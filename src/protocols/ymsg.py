"""Yahoo Messenger (YMSG) 协议解析。"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models import ApplicationLayerEvent, NetworkFlow, NetworkPacket

YMSG_PORTS = {5050, 5101}

SERVICE_NAMES = {
    1: "Logon",
    2: "Logoff",
    3: "Notify",
    4: "BuddyList",
    6: "NewMail",
    7: "UserOnline",
    8: "UserOffline",
    12: "Heartbeat",
    13: "Heartbeat",
    15: "List",
    17: "Ping",
    18: "Logoff",
    24: "UserOnline2",
    25: "UserOffline2",
    32: "CustomStatus",
    53: "FileTransfer",
    74: "PictureStatus",
    77: "PictureUpload",
    96: "PictureChecksum",
    133: "PingResponse",
    148: "Status15",
    149: "List15",
}


def is_ymsg_payload(payload: bytes) -> bool:
    return len(payload) >= 4 and payload[:4] == b"YMSG"


def _parse_kv_body(data: bytes) -> dict[str, str]:
    """解析 YMSG null 分隔的 key\\0value\\0 键值对。"""
    pairs: dict[str, str] = {}
    parts = data.split(b"\x00")
    i = 0
    while i + 1 < len(parts):
        key = parts[i].decode("utf-8", errors="replace")
        val = parts[i + 1].decode("utf-8", errors="replace")
        if key:
            pairs[key] = val
        i += 2
    return pairs


def _parse_ymsg_packet(payload: bytes, offset: int = 0) -> tuple[dict | None, int]:
    """从 offset 解析单个 YMSG 报文，返回 (parsed, next_offset)。"""
    if offset + 20 > len(payload) or not is_ymsg_payload(payload[offset:]):
        return None, offset + 1

    base = offset
    version, length, service, status, session_id = struct.unpack(
        "!HHHHI", payload[offset + 4 : offset + 16]
    )
    body_start = offset + 20
    body_end = body_start + length
    if body_end > len(payload):
        body_end = len(payload)
    body = payload[body_start:body_end]
    kv = _parse_kv_body(body)

    parsed = {
        "version": version,
        "length": length,
        "service": service,
        "service_name": SERVICE_NAMES.get(service, f"Unknown({service})"),
        "status": status,
        "session_id": session_id,
        "fields": kv,
        "username": kv.get("1", kv.get("0", "")),
        "message": kv.get("14", kv.get("97", "")),
        "recipient": kv.get("5", kv.get("4", "")),
        "status_msg": kv.get("10", kv.get("19", "")),
    }
    return parsed, body_end


def _split_ymsg_messages(payload: bytes) -> list[dict]:
    """从 TCP 流中切分多个 YMSG 报文。"""
    messages: list[dict] = []
    offset = 0
    while offset < len(payload):
        idx = payload.find(b"YMSG", offset)
        if idx == -1:
            break
        parsed, next_off = _parse_ymsg_packet(payload, idx)
        if parsed:
            messages.append(parsed)
            offset = max(next_off, idx + 4)
        else:
            offset = idx + 4
    return messages


def _make_event(flow_or_pkt, parsed: dict, idx: int, plaintext: str) -> ApplicationLayerEvent:
    from ..models import ApplicationLayerEvent

    service = parsed["service"]
    event_type = {
        1: "YMSGLogonEvent",
        2: "YMSGLogoffEvent",
        4: "YMSGBuddyListEvent",
        6: "YMSGMessageEvent",
        53: "YMSGFileTransferEvent",
    }.get(service, "YMSGPacketEvent")

    fields = {
        "ymsgService": parsed["service_name"],
        "ymsgServiceCode": service,
        "ymsgStatus": parsed["status"],
        "ymsgSessionId": parsed["session_id"],
        "ymsgVersion": parsed["version"],
    }
    if parsed["username"]:
        fields["ymsgUsername"] = parsed["username"]
    if parsed["message"]:
        fields["ymsgMessage"] = parsed["message"]
    if parsed["recipient"]:
        fields["ymsgRecipient"] = parsed["recipient"]
    if parsed["status_msg"]:
        fields["ymsgStatusMessage"] = parsed["status_msg"]
    if parsed["fields"]:
        fields["ymsgFields"] = parsed["fields"]

    if hasattr(flow_or_pkt, "flow_id"):
        flow_id = flow_or_pkt.flow_id
        src_ip, dst_ip = flow_or_pkt.src_ip, flow_or_pkt.dst_ip
        src_port, dst_port = flow_or_pkt.src_port, flow_or_pkt.dst_port
        ts = flow_or_pkt.packets[0].timestamp if flow_or_pkt.packets else None
        eid = f"evt_{flow_id}_ymsg_{idx}"
    else:
        flow_id = flow_or_pkt.flow_id
        src_ip, dst_ip = flow_or_pkt.src_ip, flow_or_pkt.dst_ip
        src_port, dst_port = flow_or_pkt.src_port, flow_or_pkt.dst_port
        ts = flow_or_pkt.timestamp
        eid = f"evt_{flow_or_pkt.packet_id}_ymsg_{idx}"

    return ApplicationLayerEvent(
        event_id=eid,
        event_type=event_type,
        protocol="YMSG",
        timestamp=ts,
        src_ip=src_ip,
        dst_ip=dst_ip,
        src_port=src_port,
        dst_port=dst_port,
        flow_id=flow_id,
        plaintext=plaintext[:2000],
        fields=fields,
    )


def extract_ymsg_events(flow: NetworkFlow) -> list[ApplicationLayerEvent]:
    payload = flow.reassembled_payload
    if not is_ymsg_payload(payload) and flow.dst_port not in YMSG_PORTS and flow.src_port not in YMSG_PORTS:
        return []

    messages = _split_ymsg_messages(payload)
    if not messages:
        return []

    events = []
    for i, parsed in enumerate(messages):
        snippet = f"YMSG {parsed['service_name']} user={parsed['username']}"
        if parsed["message"]:
            snippet += f" msg={parsed['message'][:100]}"
        events.append(_make_event(flow, parsed, i, snippet))
    return events


def extract_ymsg_from_http_post(event_fields: dict, plaintext: str) -> list[dict]:
    """HTTP POST body 内嵌的 YMSG（如 filetransfer.msg.yahoo.com）。"""
    body = event_fields.get("hasPostData") or event_fields.get("hasBody") or plaintext
    if isinstance(body, str):
        body = body.encode("latin-1", errors="replace")
    if not is_ymsg_payload(body):
        return []
    return _split_ymsg_messages(body)
