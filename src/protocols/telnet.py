"""Telnet 明文应用层事件提取。"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models import ApplicationLayerEvent, NetworkFlow

IAC = b"\xff"
TELNET_CMD_NAMES = {251: "WILL", 252: "WONT", 253: "DO", 254: "DONT", 240: "SE"}


def _strip_telnet_control(data: bytes) -> str:
    """去除 Telnet IAC 协商字节，保留可打印文本。"""
    out = bytearray()
    i = 0
    while i < len(data):
        if data[i] == 0xFF and i + 1 < len(data):
            if data[i + 1] == 0xFF:
                out.append(0xFF)
                i += 2
            elif data[i + 1] in (251, 252, 253, 254) and i + 2 < len(data):
                i += 3
            else:
                i += 2
        elif data[i] >= 0x20 or data[i] in (0x0A, 0x0D, 0x09):
            out.append(data[i])
            i += 1
        else:
            i += 1
    return out.decode("utf-8", errors="replace")


def is_tls_payload(payload: bytes) -> bool:
    """TLS 记录层：ContentType=0x16 Handshake, version 0x03xx。"""
    return len(payload) >= 2 and payload[0] == 0x16 and payload[1] in (0x03, 0x02, 0x01)


def extract_telnet_events(flow: NetworkFlow) -> list[ApplicationLayerEvent]:
    # Telnet 标准端口为 23；非 23 端口不做 Telnet 解析（避免 TLS 密文误触发 IAC）
    if flow.dst_port != 23 and flow.src_port != 23:
        return []

    payload = flow.reassembled_payload
    if is_tls_payload(payload):
        return []
    # YMSG / XMPP 等 IM 协议不是 Telnet
    if payload[:4] == b"YMSG":
        return []
    if b"jabber" in payload[:200] or b"xmpp" in payload[:200]:
        return []

    ts = flow.packets[0].timestamp if flow.packets else None
    if ts is None:
        return []

    from ..models import ApplicationLayerEvent

    events: list[ApplicationLayerEvent] = []

    for i, pkt in enumerate(flow.packets):
        if not pkt.payload:
            continue
        text = _strip_telnet_control(pkt.payload).strip()
        if not text:
            continue

        is_input = pkt.src_port != 23
        lines = [ln.strip() for ln in re.split(r"[\r\n]+", text) if ln.strip()]
        for j, line in enumerate(lines):
            fields: dict = {"telnetText": line}
            if is_input:
                fields["telnetCommand"] = line
                event_type = "TelnetInputEvent"
            else:
                fields["telnetEcho"] = line
                event_type = "TelnetOutputEvent"

            events.append(
                ApplicationLayerEvent(
                    event_id=f"evt_{flow.flow_id}_telnet_{i}_{j}",
                    event_type=event_type,
                    protocol="Telnet",
                    timestamp=pkt.timestamp,
                    src_ip=pkt.src_ip,
                    dst_ip=pkt.dst_ip,
                    src_port=pkt.src_port,
                    dst_port=pkt.dst_port,
                    flow_id=flow.flow_id,
                    plaintext=line,
                    fields=fields,
                )
            )
    return events
