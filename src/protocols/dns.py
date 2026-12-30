"""DNS 明文应用层事件提取（UDP/TCP 53）。"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models import ApplicationLayerEvent, NetworkFlow, NetworkPacket

QTYPE_NAMES = {
    1: "A", 2: "NS", 5: "CNAME", 6: "SOA", 15: "MX",
    16: "TXT", 28: "AAAA", 33: "SRV", 255: "ANY",
}


def _read_name(data: bytes, offset: int) -> tuple[str, int]:
    labels: list[str] = []
    jumped = False
    original_offset = offset
    while offset < len(data):
        length = data[offset]
        if length == 0:
            offset += 1
            break
        if (length & 0xC0) == 0xC0:
            if offset + 1 >= len(data):
                break
            ptr = ((length & 0x3F) << 8) | data[offset + 1]
            name, _ = _read_name(data, ptr)
            labels.append(name)
            offset += 2
            if not jumped:
                original_offset = offset
            jumped = True
            break
        offset += 1
        labels.append(data[offset : offset + length].decode("ascii", errors="replace"))
        offset += length
    return ".".join(labels), (original_offset if jumped else offset)


def _parse_dns_payload(payload: bytes) -> dict | None:
    if len(payload) < 12:
        return None
    txn_id, flags, qd, an, ns, ar = struct.unpack("!HHHHHH", payload[:12])
    is_query = (flags >> 15) & 1 == 0
    offset = 12
    questions: list[dict] = []
    for _ in range(qd):
        if offset >= len(payload):
            break
        name, offset = _read_name(payload, offset)
        if offset + 4 > len(payload):
            break
        qtype, qclass = struct.unpack("!HH", payload[offset : offset + 4])
        offset += 4
        questions.append({"domain": name, "qtype": QTYPE_NAMES.get(qtype, str(qtype)), "qclass": qclass})

    answers: list[dict] = []
    for _ in range(an):
        if offset >= len(payload):
            break
        name, offset = _read_name(payload, offset)
        if offset + 10 > len(payload):
            break
        rtype, rclass, _ttl, rdlen = struct.unpack("!HHIH", payload[offset : offset + 10])
        offset += 10
        rdata = payload[offset : offset + rdlen]
        offset += rdlen
        answer: dict = {"name": name, "type": QTYPE_NAMES.get(rtype, str(rtype))}
        if rtype == 1 and len(rdata) == 4:
            answer["address"] = ".".join(str(b) for b in rdata)
        elif rtype == 28 and len(rdata) == 16:
            answer["address"] = ":".join(f"{rdata[i:i+2].hex()}" for i in range(0, 16, 2))
        elif rtype in (2, 5, 12) and rdlen > 0:
            cname, _ = _read_name(rdata, 0)
            answer["cname"] = cname
        answers.append(answer)

    return {
        "transaction_id": txn_id,
        "is_query": is_query,
        "questions": questions,
        "answers": answers,
    }


def _make_event(pkt: NetworkPacket, parsed: dict, event_type: str) -> ApplicationLayerEvent:
    from ..models import ApplicationLayerEvent

    fields: dict = {"transactionId": parsed["transaction_id"]}
    if parsed["questions"]:
        q = parsed["questions"][0]
        fields["dnsQueryDomain"] = q["domain"]
        fields["dnsQueryType"] = q["qtype"]
    if parsed["answers"]:
        addrs = [a.get("address", a.get("cname", "")) for a in parsed["answers"]]
        fields["dnsAnswer"] = "; ".join(a for a in addrs if a)
        fields["dnsAnswerRecords"] = parsed["answers"]

    return ApplicationLayerEvent(
        event_id=f"evt_{pkt.packet_id}_dns_{event_type.lower()}",
        event_type=event_type,
        protocol="DNS",
        timestamp=pkt.timestamp,
        src_ip=pkt.src_ip,
        dst_ip=pkt.dst_ip,
        src_port=pkt.src_port,
        dst_port=pkt.dst_port,
        flow_id=pkt.flow_id,
        plaintext=pkt.payload.hex(),
        fields=fields,
    )


def extract_dns_from_packet(pkt: NetworkPacket) -> list[ApplicationLayerEvent]:
    if pkt.dst_port != 53 and pkt.src_port != 53:
        return []
    parsed = _parse_dns_payload(pkt.payload)
    if not parsed or not parsed["questions"]:
        return []
    if parsed["is_query"]:
        return [_make_event(pkt, parsed, "DNSQueryEvent")]
    return [_make_event(pkt, parsed, "DNSAnswerEvent")]


def extract_dns_events(flow: NetworkFlow) -> list[ApplicationLayerEvent]:
    events: list[ApplicationLayerEvent] = []
    for pkt in flow.packets:
        events.extend(extract_dns_from_packet(pkt))
    return events
