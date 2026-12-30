"""PCAP 解析 → 流重组 → 多协议明文应用层事件提取。"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from scapy.all import IP, TCP, UDP, Raw, rdpcap  # type: ignore[import-untyped]

from .layer_meta import (
    compute_flow_stats,
    parse_ethernet,
    parse_ip_meta,
    parse_tcp_meta,
)
from .models import ApplicationLayerEvent, NetworkFlow, NetworkPacket
from .protocols import (
    extract_dns_events,
    extract_ftp_events,
    extract_http_events,
    extract_smtp_events,
    extract_telnet_events,
)
from .protocols.ymsg import extract_ymsg_events, is_ymsg_payload
from .protocols.dns import extract_dns_from_packet
from .protocols.http import extract_http_from_packet

# 按端口优先匹配的协议提取器（TCP 流）
FLOW_EXTRACTORS = [
    (lambda f: f.dst_port == 53 or f.src_port == 53, extract_dns_events),
    (lambda f: f.dst_port in (80, 8080, 8000, 8888) or f.src_port in (80, 8080, 8000, 8888), extract_http_events),
    (lambda f: f.dst_port in (20, 21) or f.src_port in (20, 21), extract_ftp_events),
    (lambda f: f.dst_port in (25, 465, 587, 2525) or f.src_port in (25, 465, 587, 2525), extract_smtp_events),
    (lambda f: f.dst_port in (5050, 5101) or f.src_port in (5050, 5101), extract_ymsg_events),
    (lambda f: f.dst_port == 23 or f.src_port == 23, extract_telnet_events),
]

# 兜底：按载荷特征尝试（不含 Telnet——仅 23 端口，避免 TLS 密文误报）
FALLBACK_EXTRACTORS = [
    extract_http_events,
    extract_ymsg_events,
    extract_ftp_events,
    extract_smtp_events,
    extract_dns_events,
]


def _flow_key(src_ip: str, dst_ip: str, sport: int, dport: int, proto: str) -> str:
    endpoints = tuple(sorted([(src_ip, sport), (dst_ip, dport)]))
    raw = f"{proto}:{endpoints[0]}:{endpoints[1]}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def parse_pcap(pcap_path: str) -> list[NetworkPacket]:
    packets: list[NetworkPacket] = []
    for idx, pkt in enumerate(rdpcap(pcap_path)):
        if not pkt.haslayer(IP):
            continue
        ip = pkt[IP]
        proto = "TCP" if pkt.haslayer(TCP) else "UDP" if pkt.haslayer(UDP) else "OTHER"
        if proto == "OTHER":
            continue
        l4 = pkt[TCP] if proto == "TCP" else pkt[UDP]
        payload = bytes(pkt[Raw].load) if pkt.haslayer(Raw) else b""
        ts = datetime.fromtimestamp(float(pkt.time), tz=timezone.utc)
        sport, dport = int(l4.sport), int(l4.dport)
        flow_id = _flow_key(ip.src, ip.dst, sport, dport, proto)

        src_mac, dst_mac = parse_ethernet(pkt)
        ip_meta = parse_ip_meta(ip)
        tcp_meta: dict = {}
        if proto == "TCP":
            tcp_meta = parse_tcp_meta(l4)

        packets.append(
            NetworkPacket(
                packet_id=f"pkt_{idx}",
                src_ip=ip.src,
                dst_ip=ip.dst,
                src_port=sport,
                dst_port=dport,
                protocol=proto,
                timestamp=ts,
                payload=payload,
                flow_id=flow_id,
                src_mac=src_mac,
                dst_mac=dst_mac,
                ip_ttl=ip_meta["ip_ttl"],
                ip_tos=ip_meta["ip_tos"],
                ip_id=ip_meta["ip_id"],
                ip_flags=ip_meta["ip_flags"],
                ip_length=ip_meta["ip_length"],
                tcp_flags=tcp_meta.get("tcp_flags", ""),
                tcp_seq=tcp_meta.get("tcp_seq", 0),
                tcp_ack=tcp_meta.get("tcp_ack", 0),
                tcp_window=tcp_meta.get("tcp_window", 0),
                packet_length=len(bytes(pkt)),
                payload_length=len(payload),
            )
        )
    return packets


def reassemble_flows(packets: list[NetworkPacket]) -> dict[str, NetworkFlow]:
    flows: dict[str, NetworkFlow] = {}
    for pkt in packets:
        if pkt.flow_id not in flows:
            flows[pkt.flow_id] = NetworkFlow(
                flow_id=pkt.flow_id,
                src_ip=pkt.src_ip,
                dst_ip=pkt.dst_ip,
                src_port=pkt.src_port,
                dst_port=pkt.dst_port,
                protocol=pkt.protocol,
            )
        flows[pkt.flow_id].packets.append(pkt)
    for flow in flows.values():
        flow.packets.sort(key=lambda p: p.timestamp)
        flow.reassembled_payload = b"".join(p.payload for p in flow.packets if p.payload)
        flow.stats = compute_flow_stats(flow)
    return flows


def extract_application_events(
    packets: list[NetworkPacket],
    flows: dict[str, NetworkFlow],
) -> list[ApplicationLayerEvent]:
    """从 PCAP 提取全部协议的明文应用层事件。"""
    events: list[ApplicationLayerEvent] = []
    handled_flows: set[str] = set()

    # UDP DNS：逐包解析（每包通常是一个完整 DNS 消息）
    for pkt in packets:
        if pkt.protocol == "UDP" and (pkt.dst_port == 53 or pkt.src_port == 53):
            events.extend(extract_dns_from_packet(pkt))
            handled_flows.add(pkt.flow_id)

    # TCP 流：按端口优先 + 载荷特征兜底
    for flow in flows.values():
        if flow.protocol != "TCP" or not flow.reassembled_payload:
            continue
        if flow.flow_id in handled_flows and (flow.dst_port == 53 or flow.src_port == 53):
            continue

        matched = False
        for pred, extractor in FLOW_EXTRACTORS:
            if pred(flow):
                found = extractor(flow)
                if found:
                    events.extend(found)
                    matched = True
                    break
        if not matched:
            for extractor in FALLBACK_EXTRACTORS:
                found = extractor(flow)
                if found:
                    events.extend(found)
                    break

    # 独立单包 HTTP（无流重组场景）
    for pkt in packets:
        if pkt.protocol == "TCP" and pkt.payload:
            http_evts = extract_http_from_packet(pkt)
            existing_ids = {e.event_id for e in events}
            events.extend(e for e in http_evts if e.event_id not in existing_ids)

    events.sort(key=lambda e: e.timestamp)
    return events


def process_pcap(pcap_path: str) -> tuple[list[NetworkPacket], dict[str, NetworkFlow], list[ApplicationLayerEvent]]:
    """PCAP → 流重组 → 多协议明文应用层事件。"""
    packets = parse_pcap(pcap_path)
    flows = reassemble_flows(packets)
    events = extract_application_events(packets, flows)
    return packets, flows, events
