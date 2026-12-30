"""链路层 / 网络层 / 传输层元数据解析。"""

from __future__ import annotations

import struct
from typing import Any

# TCP 标志位
TCP_FLAG_NAMES = ["FIN", "SYN", "RST", "PSH", "ACK", "URG", "ECE", "CWR"]


def decode_tcp_flags(tcp_layer) -> str:
    flags = int(tcp_layer.flags)
    names = [TCP_FLAG_NAMES[i] for i in range(8) if flags & (1 << i)]
    return ",".join(names) if names else "NONE"


def parse_ethernet(pkt) -> tuple[str, str]:
    if pkt.haslayer("Ether"):
        eth = pkt["Ether"]
        return str(eth.src), str(eth.dst)
    return "", ""


def parse_ip_meta(ip_layer) -> dict[str, Any]:
    flags = []
    if int(ip_layer.flags) & 0x2:
        flags.append("DF")
    if int(ip_layer.flags) & 0x1:
        flags.append("MF")
    return {
        "ip_ttl": int(ip_layer.ttl),
        "ip_tos": int(ip_layer.tos),
        "ip_id": int(ip_layer.id),
        "ip_flags": ",".join(flags) if flags else "",
        "ip_length": int(ip_layer.len),
    }


def parse_tcp_meta(tcp_layer) -> dict[str, Any]:
    return {
        "tcp_flags": decode_tcp_flags(tcp_layer),
        "tcp_seq": int(tcp_layer.seq),
        "tcp_ack": int(tcp_layer.ack),
        "tcp_window": int(tcp_layer.window),
    }


def extract_tls_sni(payload: bytes) -> str | None:
    """从 TLS ClientHello 载荷中提取 SNI（不解密应用数据）。"""
    idx = 0
    while idx < len(payload) - 5:
        if payload[idx] != 0x16:  # Handshake record
            idx += 1
            continue
        if idx + 1 >= len(payload) or payload[idx + 1] not in (0x03, 0x02, 0x01):
            idx += 1
            continue
        rec_len = struct.unpack("!H", payload[idx + 3 : idx + 5])[0]
        record = payload[idx + 5 : idx + 5 + rec_len]
        if len(record) < 4 or record[0] != 0x01:  # ClientHello
            idx += 5 + max(rec_len, 1)
            continue
        sni = _parse_client_hello_sni(record)
        if sni:
            return sni
        idx += 5 + max(rec_len, 1)
    return None


def _parse_client_hello_sni(data: bytes) -> str | None:
    """解析 ClientHello 消息体中的 SNI 扩展。"""
    try:
        if len(data) < 38:
            return None
        pos = 34  # 跳过 handshake header + version + random
        session_id_len = data[pos]
        pos += 1 + session_id_len
        if pos + 2 > len(data):
            return None
        cipher_len = struct.unpack("!H", data[pos : pos + 2])[0]
        pos += 2 + cipher_len
        if pos >= len(data):
            return None
        comp_len = data[pos]
        pos += 1 + comp_len
        if pos + 2 > len(data):
            return None
        ext_total = struct.unpack("!H", data[pos : pos + 2])[0]
        pos += 2
        ext_end = pos + ext_total
        while pos + 4 <= ext_end and pos + 4 <= len(data):
            ext_type, ext_len = struct.unpack("!HH", data[pos : pos + 4])
            pos += 4
            ext_data = data[pos : pos + ext_len]
            pos += ext_len
            if ext_type == 0:  # server_name
                if len(ext_data) < 5:
                    continue
                name_len = struct.unpack("!H", ext_data[3:5])[0]
                return ext_data[5 : 5 + name_len].decode("utf-8", errors="replace")
    except (struct.error, IndexError, ValueError):
        return None
    return None


def compute_flow_stats(flow) -> dict[str, Any]:
    """从流中所有包计算传输层统计。"""
    packets = flow.packets
    if not packets:
        return {}

    byte_count = sum(p.packet_length for p in packets)
    payload_bytes = sum(p.payload_length for p in packets)
    start = packets[0].timestamp
    end = packets[-1].timestamp
    duration = (end - start).total_seconds()

    tcp_flags_seen: set[str] = set()
    for p in packets:
        if p.tcp_flags:
            for f in p.tcp_flags.split(","):
                if f:
                    tcp_flags_seen.add(f)

    tls_sni = None
    for p in packets:
        if p.payload:
            tls_sni = extract_tls_sni(p.payload)
            if tls_sni:
                break
    if not tls_sni and flow.reassembled_payload:
        tls_sni = extract_tls_sni(flow.reassembled_payload[:4096])

    return {
        "packet_count": len(packets),
        "byte_count": byte_count,
        "payload_bytes": payload_bytes,
        "start_time": start.isoformat(),
        "end_time": end.isoformat(),
        "duration_seconds": round(duration, 6),
        "tcp_flags_seen": sorted(tcp_flags_seen),
        "has_syn": "SYN" in tcp_flags_seen,
        "has_fin": "FIN" in tcp_flags_seen,
        "has_rst": "RST" in tcp_flags_seen,
        "tls_sni": tls_sni or "",
    }
