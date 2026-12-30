"""共享数据模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class NetworkPacket:
    packet_id: str
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    timestamp: datetime
    payload: bytes
    flow_id: str
    # L2
    src_mac: str = ""
    dst_mac: str = ""
    # L3
    ip_ttl: int = 0
    ip_tos: int = 0
    ip_id: int = 0
    ip_flags: str = ""
    ip_length: int = 0
    # L4 TCP
    tcp_flags: str = ""
    tcp_seq: int = 0
    tcp_ack: int = 0
    tcp_window: int = 0
    # 帧信息
    packet_length: int = 0
    payload_length: int = 0


@dataclass
class NetworkFlow:
    flow_id: str
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    packets: list[NetworkPacket] = field(default_factory=list)
    reassembled_payload: bytes = b""
    # 传输层统计（流重组后计算）
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class ApplicationLayerEvent:
    """协议级应用层事件（正常业务语义，非取证推断）。"""

    event_id: str
    event_type: str
    protocol: str
    timestamp: datetime
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    flow_id: str
    plaintext: str
    fields: dict[str, Any] = field(default_factory=dict)
