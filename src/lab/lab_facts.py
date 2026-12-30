"""本实验 PCAP（BDE983）可核对的客观中间结果锚点，写入 scoring-standard。"""

from __future__ import annotations

from typing import Any

# 邮件相关 TCP 流（与 report-answers / 指导书一致）
SMTP_MAIL_FLOWS: list[dict[str, Any]] = [
    {
        "label": "192.168.1.159:1036 → 64.12.102.142:587（短流，约 36 包）",
        "patterns": [
            r"1036",
            r"159[:\s].*1036|1036.*587",
            r"36\s*包",
        ],
    },
    {
        "label": "192.168.1.159:1038 → 64.12.102.142:587（主流，约 454 包，含附件）",
        "patterns": [
            r"1038",
            r"159[:\s].*1038|1038.*587",
            r"454\s*包",
        ],
    },
]

GLOBAL_FLOW_ANCHORS: dict[str, Any] = {
    "smtp_flow_count": 2,
    "protocol": "SMTP/587",
    "client_ip": "192.168.1.159",
    "server_ip": "64.12.102.142",
    "flow_summaries": [
        "192.168.1.159:1036 → 64.12.102.142:587",
        "192.168.1.159:1038 → 64.12.102.142:587",
    ],
    "mail_count": 2,
    "subjects": ["lunch next week", "rendezvous"],
}
