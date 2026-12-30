"""软标准等级说明（过程完整性：结果是如何得到的）。"""

from __future__ import annotations

from typing import Any

SOFT_LEVEL_LABELS: list[dict[str, Any]] = [
    {"level": 0, "label": "未说明", "description": "只给结论或完全未写过程"},
    {"level": 1, "label": "笼统来源", "description": "提到看过相关内容但未说明如何推出答案"},
    {"level": 2, "label": "有依据", "description": "说明了查看内容与推导依据"},
    {"level": 3, "label": "清楚完整", "description": "因果链清楚，依据与结论对应"},
]
