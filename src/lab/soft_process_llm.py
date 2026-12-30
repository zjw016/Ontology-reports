"""软标准（过程完整度 0～3）由 LLM 语义评判。"""

from __future__ import annotations

import json
from typing import Any

from ..agent.config import LLMConfig
from ..agent.llm_json import chat_extra_body, parse_llm_json
from .fact_rubric_templates import SOFT_LEVEL_LABELS

_SOFT_SYSTEM = """你是网络取证实验报告的过程完整性评审员。

只评「软标准」：**学生是否说明了本题答案/结果是如何得到的**（因果链、依据来源）。
不评最终答案对错（硬标准另评），也不要求具体操作细节（过滤器语法、Follow Stream 命令等）。

等级（必须取 0～3 整数）：
- 0 未说明：只给结论或完全未写过程
- 1 笼统来源：提到看过流量/邮件/附件但未说明如何推出答案
- 2 有依据：说明了查看了什么内容、依据什么信息得到结果
- 3 清楚完整：因果链清楚，依据与结论对应，反馈可精确复核

规则：
- 依据提供的融合文本（正文 + 截图转写），不得臆造
- 每个检查项独立打分
- reason 精确一句话；quote 摘录支持该等级的原文片段（无则空串）
- 只输出 JSON，不要 Markdown"""


def _soft_user_prompt(
    *,
    scope: str,
    items: list[dict[str, Any]],
    report_text: str,
    text_limit: int = 12000,
) -> str:
    compact = [
        {
            "id": it.get("id"),
            "label": it.get("label"),
            "levels": it.get("levels") or SOFT_LEVEL_LABELS,
        }
        for it in items
    ]
    body = report_text[:text_limit]
    if len(report_text) > text_limit:
        body += "\n\n…（下文已截断）"
    return f"""评审范围：{scope}

待评软标准检查项：
{json.dumps(compact, ensure_ascii=False, indent=2)}

待评文本（实验报告融合文本：正文 + 截图详细转写）：
---
{body}
---

输出 JSON：
{{
  "items": [
    {{"id": "检查项id", "level": 0, "reason": "判定理由", "quote": "原文摘录"}}
  ]
}}
"""


def _call_soft_llm(llm_config: LLMConfig, user_msg: str) -> str:
    client = llm_config.create_client()
    kwargs: dict[str, Any] = {
        "model": llm_config.model,
        "messages": [
            {"role": "system", "content": _SOFT_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": 4096,
        "temperature": 0,
    }
    extra = chat_extra_body(llm_config)
    if extra:
        kwargs["extra_body"] = extra
    resp = client.chat.completions.create(**kwargs)
    return (resp.choices[0].message.content or "").strip()


def _parse_soft_levels(raw: str, items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    data = parse_llm_json(raw)
    by_id: dict[str, dict[str, Any]] = {}
    for row in data.get("items") or []:
        if not isinstance(row, dict):
            continue
        iid = str(row.get("id") or "").strip()
        if not iid:
            continue
        try:
            level = int(row.get("level", 0))
        except (TypeError, ValueError):
            level = 0
        level = max(0, min(3, level))
        by_id[iid] = {
            "level": level,
            "reason": str(row.get("reason") or "").strip(),
            "quote": str(row.get("quote") or "").strip()[:300],
        }
    expected = {str(it.get("id")) for it in items if it.get("id")}
    for iid in expected - set(by_id):
        by_id[iid] = {"level": 0, "reason": "LLM 未返回该项", "quote": ""}
    return by_id


def _result_from_level(
    item: dict[str, Any],
    level: int,
    *,
    method: str,
    reason: str = "",
    quote: str = "",
) -> dict[str, Any]:
    levels = item.get("levels") or SOFT_LEVEL_LABELS
    label = next((l["label"] for l in levels if l.get("level") == level), str(level))
    detail = f"过程完整度 {level}/3（{label}）"
    if reason:
        detail += f" — {reason}"
    out = {
        "id": item.get("id"),
        "label": item.get("label"),
        "standard": "soft",
        "grading": item.get("grading", "level_0_3"),
        "level": level,
        "level_label": label,
        "score": round(level / 3.0, 2),
        "detail": detail,
        "method": method,
    }
    if quote:
        out["quote"] = quote
    if reason:
        out["reason"] = reason
    return out


def evaluate_soft_items(
    items: list[dict[str, Any]],
    report_text: str,
    *,
    scope: str = "过程",
    llm_config: LLMConfig | None = None,
    use_llm: bool = True,
) -> list[dict[str, Any]]:
    """
    评 soft_process 列表。
    use_llm=True 且已配置 API Key 时走 LLM；否则回退正则 level_patterns。
    """
    if not items:
        return []

    if use_llm and llm_config and llm_config.enabled:
        try:
            raw = _call_soft_llm(
                llm_config,
                _soft_user_prompt(scope=scope, items=items, report_text=report_text),
            )
            levels = _parse_soft_levels(raw, items)
            return [
                _result_from_level(
                    it,
                    levels.get(str(it.get("id")), {}).get("level", 0),
                    method="llm",
                    reason=levels.get(str(it.get("id")), {}).get("reason", ""),
                    quote=levels.get(str(it.get("id")), {}).get("quote", ""),
                )
                for it in items
            ]
        except Exception as exc:
            return [
                _result_from_level(
                    it,
                    _soft_level_rules(report_text, it),
                    method="rules_fallback",
                    reason=f"LLM 失败回退规则: {exc}",
                )
                for it in items
            ]

    return [
        _result_from_level(it, _soft_level_rules(report_text, it), method="rules")
        for it in items
    ]


def _soft_level_rules(report_text: str, item: dict[str, Any]) -> int:
    from .evaluate_fact_rubric import _soft_level

    return _soft_level(report_text, item)
