"""硬标准由 LLM 评判：答案对错 + 事实是否提到（事实仅加分不扣分）。"""

from __future__ import annotations

import json
from typing import Any

from ..agent.config import LLMConfig
from ..agent.llm_json import chat_extra_body, parse_llm_json
from .evaluate_fact_rubric import evaluate_hard_fact
from .grading import DEFAULT_ANSWER_KEY, compare_answer

_HARD_SYSTEM = """你是网络取证实验评审员，只评「硬标准」。

两类检查项：
1. **answer（最终答案）**：对照标准答案 expected，**语义等价即正确**（correct=true/false）。
   - 邮箱/口令/MD5/文件名：精确或规范匹配。
   - 地点（location）：学生给出关键城市名（Playa del Carmen、卡门、普拉亚、carmen 等）即视为正确，即使未写完整国家或标准全称。
   - 物品对（item_pair）：学生用中文「假护照」「护照」「泳装」「游泳衣」「泳衣」等同义表述，与英文 "fake passport"、"bathing suit" 等价时，视为正确。
   优先使用下面提供的 aliases / city_aliases / country_aliases 进行判断。
2. **fact（过程事实）**：待评文本中是否**明确提到**该事实（字段、数值、操作对象等）。判 mentioned=true/false。
   - 未提到 **不算错误**，仅表示未得分
   - 提到则 mentioned=true

规则：
- 仅依据待评文本与给出的学生答案，不得臆造
- reason 一句话；quote 摘录原文（无则空串）
- 只输出 JSON"""


def _hard_user_prompt(
    *,
    scope: str,
    items: list[dict[str, Any]],
    report_text: str,
    student_answers: dict[str, str],
    text_limit: int = 12000,
) -> str:
    compact = []
    for it in items:
        row: dict[str, Any] = {
            "id": it.get("id"),
            "category": it.get("category"),
            "label": it.get("label"),
            "grading": it.get("grading"),
        }
        if it.get("category") == "answer":
            row["expected"] = it.get("expected", "")
            row["answer_type"] = it.get("answer_type", "")
            row["student_answer"] = student_answers.get(str(it.get("id")), "")
            # Enrich with alias data for semantic judgment (location / item_pair)
            idx = None
            iid = str(it.get("id") or "")
            if iid.startswith("Q") and "_answer" in iid:
                try:
                    idx = int(iid[1:].split("_")[0])
                except Exception:
                    pass
            if idx and idx in DEFAULT_ANSWER_KEY:
                d = DEFAULT_ANSWER_KEY[idx]
                for k in ("aliases", "city_aliases", "country_aliases"):
                    if k in d:
                        row[k] = d[k]
            # Also keep any aliases already present in the rubric item (e.g. Q7)
            for k in ("aliases", "city_aliases", "country_aliases"):
                if k in it and k not in row:
                    row[k] = it[k]
            # Ensure the item itself has them too for rules fallback path
            for k in ("aliases", "city_aliases", "country_aliases"):
                if k in row and k not in it:
                    it[k] = row[k]  # mutate the local dict for downstream use in fallback
        if it.get("category") == "fact":
            row["hint_patterns"] = (it.get("patterns") or [])[:6]
        compact.append(row)

    body = report_text[:text_limit]
    if len(report_text) > text_limit:
        body += "\n\n…（下文已截断）"

    return f"""评审范围：{scope}

硬标准检查项：
{json.dumps(compact, ensure_ascii=False, indent=2)}

待评文本：
---
{body}
---

输出 JSON：
{{
  "items": [
    {{"id": "Q1_answer", "correct": true, "reason": "…", "quote": "…"}},
    {{"id": "Q1_fact_from", "mentioned": true, "reason": "…", "quote": "…"}}
  ]
}}
"""


def _call_hard_llm(llm_config: LLMConfig, user_msg: str) -> str:
    client = llm_config.create_client()
    kwargs: dict[str, Any] = {
        "model": llm_config.model,
        "messages": [
            {"role": "system", "content": _HARD_SYSTEM},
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


def _parse_hard_response(
    raw: str,
    items: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    data = parse_llm_json(raw)
    by_id: dict[str, dict[str, Any]] = {}
    for row in data.get("items") or []:
        if not isinstance(row, dict):
            continue
        iid = str(row.get("id") or "").strip()
        if iid:
            by_id[iid] = row
    return by_id


def _result_answer_llm(
    item: dict[str, Any],
    row: dict[str, Any],
    *,
    student_answer: str,
    method: str,
) -> dict[str, Any]:
    correct = bool(row.get("correct"))
    reason = str(row.get("reason") or "").strip()
    quote = str(row.get("quote") or "").strip()[:300]
    detail = "答案正确" if correct else "答案错误"
    if reason:
        detail += f" — {reason}"
    return {
        "id": item.get("id"),
        "label": item.get("label"),
        "category": "answer",
        "standard": "hard",
        "grading": "correct_incorrect",
        "passed": correct,
        "score": 1.0 if correct else 0.0,
        "score_contribution": "required",
        "detail": detail,
        "student_value": student_answer[:120],
        "expected": item.get("expected", ""),
        "method": method,
        "reason": reason,
        "quote": quote,
    }


def _result_fact_llm(
    item: dict[str, Any],
    row: dict[str, Any],
    *,
    method: str,
) -> dict[str, Any]:
    mentioned = bool(row.get("mentioned"))
    reason = str(row.get("reason") or "").strip()
    quote = str(row.get("quote") or "").strip()[:300]
    detail = "已提到（加分）" if mentioned else "未提到（不扣分）"
    if reason:
        detail += f" — {reason}"
    return {
        "id": item.get("id"),
        "label": item.get("label"),
        "category": "fact",
        "standard": "hard",
        "grading": "mentioned_not_mentioned",
        "passed": mentioned,
        "score": 1.0 if mentioned else 0.0,
        "score_contribution": "bonus",
        "detail": detail,
        "method": method,
        "reason": reason,
        "quote": quote,
    }


def _student_answer_map(
    items: list[dict[str, Any]],
    student_answer: str,
) -> dict[str, str]:
    return {
        str(it.get("id")): student_answer
        for it in items
        if it.get("category") == "answer"
    }


def evaluate_hard_items(
    items: list[dict[str, Any]],
    report_text: str,
    *,
    scope: str,
    student_answer: str = "",
    llm_config: LLMConfig | None = None,
    use_llm: bool = True,
) -> list[dict[str, Any]]:
    # 可验证性项由 verifiability_llm 单独处理，不参与硬标准百分制
    items = [
        it for it in items
        if it.get("category") != "verifiable" and it.get("grading") != "verify_against_ttl"
    ]
    if not items:
        return []

    if use_llm and llm_config and llm_config.enabled:
        try:
            raw = _call_hard_llm(
                llm_config,
                _hard_user_prompt(
                    scope=scope,
                    items=items,
                    report_text=report_text,
                    student_answers=_student_answer_map(items, student_answer),
                ),
            )
            parsed = _parse_hard_response(raw, items)
            out: list[dict[str, Any]] = []
            for it in items:
                iid = str(it.get("id"))
                row = parsed.get(iid, {})
                if it.get("category") == "answer":
                    out.append(
                        _result_answer_llm(
                            it,
                            row,
                            student_answer=student_answer,
                            method="llm",
                        )
                    )
                else:
                    if not row:
                        row = {"mentioned": False, "reason": "LLM 未返回该项"}
                    out.append(_result_fact_llm(it, row, method="llm"))
            return out
        except Exception as exc:
            return _evaluate_hard_rules_fallback(items, report_text, student_answer, str(exc))

    return _evaluate_hard_rules_fallback(items, report_text, student_answer, "")


def _get_rich_answer_key(it: dict[str, Any]) -> dict[str, Any]:
    """Build a comparison key for compare_answer / evaluate_hard_fact, merging aliases from DEFAULT when missing (esp. for item_pair)."""
    key = {
        "answer_type": it.get("answer_type", ""),
        "expected": it.get("expected", ""),
    }
    iid = str(it.get("id") or "")
    idx = None
    if iid.startswith("Q") and "_answer" in iid:
        try:
            idx = int(iid[1:].split("_")[0])
        except Exception:
            pass
    if idx and idx in DEFAULT_ANSWER_KEY:
        d = DEFAULT_ANSWER_KEY[idx]
        for k in ("aliases", "city_aliases", "country_aliases"):
            if k in d:
                key[k] = d[k]
    # Prefer any aliases already on the item (from fact-rubric for Q7 etc.)
    for k in ("aliases", "city_aliases", "country_aliases"):
        if k in it:
            key[k] = it[k]
    return key


def _evaluate_hard_rules_fallback(
    items: list[dict[str, Any]],
    report_text: str,
    student_answer: str,
    err: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for it in items:
        if it.get("category") == "answer":
            rich_key = _get_rich_answer_key(it)
            # Use the enriched key for correct semantic matching (aliases for items, city for location)
            r = evaluate_hard_fact(
                {**it, **rich_key},  # overlay so evaluate_hard_fact sees aliases etc.
                student_answer=student_answer,
                report_text=report_text,
            )
            r["method"] = "rules_fallback" if err else "rules"
            r["score_contribution"] = "required"
            if err:
                r["detail"] = f"{r['detail']}（LLM 失败: {err}）"
        else:
            r = evaluate_hard_fact(it, student_answer="", report_text=report_text)
            r["method"] = "rules_fallback" if err else "rules"
            r["score_contribution"] = "bonus"
            r["detail"] = (
                "已提到（加分）" if r.get("passed") else "未提到（不扣分）"
            ) + (f" — LLM 失败: {err}" if err else "")
        out.append(r)
    return out


def fact_bonus_rate(hard_results: list[dict[str, Any]]) -> float:
    """事实类硬标准：提到率仅用于加分，未提到不计负分。"""
    facts = [r for r in hard_results if r.get("category") == "fact"]
    if not facts:
        return 0.0
    return sum(1 for r in facts if r.get("passed")) / len(facts)
