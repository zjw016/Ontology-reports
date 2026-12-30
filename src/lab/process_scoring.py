"""过程分：按「步骤→结果→(可选)分析」叙事结构 + 参考取证步骤。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .scoring_standard import load_plan_for_grading
from .step_catalog import (
    _has_llm_process_quad,
    evaluate_process_from_quad,
    evaluate_process_narrative,
    match_reference_steps,
    quad_narrative_text,
)

_DEFAULT_SCORING_STANDARD = (
    Path(__file__).resolve().parents[2] / "output" / "lab" / "scoring-standard.json"
)


_PROCESS_START_RE = re.compile(
    r"四[、.．\s]*实验过程|(?:^|\n)\s*实验过程\s*$",
    re.I | re.M,
)
_GUIDE_SECTION_RE = re.compile(
    r"^[一二三四五六七八九十]+[、.．]\s*(实验目的|实验环境|实验要求|实验任务)",
    re.I | re.M,
)
_GUIDE_QUESTION_STEM_RE = re.compile(
    r"^[（(]?\s*[1-8]\s*[）)]\s*(?:Ann|他们|嵌入|附件|图片|约会).{0,80}(是什么|有哪些)[？?]?\s*$",
    re.I,
)


def is_guide_boilerplate_line(text: str) -> bool:
    """指导书模板行：实验目的/任务、重复题干等，不可作答案或过程证据。"""
    t = (text or "").strip()
    if not t:
        return False
    if _GUIDE_SECTION_RE.search(t):
        return True
    if _GUIDE_QUESTION_STEM_RE.match(t):
        return True
    if re.search(
        r"围绕以下问题展开调查|提取相关证据|本实验旨在|学习运用\s*Wireshark",
        t,
        re.I,
    ) and len(t) < 400:
        return True
    return False


def extract_process_section(full_text: str) -> str:
    if not full_text:
        return ""
    patterns = [
        r"(四[、.．\s]*实验过程[\s\S]*?)(?=\n\s*[五六]、|\n\s*五、|\n\s*实验结果|\n\s*结论|\Z)",
        r"(实验过程[\s\S]{80,}?)(?=\n\s*实验结果|\n\s*五、|\n\s*六、|\Z)",
    ]
    for pat in patterns:
        m = re.search(pat, full_text, re.I)
        if m:
            return m.group(1).strip()
    return ""


def extract_evidence_text(full_text: str) -> str:
    """学生可作答正文：从「实验过程」起（含过程、实验结果、文末汇总），剔除目的/任务模板。"""
    if not full_text:
        return ""
    m = re.search(
        r"(四[、.．\s]*实验过程[\s\S]*)",
        full_text,
        re.I,
    )
    if not m:
        m = re.search(r"((?:^|\n)实验过程[\s\S]*)", full_text, re.I | re.M)
    body = m.group(1).strip() if m else extract_process_section(full_text)
    if not body:
        return full_text
    lines = []
    for line in body.splitlines():
        if is_guide_boilerplate_line(line):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _forensic_narrative_text(
    process_section: str,
    full_text: str,
    questions: list[dict],
) -> str:
    parts: list[str] = []
    if process_section and len(process_section.strip()) >= 60:
        parts.append(process_section)

    for q in questions or []:
        sec = (q.get("section_preview") or "") + " " + " ".join(
            q.get("answer_candidates") or []
        )
        if re.search(
            r"Wireshark|Follow\s*TCP|流跟踪|\.eml|SMTP|AUTH|附件|md5|导出|Outlook|587|secretrendezvous",
            sec,
            re.I,
        ):
            parts.append(sec)

    if parts:
        return "\n".join(parts)
    ev = extract_evidence_text(full_text)
    return ev[:12000] if ev else (full_text[:12000] if full_text else "")


def _answers_without_process(full_text: str, process_section: str) -> bool:
    has_summary = bool(
        re.search(
            r"(?:^|\n)\s*[1-8][.、．]\s*(?:Ann|情人|附件|MD5|约会|嵌入)",
            full_text,
            re.I | re.M,
        )
    )
    process_rich = len(process_section) >= 120 and bool(
        re.search(r"Wireshark|流跟踪|Follow|\.eml|截图|SMTP", process_section, re.I)
    )
    return has_summary and not process_rich


def score_forensic_process(
    extraction: dict[str, Any],
    *,
    scoring_standard_path: str | Path | None = None,
    reference_path: str | Path | None = None,
    process_section: str = "",
    full_text: str = "",
) -> dict[str, Any]:
    """
    过程分：目的步骤 → 关键中间结果 → 最终结果 → 分析（见 scoring-standard.json）。

    - 步骤简短、突出目的；Wireshark/eml/邮件客户端等路径等效
    - 中间结果与最终结果对照 report-answers
    - 分析须有（说明/如图/因此等）
    """
    questions = extraction.get("questions", [])
    image_count = int(extraction.get("image_count", 0) or 0)
    process_section = process_section or extraction.get("process_section_text", "")
    full_text = full_text or extraction.get("full_document_text", "")

    ref = Path(scoring_standard_path or reference_path or _DEFAULT_SCORING_STANDARD)
    narrative = _forensic_narrative_text(process_section, full_text, questions)

    plan_meta: dict[str, Any] = {}
    narrative_eval: dict[str, Any] = {}
    match: dict[str, Any] = {}

    use_llm_quad = _has_llm_process_quad(extraction)

    if ref.is_file():
        plan = load_plan_for_grading(ref)
        plan_meta = {
            "scoring_standard": str(ref.resolve()),
            "reference_source": plan.get("rubric_source") or plan.get("source", ""),
            "reference_title": plan.get("title", ""),
            "schema": plan.get("schema", ""),
            "narrative_model": plan.get("narrative_model", {}),
            "reference_answers": plan.get("reference_answers", {}),
            "process_grading_mode": "llm_quad" if use_llm_quad else "narrative_regex",
        }
        if use_llm_quad:
            narrative_eval = evaluate_process_from_quad(plan, extraction)
            match = match_reference_steps(
                quad_narrative_text(extraction), plan, questions=questions
            )
        else:
            narrative_eval = evaluate_process_narrative(
                narrative,
                plan,
                questions,
                full_text=full_text,
                process_section=process_section,
            )
            match = match_reference_steps(narrative, plan, questions=questions)
        plan_meta["reference_required_total"] = match.get("required_total", 0)
    else:
        narrative_eval = {"structure_score": 0.0, "per_question": [], "global_cycle": {}}
        match = {"coverage": 0.0, "hits": [], "misses": [], "required_hit": 0}

    answers_only = _answers_without_process(full_text, process_section)
    structure_score = float(narrative_eval.get("structure_score", 0))
    if answers_only:
        structure_score *= 0.4

    if image_count >= 3 and len(process_section) >= 100:
        screenshot_factor = 1.0
    elif image_count >= 1:
        screenshot_factor = 0.9
    else:
        screenshot_factor = 0.6

    final_score = min(1.0, structure_score * screenshot_factor)

    complete = int(narrative_eval.get("complete_cycles", 0))
    analysis_n = int(narrative_eval.get("analysis_count", 0))
    q_cycles = narrative_eval.get("per_question") or []
    complete_q = sum(1 for p in q_cycles if p.get("pattern") == "complete")
    result_ok = sum(1 for p in q_cycles if p.get("has_result"))
    inter_ok = sum(
        1 for p in q_cycles if float(p.get("intermediate_ratio", 0)) >= 0.5
    )
    analysis_q = sum(1 for p in q_cycles if p.get("has_analysis"))

    detail = (
        f"过程：完整 {complete_q}/8 题（目的+中间结果+结果+分析）；"
        f"中间结果 {inter_ok}/8、最终结果 {result_ok}/8、分析 {analysis_q}/8；"
        f"结构分 {structure_score:.0%}"
    )
    detail += f"；截图 {image_count} 张"
    if answers_only:
        detail += "；主要为答案汇总、缺少实验过程（扣分）"

    miss_cycles = [
        f"Q{p['index']}"
        for p in q_cycles
        if p.get("pattern") in ("partial", "result_only", "step_only", "missing", "empty")
    ]
    if miss_cycles[:6]:
        detail += "；待补全：" + "、".join(miss_cycles[:6])

    return {
        "score": round(final_score, 2),
        "grading_mode": narrative_eval.get("grading_mode", "narrative_regex"),
        "structure_score": round(structure_score, 2),
        "coverage": float(match.get("coverage", 0)),
        "global_coverage": float(match.get("global_coverage", 0)),
        "per_question_avg": float(narrative_eval.get("cycle_avg", 0)),
        "screenshot_factor": screenshot_factor,
        "chain_hits": [{"id": h["id"], "label": h.get("label", h["id"])} for h in match.get("hits", [])],
        "chain_misses": [m for m in match.get("misses", []) if m.get("required")],
        "per_question": q_cycles,
        "narrative": narrative_eval,
        "reference_steps": match.get("per_question", []),
        "process_section_len": len(process_section),
        "answers_only_penalty": answers_only,
        "detail": detail,
        "reference_plan": plan_meta,
    }
