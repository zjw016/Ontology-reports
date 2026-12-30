"""按 fact-rubric.json 评估学生报告：硬标准二值 + 软标准四级。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .grading import compare_answer

# 百分制权重（v1：含官方答案对照，语义过程等旧路径）
TOTAL_SCORE_WEIGHTS = {
    "answer": 0.50,
    "soft_process": 0.40,
    "global_facts": 0.10,
}

# v2（lab-fact-rubric/2）：过程 + 事实提到，无官方答案
V2_TOTAL_SCORE_WEIGHTS = {
    "soft_process": 0.60,
    "fact_mention": 0.30,
    "global_facts": 0.10,
}

# 融合报告：答案 30% + 过程 70%（偏重过程，与教师金标一致）
FUSED_SCORE_WEIGHTS = {
    "answer": 0.30,
    "process": 0.70,
}

PROCESS_BLEND_WEIGHTS = {
    "completeness": 0.50,
    "verifiability": 0.50,
}


def verifiability_rate(v_results: list[dict[str, Any]]) -> float | None:
    """可验证性得分率：一致=1，不一致=0，未提及=0.5。无锚点返回 None。"""
    if not v_results:
        return None
    scores: list[float] = []
    for vr in v_results:
        v = vr.get("verified")
        if v is True:
            scores.append(1.0)
        elif v is False:
            scores.append(0.0)
        else:
            scores.append(0.5)
    return sum(scores) / len(scores)


def combine_process_score(
    completeness_avg_level: float,
    verify_rate: float | None,
) -> dict[str, float]:
    """过程完整性 + 可验证性合并为过程得分率（0~1）。"""
    cw = PROCESS_BLEND_WEIGHTS["completeness"]
    vw = PROCESS_BLEND_WEIGHTS["verifiability"]
    completeness_rate = max(0.0, min(1.0, completeness_avg_level / 3.0))
    if verify_rate is None:
        return {
            "completeness_rate": round(completeness_rate, 3),
            "verifiability_rate": None,
            "process_rate": round(completeness_rate, 3),
        }
    verify_rate = max(0.0, min(1.0, verify_rate))
    process_rate = cw * completeness_rate + vw * verify_rate
    return {
        "completeness_rate": round(completeness_rate, 3),
        "verifiability_rate": round(verify_rate, 3),
        "process_rate": round(process_rate, 3),
    }


def compute_fused_total_score_100(per_q: list[dict[str, Any]]) -> dict[str, Any]:
    """融合报告百分制：答案 + 过程（权重见 FUSED_SCORE_WEIGHTS）。"""
    n = max(len(per_q), 1)
    answer_rate = sum(1 for q in per_q if q.get("answer_correct")) / n
    process_rate = sum(q.get("process_rate", 0) for q in per_q) / n
    w = FUSED_SCORE_WEIGHTS
    total = 100 * (w["answer"] * answer_rate + w["process"] * process_rate)
    completeness_rate = sum(q.get("completeness_rate", 0) for q in per_q) / n
    verify_vals = [q.get("verifiability_rate") for q in per_q if q.get("verifiability_rate") is not None]
    verify_avg = sum(verify_vals) / len(verify_vals) if verify_vals else None
    return {
        "total_score_100": round(total, 1),
        "components": {
            "answer_rate": round(answer_rate, 3),
            "process_rate": round(process_rate, 3),
            "completeness_rate": round(completeness_rate, 3),
            "verifiability_rate": round(verify_avg, 3) if verify_avg is not None else None,
        },
        "weights": dict(FUSED_SCORE_WEIGHTS),
        "process_blend": dict(PROCESS_BLEND_WEIGHTS),
        "scoring_note": (
            f"融合报告评分：答案对错 {FUSED_SCORE_WEIGHTS['answer']:.0%} + "
            f"过程 {FUSED_SCORE_WEIGHTS['process']:.0%}。"
            "过程分按证据链边覆盖（可含三维部分分）；"
            "答案与过程分别汇总后再加权。"
        ),
        "grading_mode": "fused_answer+process",
    }


def rubric_uses_official_answers(rubric: dict[str, Any]) -> bool:
    gm = rubric.get("grading_model") or {}
    if gm.get("answer_source") in ("ttl_agent_solve", "answer_key_docx"):
        return True
    note = str(gm.get("official_answer") or "")
    if "TTL 智能体解题" in note:
        return True
    for q in rubric.get("questions") or []:
        if str(q.get("official_answer") or "").strip():
            if q.get("official_answer_source") == "ttl_agent_solve":
                return True
        for h in q.get("hard_facts") or []:
            if h.get("grading") == "correct_incorrect" and h.get("category") == "answer":
                return True
    schema = str(rubric.get("schema") or "")
    if schema.startswith("lab-fact-rubric/2"):
        return False
    if "不使用" in note:
        return False
    for q in rubric.get("questions") or []:
        if q.get("official_answer"):
            return True
        for h in q.get("hard_facts") or []:
            if h.get("grading") == "correct_incorrect" or h.get("category") == "answer":
                return True
    return bool(schema.startswith("lab-fact-rubric/1"))


def _match_patterns(text: str, patterns: list[str], *, require_all: bool = False) -> bool:
    if not patterns:
        return False
    hits = [bool(re.search(p, text, re.I)) for p in patterns]
    return all(hits) if require_all else any(hits)


def _soft_level(text: str, item: dict[str, Any]) -> int:
    tiers: list[list[str]] = item.get("level_patterns") or []
    level = 0
    for i, pats in enumerate(tiers, start=1):
        if _match_patterns(text, pats):
            level = i
    return min(level, 3)


def _student_answer_for_question(extraction: dict[str, Any], index: int) -> str:
    for q in extraction.get("questions") or []:
        if int(q.get("index", 0)) == index:
            return str(q.get("text_answer") or q.get("answer") or "").strip()
    return ""


def _collect_report_text(extraction: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("full_document_text", "process_section_text", "results_section_text"):
        v = extraction.get(key)
        if v:
            parts.append(str(v))
    for q in extraction.get("questions") or []:
        for key in ("text_answer", "answer", "purpose", "intermediates", "analysis"):
            v = q.get(key)
            if isinstance(v, list):
                parts.extend(str(x) for x in v)
            elif v:
                parts.append(str(v))
    return "\n".join(parts)


def evaluate_hard_fact(
    item: dict[str, Any],
    *,
    student_answer: str,
    report_text: str,
) -> dict[str, Any]:
    grading = item.get("grading", "")
    if grading == "correct_incorrect":
        key = {
            "answer_type": item.get("answer_type", ""),
            "expected": item.get("expected", ""),
        }
        for k in ("aliases", "city_aliases", "country_aliases"):
            if item.get(k):
                key[k] = item[k]
        ok, score, detail = compare_answer(student_answer, key)
        return {
            "id": item.get("id"),
            "label": item.get("label"),
            "category": "answer",
            "standard": "hard",
            "grading": grading,
            "passed": ok,
            "score": score,
            "score_contribution": "required",
            "detail": detail,
            "student_value": student_answer[:120],
            "expected": item.get("expected", ""),
            "method": "rules",
        }

    patterns = item.get("patterns") or []
    mentioned = _match_patterns(
        report_text,
        patterns,
        require_all=bool(item.get("require_all_patterns")),
    )
    return {
        "id": item.get("id"),
        "label": item.get("label"),
        "category": "fact",
        "standard": "hard",
        "grading": grading,
        "passed": mentioned,
        "score": 1.0 if mentioned else 0.0,
        "score_contribution": "bonus",
        "detail": "已提到（加分）" if mentioned else "未提到（不扣分）",
        "patterns": patterns[:4],
        "method": "rules",
    }


def evaluate_soft_item(item: dict[str, Any], report_text: str) -> dict[str, Any]:
    level = _soft_level(report_text, item)
    levels = item.get("levels") or []
    label = next((l["label"] for l in levels if l.get("level") == level), str(level))
    return {
        "id": item.get("id"),
        "label": item.get("label"),
        "standard": "soft",
        "grading": item.get("grading", "level_0_3"),
        "level": level,
        "level_label": label,
        "score": round(level / 3.0, 2),
        "detail": f"过程完整度 {level}/3（{label}）",
        "method": "rules",
    }


def evaluate_question(
    question_rubric: dict[str, Any],
    *,
    student_answer: str,
    report_text: str,
    llm_config: Any | None = None,
    use_llm_hard: bool = True,
    use_llm_soft: bool = True,
    use_official_answers: bool = True,
) -> dict[str, Any]:
    from .hard_rubric_llm import evaluate_hard_items, fact_bonus_rate
    from .soft_process_llm import evaluate_soft_items

    qidx = question_rubric.get("index", "?")
    hard_results = evaluate_hard_items(
        question_rubric.get("hard_facts") or [],
        report_text,
        scope=f"Q{qidx} {question_rubric.get('text', '')}",
        student_answer=student_answer,
        llm_config=llm_config,
        use_llm=use_llm_hard,
    )

    answer_row = next((r for r in hard_results if r.get("category") == "answer"), None)
    if not use_official_answers:
        answer_row = None
        hard_results = [r for r in hard_results if r.get("category") != "answer"]
    soft_results = evaluate_soft_items(
        question_rubric.get("soft_process") or [],
        report_text,
        scope=f"Q{qidx} {question_rubric.get('text', '')}",
        llm_config=llm_config,
        use_llm=use_llm_soft,
    )

    hard_pass = sum(1 for r in hard_results if r.get("passed"))
    hard_total = len(hard_results)
    fbonus = fact_bonus_rate(hard_results)
    soft_avg = (
        sum(r["level"] for r in soft_results) / len(soft_results) if soft_results else 0.0
    )

    answer_ok = bool(answer_row and answer_row.get("passed"))
    if use_official_answers:
        if answer_ok and fbonus >= 0.6 and soft_avg >= 2.0:
            tier = "A"
            tier_label = "答案正确且过程事实/细节充实"
        elif answer_ok:
            tier = "B"
            tier_label = "答案正确"
        elif soft_avg >= 1.5 or fbonus >= 0.4:
            tier = "C"
            tier_label = "答案有误但过程或事实描述尚可"
        else:
            tier = "D"
            tier_label = "答案与过程均不足"
    else:
        if soft_avg >= 2.5 and fbonus >= 0.6:
            tier = "A"
            tier_label = "过程完整且关键事实充分"
        elif soft_avg >= 2.0 or fbonus >= 0.5:
            tier = "B"
            tier_label = "过程或事实描述较好"
        elif soft_avg >= 1.0 or fbonus >= 0.3:
            tier = "C"
            tier_label = "过程或事实描述一般"
        else:
            tier = "D"
            tier_label = "过程与事实均不足"

    if use_official_answers:
        w = TOTAL_SCORE_WEIGHTS
        q_denom = w["answer"] + w["global_facts"] + w["soft_process"]
        q_score_100 = round(
            100
            * (
                w["answer"] * (1.0 if answer_ok else 0.0)
                + w["global_facts"] * fbonus
                + w["soft_process"] * (soft_avg / 3.0)
            )
            / q_denom,
            1,
        )
    else:
        w = V2_TOTAL_SCORE_WEIGHTS
        q_denom = w["soft_process"] + w["fact_mention"] + w["global_facts"]
        q_score_100 = round(
            100
            * (
                w["soft_process"] * (soft_avg / 3.0)
                + w["fact_mention"] * fbonus
                + w["global_facts"] * fbonus
            )
            / q_denom,
            1,
        )

    necessary_ids = set(question_rubric.get("necessary_fact_ids") or [])
    necessary = [r for r in hard_results if r["id"] in necessary_ids]

    return {
        "index": question_rubric.get("index"),
        "question_id": question_rubric.get("question_id"),
        "text": question_rubric.get("text"),
        "official_answer": question_rubric.get("official_answer") if use_official_answers else None,
        "student_answer": student_answer,
        "hard_results": hard_results,
        "soft_results": soft_results,
        "hard_pass_rate": round(hard_pass / max(hard_total, 1), 2),
        "fact_bonus_rate": round(fbonus, 2),
        "necessary_facts_mentioned": sum(1 for r in necessary if r.get("passed")),
        "necessary_facts_total": len(necessary),
        "soft_avg_level": round(soft_avg, 2),
        "score_100": q_score_100,
        "discrimination_tier": tier,
        "discrimination_label": tier_label,
        "answer_correct": answer_ok if use_official_answers else None,
        "grading_mode": "answer+process" if use_official_answers else "process+fact",
    }


def compute_total_score_100(
    per_q: list[dict[str, Any]],
    *,
    global_hard: list[dict[str, Any]] | None = None,
    use_official_answers: bool = True,
) -> dict[str, Any]:
    """
    百分制总分（满分 100）。

    公式（教师金标准推荐权重）：
      总分 = 100 × (
        0.65 × 答案正确率
      + 0.25 × 软标准过程均分/3
      + 0.05 × 全局关键锚点命中率（IP、两条流、587 等）
      + 0.05 × 事实加分率（各题事实提到比例，提到加分，未提到不扣分）
      )

    说明：事实提到（fact_bonus）在总分中仅占很小权重（5 分），主要作为“证据完整性清单”用于诊断和区分度（A/B 定级），
          避免学生通过堆砌事实描述来刷分。核心看答案是否正确 + 过程是否写清楚详细。
    """
    n = max(len(per_q), 1)
    gh = global_hard or []
    global_anchors_rate = (
        sum(1 for r in gh if r.get("passed")) / max(len(gh), 1) if gh else 0.0
    )

    if use_official_answers:
        answer_rate = sum(1 for q in per_q if q.get("answer_correct")) / n
        fact_bonus = sum(q.get("fact_bonus_rate", 0) for q in per_q) / n
        soft_rate = sum(q.get("soft_avg_level", 0) for q in per_q) / n / 3.0
        w = TOTAL_SCORE_WEIGHTS
        gf = w.get("global_facts", 0.10)
        total = 100 * (
            w["answer"] * answer_rate
            + w["soft_process"] * soft_rate
            + gf * fact_bonus
        )
        scoring_note = (
            "全局事实（原全局锚点 + 各题必要事实已合并为一个 10% 整体得分）：只加不扣。"
            "核心仍是答案正确 + 过程清晰。"
        )
        components = {
            "answer_rate": round(answer_rate, 3),
            "soft_process_rate": round(soft_rate, 3),
            "global_anchors_rate": round(global_anchors_rate, 3),
            "fact_bonus_rate": round(fact_bonus, 3),
        }
        weights = dict(TOTAL_SCORE_WEIGHTS)
    else:
        fact_bonus = sum(q.get("fact_bonus_rate", 0) for q in per_q) / n
        soft_rate = sum(q.get("soft_avg_level", 0) for q in per_q) / n / 3.0
        w = V2_TOTAL_SCORE_WEIGHTS
        total = 100 * (
            w["soft_process"] * soft_rate
            + w["fact_mention"] * fact_bonus
            + w["global_facts"] * max(fact_bonus, global_anchors_rate)
        )
        scoring_note = (
            "v2 评分：无官方答案。过程完整度 60% + 事实提到 30% + 全局事实 10%。"
            "事实未提到不扣分，主要用于诊断与区分度。"
        )
        components = {
            "soft_process_rate": round(soft_rate, 3),
            "fact_mention_rate": round(fact_bonus, 3),
            "global_anchors_rate": round(global_anchors_rate, 3),
        }
        weights = dict(V2_TOTAL_SCORE_WEIGHTS)

    return {
        "total_score_100": round(total, 1),
        "components": components,
        "weights": weights,
        "scoring_note": scoring_note,
        "grading_mode": "answer+process" if use_official_answers else "process+fact",
    }


def evaluate_extraction(
    extraction: dict[str, Any],
    rubric: dict[str, Any],
    *,
    llm_config: Any | None = None,
    use_llm_hard: bool = True,
    use_llm_soft: bool = True,
) -> dict[str, Any]:
    from .hard_rubric_llm import evaluate_hard_items
    from .soft_process_llm import evaluate_soft_items

    report_text = _collect_report_text(extraction)
    llm_on = llm_config and getattr(llm_config, "enabled", False)
    hard_method = "llm" if use_llm_hard and llm_on else "rules"
    soft_method = "llm" if use_llm_soft and llm_on else "rules"

    use_official = rubric_uses_official_answers(rubric)

    per_q = []
    for qr in rubric.get("questions") or []:
        idx = int(qr.get("index", 0))
        ans = _student_answer_for_question(extraction, idx)
        per_q.append(
            evaluate_question(
                qr,
                student_answer=ans,
                report_text=report_text,
                llm_config=llm_config,
                use_llm_hard=use_llm_hard,
                use_llm_soft=use_llm_soft,
                use_official_answers=use_official,
            )
        )

    global_hard = evaluate_hard_items(
        (rubric.get("global") or {}).get("hard_facts") or [],
        report_text,
        scope="全局事实",
        llm_config=llm_config,
        use_llm=use_llm_hard,
    )
    global_soft = evaluate_soft_items(
        (rubric.get("global") or {}).get("soft_process") or [],
        report_text,
        scope="全局过程",
        llm_config=llm_config,
        use_llm=use_llm_soft,
    )

    answer_correct_n = sum(1 for q in per_q if q.get("answer_correct"))
    tier_counts = {t: sum(1 for q in per_q if q.get("discrimination_tier") == t) for t in "ABCD"}
    total = compute_total_score_100(per_q, global_hard=global_hard, use_official_answers=use_official)

    summary: dict[str, Any] = {
        "questions": len(per_q),
        "tier_distribution": tier_counts,
        "hard_evaluation_method": hard_method,
        "soft_evaluation_method": soft_method,
        "grading_mode": total.get("grading_mode", "answer+process"),
        **total,
    }
    if use_official:
        summary["answers_correct"] = answer_correct_n
        summary["answers_correct_rate"] = round(answer_correct_n / max(len(per_q), 1), 2)
        summary["fact_weight_note"] = (
            "全局事实已合并为一个 10% 整体得分（只加不扣），不再分散在全局锚点 + 各题事实。"
        )
    else:
        summary["fact_weight_note"] = total.get("scoring_note", "")

    return {
        "student_id": extraction.get("student_id", ""),
        "student_name": extraction.get("student_name", ""),
        "source_file": extraction.get("source_file", ""),
        "rubric_schema": rubric.get("schema", ""),
        "summary": summary,
        "global": {"hard_results": global_hard, "soft_results": global_soft},
        "questions": per_q,
    }


def evaluate_from_paths(
    extraction_path: str | Path,
    rubric_path: str | Path = "output/lab/fact-rubric.json",
    *,
    llm_config: Any | None = None,
    use_llm_hard: bool = True,
    use_llm_soft: bool = True,
) -> dict[str, Any]:
    ext = json.loads(Path(extraction_path).read_text(encoding="utf-8"))
    if "extraction" in ext:
        ext = ext["extraction"]
    rubric = json.loads(Path(rubric_path).read_text(encoding="utf-8"))
    return evaluate_extraction(
        ext,
        rubric,
        llm_config=llm_config,
        use_llm_hard=use_llm_hard,
        use_llm_soft=use_llm_soft,
    )


def format_evaluation_markdown(result: dict[str, Any]) -> str:
    use_official = result.get("summary", {}).get("grading_mode") == "answer+process"

    lines = [
        f"# 事实+过程评估 · {result.get('student_name') or result.get('student_id') or '学生'}",
        "",
        f"- **总分 {result['summary'].get('total_score_100', 0):.1f} / 100**",
        f"- 硬标准评判：**{result['summary'].get('hard_evaluation_method', 'rules')}**（事实：提到加分，未提到不扣分）",
        f"- 软标准评判：**{result['summary'].get('soft_evaluation_method', 'rules')}**",
    ]
    if use_official:
        lines.append(
            f"- 答案正确：**{result['summary'].get('answers_correct', 0)}/{result['summary']['questions']}**"
        )
    else:
        lines.append(f"- 评分模式：**过程 + 事实提到**（无官方答案对照）")
    lines.extend([
        f"- 区分度分布：A={result['summary']['tier_distribution'].get('A', 0)} "
        f"B={result['summary']['tier_distribution'].get('B', 0)} "
        f"C={result['summary']['tier_distribution'].get('C', 0)} "
        f"D={result['summary']['tier_distribution'].get('D', 0)}",
        "",
        "## 逐题评估",
        "",
    ])
    for q in result.get("questions") or []:
        lines.append(f"### Q{q['index']} [{q['discrimination_tier']}] {q['discrimination_label']}")
        if q.get("student_answer"):
            lines.append(f"- 学生答案：`{q.get('student_answer', '')[:80]}`")
        if use_official and q.get("official_answer"):
            lines.append(f"- 标准答案：`{q.get('official_answer', '')[:80]}`")
        lines.append("")
        lines.append("**硬标准**")
        for h in q.get("hard_results") or []:
            mark = "✓" if h.get("passed") else "○"
            contrib = h.get("score_contribution", "")
            meth = h.get("method", "rules")
            lines.append(
                f"- {mark} [{meth}/{contrib}] {h.get('label')} — {h.get('detail')}"
            )
        lines.append("")
        lines.append("**软标准（过程）**")
        for s in q.get("soft_results") or []:
            meth = s.get("method", "rules")
            quote = ""
            if s.get("quote"):
                qtxt = s["quote"]
                quote = f" 「{qtxt[:60]}…」" if len(qtxt) > 60 else f" 「{qtxt}」"
            lines.append(f"- L{s['level']} [{meth}] {s.get('label')} — {s.get('detail')}{quote}")
        lines.append("")
    return "\n".join(lines)
