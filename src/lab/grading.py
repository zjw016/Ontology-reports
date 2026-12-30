"""学生报告答案与标准答案比对。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .extraction_source import format_quad_sources

# Ann / BDE983 实验参考答案（教师侧金标准）
DEFAULT_ANSWER_KEY: dict[int, dict[str, Any]] = {
    1: {"answer_type": "email", "expected": "sneakyg33k@aol.com"},
    2: {"answer_type": "password", "expected": "558r00lz"},
    3: {"answer_type": "email", "expected": "mistersecretx@aol.com"},
    4: {
        "answer_type": "item_pair",
        "expected": ["fake passport", "bathing suit"],
        "aliases": [["passport", "护照", "假护照"], ["bathing", "泳装", "泳衣", "游泳衣"]],
    },
    5: {"answer_type": "filename", "expected": "secretrendezvous.docx"},
    6: {"answer_type": "md5", "expected": "9e423e11db88f01bbff81172839e1923"},
    7: {
        "answer_type": "location",
        "expected": "墨西哥卡门（Playa del Carmen, Mexico）",
        "city_aliases": ["playa del carmen", "普拉亚", "卡门", "carmen", "playa"],
        "country_aliases": ["mexico", "墨西哥"],
    },
    8: {"answer_type": "md5", "expected": "aadeace50997b1ba24b09ac2ef1940b7"},
}

_PROCESS_TOTAL = 10

# 总分权重：结果 correctness 已并入过程四元「最终结果」(40%)，不再单独占 60%
SCORE_WEIGHTS = {
    "process": 0.85,
    "evidence": 0.15,
}


def _norm_email(s: str) -> str:
    m = re.search(r"[\w.+-]+@[\w.-]+\.\w+", s, re.I)
    return m.group(0).lower() if m else s.strip().lower()


def _norm_md5(s: str) -> str:
    m = re.search(r"([a-fA-F0-9]{32})", s)
    return m.group(1).lower() if m else ""


def compare_answer(student: str, key: dict[str, Any]) -> tuple[bool, float, str]:
    """返回 (是否正确, 得分 0~1, 说明)。"""
    raw = (student or "").strip()
    if not raw:
        return False, 0.0, "未抽取到答案"

    atype = key.get("answer_type", "")
    expected = key.get("expected", "")

    if atype == "email":
        got = _norm_email(raw)
        exp = _norm_email(str(expected))
        ok = got == exp
        return ok, 1.0 if ok else 0.0, f"学生={got} 标准={exp}"

    if atype == "password":
        got = re.sub(r"\s+", "", raw)
        if "@" in got and len(got) > 40:
            return False, 0.0, "疑似 Message-ID 而非口令"
        exp = str(expected)
        ok = got.lower() == exp.lower() or exp.lower() in got.lower()
        return ok, 1.0 if ok else 0.0, f"学生={got[:40]} 标准={exp}"

    if atype == "md5":
        got = _norm_md5(raw)
        exp = str(expected).lower()
        ok = got == exp
        return ok, 1.0 if ok else 0.0, f"学生={got or raw[:32]} 标准={exp}"

    if atype == "filename":
        ok = "secretrendezvous.docx" in raw.lower()
        return ok, 1.0 if ok else 0.0, f"学生={raw[:60]}"

    if atype == "item_pair":
        text = raw.lower()
        aliases = key.get("aliases", [[], []])
        hits = 0
        for group in aliases:
            if any(a.lower() in text for a in group):
                hits += 1
        ok = hits >= 2
        return ok, hits / 2, f"命中 {hits}/2 项"

    if atype == "location":
        text = raw.lower()
        city_ok = any(a in text for a in key.get("city_aliases", []))
        country_ok = any(a in text for a in key.get("country_aliases", []))
        if city_ok:
            # The distinctive city (Playa del Carmen / 卡门) is the key identifying information from the map/attachment.
            # Students commonly report just the city name; treat as fully correct.
            return True, 1.0, "关键城市命中（Playa del Carmen / 卡门等）"
        if country_ok:
            return False, 0.5, "仅命中国家"
        return False, 0.0, f"学生={raw[:80]}"

    ok = raw.lower() == str(expected).lower()
    return ok, 1.0 if ok else 0.0, f"学生={raw[:60]}"


def grade_extraction(
    extraction: dict[str, Any],
    answer_key: dict[int, dict[str, Any]] | None = None,
    *,
    scoring_standard: str | Path | None = None,
    reference_report: str | Path | None = None,
) -> dict[str, Any]:
    key = answer_key or DEFAULT_ANSWER_KEY
    per_q: list[dict[str, Any]] = []
    result_scores: list[float] = []

    qmap = {q["index"]: q for q in extraction.get("questions", [])}

    for idx in range(1, 9):
        k = key[idx]
        sq = qmap.get(idx, {})
        student_ans = sq.get("text_answer", "")
        ok, score, detail = compare_answer(student_ans, k)
        result_scores.append(score)
        sources = sq.get("extraction_sources") or (sq.get("process_quad") or {}).get(
            "sources"
        )
        per_q.append(
            {
                "index": idx,
                "answer_type": k["answer_type"],
                "student_answer": student_ans,
                "expected": k.get("expected"),
                "correct": ok,
                "result_score": score,
                "detail": detail,
                "image_count": sq.get("image_count", 0),
                "has_screenshot_evidence": sq.get("image_count", 0) > 0,
                "from_screenshot": sq.get("from_screenshot", False),
                "extraction_sources": sources or {},
                "extraction_source_summary": format_quad_sources(sources),
            }
        )

    from .evidence_scoring import score_evidence_per_question
    from .process_scoring import score_forensic_process
    from .scoring_standard import load_scoring_standard

    if extraction.get("semantic_rubric"):
        from .semantic_rubric import score_from_semantic_rubric

        rubric = load_scoring_standard(scoring_standard or reference_report)
        proc_bundle = score_from_semantic_rubric(
            extraction["semantic_rubric"], rubric, extraction
        )
        proc = proc_bundle
        process_score = float(proc.get("score", 0))
        ev = proc.get("evidence_detail") or {}
        evidence_score = float(proc.get("evidence_score", 0))
    else:
        proc = score_forensic_process(
            extraction,
            scoring_standard_path=scoring_standard or reference_report,
        )
        process_score = float(proc.get("score", 0))
        ev = score_evidence_per_question(
            extraction,
            scoring_standard_path=scoring_standard or reference_report,
        )
        evidence_score = float(ev.get("score", 0))
    evidence_per_q = {e["index"]: e for e in ev.get("per_question", [])}

    result_avg = sum(result_scores) / len(result_scores) if result_scores else 0

    wp = SCORE_WEIGHTS["process"]
    we = SCORE_WEIGHTS["evidence"]
    total = wp * process_score + we * evidence_score

    for pq in per_q:
        eq = evidence_per_q.get(pq["index"], {})
        if extraction.get("semantic_rubric"):
            sem_items = [
                x
                for x in (extraction["semantic_rubric"].get("items") or [])
                if x.get("module") == f"Q{pq['index']}" and x.get("dimension") == "evidence"
            ]
            pq["evidence_items"] = sem_items
        pq["evidence_score"] = eq.get("score", 0)
        pq["evidence_detail"] = eq.get("detail", "")
        pq["grounded_event_ids"] = eq.get("grounded_event_ids", [])

    return {
        "student_id": extraction.get("student_id"),
        "student_name": extraction.get("student_name"),
        "source_file": extraction.get("source_file"),
        "score_weights": dict(SCORE_WEIGHTS),
        "result_score_avg": round(result_avg, 2),
        "result_score_note": "仅供参考；正式总分不含独立结果维，答案正确性见过程四元「最终结果」",
        "process_score": round(process_score, 2),
        "process_detail": proc.get("detail", ""),
        "process_narrative": proc.get("narrative", {}),
        "process_chain": proc.get("chain_hits", []),
        "process_per_question": proc.get("per_question", []),
        "semantic_rubric": extraction.get("semantic_rubric"),
        "grading_mode": proc.get("grading_mode", extraction.get("process_grading_mode", "")),
        "evidence_score": evidence_score,
        "evidence_detail": ev,
        "grounding_rate": evidence_score,
        "grounding_note": "已废弃全局 grounding_rate；等同 evidence_score（Q1～Q8 均分）",
        "total_score": round(total, 2),
        "correct_count": sum(1 for q in per_q if q["correct"]),
        "questions": per_q,
        "process_hits": [h.get("id", h) if isinstance(h, dict) else h for h in proc.get("chain_hits", [])],
        "process_misses": proc.get("chain_misses", []),
        "reference_plan": proc.get("reference_plan", {}),
    }
