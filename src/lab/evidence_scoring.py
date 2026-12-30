"""分题证据评分（无全局证据维）。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .rubric_templates import QUESTION_EVIDENCE


def _question_text(sq: dict[str, Any]) -> str:
    parts = [
        sq.get("section_preview") or "",
        sq.get("text_answer") or "",
        " ".join(sq.get("answer_candidates") or []),
    ]
    return " ".join(parts)


def _match_patterns(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text, re.I) for p in patterns)


def score_one_question_evidence(
    qidx: int,
    sq: dict[str, Any],
    spec: dict[str, Any] | None = None,
) -> tuple[float, str]:
    """单题证据 0~1：截图 / 字段引用 / FTO 事件对齐（可选）。"""
    spec = spec or QUESTION_EVIDENCE.get(qidx, {})
    text = _question_text(sq)
    patterns = list(spec.get("patterns") or [])

    sources = sq.get("extraction_sources") or (sq.get("process_quad") or {}).get(
        "sources"
    ) or {}
    ans_src = sources.get("answer") or {}
    has_shot = (
        int(sq.get("image_count") or 0) > 0
        or bool(sq.get("from_screenshot"))
        or bool(ans_src.get("figure_refs"))
        or ans_src.get("kind") in ("screenshot", "text_and_screenshot")
    )
    grounded = bool(sq.get("grounded_event_ids"))
    pat_ok = _match_patterns(text, patterns) if patterns else False

    if has_shot and (pat_ok or grounded):
        return 1.0, "截图且可见相关字段/实体"
    if has_shot:
        return 0.85, "本题有截图"
    if grounded:
        return 0.75, "实体与流量本体事件对齐"
    if pat_ok:
        return 0.5, "文字引用相关字段或操作"
    return 0.0, "缺少截图或字段依据"


def score_evidence_per_question(
    extraction: dict[str, Any],
    *,
    scoring_standard_path: str | Path | None = None,
) -> dict[str, Any]:
    """Q1～Q8 证据均分（全局不参与）。"""
    qmap = {int(q["index"]): q for q in extraction.get("questions", [])}
    specs: dict[int, dict[str, Any]] = dict(QUESTION_EVIDENCE)

    if scoring_standard_path:
        from .scoring_standard import load_scoring_standard

        p = Path(scoring_standard_path)
        if p.is_file():
            rubric = load_scoring_standard(p)
            for q in rubric.get("questions", []):
                idx = int(q["index"])
                if q.get("evidence"):
                    specs[idx] = dict(q["evidence"])

    per: list[dict[str, Any]] = []
    scores: list[float] = []
    for idx in range(1, 9):
        sq = qmap.get(idx, {})
        spec = specs.get(idx, {})
        score, detail = score_one_question_evidence(idx, sq, spec)
        scores.append(score)
        sources = sq.get("extraction_sources") or (sq.get("process_quad") or {}).get(
            "sources"
        ) or {}
        ans_src = sources.get("answer") or {}
        per.append(
            {
                "index": idx,
                "score": round(score, 2),
                "detail": detail,
                "label": spec.get("label", ""),
                "image_count": sq.get("image_count", 0),
                "from_screenshot": bool(sq.get("from_screenshot"))
                or bool(ans_src.get("figure_refs"))
                or ans_src.get("kind") in ("screenshot", "text_and_screenshot"),
                "answer_source": ans_src,
                "grounded_event_ids": sq.get("grounded_event_ids") or [],
            }
        )

    avg = sum(scores) / len(scores) if scores else 0.0
    return {
        "score": round(avg, 2),
        "per_question": per,
        "scope": "per_question_only",
    }
