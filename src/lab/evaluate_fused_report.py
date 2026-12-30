"""Fused report evaluation: fusion → process understanding → (optional) evidence-flow coverage scoring / legacy verification → formal scoring.

Paper default setting (§3.2):
  A1 fusion → A2 process chain → A_E evidence flows Π_i → A_S maximum-coverage process score + answer score + feedback
  Default ``process_score_mode=evidence_flow_max_coverage``; does not call the verification agent.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from ..knowledge import TrafficKnowledgeBase
from .content_layer import build_content_layer
from .evaluate_fact_rubric import FUSED_SCORE_WEIGHTS
from .evaluation_agents import ThreeAgentEvaluator
from .report_fusion import (
    docx_direct_input_from_fused,
    docx_only_text_from_fused,
    fused_report_to_extraction,
    resolve_docx_path,
)

logger = logging.getLogger(__name__)


def _resolve_content_layer(
    kb: TrafficKnowledgeBase,
    rubric: dict[str, Any],
    ttl: str,
    content_layer: dict[str, Any] | None,
) -> dict[str, Any]:
    """Project the content layer from TTL (prefer L4, otherwise L3 heuristics); does not depend on content-layer.json."""
    if content_layer:
        return content_layer

    layer = build_content_layer(kb)
    if layer:
        layer.setdefault("available", True)
        layer.setdefault("traffic_ttl", ttl)
    return layer or {}


SKIP_VERIFIABILITY_PLACEHOLDER = "(TTL verifiability query skipped)"

PROCESS_SCORE_MODE_COVERAGE = "evidence_flow_max_coverage"
PROCESS_SCORE_MODE_RL = "r_l_union"
COVERAGE_INPUT_PROCESS_CHAIN = "process_chain"
COVERAGE_INPUT_FUSED_REPORT = "fused_report"


def _is_placeholder_student_answer(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    return any(
        k in t for k in ("未填写", "未作答", "占位", "学生未", "仅结论区")
    )


def _answers_from_result_table(fused: dict[str, Any]) -> dict[str, str]:
    """Recover each question's student conclusion from the 'experimental results summary table' in the fused report."""
    text = str(
        fused.get("body_text_only")
        or fused.get("fused_document_text")
        or fused.get("full_document_text")
        or ""
    )
    m = re.search(r"实验结果汇总表[\s\S]*", text)
    block = m.group(0) if m else ""
    if not block:
        return {}
    lines = [ln.strip() for ln in block.replace("\\r\\n", "\n").split("\n") if ln.strip()]
    hits: list[tuple[int, int]] = []
    for i, ln in enumerate(lines):
        if ln.isdigit() and 1 <= int(ln) <= 20:
            hits.append((i, int(ln)))
    seq: list[tuple[int, int]] = []
    expect = 1
    for i, n in hits:
        if n == expect:
            seq.append((i, n))
            expect += 1
    out: dict[str, str] = {}
    for j, (i, n) in enumerate(seq):
        end = seq[j + 1][0] if j + 1 < len(seq) else len(lines)
        body = [
            ln
            for ln in lines[i + 1 : end]
            if ln not in {"题号", "调查内容", "你的结论"}
        ]
        if not body:
            continue
        ans = " ".join(body[1:]).strip() if len(body) > 1 else body[0]
        if ans:
            out[f"Q{n}"] = ans
    return out


def extract_reusable_chain_bundle(
    fused_eval: dict[str, Any],
) -> dict[str, Any] | None:
    """Extract a reusable global process chain from an existing fused-eval; return None if no valid chain."""
    if not isinstance(fused_eval, dict):
        return None
    gc = fused_eval.get("global_chain")
    if not (
        isinstance(gc, dict)
        and gc.get("schema") == "lab-process-chain/2-global"
        and (gc.get("steps") or [])
    ):
        for q in fused_eval.get("questions") or []:
            qgc = (q or {}).get("global_chain")
            if (
                isinstance(qgc, dict)
                and qgc.get("schema") == "lab-process-chain/2-global"
                and (qgc.get("steps") or [])
            ):
                gc = qgc
                break
        else:
            return None
    meta = dict((fused_eval.get("fused_meta") or {}).get("global_chain_meta") or {})
    meta.setdefault("accepted", True)
    meta.setdefault("reused", True)
    question_answers: dict[str, str] = {}
    llm_qa = gc.get("question_answers") or {}
    if isinstance(llm_qa, dict):
        for k, v in llm_qa.items():
            if v:
                question_answers[str(k)] = str(v).strip()
    for q in fused_eval.get("questions") or []:
        if not isinstance(q, dict):
            continue
        idx = int(q.get("index") or 0)
        if idx <= 0:
            continue
        key = f"Q{idx}"
        if key not in question_answers:
            ans = str(q.get("student_final_answer") or q.get("student_answer") or "").strip()
            if ans:
                question_answers[key] = ans
    return {
        "global_chain": gc,
        "global_chain_meta": meta,
        "process_understanding": fused_eval.get("process_understanding"),
        "semantic_process_chain": fused_eval.get("semantic_process_chain"),
        "question_answers": question_answers,
    }


def find_chain_source_eval(
    student_name: str,
    *search_dirs: Path,
) -> Path | None:
    """Search directories in priority order for a fused-eval containing a valid global chain."""
    fname = f"{student_name}-fused-eval.json"
    for d in search_dirs:
        if not d or not d.is_dir():
            continue
        p = d / fname
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if extract_reusable_chain_bundle(data):
            return p
    return None


def _flows_to_plain(flows: list[Any]) -> list[dict[str, Any]]:
    from dataclasses import asdict

    from .evidence_flow import EvidenceFlow

    out: list[dict[str, Any]] = []
    for f in flows:
        if isinstance(f, dict):
            out.append(f)
        elif isinstance(f, EvidenceFlow):
            out.append(
                {
                    "flow_id": f.flow_id,
                    "strategy_id": f.strategy_id,
                    "hypothesis": f.hypothesis,
                    "answer": f.answer,
                    "answer_field": f.answer_field,
                    "rationale": f.rationale,
                    "chain": f.as_chain(),
                    "hops": [asdict(h) for h in f.hops],
                }
            )
    return out


def _question_index_from_tog_row(row: dict[str, Any], questions: list[dict[str, Any]]) -> int:
    """Align question index using question stem text to avoid question_index mismatching (n) in ToG results."""
    text = str(row.get("question_text") or "").strip()
    numbered = re.search(r"[（(]\s*(\d+)\s*[)）]", text[:24]) or re.match(
        r"^(?:Q|q|第)?\s*(\d+)\s*[.、:：)）]", text
    )
    parsed = int(numbered.group(1)) if numbered else 0
    stem = re.sub(r"^[（(]?\s*\d+\s*[)）.、:：]?\s*", "", text).strip()
    stem = re.sub(r"<[^>]+>", "", stem)
    best = 0
    best_n = 0
    for q in questions:
        if not isinstance(q, dict):
            continue
        qi = int(q.get("index") or 0)
        qt = re.sub(r"<[^>]+>", "", str(q.get("text") or "")).strip()
        if not qi or not qt:
            continue
        if stem and (stem[:24] in qt or qt[:24] in stem or qt in text or stem in qt):
            n = min(len(stem), len(qt))
            if n > best_n:
                best, best_n = qi, n
    if best:
        return best
    if parsed:
        return parsed
    try:
        return int(row.get("question_index") or 0)
    except (TypeError, ValueError):
        return 0


def _load_evidence_flows_json(
    path: Path, questions: list[dict[str, Any]] | None = None
) -> dict[int, list[dict[str, Any]]]:
    from .evidence_flow import enrich_flows_content_derivation
    from .evidence_flow_coverage import dedupe_flows_by_structure, ensure_scoring_pi

    data = json.loads(path.read_text(encoding="utf-8"))
    by_q: dict[int, list[dict[str, Any]]] = {}
    for row in data.get("results") or []:
        if not isinstance(row, dict):
            continue
        try:
            qi = _question_index_from_tog_row(row, questions or [])
        except (TypeError, ValueError):
            continue
        if qi <= 0:
            continue
        raw = [dict(f) for f in (row.get("flows") or []) if isinstance(f, dict)]
        # Carry question-level metadata onto every flow so downstream helpers
        # (count-mode edge trimming, identity anchors) can see what was asked.
        for f in raw:
            f.setdefault("question_text", str(row.get("question_text") or ""))
            f.setdefault("answer_type", str(row.get("answer_type") or ""))
            f.setdefault("official_answer", str(row.get("official_answer") or ""))
        # Collapse structurally identical chains (same hop/edge shape + same value) so
        # max-coverage over alternatives is not inflated by duplicated packet instances.
        raw, n_dropped = dedupe_flows_by_structure(raw)
        if n_dropped:
            print(
                f"  [flows] Q{qi}: dedupe {n_dropped} structurally identical chains, "
                f"keep {len(raw)}",
                flush=True,
            )
        # Nested Π={R}: row-level feasible_possibilities written into each flow; no question-type/mode inference.
        # Π is rebuilt from the deduplicated survivors, so stale required_flow_ids cannot
        # reference a dropped chain.
        by_q[qi] = ensure_scoring_pi(enrich_flows_content_derivation(raw))
    return by_q


def _auto_evidence_flows_path(ttl: str, rubric: dict[str, Any]) -> Path | None:
    explicit = rubric.get("evidence_flows_path") or rubric.get("qaefm_path")
    if explicit:
        p = Path(str(explicit))
        if p.exists():
            return p
    case_dir = Path(ttl).resolve().parent
    candidates = [
        case_dir / "evaluations" / "evidence-flows" / "ana-qaeFM-validation.json",
        case_dir / "evaluations" / "evidence-flows" / "qaefm-validation.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    # Any *qaeFM*.json
    folder = case_dir / "evaluations" / "evidence-flows"
    if folder.is_dir():
        hits = sorted(folder.glob("*qaeFM*.json")) + sorted(folder.glob("*qaefm*.json"))
        if hits:
            return hits[0]
    return None


def resolve_evidence_flows_by_question(
    kb: TrafficKnowledgeBase,
    rubric: dict[str, Any],
    *,
    content_layer: dict[str, Any] | None,
    ttl: str,
    evidence_flows_path: str | Path | None = None,
    evidence_flows_by_question: dict[int, list[dict[str, Any]]] | None = None,
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Resolve feasible evidence flows Π_i for each question: prefer external mapping / JSON, otherwise mine QAEFM once for this case."""
    meta: dict[str, Any] = {"source": "", "n_questions": 0, "n_flows_total": 0}
    if evidence_flows_by_question:
        by_q = {
            int(k): _flows_to_plain(v)
            for k, v in evidence_flows_by_question.items()
        }
        meta["source"] = "caller"
        meta["n_questions"] = len(by_q)
        meta["n_flows_total"] = sum(len(v) for v in by_q.values())
        return by_q, meta

    path: Path | None = None
    if evidence_flows_path:
        path = Path(evidence_flows_path)
    else:
        path = _auto_evidence_flows_path(ttl, rubric)

    if path and path.exists():
        by_q = _load_evidence_flows_json(path, list(rubric.get("questions") or []))
        meta["source"] = f"json:{path}"
        meta["n_questions"] = len(by_q)
        meta["n_flows_total"] = sum(len(v) for v in by_q.values())
        logger.info(
            "loaded QAEFM evidence flows from %s (%d questions, %d flows)",
            path,
            meta["n_questions"],
            meta["n_flows_total"],
        )
        return by_q, meta

    from .evidence_flow import evaluate_question

    by_q = {}
    for qr in rubric.get("questions") or []:
        if not isinstance(qr, dict):
            continue
        idx = int(qr.get("index") or 0)
        if idx <= 0:
            continue
        r = evaluate_question(
            kb,
            question_index=idx,
            question_text=str(qr.get("text") or ""),
            official_answer=str(qr.get("official_answer") or ""),
            answer_type=str(qr.get("answer_type") or ""),
            content_layer=content_layer,
        )
        by_q[idx] = _flows_to_plain(r.flows)
    meta["source"] = "mined"
    meta["n_questions"] = len(by_q)
    meta["n_flows_total"] = sum(len(v) for v in by_q.values())
    logger.info(
        "mined QAEFM evidence flows for case (%d questions, %d flows)",
        meta["n_questions"],
        meta["n_flows_total"],
    )
    return by_q, meta


def _discrimination_tier(answer_ok: bool, process_rate: float) -> tuple[str, str]:
    if answer_ok and process_rate >= 0.7:
        return "A", "Answer correct and process coverage good"
    if answer_ok:
        return "B", "Answer correct"
    if process_rate >= 0.5:
        return "C", "Answer incorrect but process description acceptable"
    return "D", "Both answer and process insufficient"


def _evaluate_question_formal(
    *,
    question_rubric: dict[str, Any],
    student_answer: str,
    fused_report_text: str,
    image_blocks: list[tuple[int, Any]] | None,
    docx_direct: bool,
    use_verifiability: bool,
    llm_config: Any,
    kb: TrafficKnowledgeBase,
    content_layer: dict[str, Any] | None,
    global_chain: dict[str, Any] | None = None,
    question_answers: dict[str, str] | None = None,
    missing_steps: list[dict[str, Any]] | None = None,
    evidence_flows: list[dict[str, Any]] | None = None,
    process_score_mode: str = PROCESS_SCORE_MODE_COVERAGE,
    edge_aligner: Any | None = None,
    use_llm_edge_align: bool = True,
    coverage_input: str = COVERAGE_INPUT_PROCESS_CHAIN,
) -> dict[str, Any]:
    """Paper §3.2 formalization path: process understanding → (optional verification) → scoring agent.

    Default ``coverage_input=process_chain``: process score compares global Γ against evidence subchains.
    ``coverage_input=fused_report`` is the BL-Report ablation (direct fused-report judging).
    """
    from .evaluation_agents import (
        _agent1_with_chain_retry,
        _build_agent1_repair_hint,
        _formal_score_and_feedback,
        describe_verifiability,
        split_chain_for_q,
    )

    qidx = int(question_rubric.get("index") or 0)
    qtext = str(question_rubric.get("text") or "")
    official = str(question_rubric.get("official_answer") or "")

    # Evidence-flow coverage mode: process score does not depend on ν; force skip the verification agent
    if process_score_mode == PROCESS_SCORE_MODE_COVERAGE:
        use_verifiability = False

    # ① Process-description agent
    # Prefer externally supplied global_chain (v2); otherwise extract once per question (v1, backward compatible)
    if global_chain and global_chain.get("schema") == "lab-process-chain/2-global":
        # Use split steps as the process_chain for this question
        from .semantic_process_chain_adapter import format_ri_process_description

        per_q_steps = split_chain_for_q(global_chain, qidx)
        proc = {
            "student_final_answer": (
                (question_answers or {}).get(f"Q{qidx}") or student_answer
            ),
            "process_description": format_ri_process_description(per_q_steps),
            "completeness_note": "",
            "process_chain": {
                "schema": "lab-process-chain/1",
                "question_index": f"Q{qidx}",
                "student_answer": (
                    (question_answers or {}).get(f"Q{qidx}") or student_answer
                ),
                "steps": per_q_steps,
            },
        }
    else:
        proc = _agent1_with_chain_retry(
            question_index=qidx,
            question_text=qtext,
            student_answer=student_answer,
            fused_report_text=fused_report_text,
            llm_config=llm_config,
            image_blocks=image_blocks,
            docx_direct=docx_direct,
            followup_hint_fn=lambda err, prev: _build_agent1_repair_hint(err, prev),
        )

    # Which process_chain to feed Agent 3 / Agent 2?
    #   - global_chain exists (v2) → split out this question's R_i before verification (avoid misapplying global step numbers)
    #   - otherwise (v1) → feed the chain extracted for this question
    proc_chain_for_agent = global_chain or proc.get("process_chain") or None
    r_i_only_steps = split_chain_for_q(proc_chain_for_agent, qidx) if proc_chain_for_agent else []
    # Verification feeds only this question's R_i; if R_i is empty, never fall back to the whole global chain (otherwise the whole chain is treated as unique to this question)
    verify_chain = {
        "schema": "lab-process-chain/1",
        "question_index": f"Q{qidx}",
        "steps": list(r_i_only_steps),
    }

    # ② Verifiability agent (only two-state ν; no longer produces missing_steps)
    if use_verifiability:
        verify = describe_verifiability(
            question_index=qidx,
            question_text=qtext,
            process_description=proc.get("process_description") or "",
            process_chain=verify_chain,
            kb=kb,
            llm_config=llm_config,
            content_layer=content_layer,
        )
        ver_desc = verify.get("verifiability_description", "")
        svs = verify.get("step_verifications") or []
        verified_points = list(verify.get("verified_points") or [])
        mismatch_points = list(verify.get("mismatch_points") or [])
    else:
        verify = {
            "verifiability_description": "",
            "step_verifications": [],
            "verified_points": [],
            "mismatch_points": [],
            "missing_steps": [],
        }
        ver_desc = SKIP_VERIFIABILITY_PLACEHOLDER
        svs = []
        verified_points = []
        mismatch_points = ["(Agent 3 TTL check skipped; step correctness cannot be verified)"]

    # L_i: missing_steps from the process-description agent (passed by caller)
    process_missing = list(missing_steps or [])

    # ③ Formal scoring: LLM classifies answer/R_i feedback; L_i directly adopts process-side missing_steps
    student_final = proc.get("student_final_answer") or student_answer
    report_for_coverage = (
        fused_report_text
        if coverage_input == COVERAGE_INPUT_FUSED_REPORT
        else None
    )
    scoring = _formal_score_and_feedback(
        question_index=qidx,
        question_text=qtext,
        student_final_answer=student_final,
        process_description=proc.get("process_description") or "",
        verifiability_description=ver_desc,
        completeness_note=proc.get("completeness_note") or "",
        step_verifications=svs,
        process_chain=proc_chain_for_agent,
        official_answer=official,
        question_rubric=question_rubric,
        use_verifiability=use_verifiability,
        llm_config=llm_config,
        generate_feedback=True,
        fused_report_text=fused_report_text,
        missing_steps=process_missing,
        evidence_flows=evidence_flows,
        process_score_mode=process_score_mode,
        edge_aligner=edge_aligner,
        use_llm_edge_align=use_llm_edge_align,
        report_text=report_for_coverage,
    )

    process_rate = scoring["process_rate"]
    answer_ok = scoring["answer_correct"]
    tier, tier_label = _discrimination_tier(answer_ok, process_rate)

    flow = ["process_description_agent"]
    if use_verifiability:
        flow.append("verifiability_agent_ttl")
    flow.append("scoring_feedback_agent_formal")
    if process_score_mode == "evidence_flow_max_coverage":
        flow.append("evidence_flow_coverage")
        if edge_aligner is not None or use_llm_edge_align:
            flow.append("llm_edge_align")

    # Write the split v1 chain in the result for this question (keep downstream compatibility), and include global_chain as well
    out_process_chain = proc.get("process_chain") or {}
    return {
        "index": qidx,
        "question_id": question_rubric.get("question_id"),
        "text": qtext,
        "official_answer": official,
        "student_answer": student_final,
        "student_final_answer": student_final,
        "rule_extracted_answer": student_answer,
        "process_description": proc.get("process_description") or "",
        "completeness_note": proc.get("completeness_note") or "",
        "process_chain": out_process_chain,
        "global_chain": global_chain,  # v2: global chain for the whole report (same copy for each question)
        "verifiability_description": ver_desc,
        "ttl_queries_summary": verify.get("ttl_queries_summary", "") if use_verifiability else "",
        "verified_points": verified_points,
        "mismatch_points": mismatch_points,
        "step_verifications": svs,
        "feedback": scoring.get("feedback", ""),
        "process_feedback": scoring.get("process_feedback", ""),
        "answer_feedback": scoring.get("answer_feedback", ""),
        "answer_correct": answer_ok,
        "answer_score": scoring["answer_score"],
        "answer_tier": scoring.get("answer_tier", ""),
        "answer_evidence": scoring.get("answer_evidence", ""),
        "answer_judge_mode": scoring.get("answer_judge_mode", ""),
        "process_score": scoring["process_score"],
        "process_rate": process_rate,
        "score_100": scoring["score_100"],
        "discrimination_tier": tier,
        "discrimination_label": tier_label,
        "r_i_classifications": scoring.get("r_i_classifications", []),
        "l_i_steps": scoring.get("l_i_steps", []),
        # L_i: default from process-description agent; in evidence-flow coverage mode, uncovered hops of π*
        "missing_steps": scoring.get("l_i_steps") or process_missing,
        "missing_steps_source": (
            "evidence_flow_uncovered_hops"
            if process_score_mode == "evidence_flow_max_coverage"
            else "process_description_agent"
        ),
        "formal_breakdown": scoring.get("formal_breakdown", {}),
        "student_steps_text": str(
            (scoring.get("formal_breakdown") or {}).get("student_steps_text") or ""
        ),
        "evidence_flow_coverage": scoring.get("formal_breakdown")
        if process_score_mode == "evidence_flow_max_coverage"
        else None,
        "process_score_mode": process_score_mode,
        "grading_mode": "three_agent_fused_formal",
        "evaluation_source": "three_agent_pipeline",
        "evaluation_flow": flow,
        "agent_outputs": {
            "process": proc,
            "verifiability": verify,
            "scoring": scoring,
        },
    }


def rescore_no_verifiability_from_full_eval(
    fused_eval: dict[str, Any],
    rubric: dict[str, Any],
    *,
    llm_config: Any,
    source_eval_path: str | Path | None = None,
) -> dict[str, Any]:
    """Ablation 2: reuse Agent 1 output from the full configuration, skip only Agent 2, and rerun Agent 3."""
    from .evaluation_agents import score_and_feedback

    rubric_by_idx = {int(q.get("index") or 0): q for q in (rubric.get("questions") or [])}
    per_q: list[dict[str, Any]] = []

    for q in fused_eval.get("questions") or []:
        idx = int(q.get("index") or 0)
        qr = rubric_by_idx.get(idx)
        if not qr:
            continue

        student_final = str(q.get("student_final_answer") or q.get("student_answer") or "")
        rule_ans = str(q.get("rule_extracted_answer") or "")
        proc_desc = str(q.get("process_description") or "")
        completeness = str(q.get("completeness_note") or "")

        scoring = score_and_feedback(
            question_index=idx,
            question_text=str(qr.get("text") or ""),
            student_final_answer=student_final,
            rule_extracted_answer=rule_ans,
            official_answer=str(qr.get("official_answer") or ""),
            process_description=proc_desc,
            verifiability_description=SKIP_VERIFIABILITY_PLACEHOLDER,
            completeness_note=completeness,
            verified_points=[],
            mismatch_points=["(Agent 2 TTL check skipped; step correctness cannot be verified)"],
            ttl_queries_summary="",
            llm_config=llm_config,
            question_rubric=qr,
        )
        process_rate = scoring["process_rate"]
        answer_ok = scoring["answer_correct"]
        tier, tier_label = _discrimination_tier(answer_ok, process_rate)

        per_q.append(
            {
                "index": idx,
                "question_id": qr.get("question_id"),
                "text": qr.get("text"),
                "official_answer": qr.get("official_answer"),
                "student_answer": student_final,
                "student_final_answer": student_final,
                "rule_extracted_answer": rule_ans,
                "process_description": proc_desc,
                "completeness_note": completeness,
                "verifiability_description": "",
                "feedback": scoring["feedback"],
                "process_feedback": scoring.get("process_feedback", ""),
                "answer_feedback": scoring.get("answer_feedback", ""),
                "answer_correct": answer_ok,
                "answer_score": scoring["answer_score"],
                "process_score": scoring["process_score"],
                "process_rate": process_rate,
                "process_completeness_score": scoring.get("process_completeness_score"),
                "process_verifiability_score": scoring.get("process_verifiability_score"),
                "score_100": scoring["score_100"],
                "discrimination_tier": tier,
                "discrimination_label": tier_label,
                "evaluation_flow": ["process_description_agent", "scoring_feedback_agent"],
                "agent_outputs": {
                    "process": {
                        "process_description": proc_desc,
                        "student_final_answer": student_final,
                        "completeness_note": completeness,
                        "reused_from_full_eval": True,
                    },
                    "scoring": scoring,
                },
            }
        )

    per_q.sort(key=lambda x: int(x.get("index") or 0))
    answer_correct_n = sum(1 for q in per_q if q.get("answer_correct"))
    tier_counts = {t: sum(1 for q in per_q if q.get("discrimination_tier") == t) for t in "ABCD"}
    total = compute_three_agent_total(per_q, process_score_mode=PROCESS_SCORE_MODE_RL)
    prev_meta = fused_eval.get("fused_meta") or {}

    return {
        "student_id": fused_eval.get("student_id", ""),
        "student_name": fused_eval.get("student_name", ""),
        "source_file": fused_eval.get("source_file", ""),
        "rubric_schema": rubric.get("schema", fused_eval.get("rubric_schema", "")),
        "evaluation_target": "fused_report_three_agent",
        "traffic_ttl": fused_eval.get("traffic_ttl", rubric.get("traffic_ttl", "")),
        "ablation": "no_verifiability",
        "fused_meta": {
            **prev_meta,
            "use_verifiability": False,
            "reuse_agent1_from_full_eval": True,
            "reuse_agent1_source": str(source_eval_path or ""),
        },
        "summary": {
            "questions": len(per_q),
            "tier_distribution": tier_counts,
            "evaluation_method": "three_agent_pipeline",
            "answers_correct": answer_correct_n,
            "answers_correct_rate": round(answer_correct_n / max(len(per_q), 1), 2),
            "evaluation_target": "fused_report_three_agent",
            "transcript_count": prev_meta.get("transcript_count", fused_eval.get("summary", {}).get("transcript_count", 0)),
            **total,
        },
        "questions": per_q,
    }


def compute_three_agent_total(
    per_q: list[dict[str, Any]],
    *,
    process_score_mode: str = PROCESS_SCORE_MODE_COVERAGE,
    process_rate_override: float | None = None,
    coverage_input: str = COVERAGE_INPUT_PROCESS_CHAIN,
) -> dict[str, Any]:
    """Aggregate per-question scores into a total score.

    process_rate_override: under coverage scoring, use the whole-exam deduplicated edge coverage rate instead of mean(p_i).
    """
    n = max(len(per_q), 1)
    answer_rate = sum(q.get("answer_score", 0) for q in per_q) / n
    if process_rate_override is not None:
        process_rate = float(process_rate_override)
    else:
        process_rate = sum(q.get("process_rate", 0) for q in per_q) / n
    w = FUSED_SCORE_WEIGHTS
    total = 100 * (w["answer"] * answer_rate + w["process"] * process_rate)
    if process_score_mode == PROCESS_SCORE_MODE_COVERAGE:
        if coverage_input == COVERAGE_INPUT_FUSED_REPORT:
            note = (
                "BL-Report: answer 30% + process 70%. "
                "Judge evidence-subchain coverage against the fused report (including screenshot transcripts); "
                "process score = whole-exam deduplicated edge mean P=Σedge_score/|⋃E(π_i*)|."
            )
        else:
            note = (
                "OKGM: answer 30% + process 70%. "
                "Judge evidence-subchain coverage by comparing process chain Γ against reference steps; "
                "process score = whole-exam deduplicated edge mean P=Σedge_score/|⋃E(π_i*)|."
            )
        mode = "evidence_flow_coverage"
    else:
        note = (
            "Compatibility setting: answer 50% + process 50%. "
            "Flow: process description → (optional) TTL verification → formal scoring; process score based on R_i∪L_i."
        )
        mode = "three_agent_fused"
    return {
        "total_score_100": round(total, 1),
        "components": {
            "answer_rate": round(answer_rate, 3),
            "process_rate": round(process_rate, 3),
        },
        "weights": dict(FUSED_SCORE_WEIGHTS),
        "scoring_note": note,
        "grading_mode": mode,
        "process_score_mode": process_score_mode,
    }


def evaluate_fused_report(
    fused: dict[str, Any],
    rubric: dict[str, Any],
    *,
    ttl_path: str | None = None,
    llm_config: Any | None = None,
    content_layer: dict[str, Any] | None = None,
    use_verifiability: bool | None = None,
    docx_direct: bool = False,
    docx_text_only: bool = False,
    use_agent1_tools: bool = False,
    use_formal_scoring: bool = True,
    use_global_chain: bool = True,
    use_semantic_process_chain: bool = True,
    process_score_mode: str = PROCESS_SCORE_MODE_COVERAGE,
    evidence_flows_path: str | Path | None = None,
    evidence_flows_by_question: dict[int, list[dict[str, Any]]] | None = None,
    coverage_input: str = COVERAGE_INPUT_PROCESS_CHAIN,
    reuse_chain_bundle: dict[str, Any] | None = None,
    reuse_chain_source: str | Path | None = None,
) -> dict[str, Any]:
    """Fused report evaluation (paper default: evidence-flow maximum-coverage process score, no verification agent).

    - A1 / fusion input: fused report (or docx ablation)
    - A2: semantic/global process chain (operates_on→uses, obtains→produces)
    - A_E: feasible evidence flows Π_i for each question (JSON cache or on-the-fly QAEFM)
    - A_S: answer classification + ``p_i=cov(Γ,π*)`` (Γ compared against subchains) + feedback

    Default ``coverage_input=process_chain`` (OKGM main path); ``fused_report`` is the BL-Report ablation.
    """
    from ..agent.config import LLMConfig

    if docx_text_only and docx_direct:
        raise ValueError("docx_text_only and docx_direct cannot be enabled at the same time")

    if process_score_mode not in {
        PROCESS_SCORE_MODE_COVERAGE,
        PROCESS_SCORE_MODE_RL,
    }:
        raise ValueError(f"Unknown process_score_mode: {process_score_mode}")
    if coverage_input not in {COVERAGE_INPUT_PROCESS_CHAIN, COVERAGE_INPUT_FUSED_REPORT}:
        raise ValueError(f"Unknown coverage_input: {coverage_input}")

    # Default: coverage mode disables verification; R∪L mode enables verification (can be explicitly overridden)
    if use_verifiability is None:
        use_verifiability = process_score_mode != PROCESS_SCORE_MODE_COVERAGE
    if process_score_mode == PROCESS_SCORE_MODE_COVERAGE:
        use_verifiability = False

    cfg = llm_config or LLMConfig.from_env()
    cfg.require()

    ttl = str(
        ttl_path
        or rubric.get("traffic_ttl")
        or rubric.get("pcap_file")
        or ""
    )
    if not (ttl and Path(ttl).exists()) and rubric.get("content_layer_path"):
        legacy = Path(rubric["content_layer_path"]).parent
        for candidate in legacy.glob("*.ttl"):
            ttl = str(candidate)
            break
    if ttl and Path(ttl).exists():
        kb = TrafficKnowledgeBase.from_ttl(ttl)
    else:
        kb = TrafficKnowledgeBase.from_pipeline(
            events=[], flows=[], pcap_name="okgm-score-without-ttl"
        )
        ttl = ttl or ""
    content_layer = _resolve_content_layer(kb, rubric, ttl, content_layer)

    flows_by_q: dict[int, list[dict[str, Any]]] = {}
    flows_meta: dict[str, Any] = {}
    if process_score_mode == PROCESS_SCORE_MODE_COVERAGE:
        flows_by_q, flows_meta = resolve_evidence_flows_by_question(
            kb,
            rubric,
            content_layer=content_layer,
            ttl=ttl,
            evidence_flows_path=evidence_flows_path,
            evidence_flows_by_question=evidence_flows_by_question,
        )

    # Coverage scoring: use LlmEdgeAligner for Γ comparison; use ReportSpanAligner for direct fused-report judging
    edge_aligner: Any | None = None
    if process_score_mode == PROCESS_SCORE_MODE_COVERAGE:
        try:
            if coverage_input == COVERAGE_INPUT_FUSED_REPORT:
                from .report_span_align import ReportSpanAligner

                edge_aligner = ReportSpanAligner(cfg)
            else:
                from .evidence_flow_llm_align import LlmEdgeAligner

                edge_aligner = LlmEdgeAligner(cfg)
        except Exception:
            edge_aligner = None

    evaluator = ThreeAgentEvaluator(
        kb=kb,
        llm_config=cfg,
        content_layer=content_layer,
        ttl_path=ttl,
    )

    extraction = fused_report_to_extraction(fused)
    image_blocks: list | None = None
    docx_source = ""
    if docx_text_only:
        p = resolve_docx_path(fused)
        docx_source = str(p) if p else ""
        full_text = docx_only_text_from_fused(fused)
        extraction["full_document_text"] = full_text
        extraction["process_section_text"] = full_text
        extraction["_evaluation_source"] = "docx_text_only"
    elif docx_direct:
        full_text, image_blocks, docx_path = docx_direct_input_from_fused(fused)
        docx_source = str(docx_path)
        extraction["full_document_text"] = full_text
        extraction["process_section_text"] = full_text
        extraction["_evaluation_source"] = "docx_direct_multimodal"
    else:
        full_text = extraction.get("full_document_text") or ""

    process_understanding: dict[str, Any] | None = None
    semantic_process_chain: list[dict[str, Any]] | None = None

    # ---- v2 global chain: extract the whole report's process chain at once (default: semantic uses/produces) ----
    global_chain: dict[str, Any] | None = None
    question_answers: dict[str, str] = {}
    global_chain_meta: dict[str, Any] = {"attempted": False, "accepted": False}
    if reuse_chain_bundle and reuse_chain_bundle.get("global_chain"):
        global_chain = reuse_chain_bundle["global_chain"]
        global_chain_meta = dict(reuse_chain_bundle.get("global_chain_meta") or {})
        global_chain_meta["reused"] = True
        global_chain_meta.setdefault("accepted", True)
        if reuse_chain_source:
            global_chain_meta["reuse_chain_source"] = str(reuse_chain_source)
        process_understanding = reuse_chain_bundle.get("process_understanding")
        semantic_process_chain = reuse_chain_bundle.get("semantic_process_chain")
        question_answers = dict(reuse_chain_bundle.get("question_answers") or {})
    elif use_global_chain and not use_agent1_tools:
        question_list = [
            {
                "index": int(qr.get("index") or 0),
                "text": str(qr.get("text") or ""),
                "official_answer": str(qr.get("official_answer") or ""),
                "answer_type": str(qr.get("answer_type") or ""),
            }
            for qr in (rubric.get("questions") or [])
            if isinstance(qr, dict)
        ]
        try:
            gc: dict[str, Any] | None = None
            if use_semantic_process_chain:
                from .semantic_process_chain_adapter import (
                    describe_global_process_chain_from_semantic,
                )

                try:
                    gc = describe_global_process_chain_from_semantic(
                        fused=fused,
                        questions=question_list,
                        llm_config=cfg,
                    )
                    global_chain_meta = {
                        "attempted": True,
                        "source": "semantic_uses_produces",
                        "failure_reason": (
                            gc.get("_failure_reason")
                            if isinstance(gc, dict)
                            else "non_dict_return"
                        ),
                        "n_steps": len((gc or {}).get("steps") or [])
                        if isinstance(gc, dict)
                        else 0,
                        "n_semantic_steps": len(
                            ((gc or {}).get("process_understanding") or {}).get(
                                "semantic_steps"
                            )
                            or []
                        )
                        if isinstance(gc, dict)
                        else 0,
                    }
                except Exception as sem_exc:
                    # Semantic extraction failed (e.g. JSON truncation) → continue with Lx global chain; do not fall back directly to per-question
                    logger.warning(
                        "semantic process chain raised (%s); will fallback to Lx global chain",
                        sem_exc,
                    )
                    gc = {
                        "steps": [],
                        "_failure_reason": (
                            f"exception: {type(sem_exc).__name__}: {sem_exc}"
                        ),
                        "process_chain_source": "semantic_uses_produces",
                    }
                    global_chain_meta = {
                        "attempted": True,
                        "source": "semantic_uses_produces",
                        "failure_reason": gc["_failure_reason"],
                        "n_steps": 0,
                        "n_semantic_steps": 0,
                    }
            if not (isinstance(gc, dict) and gc.get("steps")):
                # Fallback: legacy L0–L5 directly extracts the global chain
                from .evaluation_agents import describe_global_process_chain

                if use_semantic_process_chain:
                    logger.warning(
                        "semantic process chain empty (%s); fallback to Lx global chain",
                        (gc or {}).get("_failure_reason") if isinstance(gc, dict) else "none",
                    )
                gc = describe_global_process_chain(
                    questions=question_list,
                    fused_report_text=full_text,
                    llm_config=cfg,
                    image_blocks=image_blocks,
                    docx_direct=docx_direct and not docx_text_only,
                    extraction=extraction,
                )
                global_chain_meta = {
                    "attempted": True,
                    "source": "lx_global_chain",
                    "prior_semantic_failure": global_chain_meta.get("failure_reason"),
                    "failure_reason": (
                        gc.get("_failure_reason") if isinstance(gc, dict) else "non_dict_return"
                    ),
                    "finish_reason": gc.get("finish_reason") if isinstance(gc, dict) else None,
                    "n_steps": len((gc or {}).get("steps") or []) if isinstance(gc, dict) else 0,
                }

            if isinstance(gc, dict) and gc.get("steps"):
                process_understanding = gc.get("process_understanding") or None
                semantic_process_chain = gc.get("semantic_process_chain") or None
                # Global chain for scoring excludes large semantic raw text (avoid writing it repeatedly per question)
                global_chain = {
                    k: v
                    for k, v in gc.items()
                    if k
                    not in {
                        "process_understanding",
                        "semantic_process_chain",
                        "semantic_inferences",
                    }
                }
                llm_qa = global_chain.get("question_answers") or {}
                if not isinstance(llm_qa, dict):
                    logger.warning(
                        "global chain question_answers is %s, ignored",
                        type(llm_qa).__name__,
                    )
                    llm_qa = {}
                for q in question_list:
                    idx = q["index"]
                    llm_ans = str(llm_qa.get(f"Q{idx}") or "").strip()
                    question_answers[f"Q{idx}"] = llm_ans
                global_chain_meta["accepted"] = True
                global_chain_meta["failure_reason"] = gc.get("_failure_reason")
                global_chain_meta["source"] = gc.get("process_chain_source") or global_chain_meta.get(
                    "source"
                )
            else:
                global_chain_meta["accepted"] = False
                logger.warning(
                    "global chain extract returned no steps (%s); fall back to per-question",
                    global_chain_meta.get("failure_reason"),
                )
        except Exception as exc:
            logger.warning("global chain extract failed (fall back to per-question): %s", exc)
            global_chain = None
            global_chain_meta = {
                "attempted": True,
                "accepted": False,
                "source": "semantic_uses_produces" if use_semantic_process_chain else "lx_global_chain",
                "failure_reason": f"exception: {type(exc).__name__}: {exc}",
            }

    # Missing steps: in coverage mode, provided by uncovered hops of π* (filled during scoring); legacy mode still uses the LLM to list missing steps
    missing_by_question: dict[str, list[dict[str, Any]]] = {}
    if (
        process_score_mode == PROCESS_SCORE_MODE_RL
        and global_chain
        and (global_chain.get("steps") or [])
    ):
        try:
            from .evaluation_agents import describe_missing_critical_steps

            q_for_missing = [
                {
                    "index": int(qr.get("index") or 0),
                    "text": str(qr.get("text") or ""),
                }
                for qr in (rubric.get("questions") or [])
                if isinstance(qr, dict) and qr.get("index")
            ]
            missing_by_question = describe_missing_critical_steps(
                questions=q_for_missing,
                global_chain=global_chain,
                fused_report_text=full_text,
                llm_config=cfg,
            )
            global_chain_meta["missing_steps_source"] = "process_description_agent"
            global_chain_meta["missing_steps_total"] = sum(
                len(v) for v in missing_by_question.values()
            )
        except Exception as exc:
            logger.warning("describe_missing_critical_steps failed: %s", exc)
            missing_by_question = {}
            global_chain_meta["missing_steps_source"] = f"failed:{type(exc).__name__}"
    elif process_score_mode == PROCESS_SCORE_MODE_COVERAGE:
        global_chain_meta["missing_steps_source"] = "evidence_flow_uncovered_hops"

    per_q: list[dict[str, Any]] = []
    for qr in rubric.get("questions") or []:
        idx = int(qr.get("index") or 0)
        ans = str(question_answers.get(f"Q{idx}") or "").strip()

        # Agent 1: default uses the original prompt version (describe_process); only when use_agent1_tools=True use the tool-loop version (experimental mode)
        if use_agent1_tools:
            from .evaluation_agents import describe_process_with_tools
            proc = describe_process_with_tools(
                question_index=idx,
                question_text=str(qr.get("text") or ""),
                student_answer=ans,
                fused_report=dict(fused),
                rubric=rubric,
                llm_config=cfg,
                image_blocks=image_blocks,
                docx_direct=docx_direct and not docx_text_only,
            )
        else:
            proc = None  # Marked below to use the original describe_process

        if use_verifiability:
            if proc is not None:
                # Tool-based Agent 1 output goes directly into evaluator (need construct consumable structure)
                from .evaluation_agents import describe_verifiability, score_and_feedback
                ver = describe_verifiability(
                    question_index=idx,
                    question_text=str(qr.get("text") or ""),
                    process_description=proc["process_description"],
                    kb=kb,
                    llm_config=cfg,
                    process_chain=global_chain or proc.get("process_chain"),
                    content_layer=content_layer,
                )
                if use_formal_scoring:
                    from .evaluation_agents import _formal_score_and_feedback
                    scoring = _formal_score_and_feedback(
                        question_index=idx,
                        question_text=str(qr.get("text") or ""),
                        student_final_answer=proc.get("student_final_answer") or ans,
                        process_description=proc["process_description"],
                        verifiability_description=ver.get("verifiability_description", ""),
                        completeness_note=proc.get("completeness_note", ""),
                        step_verifications=ver.get("step_verifications", []),
                        process_chain=global_chain or proc.get("process_chain"),
                        official_answer=str(qr.get("official_answer") or ""),
                        question_rubric=qr,
                        llm_config=cfg,
                        generate_feedback=True,
                        fused_report_text=full_text,
                        missing_steps=list(missing_by_question.get(f"Q{idx}") or []),
                        evidence_flows=list(flows_by_q.get(idx) or []),
                        process_score_mode=process_score_mode,
                        use_verifiability=True,
                        edge_aligner=edge_aligner,
                    )
                else:
                    scoring = score_and_feedback(
                        question_index=idx,
                        question_text=str(qr.get("text") or ""),
                        student_final_answer=proc.get("student_final_answer") or ans,
                        rule_extracted_answer=ans,
                        official_answer=str(qr.get("official_answer") or ""),
                        process_description=proc["process_description"],
                        verifiability_description=ver.get("verifiability_description", ""),
                        completeness_note=proc.get("completeness_note", ""),
                        verified_points=ver.get("verified_points", []),
                        mismatch_points=ver.get("mismatch_points", []),
                        ttl_queries_summary=ver.get("ttl_queries_summary", ""),
                        llm_config=cfg,
                        question_rubric=qr,
                    )
                process_rate = scoring["process_rate"]
                answer_ok = scoring["answer_correct"]
                tier, tier_label = _discrimination_tier(answer_ok, process_rate)
                q_result = {
                    "index": idx,
                    "question_id": qr.get("question_id"),
                    "text": qr.get("text"),
                    "official_answer": qr.get("official_answer"),
                    "student_answer": proc.get("student_final_answer") or ans,
                    "student_final_answer": proc.get("student_final_answer") or ans,
                    "rule_extracted_answer": ans,
                    "process_description": proc["process_description"],
                    "completeness_note": proc.get("completeness_note", ""),
                    "verifiability_description": ver.get("verifiability_description", ""),
                    "ttl_queries_summary": ver.get("ttl_queries_summary", ""),
                    "verified_points": ver.get("verified_points", []),
                    "mismatch_points": ver.get("mismatch_points", []),
                    "step_verifications": ver.get("step_verifications", []),
                    "feedback": scoring["feedback"],
                    "process_feedback": scoring.get("process_feedback", ""),
                    "answer_feedback": scoring.get("answer_feedback", ""),
                    "answer_correct": answer_ok,
                    "answer_score": scoring["answer_score"],
                    "process_score": scoring["process_score"],
                    "process_rate": process_rate,
                    "process_completeness_score": scoring.get("process_completeness_score"),
                    "process_verifiability_score": scoring.get("process_verifiability_score"),
                    "score_100": scoring["score_100"],
                    "discrimination_tier": tier,
                    "discrimination_label": tier_label,
                    "process_chain": proc.get("process_chain") or {},
                    "evaluation_flow": [
                        "process_description_agent_with_tools",
                        "verifiability_agent_ttl",
                        "scoring_feedback_agent",
                    ],
                    "agent_outputs": {
                        "process": proc,
                        "verifiability": ver,
                        "scoring": scoring,
                    },
                }
            else:
                # Default path: use paper §3.2 formalization (LLM classification + rule formula)
                if use_formal_scoring:
                    q_result = _evaluate_question_formal(
                        question_rubric=qr,
                        student_answer=ans,
                        fused_report_text=full_text,
                        image_blocks=image_blocks,
                        docx_direct=docx_direct and not docx_text_only,
                        use_verifiability=use_verifiability,
                        llm_config=cfg,
                        kb=kb,
                        content_layer=content_layer,
                        global_chain=global_chain,
                        question_answers=question_answers,
                        missing_steps=list(missing_by_question.get(f"Q{idx}") or []),
                        evidence_flows=list(flows_by_q.get(idx) or []),
                        process_score_mode=process_score_mode,
                        edge_aligner=edge_aligner,
                        coverage_input=coverage_input,
                    )
                else:
                    q_result = evaluator.evaluate_question(
                        qr,
                        student_answer=ans,
                        fused_report_text=full_text,
                        image_blocks=image_blocks,
                        docx_direct=docx_direct and not docx_text_only,
                    )
        else:
            # No verification: default paper coverage scoring, or r_l_union ablation
            if use_formal_scoring:
                q_result = _evaluate_question_formal(
                    question_rubric=qr,
                    student_answer=ans,
                    fused_report_text=full_text,
                    image_blocks=image_blocks,
                    docx_direct=docx_direct and not docx_text_only,
                    use_verifiability=False,
                    llm_config=cfg,
                    kb=kb,
                    content_layer=content_layer,
                    global_chain=global_chain,
                    question_answers=question_answers,
                    missing_steps=list(missing_by_question.get(f"Q{idx}") or []),
                    evidence_flows=list(flows_by_q.get(idx) or []),
                    process_score_mode=process_score_mode,
                    edge_aligner=edge_aligner,
                    coverage_input=coverage_input,
                )
            else:
                from .evaluation_agents import describe_process, score_and_feedback
                if proc is None:
                    proc = describe_process(
                        question_index=idx,
                        question_text=str(qr.get("text") or ""),
                        student_answer=ans,
                        fused_report_text=full_text,
                        llm_config=cfg,
                        image_blocks=image_blocks,
                        docx_direct=docx_direct and not docx_text_only,
                    )
                scoring = score_and_feedback(
                    question_index=idx,
                    question_text=str(qr.get("text") or ""),
                    student_final_answer=proc.get("student_final_answer") or ans,
                    rule_extracted_answer=ans,
                    official_answer=str(qr.get("official_answer") or ""),
                    process_description=proc["process_description"],
                    verifiability_description=SKIP_VERIFIABILITY_PLACEHOLDER,
                    completeness_note=proc.get("completeness_note", ""),
                    verified_points=[],
                    mismatch_points=["(Agent 2 TTL check skipped; step correctness cannot be verified)"],
                    ttl_queries_summary="",
                    llm_config=cfg,
                    question_rubric=qr,
                )
                process_rate = scoring["process_rate"]
                answer_ok = scoring["answer_correct"]
                tier, tier_label = _discrimination_tier(answer_ok, process_rate)
                q_result = {
                    "index": idx,
                    "question_id": qr.get("question_id"),
                    "text": qr.get("text"),
                    "official_answer": qr.get("official_answer"),
                    "student_answer": proc.get("student_final_answer") or ans,
                    "student_final_answer": proc.get("student_final_answer") or ans,
                    "rule_extracted_answer": ans,
                    "process_description": proc["process_description"],
                    "completeness_note": proc.get("completeness_note", ""),
                    "verifiability_description": "",
                    "feedback": scoring["feedback"],
                    "process_feedback": scoring.get("process_feedback", ""),
                    "answer_feedback": scoring.get("answer_feedback", ""),
                    "answer_correct": answer_ok,
                    "answer_score": scoring["answer_score"],
                    "process_score": scoring["process_score"],
                    "process_rate": process_rate,
                    "process_completeness_score": scoring.get("process_completeness_score"),
                    "process_verifiability_score": scoring.get("process_verifiability_score"),
                    "score_100": scoring["score_100"],
                    "discrimination_tier": tier,
                    "discrimination_label": tier_label,
                    "process_chain": proc.get("process_chain") or {},
                    "evaluation_flow": ["process_description_agent", "scoring_feedback_agent"],
                }
        per_q.append(q_result)

    answer_correct_n = sum(1 for q in per_q if q.get("answer_correct"))
    tier_counts = {t: sum(1 for q in per_q if q.get("discrimination_tier") == t) for t in "ABCD"}

    unique_cov: dict[str, Any] | None = None
    process_override: float | None = None
    if process_score_mode == PROCESS_SCORE_MODE_COVERAGE and per_q:
        from .evidence_flow_coverage import aggregate_unique_edge_process

        unique_cov = aggregate_unique_edge_process(per_q)
        process_override = float(unique_cov.get("process_rate") or 0.0)
        n_scored = len(per_q)
        n_with_pi = sum(
            1
            for q in per_q
            if (flows_by_q.get(int(q.get("index") or 0)) or [])
        )
        if n_scored and n_with_pi < n_scored:
            mean_local = sum(float(q.get("process_rate") or 0) for q in per_q) / n_scored
            process_override = mean_local
            unique_cov["incomplete_pi"] = True
            unique_cov["n_questions_with_pi"] = n_with_pi
            unique_cov["n_questions_scored"] = n_scored
            unique_cov["process_rate_if_unique_only"] = unique_cov.get("process_rate")
            unique_cov["note"] = (
                f"Only {n_with_pi}/{n_scored} questions have evidence chain Π; the whole-exam process score uses the mean coverage rate across questions, "
                "to avoid treating the few mined edges as 100% of the whole exam."
            )
        # Keep local cov at question level for traceability; whole-exam process rate uses deduplication
        for q in per_q:
            q["process_score_local"] = q.get("process_score")
            q["process_rate_local"] = q.get("process_rate")

    total = compute_three_agent_total(
        per_q,
        process_score_mode=process_score_mode,
        process_rate_override=process_override,
        coverage_input=coverage_input,
    )
    if unique_cov is not None:
        total["unique_edge_coverage"] = {
            "n_unique_edges": unique_cov.get("n_unique_edges"),
            "n_unique_covered": unique_cov.get("n_unique_covered"),
            "n_unique_partial": unique_cov.get("n_unique_partial"),
            "score_sum": unique_cov.get("score_sum"),
            "process_rate": unique_cov.get("process_rate"),
            "mode": unique_cov.get("mode"),
            "edges": [
                {
                    "relation": e.get("relation"),
                    "src": e.get("src_entity_type"),
                    "dst": e.get("dst_entity_type"),
                    "dst_value": e.get("dst_value"),
                    "questions": e.get("questions"),
                    "edge_score": e.get("edge_score"),
                    "use_score": e.get("use_score"),
                    "op_score": e.get("op_score"),
                    "prod_score": e.get("prod_score"),
                    "matched_step": e.get("matched_step"),
                    "reason": e.get("reason"),
                    "covered": float(e.get("edge_score") or 0) >= 0.999,
                }
                for e in (unique_cov.get("edges") or [])
            ],
        }
        total["components"]["process_rate_mean_per_question"] = round(
            sum(float(q.get("process_rate_local") or 0) for q in per_q) / max(len(per_q), 1),
            3,
        )

    eval_target = (
        "docx_text_only_paper_pipeline"
        if docx_text_only
        else (
            "docx_direct_paper_pipeline"
            if docx_direct
            else "fused_report_paper_pipeline"
        )
    )
    return {
        "student_id": extraction.get("student_id", ""),
        "student_name": extraction.get("student_name", ""),
        "source_file": extraction.get("source_file", ""),
        "rubric_schema": rubric.get("schema", ""),
        "evaluation_target": eval_target,
        "traffic_ttl": ttl,
        "process_score_mode": process_score_mode,
        "evidence_flows_meta": flows_meta,
        "ablation": (
            "docx_text_only"
            if docx_text_only
            else (
                "docx_direct"
                if docx_direct
                else (
                    None
                    if process_score_mode == PROCESS_SCORE_MODE_COVERAGE
                    else ("no_verifiability" if not use_verifiability else None)
                )
            )
        ),
        "fused_meta": {
            "transcript_count": len(fused.get("figure_transcripts") or []),
            "fused_text_length": len(fused.get("fused_document_text") or ""),
            "input_text_length": len(full_text),
            "docx_text_only": docx_text_only,
            "docx_direct": docx_direct,
            "docx_source": docx_source,
            "image_count": len(image_blocks or []),
            "use_verifiability": use_verifiability,
            "use_agent1_tools": use_agent1_tools,
            "agent1_mode": "tools" if use_agent1_tools else "prompt",
            "use_global_chain": use_global_chain,
            "use_semantic_process_chain": use_semantic_process_chain,
            "global_chain_meta": global_chain_meta,
            "use_formal_scoring": use_formal_scoring,
            "agent3_mode": "formal" if use_formal_scoring else "llm",
            "process_score_mode": process_score_mode,
            "coverage_input": coverage_input,
            "evidence_flows_meta": flows_meta,
            "question_sections_count": len(fused.get("question_sections") or {}),
            **(
                {
                    "reuse_chain_from_eval": True,
                    "reuse_chain_source": str(reuse_chain_source or ""),
                }
                if reuse_chain_bundle
                else {}
            ),
        },
        "summary": {
            "questions": len(per_q),
            "tier_distribution": tier_counts,
            "evaluation_method": (
                "evidence_flow_coverage"
                if process_score_mode == PROCESS_SCORE_MODE_COVERAGE
                else "three_agent_pipeline"
            ),
            "answers_correct": answer_correct_n,
            "answers_correct_rate": round(answer_correct_n / max(len(per_q), 1), 2),
            "evaluation_target": eval_target,
            "transcript_count": len(fused.get("figure_transcripts") or []),
            **total,
        },
        "questions": per_q,
        "global_chain": global_chain,
        "process_understanding": process_understanding,
        "semantic_process_chain": semantic_process_chain,
        "missing_by_question": missing_by_question,
        "evidence_flows_by_question": {
            f"Q{k}": v for k, v in flows_by_q.items()
        }
        if flows_by_q
        else {},
    }


def evaluate_fused_from_paths(
    fused_path: str | Path,
    rubric_path: str | Path = "output/lab/fact-rubric.json",
    *,
    ttl_path: str | None = None,
    llm_config: Any | None = None,
    use_verifiability: bool | None = None,
    docx_direct: bool = False,
    docx_text_only: bool = False,
    use_agent1_tools: bool = False,
    use_formal_scoring: bool = True,
    use_global_chain: bool = True,
    use_semantic_process_chain: bool = True,
    process_score_mode: str = PROCESS_SCORE_MODE_COVERAGE,
    evidence_flows_path: str | Path | None = None,
    coverage_input: str = COVERAGE_INPUT_PROCESS_CHAIN,
    reuse_chain_bundle: dict[str, Any] | None = None,
    reuse_chain_source: str | Path | None = None,
) -> dict[str, Any]:
    fused = json.loads(Path(fused_path).read_text(encoding="utf-8"))
    rubric = json.loads(Path(rubric_path).read_text(encoding="utf-8"))
    return evaluate_fused_report(
        fused,
        rubric,
        ttl_path=ttl_path,
        llm_config=llm_config,
        use_verifiability=use_verifiability,
        docx_direct=docx_direct,
        docx_text_only=docx_text_only,
        use_agent1_tools=use_agent1_tools,
        use_formal_scoring=use_formal_scoring,
        use_global_chain=use_global_chain,
        use_semantic_process_chain=use_semantic_process_chain,
        process_score_mode=process_score_mode,
        evidence_flows_path=evidence_flows_path,
        coverage_input=coverage_input,
        reuse_chain_bundle=reuse_chain_bundle,
        reuse_chain_source=reuse_chain_source,
    )


def format_fused_evaluation_markdown(result: dict[str, Any]) -> str:
    s = result.get("summary") or {}
    comp = s.get("components") or {}
    mode = result.get("process_score_mode") or s.get("process_score_mode") or ""
    if mode == PROCESS_SCORE_MODE_COVERAGE:
        process_note = "Evidence-flow maximum coverage cov(Γ,π*) · edge alignment"
        flow_note = "① Fusion/process understanding → ② evidence flows Π_i → ③ scoring (coverage + answer + feedback)"
    else:
        process_note = "Completeness + verifiability (compatibility mode)"
        flow_note = "① Process description → ② verifiability (TTL) → ③ scoring feedback"
    lines = [
        f"# Evaluation report · {result.get('student_name') or result.get('student_id') or 'student'}",
        "",
        f"- **Total score {s.get('total_score_100', 0):.1f} / 100**",
        f"- Answer ({int(FUSED_SCORE_WEIGHTS['answer']*100)}%): correct **{s.get('answers_correct', 0)}/{s.get('questions', 8)}**"
        f"(score rate {comp.get('answer_rate', 0):.0%})",
        f"- Process ({int(FUSED_SCORE_WEIGHTS['process']*100)}%): score rate **{comp.get('process_rate', 0):.0%}** ({process_note})",
        f"- Evaluation flow: {flow_note}",
        f"- process_score_mode: `{mode or '—'}`",
        f"- TTL: `{result.get('traffic_ttl', '')}`",
        f"- Screenshot transcripts: **{s.get('transcript_count', 0)}**",
        f"- Discrimination: A={s.get('tier_distribution', {}).get('A', 0)} "
        f"B={s.get('tier_distribution', {}).get('B', 0)} "
        f"C={s.get('tier_distribution', {}).get('C', 0)} "
        f"D={s.get('tier_distribution', {}).get('D', 0)}",
        "",
        "## Per-question evaluation",
        "",
    ]

    for q in result.get("questions") or []:
        lines.append(f"### Q{q['index']} [{q.get('discrimination_tier', '?')}] {q.get('discrimination_label', '')}")
        lines.append(
            f"- **Question score {q.get('score_100', 0):.1f}**"
            f"(answer {'✓' if q.get('answer_correct') else '✗'}"
            f" · process {q.get('process_rate', 0):.0%})"
        )
        if q.get("student_answer"):
            lines.append(f"- Student answer: `{q.get('student_answer', '')[:80]}`")
        if q.get("official_answer"):
            lines.append(f"- Official answer: `{q.get('official_answer', '')[:80]}`")
        lines.append("")

        lines.append("**① Process understanding (process chain R_i)**")
        lines.append(q.get("process_description") or "(none)")
        if q.get("completeness_note"):
            lines.append(f"> Completeness note: {q['completeness_note']}")
        lines.append("")

        if mode == PROCESS_SCORE_MODE_COVERAGE:
            cov = q.get("evidence_flow_coverage") or q.get("formal_breakdown") or {}
            lines.append("**② Evidence-flow coverage (scoring agent process side)**")
            lines.append(
                f"- π*=`{cov.get('selected_flow_id') or '—'}` "
                f"covered {cov.get('n_covered', '?')}/{cov.get('n_critical', '?')} "
                f"= {cov.get('coverage_ratio', q.get('process_rate', 0)):.0%} "
                f"complete={cov.get('complete')}"
            )
            for m in (q.get("missing_steps") or [])[:5]:
                lines.append(f"  - Uncovered [{m.get('layer')}] {m.get('action')}")
            steps_text = str(
                q.get("student_steps_text")
                or cov.get("student_steps_text")
                or ""
            ).strip()
            if steps_text:
                lines.append("")
                lines.append("**Student steps (LLM)**")
                lines.append(steps_text)
            lines.append("")
            lines.append("**③ Answer and feedback**")
        else:
            lines.append("**② Verifiability description (compatibility: TTL verification)**")
            lines.append(q.get("verifiability_description") or "(none)")
            if q.get("ttl_queries_summary"):
                lines.append(f"> TTL queries: {q['ttl_queries_summary']}")
            verified = q.get("verified_points") or []
            mismatch = q.get("mismatch_points") or []
            if verified:
                lines.append(f"> Consistent points: {'; '.join(str(x) for x in verified[:5])}")
            if mismatch:
                lines.append(f"> Mismatch/unverified: {'; '.join(str(x) for x in mismatch[:5])}")
            lines.append("")
            lines.append("**③ Scoring and feedback**")
        if q.get("feedback"):
            lines.append(q["feedback"])
        if q.get("answer_feedback"):
            lines.append(f"- Answer feedback: {q['answer_feedback']}")
        if q.get("process_feedback"):
            lines.append(f"- Process feedback: {q['process_feedback']}")
        lines.append("")

    return "\n".join(lines)
