"""从 report-answers.json 生成过程评分标准 scoring-standard.json。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .lab_facts import GLOBAL_FLOW_ANCHORS, SMTP_MAIL_FLOWS
from .rubric_templates import GLOBAL_RUBRIC, QUESTION_EVIDENCE, QUESTION_RUBRIC
from .step_catalog import _build_reference_answer_keys, load_reference_plan

CORE_GLOBAL = {"global_step_2"}

SCHEMA = "lab-process-rubric/4"

NARRATIVE_MODEL = {
    "pattern": "chained_action → artifact → final_result → reasoning",
    "step_rule": "目的=可核对操作（跟流/打开/查看/解码/导出等），不能仅重复题干",
    "intermediate_rule": "中间=前置动作的可核对产物（邮箱/流号/字段摘录/哈希/正文片段等），不是操作本身",
    "result_rule": "最终结果对照 expected_result（来自 report-answers generated_answer）",
    "analysis_rule": "分析=基于本题动作与中间结果的因果说明，证据须与中间结果同题段；按 chain_order 链式判定",
    "chain_rule": "每题检查点按先后依赖评估，前置未满足则后续不得单独判真",
}

DEFAULT_WEIGHTS = {
    "global_cycle": 0.12,
    "per_question_cycles": 0.88,
    "cycle_components": {
        "purpose_step": 0.30,
        "intermediate_results": 0.20,
        "final_result": 0.40,
        "analysis": 0.10,
    },
}

# 与 grading.SCORE_WEIGHTS 一致；证据仅 Q1～Q8，无全局项
TOTAL_SCORE_WEIGHTS = {
    "process": 0.85,
    "evidence": 0.15,
    "evidence_scope": "per_question_only",
}


def _merge_rubric(qidx: int, agent_steps: list[dict[str, Any]]) -> dict[str, Any]:
    """量表模板 + 智能体步骤说明（供教师参考，不强制学生照抄）。"""
    base = dict(QUESTION_RUBRIC.get(qidx, {}))
    agent_ref = "；".join(s.get("description", "") for s in agent_steps if s.get("description"))
    base["agent_reference_steps"] = agent_ref
    return base


def build_scoring_standard(report_answers_path: str | Path) -> dict[str, Any]:
    src = Path(report_answers_path)
    data = json.loads(src.read_text(encoding="utf-8"))
    answer_keys = _build_reference_answer_keys(data)

    global_agent = [
        {
            "step_id": gs.get("step_id"),
            "description": gs.get("description", ""),
            "required_for_process": gs.get("step_id") in CORE_GLOBAL,
        }
        for gs in data.get("global_steps", [])
    ]

    questions_out: list[dict[str, Any]] = []
    for q in data.get("questions", []):
        qidx = int(q["index"])
        agent_steps = list(q.get("steps", []))
        rubric = _merge_rubric(qidx, agent_steps)
        ak = answer_keys.get(qidx, {})

        questions_out.append(
            {
                "index": qidx,
                "question_id": q.get("question_id", f"Q{qidx}"),
                "text": q.get("text", ""),
                "expected_result": (q.get("generated_answer") or "").strip(),
                "answer_key": {k: v for k, v in ak.items() if k != "reference_raw"},
                "process_cycle": rubric,
                "evidence": dict(QUESTION_EVIDENCE.get(qidx, {})),
            }
        )

    return {
        "schema": SCHEMA,
        "generated_from": str(src.resolve()),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "lab_id": data.get("lab_id", ""),
        "title": data.get("title", ""),
        "pcap_file": data.get("pcap_file", ""),
        "narrative_model": NARRATIVE_MODEL,
        "weights": DEFAULT_WEIGHTS,
        "total_score_weights": TOTAL_SCORE_WEIGHTS,
        "global": {
            **GLOBAL_RUBRIC,
            "expected_anchors": GLOBAL_FLOW_ANCHORS,
            "expected_flows_detail": SMTP_MAIL_FLOWS,
            "agent_reference_steps": "；".join(
                g["description"] for g in global_agent if g.get("description")
            ),
            "required_step_id": "global_step_2",
        },
        "questions": questions_out,
    }


def export_scoring_standard(
    report_answers_path: str | Path,
    output_path: str | Path,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rubric = build_scoring_standard(report_answers_path)
    out.write_text(json.dumps(rubric, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_scoring_standard(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    schema = data.get("schema", "")
    if schema not in (SCHEMA, "lab-process-rubric/2", "lab-process-rubric/1"):
        raise ValueError(f"不支持的评分标准 schema: {schema!r}")
    return data


def rubric_to_plan(rubric: dict[str, Any]) -> dict[str, Any]:
    """scoring-standard.json → 评分引擎内部 plan。"""
    question_cycles: dict[int, dict[str, Any]] = {}
    reference_answers: dict[int, str] = {}
    reference_answer_keys: dict[int, dict[str, Any]] = {}
    analysis_reference: dict[int, str] = {}

    for q in rubric.get("questions", []):
        idx = int(q["index"])
        cycle = q.get("process_cycle") or {}
        question_cycles[idx] = cycle
        reference_answers[idx] = q.get("expected_result", "")
        reference_answer_keys[idx] = dict(q.get("answer_key", {}))
        if reference_answers[idx]:
            reference_answer_keys[idx]["reference_raw"] = reference_answers[idx]
        analysis_reference[idx] = cycle.get("analysis_hint", "")

    global_cycle = dict(rubric.get("global") or GLOBAL_RUBRIC)

    return {
        "source": rubric.get("generated_from", ""),
        "rubric_source": rubric.get("generated_from", ""),
        "lab_id": rubric.get("lab_id", ""),
        "title": rubric.get("title", ""),
        "schema": rubric.get("schema", SCHEMA),
        "weights": rubric.get("weights", DEFAULT_WEIGHTS),
        "narrative_model": rubric.get("narrative_model", NARRATIVE_MODEL),
        "global_cycle": global_cycle,
        "question_cycles": question_cycles,
        "reference_answers": reference_answers,
        "reference_answer_keys": reference_answer_keys,
        "analysis_reference": analysis_reference,
        "steps": [],
    }


def load_plan_for_grading(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if raw.get("schema", "").startswith("lab-process-rubric/"):
        return rubric_to_plan(raw)
    if "global_steps" in raw and "questions" in raw:
        return load_reference_plan(p)
    raise ValueError(f"无法识别评分输入文件: {p}")
