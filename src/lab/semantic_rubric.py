"""严格按 scoring-standard.json：LLM 语义逐项判定 + 原文/截图证据。"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

from ..agent.config import LLMConfig
from ..agent.llm_json import chat_extra_body, parse_llm_json
from ..agent.vision import _mime_for_path
from .extraction_source import normalize_field_source, verify_field_source
from .grading import compare_answer
from .parse_report import DocxBlock, classify_image, filter_blocks_for_evidence
from .report_llm import _blocks_to_document_text, _select_images_for_llm
from .chain_rubric import enforce_chain_constraints, group_checklist_by_module
from .scoring_standard import load_scoring_standard

_SYSTEM = """你是实验报告评分助手。按链式四元叙事判定学生过程：动作→产物→推理。
只输出 JSON，不要 Markdown，不要解释，不要 thinking/推理过程。"""

_MODULE_CHAIN_TEMPLATE = """## 模块：{module_label}
本题须按 chain_order **先后**判定，不得跨题/global 凑点。

### 检查点（role: action=操作动作, artifact=动作产物, reasoning=因果分析）
{checklist_json}

## 学生实验报告（**仅**实验过程及之后；[图N] 为截图）
{document_text}

## 任务
仅对本模块检查点输出 JSON：
{{
  "items": [
    {{
      "id": "与检查点 id 完全一致",
      "present": true或false,
      "source": {{
        "kind": "text|screenshot|text_and_screenshot|unknown",
        "section": "章节如：四、实验过程",
        "text_quote": "支持判定的原文逐字摘录（present=false 时必须为空字符串）",
        "figure_refs": ["图1"],
        "note": "简要说明"
      }}
    }}
  ]
}}

链式规则（严格执行）：
1. 按 chain_order 从小到大阅读；depends_on 所列前置步骤若 present=false，则当前项必须为 false
2. action：须写明具体操作（跟流/打开 eml/查看字段/解码/导出等），禁止仅重复题干或标准答案
3. artifact：须写出前置动作得到的**可核对事实**（邮箱地址、流号 1036/1038、字段摘录、哈希、正文片段等），禁止只有动词没有数据
4. reasoning（分析）：仅当前序 action 与 artifact 已在**本题相邻段落**体现时方可为 true；须解释「如何从产物得到结论」
5. present=true 时 text_quote 和/或 figure_refs 至少一项非空；摘录必须来自报告原文
6. 证据须来自本题相关段落；不得用其他题的叙述充数
7. items 必须覆盖本模块全部 id
"""


def _item_id(module: str, dimension: str, index: int) -> str:
    return f"{module}.{dimension}.{index}"


def _chain_fields(entry: dict[str, Any], *, default_order: int) -> dict[str, Any]:
    role = entry.get("role") or (
        "action"
        if entry.get("_dimension") == "purpose"
        else "artifact"
        if entry.get("_dimension") == "intermediate"
        else ""
    )
    patterns = list(entry.get("patterns") or [])
    meta: dict[str, Any] = {
        "chain_order": int(entry.get("chain_order", default_order)),
        "role": role,
        "depends_on": list(entry.get("depends_on") or []),
    }
    if role == "artifact" and patterns:
        meta["artifact_patterns"] = patterns
    if entry.get("require_all_patterns"):
        meta["require_all_patterns"] = True
    return meta


def _expand_process_cycle(
    pc: dict[str, Any],
    mod: str,
    *,
    question_text: str = "",
) -> list[dict[str, Any]]:
    """按 chain_order 展开过程查点（动作与产物交错）。"""
    staged: list[dict[str, Any]] = []

    for i, p in enumerate(pc.get("purposes") or []):
        label = (p.get("label") or "").strip()
        if not label:
            continue
        entry = {**p, "_dimension": "purpose"}
        staged.append(
            {
                "id": _item_id(mod, "purpose", i),
                "module": mod,
                "dimension": "purpose",
                "label": label,
                "question_text": question_text,
                **_chain_fields(entry, default_order=1 + i * 2),
            }
        )

    for i, ir in enumerate(pc.get("intermediate_results") or []):
        label = (ir.get("label") or "").strip()
        if not label:
            continue
        entry = {**ir, "_dimension": "intermediate"}
        staged.append(
            {
                "id": _item_id(mod, "intermediate", i),
                "module": mod,
                "dimension": "intermediate",
                "label": label,
                "question_text": question_text,
                **_chain_fields(entry, default_order=2 + i * 2),
            }
        )

    ah = (pc.get("analysis_hint") or "").strip()
    if ah:
        staged.append(
            {
                "id": _item_id(mod, "analysis", 0),
                "module": mod,
                "dimension": "analysis",
                "label": ah,
                "question_text": question_text,
                "chain_order": int(pc.get("analysis_chain_order", 99)),
                "role": "reasoning",
                "depends_on": list(pc.get("analysis_depends_on") or []),
            }
        )

    staged.sort(key=lambda x: (x.get("chain_order", 99), x.get("dimension", ""), x.get("id", "")))
    return staged


def build_checklist(rubric: dict[str, Any]) -> list[dict[str, Any]]:
    """从 scoring-standard.json 展开链式检查点。"""
    items: list[dict[str, Any]] = []

    g = rubric.get("global") or {}
    items.extend(_expand_process_cycle(g, "global"))

    for q in rubric.get("questions") or []:
        idx = int(q["index"])
        mod = f"Q{idx}"
        pc = q.get("process_cycle") or {}
        items.extend(_expand_process_cycle(pc, mod, question_text=q.get("text", "")))
        ev = q.get("evidence") or {}
        el = (ev.get("label") or "").strip()
        if el:
            items.append(
                {
                    "id": _item_id(mod, "evidence", 0),
                    "module": mod,
                    "dimension": "evidence",
                    "label": el,
                    "question_text": q.get("text", ""),
                    "chain_order": 100,
                    "role": "evidence",
                    "depends_on": [],
                }
            )

    return items


_MODULE_LABELS = {
    "global": "全局流量定位",
    **{f"Q{i}": f"第{i}题" for i in range(1, 9)},
}


MODULE_ORDER = ["global"] + [f"Q{i}" for i in range(1, 9)]
DIMENSION_ORDER = ["purpose", "intermediate", "result", "analysis", "evidence"]
DIMENSION_LABELS = {
    "purpose": "目的",
    "intermediate": "中间",
    "result": "结果",
    "analysis": "分析",
    "evidence": "证据",
}


def build_full_checklist(rubric: dict[str, Any]) -> list[dict[str, Any]]:
    """检查点列表 + 每题最终结果（compare_answer 用）。"""
    items = build_checklist(rubric)
    for q in rubric.get("questions") or []:
        idx = int(q["index"])
        mod = f"Q{idx}"
        exp = (q.get("expected_result") or "").strip()
        items.append(
            {
                "id": _item_id(mod, "result", 0),
                "module": mod,
                "dimension": "result",
                "label": f"最终结果：{exp}",
                "expected_result": exp,
                "question_text": q.get("text", ""),
            }
        )
    return sort_checkpoints(items)


def sort_checkpoints(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _key(row: dict[str, Any]) -> tuple[int, int, str]:
        mod = row.get("module", "")
        mi = MODULE_ORDER.index(mod) if mod in MODULE_ORDER else 99
        dim = row.get("dimension", "")
        di = DIMENSION_ORDER.index(dim) if dim in DIMENSION_ORDER else 99
        return mi, di, str(row.get("id", ""))

    return sorted(items, key=_key)


def weight_hint_for_checkpoint(row: dict[str, Any], rubric: dict[str, Any]) -> str:
    """检查点所属权重说明（Excel 金标准表）。"""
    dim = row.get("dimension", "")
    mod = row.get("module", "")
    w = (rubric.get("weights") or {}).get("cycle_components") or {}
    wg = float((rubric.get("weights") or {}).get("global_cycle", 0.12))
    if dim == "evidence":
        return "证据维 15% · 每题均分 1/8"
    dim_pct = {
        "purpose": w.get("purpose_step", 0.30),
        "intermediate": w.get("intermediate_results", 0.20),
        "result": w.get("final_result", 0.40),
        "analysis": w.get("analysis", 0.10),
    }.get(dim, 0)
    scope = f"全局×{wg:.0%}" if mod == "global" else f"Q均×{1-wg:.0%}"
    return f"过程 85% · {DIMENSION_LABELS.get(dim, dim)}{dim_pct:.0%} · {scope} · 维内均分"


def _call_llm_rubric(
    llm_config: LLMConfig,
    user_text: str,
    image_blocks: list[tuple[int, DocxBlock]],
) -> str:
    client = llm_config.create_client()
    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for idx, b in image_blocks:
        if not b.image_bytes:
            continue
        mime = _mime_for_path(b.image_name or "image.png")
        b64 = base64.b64encode(b.image_bytes).decode("ascii")
        content.append(
            {"type": "text", "text": f"--- [图{idx}]（{classify_image(b.image_bytes)}）---"}
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            }
        )
    kwargs: dict[str, Any] = {
        "model": llm_config.model,
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": content},
        ],
        "max_tokens": 16384,
        "temperature": 0,
    }
    extra = chat_extra_body(llm_config)
    if extra:
        kwargs["extra_body"] = extra
    resp = client.chat.completions.create(**kwargs)
    return (resp.choices[0].message.content or "").strip()


def _parse_llm_items(raw: str) -> list[dict[str, Any]]:
    data = parse_llm_json(raw)
    return list(data.get("items") or [])


def _validate_item(
    item: dict[str, Any],
    source_raw: dict[str, Any],
    document_text: str,
) -> dict[str, Any]:
    """present=true 须有可核对证据；否则降为 false。"""
    present = bool(item.get("present"))
    src = normalize_field_source(source_raw or {})
    if not present:
        return {
            "present": False,
            "score": 0.0,
            "source": {
                "kind": "unknown",
                "section": "",
                "text_quote": "",
                "figure_refs": [],
                "note": "",
                "verified": False,
            },
            "reject_reason": "",
        }

    quote = (src.get("text_quote") or "").strip()
    figures = src.get("figure_refs") or []
    if not quote and not figures:
        return {
            "present": False,
            "score": 0.0,
            "source": src,
            "reject_reason": "判定有但未提供原文或截图编号",
        }

    if quote:
        src = verify_field_source(src, document_text)
        if not src.get("verified") and not figures:
            return {
                "present": False,
                "score": 0.0,
                "source": src,
                "reject_reason": "原文摘录无法在报告中核对",
            }
    else:
        src["verified"] = False

    return {
        "present": True,
        "score": 1.0,
        "source": src,
        "reject_reason": "",
    }


def _dimension_ratio(items: list[dict[str, Any]], dimension: str) -> tuple[float, list[dict]]:
    dim_items = [x for x in items if x.get("dimension") == dimension]
    if not dim_items:
        return 1.0, []
    n = len(dim_items)
    unit = 1.0 / n
    scored: list[dict] = []
    total = 0.0
    for it in dim_items:
        s = unit if it.get("present") else 0.0
        total += s
        scored.append({**it, "unit_score": round(unit, 4), "earned_score": round(s, 4)})
    return round(total, 4), scored


def _module_process_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [x for x in items if x.get("dimension") in ("purpose", "intermediate", "analysis")]


def score_cycle_from_items(
    module_items: list[dict[str, Any]],
    *,
    result_score: float = 0.0,
    weights: dict[str, float],
) -> dict[str, Any]:
    proc_items = _module_process_items(module_items)
    purpose_r, purpose_detail = _dimension_ratio(proc_items, "purpose")
    inter_r, inter_detail = _dimension_ratio(proc_items, "intermediate")
    ana_r, ana_detail = _dimension_ratio(proc_items, "analysis")

    w_p = float(weights.get("purpose_step", 0.30))
    w_i = float(weights.get("intermediate_results", 0.20))
    w_r = float(weights.get("final_result", 0.40))
    w_a = float(weights.get("analysis", 0.10))

    cycle_score = w_p * purpose_r + w_i * inter_r + w_r * result_score + w_a * ana_r

    complete = (
        purpose_r >= 1.0
        and inter_r >= 1.0
        and result_score >= 1.0
        and ana_r >= 1.0
    )

    return {
        "purpose_ratio": purpose_r,
        "intermediate_ratio": inter_r,
        "analysis_ratio": ana_r,
        "result_score": round(result_score, 2),
        "cycle_score": round(cycle_score, 4),
        "has_purpose_step": purpose_r > 0,
        "has_result": result_score >= 0.5,
        "has_analysis": ana_r > 0,
        "intermediate_ratio_legacy": inter_r,
        "pattern": "complete" if complete else "partial" if cycle_score >= 0.5 else "missing",
        "purpose_items": purpose_detail,
        "intermediate_items": inter_detail,
        "analysis_items": ana_detail,
    }


def _compact_chain_row(row: dict[str, Any]) -> dict[str, Any]:
    out = {
        "id": row["id"],
        "chain_order": row.get("chain_order"),
        "role": row.get("role"),
        "depends_on": row.get("depends_on") or [],
        "dimension": row.get("dimension"),
        "label": row.get("label"),
    }
    return out


def _evaluate_module_chain(
    module: str,
    module_rows: list[dict[str, Any]],
    *,
    doc_text: str,
    plain_text: str,
    llm_config: LLMConfig,
    image_blocks: list[tuple[int, DocxBlock]],
) -> list[dict[str, Any]]:
    compact = [_compact_chain_row(r) for r in module_rows]
    user_msg = _MODULE_CHAIN_TEMPLATE.format(
        module_label=_MODULE_LABELS.get(module, module),
        checklist_json=json.dumps(compact, ensure_ascii=False, indent=2),
        document_text=doc_text,
    )

    last_err: Exception | None = None
    llm_items: list[dict[str, Any]] = []
    for attempt_images in (image_blocks, image_blocks[:2], []):
        try:
            raw = _call_llm_rubric(llm_config, user_msg, attempt_images)
            llm_items = _parse_llm_items(raw)
            if llm_items:
                break
        except Exception as exc:
            last_err = exc
    if not llm_items and last_err:
        raise last_err

    by_id = {str(x.get("id")): x for x in llm_items if x.get("id")}
    evaluated: list[dict[str, Any]] = []
    for ck in module_rows:
        raw_item = by_id.get(ck["id"], {})
        validated = _validate_item(raw_item, raw_item.get("source") or {}, plain_text)
        evaluated.append(
            {
                **ck,
                "present": validated["present"],
                "score": validated["score"],
                "source": validated["source"],
                "reject_reason": validated.get("reject_reason", ""),
            }
        )
    return evaluated


def evaluate_semantic_rubric(
    blocks: list[DocxBlock],
    rubric: dict[str, Any],
    llm_config: LLMConfig,
) -> dict[str, Any]:
    """按模块链式 LLM 判定 + 确定性链约束，返回 rubric_evaluation。"""
    checklist = build_checklist(rubric)
    grouped = group_checklist_by_module(checklist)
    evidence_blocks = filter_blocks_for_evidence(blocks)
    doc_text, all_images = _blocks_to_document_text(evidence_blocks)
    plain_text = "\n".join(b.text for b in evidence_blocks if b.kind == "text")
    picked = _select_images_for_llm(all_images)

    evaluated: list[dict[str, Any]] = []
    module_errors: list[str] = []

    for module in MODULE_ORDER:
        if module not in grouped:
            continue
        try:
            mod_eval = _evaluate_module_chain(
                module,
                grouped[module],
                doc_text=doc_text,
                plain_text=plain_text,
                llm_config=llm_config,
                image_blocks=picked,
            )
            evaluated.extend(mod_eval)
        except Exception as exc:
            module_errors.append(f"{module}: {exc}")
            for ck in grouped[module]:
                evaluated.append(
                    {
                        **ck,
                        "present": False,
                        "score": 0.0,
                        "source": {
                            "kind": "unknown",
                            "section": "",
                            "text_quote": "",
                            "figure_refs": [],
                            "note": "",
                            "verified": False,
                        },
                        "reject_reason": f"模块链式判定失败: {exc}",
                    }
                )

    evaluated, chain_misses = enforce_chain_constraints(evaluated)

    return {
        "grading_mode": "semantic_rubric_chain",
        "scoring_standard_schema": rubric.get("schema", ""),
        "checklist_count": len(checklist),
        "module_count": len(grouped),
        "items": evaluated,
        "chain_misses": chain_misses,
        "module_errors": module_errors,
        "document_text_len": len(plain_text),
    }


def score_from_semantic_rubric(
    rubric_eval: dict[str, Any],
    rubric: dict[str, Any],
    extraction: dict[str, Any],
) -> dict[str, Any]:
    """由 semantic_rubric 结果计算过程分 + 证据分。"""
    items = rubric_eval.get("items") or []
    weights = (rubric.get("weights") or {}).get("cycle_components") or {
        "purpose_step": 0.30,
        "intermediate_results": 0.20,
        "final_result": 0.40,
        "analysis": 0.10,
    }
    w_global = float((rubric.get("weights") or {}).get("global_cycle", 0.12))

    qmap = {int(q["index"]): q for q in extraction.get("questions") or []}
    ref_keys: dict[int, dict] = {}
    for q in rubric.get("questions") or []:
        idx = int(q["index"])
        ak = dict(q.get("answer_key") or {})
        ak["reference_raw"] = q.get("expected_result", "")
        ref_keys[idx] = ak

    global_items = [x for x in items if x.get("module") == "global"]
    global_cycle = score_cycle_from_items(global_items, result_score=0.0, weights=weights)
    global_cycle["index"] = "global"

    per_question: list[dict[str, Any]] = []
    for idx in range(1, 9):
        mod = f"Q{idx}"
        mod_items = [x for x in items if x.get("module") == mod]
        sq = qmap.get(idx, {})
        ans = (sq.get("text_answer") or "").strip()
        _ok, result_score, result_detail = compare_answer(ans, ref_keys.get(idx, {}))
        cycle = score_cycle_from_items(
            mod_items, result_score=result_score, weights=weights
        )
        cycle["index"] = idx
        cycle["expected_result"] = ref_keys.get(idx, {}).get("reference_raw", "")
        cycle["result_detail"] = result_detail
        per_question.append(cycle)

    q_avg = sum(p["cycle_score"] for p in per_question) / 8
    structure_score = w_global * global_cycle["cycle_score"] + (1.0 - w_global) * q_avg

    evidence_scores: list[dict[str, Any]] = []
    ev_total: list[float] = []
    for idx in range(1, 9):
        mod = f"Q{idx}"
        ev_items = [x for x in items if x.get("module") == mod and x.get("dimension") == "evidence"]
        if not ev_items:
            ev_total.append(0.0)
            continue
        n = len(ev_items)
        earned = sum(1.0 / n for it in ev_items if it.get("present"))
        ev_total.append(earned)
        evidence_scores.append(
            {
                "index": idx,
                "score": round(earned, 2),
                "items": ev_items,
                "detail": f"语义证据 {sum(1 for it in ev_items if it.get('present'))}/{n} 项",
            }
        )

    evidence_score = sum(ev_total) / len(ev_total) if ev_total else 0.0

    complete_cycles = sum(1 for p in per_question if p.get("pattern") == "complete") + (
        1 if global_cycle.get("pattern") == "complete" else 0
    )
    purpose_hits = sum(
        1 for x in items if x.get("dimension") == "purpose" and x.get("present")
    )
    inter_hits = sum(
        1 for x in items if x.get("dimension") == "intermediate" and x.get("present")
    )
    ana_hits = sum(
        1 for x in items if x.get("dimension") == "analysis" and x.get("present")
    )
    ev_hits = sum(1 for x in items if x.get("dimension") == "evidence" and x.get("present"))

    complete_q = sum(1 for p in per_question if p.get("pattern") == "complete")
    detail = (
        f"语义金标准：目的 {purpose_hits} 项、中间 {inter_hits} 项、分析 {ana_hits} 项、证据 {ev_hits} 项命中；"
        f"结构分 {structure_score:.0%}；完整四元 {complete_q}/8 题"
    )

    chain_misses = list(rubric_eval.get("chain_misses") or [])
    chain_hits = [
        {"id": x.get("id"), "label": x.get("label"), "module": x.get("module")}
        for x in items
        if x.get("present") and x.get("role") in ("action", "artifact", "reasoning")
    ]

    return {
        "score": round(min(1.0, structure_score), 2),
        "grading_mode": "semantic_rubric_chain",
        "structure_score": round(structure_score, 4),
        "screenshot_factor": 1.0,
        "narrative": {
            "grading_mode": "semantic_rubric_chain",
            "structure_score": round(structure_score, 2),
            "complete_cycles": complete_cycles,
            "global_cycle": global_cycle,
            "per_question": per_question,
            "cycle_avg": round(q_avg, 2),
        },
        "per_question": per_question,
        "detail": detail,
        "evidence_score": round(evidence_score, 2),
        "evidence_detail": {
            "score": round(evidence_score, 2),
            "per_question": evidence_scores,
            "scope": "per_question_only",
            "grading_mode": "semantic_rubric_chain",
        },
        "process_hits": [],
        "process_misses": [],
        "chain_hits": chain_hits,
        "chain_misses": chain_misses,
        "reference_plan": {
            "scoring_standard": rubric.get("generated_from", ""),
            "schema": rubric.get("schema", ""),
            "process_grading_mode": "semantic_rubric_chain",
        },
    }


def run_semantic_rubric_pipeline(
    blocks: list[DocxBlock],
    extraction: dict[str, Any],
    *,
    scoring_standard_path: str | Path,
    llm_config: LLMConfig,
) -> dict[str, Any]:
    rubric = load_scoring_standard(scoring_standard_path)
    rubric_eval = evaluate_semantic_rubric(blocks, rubric, llm_config)
    scores = score_from_semantic_rubric(rubric_eval, rubric, extraction)
    return {"semantic_rubric": rubric_eval, "scores": scores}
