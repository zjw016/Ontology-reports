"""语义过程链 → 评分用全局过程链适配。

复用 fused_step_extractor 的「对什么操作 / 生成了什么」抽取：
  semantic_steps(operates_on, obtains)
  → materialize uses / produces
  → lab-process-chain/2-global（带 layer / expected_class / question_keys）

下游 A3 TTL 核验与 A4 形式化评分仍走现有 R_i 首次归属切分。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..agent.config import LLMConfig


def fused_report_to_fused_steps(fused: dict[str, Any]) -> list[Any]:
    """从融合报告构造语义抽取所需的 FusedProcessStep 列表。"""
    from .parse_report import filter_blocks_for_evidence, iter_docx_blocks
    from .process_graph_prov import build_fused_steps, build_timeline
    from .report_fusion import resolve_docx_path

    transcripts = list(fused.get("figure_transcripts") or [])
    path = resolve_docx_path(fused)
    if path is not None and path.exists():
        blocks = filter_blocks_for_evidence(iter_docx_blocks(path))
        timeline = build_timeline(blocks, transcripts)
        steps = build_fused_steps(timeline)
        if steps:
            return steps
    return _fused_text_to_steps(fused)


_FIG_HDR = re.compile(r"^\[(图\d+)\s*[^\]]*\]\s*(.*)$")
_QUESTION_HDR = re.compile(r"(?:问题|题)\s*[（(]?\s*(\d+)\s*[）)]?|[（(](\d+)[）)]")


def _fused_text_to_steps(fused: dict[str, Any]) -> list[Any]:
    """无源 docx 时：按融合正文段落 + [图N] 块切成伪 fused_steps。"""
    from .process_graph_prov import FusedProcessStep

    text = str(
        fused.get("process_section_text")
        or fused.get("fused_document_text")
        or fused.get("full_document_text")
        or ""
    ).strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    transcripts = {
        str(item.get("figure") or ""): item
        for item in (fused.get("figure_transcripts") or [])
        if isinstance(item, dict) and str(item.get("figure") or "")
    }
    steps: list[Any] = []
    buf_text: list[str] = []
    buf_figs: list[dict[str, Any]] = []
    current_q = 0
    bi = 0

    def _flush() -> None:
        nonlocal bi, buf_text, buf_figs
        body = "\n".join(buf_text).strip()
        if not body and not buf_figs:
            return
        fused_parts = [body] if body else []
        for fig in buf_figs:
            cap = str(fig.get("caption") or "")
            figure = str(fig.get("figure") or "")
            if figure and cap:
                fused_parts.append(f"[{figure}：{cap}]")
            elif figure:
                fused_parts.append(f"[{figure}]")
        primary = buf_figs[0] if buf_figs else {}
        steps.append(
            FusedProcessStep(
                block_index=bi,
                span_id=f"t_{bi}",
                text=body or str(primary.get("caption") or ""),
                fused_narrative="\n".join(fused_parts),
                scope=f"Q{current_q}" if current_q else "global",
                question_index=current_q,
                figure=str(primary.get("figure") or ""),
                figure_caption=str(primary.get("caption") or ""),
                figures=list(buf_figs),
                transcript=dict(primary.get("transcript") or {}),
            )
        )
        bi += 1
        buf_text = []
        buf_figs = []

    for para in paragraphs:
        m = _FIG_HDR.match(para.split("\n", 1)[0].strip())
        if m:
            fig = m.group(1)
            rest = para[m.end() :].strip() if m.end() < len(para) else (m.group(2) or "")
            # 多行图块：首行 caption + 后续字段
            lines = para.split("\n")
            caption = (m.group(2) or "").strip()
            if len(lines) > 1:
                caption = (caption + " " + " ".join(x.strip() for x in lines[1:])).strip()
            full_caption = (caption or rest).strip()
            stored = transcripts.get(fig)
            transcript = dict(stored) if isinstance(stored, dict) else {
                "figure": fig,
                "visible_summary": full_caption,
            }
            if buf_text or buf_figs:
                _flush()
            buf_figs.append(
                {
                    "figure": fig,
                    "caption": full_caption,
                    "block_index": bi,
                    "transcript": transcript,
                }
            )
            _flush()
            continue
        qm = _QUESTION_HDR.search(para[:40])
        if qm:
            current_q = int(qm.group(1) or qm.group(2) or 0)
        if buf_figs and buf_text:
            _flush()
        buf_text.append(para)
        # 正文后若已积图，下一段非图时 flush 在下一轮；若本段后直接结束则靠最终 flush
        if buf_figs:
            _flush()

    _flush()
    return steps


def _entity_labels(entries: list[dict[str, Any]] | None) -> list[str]:
    out: list[str] = []
    for e in entries or []:
        if not isinstance(e, dict):
            continue
        lab = str(e.get("label") or e.get("name") or "").strip()
        if lab:
            out.append(lab)
    return out


_META_SYSTEM = """You label process-extraction steps with ontology metadata.
Return JSON only, no Markdown."""

_META_USER = """Assign ontology layer metadata for the semantic steps below.

## [LAYER_ONTOLOGY]
{ontology}

## [STEPS]
{steps_json}

## Output JSON
{{
  "steps": [
    {{
      "index": 0,
      "layer": "L0..L5",
      "expected_class": "fto:.."
    }}
  ]
}}

Rules:
- layer is one of L0..L5; expected_class must be in that layer's allowed whitelist (L0 may be empty or fto:ByteStream)
- Output one entry for every step index shown in [STEPS]"""

_ANSWER_SYSTEM = """You extract a student's final answer to each requested question from a fused lab report.
This is the result extractor. It is separate from process extraction: do not invent operations, and do not require a process step in order to report a stated answer.
Use only values actually stated or visible in the report. Return JSON only, no Markdown.
When the report states a conclusion in a results summary or answer list, that stated value is the student's answer. When the narrative and the stated conclusion disagree, report the student's stated conclusion."""

_ANSWER_USER = """Fill question_answers for the requested question indices.
Read only the fused report. Do not use or reconstruct process steps.

## [QUESTION_STEMS]
{questions}

## [ANSWER_TYPE_RULES]
{answer_type_rules}

## [FUSED_REPORT]
{report_narrative}

## Output JSON
{{
  "question_answers": [
    {{"question": 1, "span_id": "t_1", "canonical_key": "...", "name": "...", "answer": "..."}}
  ]
}}

Rules:
- Return one entry for each requested question index
- answer must be the student's own value from the report, not an ideal answer
- span_id is the report span where that answer is stated, when known"""


def _llm_json_call(llm_config: LLMConfig, system: str, user: str, *, max_tokens: int = 4096) -> dict[str, Any]:
    from ..agent.llm_json import chat_extra_body, message_text, parse_llm_json

    client = llm_config.create_client()
    kwargs: dict[str, Any] = {
        "model": llm_config.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    # This call emits one large JSON object; reasoning tokens would consume the
    # completion budget and truncate it, so thinking stays off.
    extra = chat_extra_body(llm_config, thinking=False)
    if extra:
        kwargs["extra_body"] = extra
    resp = client.chat.completions.create(**kwargs)
    raw = message_text(resp).strip()
    return parse_llm_json(raw)


def _layer_ontology_text() -> str:
    from .process_chain import LAYER_EXPECTED_CLASSES, LAYERS

    lines: list[str] = []
    for layer in LAYERS:
        allowed = ", ".join(LAYER_EXPECTED_CLASSES.get(layer, ())) or "(empty)"
        lines.append(f"- {layer}: allowed expected_class: {allowed}")
    return "\n".join(lines)


def _questions_block(questions: list[dict[str, Any]] | None) -> str:
    lines: list[str] = []
    for q in questions or []:
        if not isinstance(q, dict):
            continue
        idx = int(q.get("index") or 0)
        if not idx:
            continue
        text = str(q.get("text") or "").strip()
        lines.append(f"Q{idx}: {text}")
    return "\n".join(lines) or "(no question stems provided)"


def _llm_fill_step_metadata(
    understanding: dict[str, Any],
    *,
    llm_config: LLMConfig | None,
    questions: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """If the extraction call left layer/expected_class blank, ask the LLM to label them."""
    if llm_config is None:
        return understanding
    steps = [s for s in (understanding.get("semantic_steps") or []) if isinstance(s, dict)]
    if not steps:
        return understanding
    from .process_chain import LAYER_EXPECTED_CLASSES, LAYERS

    missing_idx = [
        i
        for i, s in enumerate(steps)
        if str(s.get("layer") or "").upper() not in LAYERS
        or (
            str(s.get("layer") or "").upper() != "L0"
            and str(s.get("expected_class") or "").strip() not in LAYER_EXPECTED_CLASSES.get(
                str(s.get("layer") or "").upper(), ()
            )
        )
    ]
    if not missing_idx:
        return understanding

    payload = []
    for i in missing_idx:
        s = steps[i]
        payload.append(
            {
                "index": i,
                "operation": s.get("operation"),
                "operates_on": [
                    {"name": r.get("name"), "kind": r.get("kind"), "detail": r.get("detail")}
                    for r in (s.get("operates_on") or [])
                    if isinstance(r, dict)
                ],
                "obtains": [
                    {"name": r.get("name"), "kind": r.get("kind"), "detail": r.get("detail")}
                    for r in (s.get("obtains") or [])
                    if isinstance(r, dict)
                ],
                "layer": s.get("layer"),
                "expected_class": s.get("expected_class"),
            }
        )
    try:
        data = _llm_json_call(
            llm_config,
            _META_SYSTEM,
            _META_USER.format(
                ontology=_layer_ontology_text(),
                steps_json=json.dumps(payload, ensure_ascii=False, indent=2),
            ),
        )
    except Exception:
        return understanding
    out = dict(understanding)
    new_steps = [dict(s) for s in steps]
    for item in data.get("steps") or []:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("index"))
        except (TypeError, ValueError):
            continue
        if idx < 0 or idx >= len(new_steps):
            continue
        if str(item.get("layer") or "").strip().upper() in LAYERS:
            new_steps[idx]["layer"] = str(item["layer"]).strip().upper()
        if str(item.get("expected_class") or "").strip():
            new_steps[idx]["expected_class"] = str(item["expected_class"]).strip()
    out["semantic_steps"] = new_steps
    return out


def _llm_fill_missing_answers(
    understanding: dict[str, Any],
    *,
    fused_steps: list[Any] | None,
    questions: list[dict[str, Any]] | None,
    llm_config: LLMConfig | None,
) -> dict[str, Any]:
    """Extract every requested answer from the fused report, separately from process steps."""
    if llm_config is None or not questions:
        return understanding
    required: list[int] = []
    specs: dict[int, dict[str, str]] = {}
    for q in questions:
        if isinstance(q, dict):
            idx = int(q.get("index") or 0)
            if idx:
                required.append(idx)
                specs[idx] = {
                    "text": str(q.get("text") or ""),
                    "answer_type": str(q.get("answer_type") or ""),
                }
    if not required:
        return understanding

    from .question_spec_utils import build_answer_type_rules

    narrative_parts: list[str] = []
    for s in fused_steps or []:
        sid = str(s.get("span_id") if isinstance(s, dict) else getattr(s, "span_id", ""))
        text = str(s.get("fused_narrative") if isinstance(s, dict) else getattr(s, "fused_narrative", "")).strip()
        if text:
            narrative_parts.append(f"--- [{sid}] ---\n{text}")
    q_block = "\n".join(
        f"Q{q['index']}: {q.get('text', '')}"
        for q in questions
        if isinstance(q, dict) and int(q.get("index") or 0) in required
    )
    try:
        data = _llm_json_call(
            llm_config,
            _ANSWER_SYSTEM,
            _ANSWER_USER.format(
                questions=q_block,
                answer_type_rules=build_answer_type_rules(specs),
                report_narrative="\n\n".join(narrative_parts)[:24000],
            ),
            max_tokens=4096,
        )
    except Exception:
        return understanding
    out = dict(understanding)
    qas: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item in data.get("question_answers") or []:
        if not isinstance(item, dict):
            continue
        try:
            qi = int(item.get("question") or 0)
        except (TypeError, ValueError):
            continue
        if qi not in required or qi in seen:
            continue
        parsed: dict[str, Any] = {"question": qi}
        for key in ("span_id", "canonical_key", "name", "answer"):
            val = str(item.get(key) or "").strip()
            if val:
                parsed[key] = val[:160]
        if not parsed.get("answer") and parsed.get("name"):
            parsed["answer"] = parsed["name"]
        if not parsed.get("answer"):
            continue
        qas.append(parsed)
        seen.add(qi)
    out["question_answers"] = qas
    return out


def _question_keys_for_semantic_step(
    sem: dict[str, Any],
    *,
    understanding: dict[str, Any],
    all_sem: list[dict[str, Any]],
    idx: int,
) -> list[str]:
    """Collect question_keys from explicit LLM labels/tags only (no heuristic inference)."""
    del all_sem, idx
    keys: list[str] = []

    def _add(q: Any) -> None:
        s = str(q).strip()
        if not s:
            return
        if s.isdigit():
            qi = int(s)
        elif s.upper().startswith("Q") and s[1:].isdigit():
            qi = int(s[1:])
        else:
            return
        if qi < 1:
            return
        k = f"Q{qi}"
        if k not in keys:
            keys.append(k)

    for q in sem.get("question_keys") or []:
        _add(q)

    for ob in sem.get("obtains") or []:
        if isinstance(ob, dict):
            for q in ob.get("answer_for_questions") or []:
                _add(q)

    sid = str(sem.get("span_id") or "")
    for qa in understanding.get("question_answers") or []:
        if not isinstance(qa, dict):
            continue
        if sid and str(qa.get("span_id") or "") == sid:
            _add(qa.get("question"))

    for inf in understanding.get("inferences") or []:
        if not isinstance(inf, dict):
            continue
        if sid and str(inf.get("span_id") or "") == sid:
            for q in inf.get("related_questions") or []:
                _add(q)

    return keys


def _field_values_from_io(
    uses: list[dict[str, Any]],
    produces: list[dict[str, Any]],
) -> dict[str, str]:
    fv: dict[str, str] = {}
    for e in list(uses) + list(produces):
        if not isinstance(e, dict):
            continue
        props = e.get("properties") or {}
        if not isinstance(props, dict):
            continue
        for key in ("email", "hash", "filename", "value", "filter"):
            val = props.get(key)
            if val and key not in fv:
                fv[key] = str(val)
        ck = str(props.get("canonical_key") or "")
        if ck.startswith("email:") and "email" not in fv:
            fv["email"] = ck.split(":", 1)[1]
        if ck.startswith("md5:") and "hash" not in fv:
            fv["hash"] = ck.split(":", 1)[1]
        if ck.startswith("file:") and "filename" not in fv:
            fv["filename"] = ck.split(":", 1)[1]
    return fv


def semantic_to_scoring_global_chain(
    understanding: dict[str, Any],
    process_chain: list[dict[str, Any]],
    *,
    question_count: int,
) -> dict[str, Any]:
    """uses/produces 物化链 → lab-process-chain/2-global。"""
    sem_steps = [
        s for s in (understanding.get("semantic_steps") or []) if isinstance(s, dict)
    ]
    by_span = {str(s.get("span_id") or ""): (i, s) for i, s in enumerate(sem_steps)}
    by_order = {int(s.get("order") or 0): (i, s) for i, s in enumerate(sem_steps)}

    steps_out: list[dict[str, Any]] = []
    for i, pc in enumerate(process_chain):
        if not isinstance(pc, dict):
            continue
        action = str(pc.get("action") or "").strip()
        if not action:
            continue
        uses = [u for u in (pc.get("uses") or []) if isinstance(u, dict)]
        produces = [p for p in (pc.get("produces") or []) if isinstance(p, dict)]
        screenshots = [
            s for s in (pc.get("screenshot_evidence") or []) if isinstance(s, dict)
        ]

        sid = str(pc.get("span_id") or "")
        if sid in by_span:
            sem_i, sem = by_span[sid]
        else:
            order = int(pc.get("order") or 0)
            sem_i, sem = by_order.get(order, (i, {}))

        layer = str(sem.get("layer") or pc.get("layer") or "").strip().upper() if isinstance(sem, dict) else ""
        expected_class = (
            str(sem.get("expected_class") or pc.get("expected_class") or "").strip()
            if isinstance(sem, dict)
            else ""
        )
        qkeys = _question_keys_for_semantic_step(
            sem if isinstance(sem, dict) else {},
            understanding=understanding,
            all_sem=sem_steps,
            idx=sem_i if isinstance(sem_i, int) else i,
        )

        use_labs = "、".join(_entity_labels(uses)) or "（无）"
        # 「得到」含 obtains 产物 + 配图（图N+内容），便于挂题与前端展示
        got_labs = "、".join(_entity_labels(produces) + _entity_labels(screenshots)) or "（无）"
        desc = f"{action}；操作对象：{use_labs}；得到：{got_labs}"

        evidence: dict[str, Any] = {
            "description": desc,
            "uses": uses,
            "produces": produces,
        }
        if screenshots:
            evidence["screenshot_evidence"] = screenshots
            evidence["reference"] = "、".join(
                str((s.get("properties") or {}).get("figure") or s.get("label") or "")
                for s in screenshots
            ).strip("、")
        fv = _field_values_from_io(uses, produces)
        if fv:
            evidence["field_values"] = fv

        steps_out.append(
            {
                "step": len(steps_out) + 1,
                "layer": layer,
                "action": action,
                "expected_class": expected_class,
                "evidence": evidence,
                "question_keys": qkeys,
                "span_id": sid,
                "semantic_order": int(pc.get("order") or len(steps_out) + 1),
            }
        )

    # 答案：优先 question_answers 列表
    qa_map: dict[str, str] = {}
    for qa in understanding.get("question_answers") or []:
        if not isinstance(qa, dict):
            continue
        try:
            qi = int(qa.get("question") or 0)
        except (TypeError, ValueError):
            continue
        if not qi:
            continue
        ans = str(qa.get("answer") or qa.get("name") or "").strip()
        if ans:
            qa_map[f"Q{qi}"] = ans
    # 补充 obtains 上的答案标注
    for sem in sem_steps:
        for ob in sem.get("obtains") or []:
            if not isinstance(ob, dict):
                continue
            name = str(ob.get("name") or "").strip()
            if not name:
                continue
            for q in ob.get("answer_for_questions") or []:
                try:
                    qi = int(q)
                except (TypeError, ValueError):
                    continue
                qa_map.setdefault(f"Q{qi}", name)

    return {
        "schema": "lab-process-chain/2-global",
        "global_question_count": question_count,
        "steps": steps_out,
        "question_answers": qa_map,
        "process_chain_source": "semantic_uses_produces",
    }


def format_ri_process_description(steps: list[dict[str, Any]]) -> str:
    """把 R_i / 全局步格式化为可读过程描述（含操作对象/产物）。"""
    lines: list[str] = []
    for st in steps:
        if not isinstance(st, dict):
            continue
        layer = st.get("layer") or "?"
        action = st.get("action") or ""
        ev = st.get("evidence") if isinstance(st.get("evidence"), dict) else {}
        desc = str((ev or {}).get("description") or action)
        lines.append(f"- [{layer}] {desc}")
    return "\n".join(lines) if lines else ""


def describe_global_process_chain_from_semantic(
    *,
    fused: dict[str, Any],
    questions: list[dict[str, Any]],
    llm_config: LLMConfig,
    understand_system_override: str | None = None,
) -> dict[str, Any]:
    """Agent 2（论文编号）过程描述：语义 operates_on/obtains → uses/produces → 评分全局链。

    ``understand_system_override``：覆盖阶段-1 理解 system（BL-SA 统一 persona）；Ours 默认 None。
    """
    from .fused_step_extractor import extract_whole_report_with_llm
    from .evaluation_agents import normalize_global_chain_question_keys
    from .question_spec_utils import specs_from_rubric_questions
    from .process_chain import ProcessChain, ProcessChainStep, validate_chain

    fused_steps = fused_report_to_fused_steps(fused)
    if not fused_steps:
        return {
            "schema": "lab-process-chain/2-global",
            "steps": [],
            "question_answers": {},
            "_failure_reason": "no_fused_steps",
            "process_chain_source": "semantic_uses_produces",
        }

    specs = specs_from_rubric_questions(questions)
    search_paths: list[str | Path] = []
    src = fused.get("source_file")
    if src:
        search_paths.append(src)
    case_rubric = Path("output/ana案件/fact-rubric.json")
    if case_rubric.exists():
        search_paths.append(case_rubric)

    try:
        chain, inferences, _grouped, _flat, understanding = extract_whole_report_with_llm(
            fused_steps,
            llm_config,
            question_specs=specs or None,
            search_paths=search_paths or None,
            system_override=understand_system_override,
        )
    except Exception as exc:
        return {
            "schema": "lab-process-chain/2-global",
            "steps": [],
            "question_answers": {},
            "_failure_reason": f"exception: {type(exc).__name__}: {exc}",
            "process_chain_source": "semantic_uses_produces",
        }

    understanding = _llm_fill_missing_answers(
        understanding,
        fused_steps=fused_steps,
        questions=questions,
        llm_config=llm_config,
    )

    n = len(questions) or 8
    scoring = semantic_to_scoring_global_chain(
        understanding,
        chain,
        question_count=n,
    )
    scoring = normalize_global_chain_question_keys(scoring) or scoring

    # 走一次 schema 校验，生成 question_to_steps（首次归属）
    try:
        pc_obj = ProcessChain(
            schema_version="lab-process-chain/2-global",
            global_question_count=n,
            steps=[
                ProcessChainStep(
                    step=int(s.get("step") or i + 1),
                    layer=str(s.get("layer") or "L5"),
                    action=str(s.get("action") or ""),
                    expected_class=str(s.get("expected_class") or ""),
                    evidence=dict(s.get("evidence") or {})
                    if isinstance(s.get("evidence"), dict)
                    else {},
                    question_keys=list(s.get("question_keys") or []),
                )
                for i, s in enumerate(scoring.get("steps") or [])
                if isinstance(s, dict)
            ],
        )
        validate_chain(pc_obj)
        scoring["question_to_steps"] = dict(pc_obj.question_to_steps)
    except Exception as exc:
        scoring["_validate_warning"] = str(exc)

    scoring["process_understanding"] = understanding
    scoring["semantic_process_chain"] = chain
    scoring["semantic_inferences"] = inferences
    scoring["process_chain_source"] = "semantic_uses_produces"
    if not scoring.get("steps"):
        scoring["_failure_reason"] = "empty_semantic_chain"
    return scoring


__all__ = [
    "describe_global_process_chain_from_semantic",
    "format_ri_process_description",
    "fused_report_to_fused_steps",
    "semantic_to_scoring_global_chain",
]
