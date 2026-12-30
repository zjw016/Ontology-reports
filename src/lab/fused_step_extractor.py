"""LLM-only process extraction: one semantic-understanding call produces detailed atomic steps, question attribution and answers."""

from __future__ import annotations

import os
import re

import json
from pathlib import Path
from typing import Any

from ..agent.config import LLMConfig
from ..agent.llm_json import chat_extra_body, message_text
from .question_spec_utils import (
    build_questions_block,
    discover_question_specs,
    load_question_specs_from_path,
    question_indices,
)

_VALID_ROLES = frozenset({"action", "entity", "observation", "inference", "skip"})
_VALID_IO = frozenset({"uses", "produces", "screenshot", ""})


# ── Process extraction agent A_P: semantic understanding (one LLM call, no rule post-processing) ──

_UNDERSTAND_SYSTEM = """You are the process-extraction agent for network-traffic forensics laboratory reports. Read the fused report in time order and give the ordered atomic steps the student performed. Write each operation in Chinese, as a verb plus an object, with the object taken from the report content. Name the concrete object shown in the report. If one sentence contains several operations, write each operation as its own separate step. Include an operation only when the report text or a screenshot shows the student actually performed it. Read the whole report. Do not invent operations. Do not extract final answers.

Each step records four fields: operation, operates_on, obtains, causal_note. In obtains, write the concrete value this operation produced or read. When the report text or a screenshot shows a concrete value, copy that value into obtains. Do not replace the value with a generic label. Keep each step complete: if the operation opens or reads a message, file, or screenshot, copy every concrete value that step shows into obtains. Do not stop at a partial summary.

Output JSON only."""

_UNDERSTAND_USER = """Extract the student's operations from the slots below. Do not fill question answers.

## [SPAN_INDEX]
{span_index}

## [PROCESS_SECTION]
{report_narrative}

## Output JSON schema
{{
  "experiment_summary": "short summary",
  "semantic_steps": [
    {{
      "order": 1,
      "span_id": "t_1",
      "operation": "中文动词+报告中的具体对象",
      "operates_on": [
        {{"name": "具体对象", "kind": "...", "canonical_key": "...", "explicit": true, "detail": "对象的名称、标识和报告中可见的属性"}}
      ],
      "obtains": [
        {{"name": "得到的具体值", "kind": "...", "canonical_key": "...", "explicit": true, "detail": "报告或截图中的具体值"}}
      ],
      "causal_note": "follows step N"
    }}
  ],
  "inferences": []
}}
"""


def _step_field(step: Any, name: str, default: str = "") -> str:
    if isinstance(step, dict):
        val = step.get(name, default)
    else:
        val = getattr(step, name, default)
    return str(val or default)


def _report_narrative_block(steps: list[Any]) -> str:
    parts: list[str] = []
    for s in steps:
        sid = _step_field(s, "span_id")
        text = _step_field(s, "fused_narrative").strip()
        if text:
            parts.append(f"--- [{sid}] ---\n{text}")
    return "\n\n".join(parts)


def _span_index_block(steps: list[Any]) -> str:
    lines: list[str] = []
    for s in steps:
        sid = _step_field(s, "span_id")
        preview = _step_field(s, "text").strip().replace("\n", " ")[:80]
        figs = s.get("figures") if isinstance(s, dict) else getattr(s, "figures", None)
        if not figs:
            single = _step_field(s, "figure")
            figs = [{"figure": single}] if single else []
        fig_parts: list[str] = []
        for f in figs or []:
            if not isinstance(f, dict):
                continue
            fig = str(f.get("figure") or "").strip()
            if not fig:
                continue
            tr = f.get("transcript") if isinstance(f.get("transcript"), dict) else {}
            tr_sum = str(tr.get("visible_summary") or "").strip().replace("\n", " ")[:100]
            if tr_sum:
                fig_parts.append(f"{fig}(transcript:{tr_sum})")
            else:
                fig_parts.append(fig)
        fig_hint = f" → {', '.join(fig_parts)}" if fig_parts else ""
        lines.append(f"- {sid}{fig_hint}: {preview}")
    return "\n".join(lines)


_DEFAULT_GUIDE_SPEC_PATH = Path("output/lab/guide-spec.json")


def _build_guide_questions_block(specs: dict[int, dict[str, str]]) -> str:
    return build_questions_block(specs, prefix="Q{i}: ", include_type=True)


def resolve_question_specs(
    question_specs: dict[int, dict[str, str]] | None = None,
    guide_spec_path: str | Path | None = None,
    *,
    search_paths: list[str | Path] | None = None,
) -> dict[int, dict[str, str]]:
    if question_specs:
        return question_specs
    if guide_spec_path:
        specs = load_question_specs_from_path(guide_spec_path)
        if specs:
            return specs
    path = Path(guide_spec_path) if guide_spec_path else _DEFAULT_GUIDE_SPEC_PATH
    specs = load_question_specs_from_path(path)
    if specs:
        return specs
    discovered = discover_question_specs(*([path] + (search_paths or [])))
    if discovered:
        return discovered
    return {i: {"text": f"Question {i}", "answer_type": ""} for i in question_indices(None)}


def _extract_thinking_requested() -> bool:
    """Reasoning for process extraction only.

    The coverage judge and the answer extractor stay non-reasoning, because a
    reasoning run of the extraction is the only place that needs it. ``None`` passed
    to the LLM helpers resolves through this switch; an explicit True/False still
    wins.
    """
    return os.environ.get("LAB_LLM_THINKING_EXTRACT", "").strip().lower() in {
        "1",
        "on",
        "true",
        "yes",
    }


def _llm_chat(
    llm_config: LLMConfig,
    system: str,
    user: str,
    *,
    max_tokens: int = 16384,
    thinking: bool | None = None,
) -> str:
    """One chat call. ``thinking=None`` defers to the global LAB_LLM_THINKING switch.

    Process extraction normally forces reasoning off: a single large JSON body would
    otherwise be truncated by the reasoning tokens. ``thinking=None`` lets a caller
    experiment with reasoning on while keeping a generous budget.
    """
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
    use_thinking = _extract_thinking_requested() if thinking is None else bool(thinking)
    extra = chat_extra_body(llm_config, thinking=use_thinking)
    if extra:
        kwargs["extra_body"] = extra
    resp = client.chat.completions.create(**kwargs)
    return message_text(resp).strip()


def _call_understand_llm(
    llm_config: LLMConfig,
    steps: list[Any],
    *,
    question_specs: dict[int, dict[str, str]] | None = None,
    guide_spec_path: str | Path | None = None,
    search_paths: list[str | Path] | None = None,
    repair_hint: str = "",
    system_override: str | None = None,
    thinking: bool | None = None,
) -> str:
    del question_specs, guide_spec_path, search_paths
    user_msg = _UNDERSTAND_USER.format(
        report_narrative=_report_narrative_block(steps),
        span_index=_span_index_block(steps),
    )
    if repair_hint.strip():
        user_msg = user_msg + "\n\n" + repair_hint.strip()
    system = (system_override or "").strip() or _UNDERSTAND_SYSTEM
    return _llm_chat(llm_config, system, user_msg, thinking=thinking)


def _parse_question_indices(raw: Any) -> list[int]:
    rqs: list[int] = []
    if raw is None:
        return rqs
    items = raw if isinstance(raw, list) else [raw]
    for q in items:
        try:
            qi = int(q)
            if 1 <= qi <= 8:
                rqs.append(qi)
        except (TypeError, ValueError):
            pass
    return sorted(set(rqs))


def _parse_entity_ref(entry: Any) -> dict[str, Any] | None:
    if isinstance(entry, str):
        entry = {"name": entry}
    if not isinstance(entry, dict):
        return None
    name = str(entry.get("name") or entry.get("label") or "").strip()[:160]
    if not name:
        return None
    ck = str(entry.get("canonical_key") or "").strip()
    parsed = {
        "name": name,
        "kind": str(entry.get("kind") or entry.get("type") or "").strip(),
        "explicit": bool(entry.get("explicit", True)),
        "detail": str(entry.get("detail") or "").strip()[:600],
    }
    if ck:
        parsed["canonical_key"] = ck
    afq = _parse_question_indices(entry.get("answer_for_questions"))
    if afq:
        parsed["answer_for_questions"] = afq
    return parsed


def _parse_question_answer_entry(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    try:
        q = int(entry.get("question") or entry.get("q") or 0)
    except (TypeError, ValueError):
        return None
    if not (1 <= q <= 8):
        return None
    sid = str(entry.get("span_id") or "").strip()
    name = str(entry.get("name") or entry.get("answer") or "").strip()[:160]
    answer = str(entry.get("answer") or name).strip()[:160]
    ck = str(entry.get("canonical_key") or "").strip()
    if not sid and not ck and not name:
        return None
    parsed: dict[str, Any] = {"question": q}
    if sid:
        parsed["span_id"] = sid
    if ck:
        parsed["canonical_key"] = ck
    if name:
        parsed["name"] = name
    if answer:
        parsed["answer"] = answer
    return parsed


def normalize_process_understanding(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize the Stage 1 semantic-understanding output."""
    steps: list[dict[str, Any]] = []
    for i, entry in enumerate(raw.get("semantic_steps") or []):
        if not isinstance(entry, dict):
            continue
        operation = str(entry.get("operation") or "").strip()[:200]
        if not operation:
            continue
        operates_on: list[dict[str, Any]] = []
        for ref in entry.get("operates_on") or []:
            parsed = _parse_entity_ref(ref)
            if parsed:
                operates_on.append(parsed)
        obtains: list[dict[str, Any]] = []
        for ref in entry.get("obtains") or []:
            parsed = _parse_entity_ref(ref)
            if parsed:
                obtains.append(parsed)
        steps.append(
            {
                "order": int(entry.get("order") or (i + 1)),
                "span_id": str(entry.get("span_id") or "").strip(),
                "operation": operation,
                "operates_on": operates_on,
                "obtains": obtains,
                "causal_note": str(entry.get("causal_note") or "").strip()[:300],
                "layer": str(entry.get("layer") or "").strip().upper(),
                "expected_class": str(entry.get("expected_class") or "").strip(),
                "question_keys": [],
            }
        )
    steps.sort(key=lambda x: x["order"])

    inferences: list[dict[str, Any]] = []
    for inf in raw.get("inferences") or []:
        if not isinstance(inf, dict):
            continue
        stmt = str(inf.get("statement") or inf.get("label") or "").strip()[:160]
        if not stmt:
            continue
        rqs: list[int] = []
        for q in inf.get("related_questions") or []:
            try:
                qi = int(q)
                if 1 <= qi <= 8:
                    rqs.append(qi)
            except (TypeError, ValueError):
                pass
        inferences.append(
            {
                "span_id": str(inf.get("span_id") or "").strip(),
                "statement": stmt,
                "related_questions": sorted(set(rqs)),
            }
        )

    question_answers: list[dict[str, Any]] = []
    for qa in raw.get("question_answers") or []:
        parsed = _parse_question_answer_entry(qa)
        if parsed:
            question_answers.append(parsed)
    deduped_by_q: dict[int, dict[str, Any]] = {}
    order_q: list[int] = []
    for qa in question_answers:
        q = int(qa["question"])
        if q not in deduped_by_q:
            deduped_by_q[q] = qa
            order_q.append(q)
        elif not str(deduped_by_q[q].get("answer") or "").strip() and str(qa.get("answer") or "").strip():
            deduped_by_q[q] = qa
    deduped_qas = [deduped_by_q[q] for q in order_q]

    result = {
        "experiment_summary": str(raw.get("experiment_summary") or "").strip()[:500],
        "semantic_steps": steps,
        "inferences": inferences,
        "question_answers": deduped_qas,
    }
    return result


def _semantic_ref_to_graph_entity(ref: dict[str, Any], *, io: str) -> dict[str, Any]:
    """Semantic operates_on/obtains → process_chain entity entry."""
    name = str(ref.get("name") or "")[:160]
    kind = str(ref.get("kind") or "")
    key = str(ref.get("canonical_key") or "")
    detail = str(ref.get("detail") or "")
    props: dict[str, str] = {}
    if key:
        props["canonical_key"] = key
    if key.startswith("file:"):
        props["type"] = "file"
        props["filename"] = key[5:]
    elif key.startswith("email:"):
        props["type"] = "email"
        props["email"] = key[6:]
    elif key.startswith("md5:"):
        props["type"] = "hash"
        props["hash"] = key[4:]
    elif key.startswith("tool:"):
        props["type"] = "tool"
    elif key.startswith("filter:"):
        props["type"] = "filter"
        props["value"] = key[7:]
    if detail:
        props["detail"] = detail[:600]
    if ref.get("explicit") is False and io == "uses":
        props["inferred"] = "true"
    return {"label": name, "properties": props, "_io": io, "_kind": kind}


def materialize_process_chain_from_semantic(
    understanding: dict[str, Any],
    *,
    valid_span_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Structural serialization: semantic_steps → process_chain (1:1 with the LLM's output).
    - operates_on → uses (already includes LLM-provided carried-over objects)
    - obtains → produces
    No semantic matching, keyword lookup, regex extraction or second LLM call happens here.
    """
    chain: list[dict[str, Any]] = []
    sem_steps = [
        s for s in (understanding.get("semantic_steps") or []) if isinstance(s, dict)
    ]
    for i, step in enumerate(sem_steps):
        if not isinstance(step, dict):
            continue
        sid = str(step.get("span_id") or "").strip()
        if valid_span_ids and sid and sid not in valid_span_ids:
            continue
        operation = str(step.get("operation") or "").strip()[:200]
        if not operation:
            continue
        uses: list[dict[str, Any]] = []
        for ref in step.get("operates_on") or []:
            if not isinstance(ref, dict):
                continue
            ent = _semantic_ref_to_graph_entity(ref, io="uses")
            uses.append({"label": ent["label"], "properties": ent["properties"]})
        produces: list[dict[str, Any]] = []
        for ref in step.get("obtains") or []:
            if not isinstance(ref, dict):
                continue
            ent = _semantic_ref_to_graph_entity(ref, io="produces")
            produces.append({"label": ent["label"], "properties": ent["properties"]})
        qkeys = list(step.get("question_keys") or [])
        rqs: list[int] = []
        for qk in qkeys:
            qs = str(qk).strip().upper().lstrip("Q")
            if qs.isdigit():
                rqs.append(int(qs))
        chain.append(
            {
                "order": int(step.get("order") or (len(chain) + 1)),
                "span_id": sid,
                "action": operation,
                "uses": uses,
                "produces": produces,
                "related_questions": sorted(set(rqs)),
                "layer": str(step.get("layer") or "").strip().upper(),
                "expected_class": str(step.get("expected_class") or "").strip(),
                "question_keys": qkeys,
                "semantic_sync": True,
            }
        )
    chain.sort(key=lambda x: x["order"])
    return canonicalize_process_chain_entities(chain)


def materialize_inferences_from_semantic(
    understanding: dict[str, Any],
    *,
    valid_span_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    inferences: list[dict[str, Any]] = []
    for inf in understanding.get("inferences") or []:
        if not isinstance(inf, dict):
            continue
        sid = str(inf.get("span_id") or "").strip()
        if valid_span_ids and sid and sid not in valid_span_ids:
            continue
        label = str(inf.get("statement") or inf.get("label") or "").strip()[:160]
        if not label:
            continue
        rqs: list[int] = []
        for q in inf.get("related_questions") or []:
            try:
                qi = int(q)
                if 1 <= qi <= 8:
                    rqs.append(qi)
            except (TypeError, ValueError):
                pass
        inferences.append(
            {
                "span_id": sid,
                "role": "inference",
                "label": label,
                "properties": {},
                "io": "",
                "related_questions": sorted(set(rqs)),
                "extraction_source": "llm",
            }
        )
    return inferences


def _align_chain_with_semantic(
    chain: list[dict[str, Any]],
    understanding: dict[str, Any],
) -> list[dict[str, Any]]:
    """Overwrite process_chain with semantic steps to ensure consistency with semantic_steps."""
    return materialize_process_chain_from_semantic(understanding)


def _entry_canonical_key(ent: dict[str, Any]) -> str:
    """Read only the canonical_key supplied by the LLM (no regex/alias inference)."""
    props = ent.get("properties") if isinstance(ent.get("properties"), dict) else {}
    return str(props.get("canonical_key") or "").strip()


def canonicalize_process_chain_entities(chain: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Unify entries that share the LLM-provided canonical_key; never infer keys from text."""
    registry: dict[str, dict[str, Any]] = {}

    def _apply(ent: dict[str, Any]) -> dict[str, Any]:
        ent = dict(ent)
        props = dict(ent.get("properties") or {})
        key = _entry_canonical_key(ent)
        if not key:
            return ent
        canon = registry.get(key)
        if not canon:
            props["canonical_key"] = key
            canon = {"label": str(ent.get("label") or "")[:160], "properties": props}
            registry[key] = canon
        else:
            props = dict(canon["properties"])
            props.update({k: v for k, v in (ent.get("properties") or {}).items() if v})
            props["canonical_key"] = key
        ent["label"] = canon["label"] or ent.get("label") or ""
        ent["properties"] = props
        return ent

    for entry in chain:
        entry["uses"] = [_apply(u) for u in entry.get("uses") or []]
        entry["produces"] = [_apply(p) for p in entry.get("produces") or []]
    return chain


def _parse_entity_entry(
    entry: Any,
    *,
    span_id: str,
    io: str,
    default_rqs: list[int],
) -> dict[str, Any] | None:
    if isinstance(entry, str):
        entry = {"label": entry}
    if not isinstance(entry, dict):
        return None
    label = str(entry.get("label") or "").strip()[:160]
    if not label:
        return None
    props = entry.get("properties")
    if not isinstance(props, dict):
        props = {}
    props = {str(k): str(v) for k, v in props.items() if v is not None}
    rqs = list(default_rqs)
    for q in entry.get("related_questions") or []:
        try:
            qi = int(q)
            if 1 <= qi <= 8:
                rqs.append(qi)
        except (TypeError, ValueError):
            pass
    parsed = {
        "span_id": span_id,
        "role": "observation",
        "label": label,
        "properties": props,
        "io": io,
        "related_questions": sorted(set(rqs)),
        "extraction_source": "llm",
    }
    key = _entry_canonical_key(parsed)
    if key:
        parsed["properties"]["canonical_key"] = key
    return parsed


def _parse_screenshot_entry(
    entry: Any,
    *,
    span_id: str,
    default_rqs: list[int],
) -> dict[str, Any] | None:
    if isinstance(entry, str):
        entry = {"figure": "", "shows": entry}
    if not isinstance(entry, dict):
        return None
    figure = str(entry.get("figure") or entry.get("properties", {}).get("figure") or "").strip()
    shows = str(
        entry.get("shows")
        or entry.get("summary")
        or entry.get("properties", {}).get("summary")
        or entry.get("label")
        or ""
    ).strip()[:200]
    label = str(entry.get("label") or "").strip()
    if not label:
        label = f"{figure}: {shows}" if figure and shows else (figure or shows)
    label = label[:160]
    if not label:
        return None
    props = entry.get("properties") if isinstance(entry.get("properties"), dict) else {}
    props = {str(k): str(v) for k, v in props.items() if v is not None}
    props.setdefault("type", "screenshot")
    if figure:
        props["figure"] = figure
    if shows:
        props["summary"] = shows
    props["role"] = "screenshot_evidence"
    return _parse_entity_entry(
        {"label": label, "properties": props},
        span_id=span_id,
        io="screenshot",
        default_rqs=default_rqs,
    )


def _parse_item(entry: dict[str, Any], span_id: str) -> dict[str, Any] | None:
    role = str(entry.get("role") or "skip").strip().lower()
    if role == "entity":
        role = "observation"
    if role not in _VALID_ROLES or role == "skip":
        return None
    label = str(entry.get("label") or "").strip()[:160]
    if not label:
        return None
    io = str(entry.get("io") or "").strip().lower()
    if io not in _VALID_IO:
        io = ""
    props = entry.get("properties")
    if not isinstance(props, dict):
        props = {}
    props = {str(k): str(v) for k, v in props.items() if v is not None}
    rqs: list[int] = []
    for q in entry.get("related_questions") or []:
        try:
            qi = int(q)
            if 1 <= qi <= 8:
                rqs.append(qi)
        except (TypeError, ValueError):
            pass
    return {
        "span_id": span_id,
        "role": role,
        "label": label,
        "properties": props,
        "io": io,
        "related_questions": sorted(set(rqs)),
        "extraction_source": "llm",
    }


def _audit_process_chain(chain: list[dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    for entry in chain:
        order = entry.get("order")
        action = str(entry.get("action") or "")
        uses = entry.get("uses") or []
        produces = entry.get("produces") or []
        if not uses:
            issues.append(f"Step {order} has no uses: {action[:30]}")
        use_keys = {
            _entry_canonical_key(u)
            for u in uses
            if isinstance(u, dict) and _entry_canonical_key(u)
        }
        for p in produces:
            if not isinstance(p, dict):
                continue
            pk = _entry_canonical_key(p)
            if pk and pk in use_keys:
                issues.append(f"Step {order} same entity both uses and produces: {pk[:30]}")
        if len(produces) > 4:
            issues.append(f"Step {order} has too many produces({len(produces)}): {action[:30]}")
    return issues


def normalize_whole_report_extraction(
    raw: dict[str, Any],
    *,
    valid_span_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    chain: list[dict[str, Any]] = []
    for i, entry in enumerate(raw.get("process_chain") or []):
        if not isinstance(entry, dict):
            continue
        sid = str(entry.get("span_id") or "").strip()
        if valid_span_ids and sid and sid not in valid_span_ids:
            continue
        action = str(entry.get("action") or entry.get("label") or "").strip()[:160]
        if not action:
            continue
        rqs: list[int] = []
        for q in entry.get("related_questions") or []:
            try:
                qi = int(q)
                if 1 <= qi <= 8:
                    rqs.append(qi)
            except (TypeError, ValueError):
                pass
        uses: list[dict[str, Any]] = []
        for u in entry.get("uses") or []:
            parsed = _parse_entity_entry(u, span_id=sid, io="uses", default_rqs=rqs)
            if parsed:
                uses.append(parsed)
        produces: list[dict[str, Any]] = []
        for p in entry.get("produces") or []:
            parsed = _parse_entity_entry(p, span_id=sid, io="produces", default_rqs=rqs)
            if parsed:
                produces.append(parsed)
        screenshots: list[dict[str, Any]] = []
        for sh in entry.get("screenshot_evidence") or []:
            parsed = _parse_screenshot_entry(sh, span_id=sid, default_rqs=rqs)
            if parsed:
                screenshots.append(parsed)
        chain.append(
            {
                "order": int(entry.get("order") or (i + 1)),
                "span_id": sid,
                "action": action,
                "uses": uses,
                "produces": produces,
                "screenshot_evidence": screenshots,
                "related_questions": sorted(set(rqs)),
            }
        )
    chain.sort(key=lambda x: x["order"])
    chain = canonicalize_process_chain_entities(chain)

    inferences: list[dict[str, Any]] = []
    for inf in raw.get("inferences") or []:
        if not isinstance(inf, dict):
            continue
        sid = str(inf.get("span_id") or "").strip()
        label = str(inf.get("label") or inf.get("statement") or "").strip()[:160]
        if not label:
            continue
        rqs: list[int] = []
        for q in inf.get("related_questions") or []:
            try:
                qi = int(q)
                if 1 <= qi <= 8:
                    rqs.append(qi)
            except (TypeError, ValueError):
                pass
        inferences.append(
            {
                "span_id": sid,
                "role": "inference",
                "label": label,
                "properties": {},
                "io": "",
                "related_questions": sorted(set(rqs)),
                "extraction_source": "llm",
            }
        )
    return chain, inferences


def chain_to_span_labels(
    chain: list[dict[str, Any]],
    inferences: list[dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    flat: list[dict[str, Any]] = []

    for entry in chain:
        sid = entry["span_id"]
        action_item = {
            "span_id": sid,
            "role": "action",
            "label": entry["action"],
            "properties": {},
            "io": "",
            "related_questions": entry.get("related_questions") or [],
            "extraction_source": "llm",
            "chain_order": entry.get("order"),
        }
        grouped.setdefault(sid, []).append(action_item)
        flat.append(action_item)

        def _annotate_ent(raw: Any, *, io: str) -> dict[str, Any]:
            ent = dict(raw) if isinstance(raw, dict) else {"label": str(raw)}
            ent.setdefault("span_id", sid)
            ent.setdefault("role", "observation")
            ent.setdefault("io", io)
            ent.setdefault("related_questions", entry.get("related_questions") or [])
            ent.setdefault("extraction_source", "llm")
            ent["chain_order"] = entry.get("order")
            return ent

        for ent in entry.get("uses") or []:
            ann = _annotate_ent(ent, io="uses")
            grouped.setdefault(sid, []).append(ann)
            flat.append(ann)
        for ent in entry.get("produces") or []:
            ann = _annotate_ent(ent, io="produces")
            grouped.setdefault(sid, []).append(ann)
            flat.append(ann)
        for ent in entry.get("screenshot_evidence") or []:
            ann = _annotate_ent(ent, io="screenshot")
            grouped.setdefault(sid, []).append(ann)
            flat.append(ann)

    for inf in inferences:
        grouped.setdefault(inf["span_id"], []).append(inf)
        flat.append(inf)

    return grouped, flat


def normalize_fused_extraction(raw: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    if raw.get("process_chain"):
        chain, inferences = normalize_whole_report_extraction(raw)
        return chain_to_span_labels(chain, inferences)
    grouped: dict[str, list[dict[str, Any]]] = {}
    flat: list[dict[str, Any]] = []
    for step in raw.get("steps") or []:
        sid = str(step.get("span_id") or "").strip()
        if not sid:
            continue
        for entry in step.get("items") or []:
            if not isinstance(entry, dict):
                continue
            parsed = _parse_item(entry, sid)
            if not parsed:
                continue
            grouped.setdefault(sid, []).append(parsed)
            flat.append(parsed)
    return grouped, flat


def extract_whole_report_with_llm(
    fused_steps: list[Any],
    llm_config: LLMConfig,
    *,
    question_specs: dict[int, dict[str, str]] | None = None,
    guide_spec_path: str | Path | None = None,
    search_paths: list[str | Path] | None = None,
    max_parse_retries: int = 3,
    system_override: str | None = None,
    thinking: bool | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, list[dict[str, Any]]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """LLM-only process extraction → structural serialization. Returns chain, inferences, grouped, flat, understanding.

    One LLM call produces semantic_steps (with detailed operates_on/obtains and causal_note) and inferences.
    Final question answers are not extracted here; a separate result call fills question_answers.
    Code only serializes those fields and never matches keywords/regexes.
    If JSON parsing fails, retry up to ``max_parse_retries`` times.

    ``system_override``: overrides the A_P understanding system (used for the BL-SA unified persona); defaults to the dedicated A_P prompt.
    """
    import logging

    from ..agent.llm_json import parse_process_understanding_json

    logger = logging.getLogger(__name__)

    if not fused_steps:
        return [], [], {}, [], {}
    valid_sids = {_step_field(s, "span_id") for s in fused_steps if _step_field(s, "span_id")}

    understanding: dict[str, Any] = {}
    last_err: BaseException | None = None
    max_attempts = max(1, int(max_parse_retries))
    for attempt in range(1, max_attempts + 1):
        repair = ""
        if attempt > 1 and not understanding:
            repair = (
                "[Retry / JSON repair] The previous response could not be parsed"
                + (f" ({type(last_err).__name__}: {str(last_err)[:160]})" if last_err else "")
                + ". Please output **only** one complete valid JSON object: "
                "it must contain a non-empty `semantic_steps` array; no Markdown code fences, no explanatory text before or after the JSON, "
                "and do not output a second JSON. Properly escape quotes inside strings."
            )
        raw = _call_understand_llm(
            llm_config,
            fused_steps,
            question_specs=question_specs,
            guide_spec_path=guide_spec_path,
            search_paths=search_paths,
            repair_hint=repair,
            system_override=system_override,
            thinking=thinking,
        )
        try:
            understand_raw = parse_process_understanding_json(raw)
            candidate = normalize_process_understanding(understand_raw)
            steps = candidate.get("semantic_steps") or []
            if not (isinstance(steps, list) and steps):
                last_err = ValueError("semantic_steps empty after normalize")
                logger.warning(
                    "semantic understand attempt %s/%s: empty semantic_steps",
                    attempt,
                    max_attempts,
                )
                understanding = {}
                continue
            understanding = candidate
            break
        except Exception as exc:
            last_err = exc
            logger.warning(
                "semantic understand attempt %s/%s parse failed: %s",
                attempt,
                max_attempts,
                exc,
            )
            if not understanding:
                understanding = {}
    else:
        if not (understanding.get("semantic_steps") or []):
            if last_err:
                raise last_err
            raise json.JSONDecodeError(
                "semantic understand failed after retries",
                "",
                0,
            )

    # The process chain is generated deterministically from semantic steps to avoid Stage-2 LLM graphification and semantic drift
    chain = materialize_process_chain_from_semantic(understanding)
    inferences = materialize_inferences_from_semantic(understanding)

    audit = _audit_process_chain(chain)
    if audit:
        for entry in chain:
            entry["_audit"] = [a for a in audit if f"Step {entry.get('order')}" in a]

    grouped, flat = chain_to_span_labels(chain, inferences)
    return chain, inferences, grouped, flat, understanding


def extract_fused_steps_with_llm(
    fused_steps: list[Any],
    llm_config: LLMConfig,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    _, _, grouped, flat, _ = extract_whole_report_with_llm(fused_steps, llm_config)
    return grouped, flat
