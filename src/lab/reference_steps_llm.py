"""根据题干 + ToG 证据链，调用大模型生成参考实验步骤（reference_procedure）。

整条证据链只生成一句面向学生的最小可行参考过程，不按边拆分。
"""

from __future__ import annotations

from typing import Any

from ..agent.config import LLMConfig
from ..agent.llm_json import (
    chat_extra_body,
    message_text,
    parse_llm_json,
    thinking_requested as thinking_enabled,
)
from .evidence_flow_coverage import iter_evidence_edges
from .evidence_flow_llm_align import build_required_checklist
from .forensics_context import FORENSICS_SCENE, chat_completions_create, prepend_forensics_user_context

_SYSTEM = (
    FORENSICS_SCENE
    + """You write one reference investigative procedure for a network-traffic forensics exercise.
Given a question stem and one mined evidence chain (hops in order), write ONE
student-facing reference procedure: the minimal viable sequence of operations a student
can actually perform with the tools to reach the result the question asks for.

Output only one JSON object with the fields required_op (a short operator name) and reference_procedure (one student-facing sentence describing the minimal operations performed and the key result obtained).
Only state the key result that the question asks for (for example a count, a host, a title or a credential); never write attribute values that the question does not ask for (such as MD5 hashes, specific ports, IP addresses, URLs, filenames or other intermediate attributes).
Write all steps in student-facing, tool-observable language and do not use knowledge-graph terminology; do not copy the reference answer value into the procedure.
"""
)


def _chat_json(llm: LLMConfig, system: str, user: str) -> dict[str, Any]:
    """One chain → exactly one LLM call (no retries; failures keep structural skeleton)."""
    client = llm.create_client()
    kwargs: dict[str, Any] = {
        "model": llm.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prepend_forensics_user_context(user)},
        ],
        "temperature": 0.0,
        "max_tokens": 2048,
    }
    extra = chat_extra_body(llm)
    if extra:
        kwargs["extra_body"] = extra
    if thinking_enabled():
        kwargs["max_tokens"] = max(2048, int(kwargs["max_tokens"]) * 4)
    resp = chat_completions_create(client, **kwargs)
    raw = message_text(resp).strip()
    data = parse_llm_json(raw)
    steps = _coerce_steps(data)
    if steps:
        return {"steps": steps}
    raise ValueError(f"bad shape: {raw[:180]!r}")


def _coerce_steps(data: Any) -> list[dict[str, Any]]:
    """Accept {"steps":[...]} or another single-object wrapper / edge_id-keyed mapping."""
    import json as _json

    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        if isinstance(data.get("steps"), list):
            items = data["steps"]
        else:
            items = []
            for v in data.values():
                if isinstance(v, list) and v and isinstance(v[0], dict) and "edge_id" in v[0]:
                    items = v
                    break
            if not items and all(isinstance(v, dict) for v in data.values()) and data:
                mapped = []
                for k, v in data.items():
                    row = dict(v)
                    row.setdefault("edge_id", k)
                    mapped.append(row)
                items = mapped
    else:
        items = []
    out = [s for s in items if isinstance(s, dict) and s.get("edge_id")]
    if out:
        return out
    return []


def _slim_hops(hops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, h in enumerate(hops):
        if not isinstance(h, dict):
            continue
        attrs = []
        for a in (h.get("attrs") or [])[:6]:
            if not isinstance(a, dict):
                continue
            attrs.append(
                {
                    "field": str(a.get("field") or "")[:40],
                    "value": str(a.get("value") or "")[:80],
                }
            )
        row = {
            "hop": i,
            "layer": h.get("layer"),
            "entity_type": h.get("entity_type"),
            "attrs": attrs,
        }
        if h.get("is_attribute") or h.get("attribute_field"):
            row["is_attribute"] = True
            row["attribute_field"] = str(h.get("attribute_field") or "")
        out.append(row)
    return out


def _slim_edges(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, e in enumerate(edges):
        if not isinstance(e, dict):
            continue
        out.append(
            {
                "edge_id": f"e{i}",
                "src_index": e.get("src_index"),
                "dst_index": e.get("dst_index"),
                "relation": e.get("relation"),
                "how": str(e.get("how") or "")[:120],
            }
        )
    return out


def llm_reference_steps(
    llm: LLMConfig,
    *,
    hops: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """LLM writes the step text for every edge (no rule-based step dictionary)."""
    import json

    skeleton = build_required_checklist(hops, edges, meta)
    if not skeleton:
        return []
    edges_view = _slim_edges(edges)
    for row, sk in zip(edges_view, skeleton):
        row["relation_how"] = str(sk.get("relation") or "")
        if sk.get("dst_is_attribute"):
            row["dst_is_attribute"] = True
            row["attribute_field"] = str(sk.get("attribute_field") or "")
    user = (
        "请为下列证据链生成参考实验步骤（与 edges 一一对应）。\n\n"
        f"## 本题\n{json.dumps({k: meta.get(k) for k in ('question_text','answer_field','flow_id') if meta.get(k)}, ensure_ascii=False)}\n\n"
        f"## hops\n{json.dumps(_slim_hops(hops), ensure_ascii=False)}\n\n"
        f"## edges (edge_id / src_index / dst_index / relation; write one step per edge in this order)\n"
        f"{json.dumps(edges_view, ensure_ascii=False)}\n"
    )
    try:
        data = _chat_json(llm, _SYSTEM, user)
        steps = data.get("steps") if isinstance(data, dict) else None
        if not isinstance(steps, list) or not steps:
            raise ValueError("empty steps")
        by_id = {
            str(s.get("edge_id") or "").strip(): s
            for s in steps
            if isinstance(s, dict) and s.get("edge_id")
        }
        # LLM 条数不对则整表回退结构骨架，避免残留超长旧清单被部分合并
        if len(by_id) != len(skeleton):
            print(
                f"  [ref-steps] LLM steps={len(by_id)} != edges={len(skeleton)} → structural skeleton",
                flush=True,
            )
            for it in skeleton:
                it["generated_by"] = "llm_count_mismatch"
            return skeleton
        gold = str(meta.get("answer") or "").strip()
        merged: list[dict[str, Any]] = []
        for it in skeleton:
            eid = str(it.get("edge_id") or "")
            row = dict(it)
            alt = by_id.get(eid)
            if alt:
                how = str(alt.get("how_student_gets_result") or "").strip()
                op = str(alt.get("required_op") or "").strip()
                if gold and len(gold) >= 8 and gold.lower() in how.lower():
                    import re as _re

                    how = _re.sub(_re.escape(gold), "the asked value", how, flags=_re.I)
                if how:
                    row["how_student_gets_result"] = how[:400]
                if op:
                    row["required_op"] = op[:160]
            row["generated_by"] = llm.model
            merged.append(row)
        return merged
    except Exception as exc:
        print(f"  [ref-steps] LLM FAIL → structural skeleton: {exc}", flush=True)
        for it in skeleton:
            it["generated_by"] = "llm_failed_structural"
        return skeleton



def _strip_gold_answer(text: str, gold: str) -> str:
    if gold and len(gold) >= 8 and gold.lower() in (text or "").lower():
        import re as _re

        return _re.sub(_re.escape(gold), "题目要求的关键结果", text, flags=_re.I)
    return text


def llm_reference_procedure(
    llm: LLMConfig,
    *,
    hops: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    meta: dict[str, Any],
) -> str:
    """One student-facing minimal procedure for the whole evidence chain (one LLM call)."""
    import json

    edges_view = _slim_edges(edges)
    user = (
        "请为下列证据链生成一条参考实验步骤（整条证据链只写一句最小可行过程，不按边拆分）。\n\n"
        f"## 本题\n{json.dumps({k: meta.get(k) for k in ('question_text','answer_field','flow_id') if meta.get(k)}, ensure_ascii=False)}\n\n"
        f"## hops\n{json.dumps(_slim_hops(hops), ensure_ascii=False)}\n\n"
        f"## edges (evidence chain structure only; do not write one step per edge)\n"
        f"{json.dumps(edges_view, ensure_ascii=False)}\n"
    )
    client = llm.create_client()
    kwargs: dict[str, Any] = {
        "model": llm.model,
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": prepend_forensics_user_context(user)},
        ],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    extra = chat_extra_body(llm)
    if extra:
        kwargs["extra_body"] = extra
    if thinking_enabled():
        # Reasoning tokens share the completion budget; too small a cap leaves
        # content empty and the JSON parse then fails on an empty string.
        kwargs["max_tokens"] = 2048
    resp = chat_completions_create(client, **kwargs)
    raw = message_text(resp).strip()
    data = parse_llm_json(raw)
    if not isinstance(data, dict):
        raise ValueError(f"bad shape: {raw[:180]!r}")
    proc = str(data.get("reference_procedure") or data.get("procedure") or "").strip()
    if not proc:
        proc = raw.strip().strip('"')
    if not proc:
        raise ValueError("empty reference_procedure")
    proc = _strip_gold_answer(proc, str(meta.get("answer") or "").strip())
    return proc[:600]

def _slim_reference_step(step: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "edge_id",
        "src_hop",
        "dst_hop",
        "relation",
        "required_op",
        "how_student_gets_result",
    )
    return {k: step[k] for k in keep if k in step and step[k] not in (None, "")}


def attach_reference_steps_to_answer_attr(
    flow: dict[str, Any],
    checklist: list[dict[str, Any]] | None = None,
) -> None:
    """Attach the reference experiment steps as an extra layer on the answer attribute.

    Finds the attribute entry matching ``flow['answer_field']`` (preferring the
    deepest/anchor hop; falls back to the last attribute of the last hop) and
    writes ``reference_steps`` on it. The list mirrors ``flow['reference_steps']``
    in slim form (edge_id/relation/required_op/how_student_gets_result).
    """
    steps = checklist if checklist is not None else flow.get("reference_steps")
    steps = [_slim_reference_step(s) for s in (steps or []) if isinstance(s, dict)]
    if not steps:
        return
    hops = flow.get("hops") or []
    af = str(flow.get("answer_field") or "")
    target: dict[str, Any] | None = None
    if af:
        for hop in reversed(hops):
            if not isinstance(hop, dict):
                continue
            for a in hop.get("attrs") or []:
                if isinstance(a, dict) and str(a.get("field") or "") == af:
                    target = a
                    break
            if target is not None:
                break
    if target is None:
        for hop in reversed(hops):
            if not isinstance(hop, dict):
                continue
            attrs = [a for a in (hop.get("attrs") or []) if isinstance(a, dict)]
            if attrs:
                target = attrs[-1]
                break
    if target is None:
        return
    target["reference_steps"] = steps



def attach_reference_procedure_to_answer_attr(flow: dict[str, Any], procedure: str) -> None:
    """Attach the flow-level reference procedure to the matching answer attribute."""
    text = str(procedure or "").strip()
    if not text:
        return
    hops = flow.get("hops") or []
    af = str(flow.get("answer_field") or "")
    target: dict[str, Any] | None = None
    if af:
        for hop in reversed(hops):
            if not isinstance(hop, dict):
                continue
            for a in hop.get("attrs") or []:
                if isinstance(a, dict) and str(a.get("field") or "") == af:
                    target = a
                    break
            if target is not None:
                break
    if target is None:
        for hop in reversed(hops):
            if not isinstance(hop, dict):
                continue
            attrs = [a for a in (hop.get("attrs") or []) if isinstance(a, dict)]
            if attrs:
                target = attrs[-1]
                break
    if target is None:
        return
    target["reference_procedure"] = text
    target.pop("reference_steps", None)

def _chain_signature(
    hops: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    meta_full: dict[str, Any],
) -> str:
    """Stable signature of one evidence chain (used to avoid duplicate LLM calls)."""
    import json

    payload = {
        "question_text": str(meta_full.get("question_text") or ""),
        "answer_field": str(meta_full.get("answer_field") or ""),
        "answer": str(meta_full.get("answer") or ""),
        "hops": [
            {
                "layer": h.get("layer"),
                "entity_type": h.get("entity_type"),
                "entity_id": h.get("entity_id"),
            }
            for h in hops
            if isinstance(h, dict)
        ],
        "edges": _slim_edges(edges),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _valid_existing_steps(
    flow: dict[str, Any],
    edges: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Return an existing checklist only when it still matches the current edge list."""
    old = flow.get("reference_steps")
    if not isinstance(old, list) or not old or len(old) != len(edges):
        return None
    want = [f"e{i}" for i in range(len(edges))]
    got = [
        str(s.get("edge_id") or "") for s in old if isinstance(s, dict)
    ]
    if got != want:
        return None
    if not all(
        isinstance(s, dict)
        and (str(s.get("required_op") or "").strip() or str(s.get("how_student_gets_result") or "").strip())
        for s in old
    ):
        return None
    return [dict(s) for s in old]


def attach_reference_steps_to_flows(
    row: dict[str, Any],
    *,
    llm_config: LLMConfig,
    rule_only: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """就地为 row['flows'] 写入一条 flow 级 reference_procedure；返回 row。

    One evidence chain = one student-facing minimal procedure (at most one LLM call):
    - an existing ``reference_procedure`` is reused (unless ``force``);
    - identical chains within this row share the same cached result;
    - legacy per-edge ``reference_steps`` are dropped so the judge only sees the
      chain-level procedure.
    """
    qtext = str(row.get("question_text") or "")
    af = str(row.get("answer_field") or "")
    flows = row.get("flows") or []
    n_flows_with = 0
    n_llm_calls = 0
    chain_cache: dict[str, str] = {}
    for f in flows:
        if not isinstance(f, dict):
            continue
        hops = [h for h in (f.get("hops") or []) if isinstance(h, dict)]
        edges = list(iter_evidence_edges(f))
        if not edges:
            continue
        meta = {
            "flow_id": str(f.get("flow_id") or ""),
            "answer": "",
            "answer_field": str(f.get("answer_field") or af),
            "question_text": qtext,
            "chain": str(f.get("chain") or ""),
        }
        meta_full = {
            **meta,
            "answer": str(f.get("answer") or row.get("predicted_answer") or "")[:80],
        }

        old_proc = f.get("reference_procedure")
        if isinstance(f.get("reference_steps"), list):
            f.pop("reference_steps", None)

        if not rule_only and not force and isinstance(old_proc, str) and old_proc.strip():
            attach_reference_procedure_to_answer_attr(f, old_proc)
            n_flows_with += 1
            continue

        sig = _chain_signature(hops, edges, meta_full)
        if sig in chain_cache:
            proc = chain_cache[sig]
            print(
                f"  [ref-steps] reuse same-chain procedure for {meta['flow_id']} (0 LLM call)",
                flush=True,
            )
        elif rule_only:
            rels = [str(e.get("relation") or "") for e in edges]
            proc = "按证据链依次操作：" + " → ".join(x for x in rels if x)
        else:
            print(
                f"  [ref-steps] generate procedure for {meta['flow_id']} "
                f"(edges={len(edges)}, 1 LLM call) …",
                flush=True,
            )
            n_llm_calls += 1
            proc = llm_reference_procedure(
                llm_config, hops=hops, edges=edges, meta=meta_full
            )
        chain_cache.setdefault(sig, proc)
        f["reference_procedure"] = proc
        attach_reference_procedure_to_answer_attr(f, proc)
        n_flows_with += 1
        print(f"  [ref-steps] {meta['flow_id']}: {proc[:120]}", flush=True)

    row["reference_procedure_n_flows"] = n_flows_with
    row["reference_procedure_llm_calls"] = n_llm_calls
    row["reference_procedure_generated"] = True
    # legacy summary keys
    row["reference_steps_n_flows"] = n_flows_with
    row["reference_steps_n_items"] = n_flows_with
    row["reference_steps_llm_calls"] = n_llm_calls
    row["reference_steps_generated"] = True
    return row
