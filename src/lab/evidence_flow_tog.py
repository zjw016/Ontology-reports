"""Think-on-Graph evidence-chain mining — clean, entity-centric implementation.

Core idea (one candidate entity = one graph node):

  1. Init: the LLM receives the question, the reference answer (disambiguation
     only; the final answer must be literally grounded in graph facts) and the
     live knowledge-graph schema (labels, layers, relation patterns, property
     keys). It picks exploration seed labels (optional keyword) + answer_type.
  2. Candidates: Neo4j enumerates entity NODES for those seed labels. A node is
     never expanded into several "field candidates": e.g. if the graph has 2
     SMTPMailDataEvent nodes, there are exactly 2 candidates for that label.
  3. Entity judgement: for each candidate entity the graph is queried for the
     entity's full properties + direct relation context (neighbours) + shared-
     identifier (L5) context. That evidence is given to the LLM alone, which
     decides whether THIS entity can actually answer the question stem (every
     qualifier/role must be supported by concrete facts, not mere string
     presence). The answer value must be a literal substring/property of the
     entity's own graph properties. Encoded text (Base64/percent-encoding/hex)
     is never accepted as a plaintext answer — the LLM must follow a relation
     to a node that literally carries the decoded plaintext instead.
     If the entity cannot answer, the LLM may continue to one neighbour
     (max_depth hops) or reject it.
  4. Backtrack: every accepted anchor entity is traced to its capture root
     (L1 NetworkPacket ... anchor) through adjacent-layer edges; duplicate
     same-root branches are collapsed to the most relevant one.
  5. Pack: qualified chains are grouped into the feasible set Π={R} and emitted
     in the standard flow structure expected by the span/full grading code.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..agent.config import LLMConfig
from ..agent.llm_json import chat_extra_body, message_text, parse_llm_json
from .evidence_flow import (
    EvidenceFlow,
    FlowAttr,
    FlowHop,
    FlowNextLink,
    _match_answer,
    infer_answer_type,
    is_encoding_variant,
)
from .forensics_context import (
    FORENSICS_SCENE,
    chat_completions_create,
    prepend_forensics_user_context,
)
from .neo4j_kb import LAYER_OF, Neo4jKB, GraphNode

# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _prop_str(value: Any) -> str:
    """Normalise a node property value to a clean string."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        items = [str(_prop_str(x)) for x in value]
        items = [x for x in items if x]
        if not items:
            return ""
        if len(items) == 1:
            return items[0]
        return json.dumps(items, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _clip_long(text: str, cap: int = 4000) -> str:
    """Keep head + tail of a long text property so relevant payload parts stay visible."""
    if len(text) <= cap:
        return text
    head = int(cap * 0.8)
    tail = cap - head
    return text[:head] + "\n…[clipped]…\n" + text[-tail:]


def _props_for_llm(
    props: dict[str, Any] | None,
    *,
    short_cap: int = 600,
    long_cap: int = 4000,
) -> dict[str, str]:
    """Complete entity properties for the LLM (long payload text clipped head+tail, never dropped)."""
    out: dict[str, str] = {}
    for key, val in (props or {}).items():
        if key == "uri":
            continue
        s = _prop_str(val).strip()
        if not s:
                continue
        if len(s) > short_cap:
            out[str(key)] = _clip_long(s, long_cap)
        else:
            out[str(key)] = s
    return out


def _chat_json(
    llm: LLMConfig,
    system: str,
    user: str,
    *,
    retries: int = 3,
    max_tokens: int = 1536,
) -> dict[str, Any]:
    client = llm.create_client()
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": prepend_forensics_user_context(
                    user
                    if attempt == 0
                    else user
                    + "\n\nOutput exactly one valid JSON object and no Markdown."
                ),
            },
        ]
        kwargs: dict[str, Any] = {
            "model": llm.model,
            "messages": messages,
            "temperature": 0.1 if attempt == 0 else 0.0,
            "max_tokens": max_tokens,
        }
        extra = chat_extra_body(llm)
        if extra:
            kwargs["extra_body"] = extra
        try:
            resp = chat_completions_create(client, **kwargs)
            text = message_text(resp)
            if not text.strip():
                last_err = ValueError(
                    "empty content+reasoning (OpenCode deepseek misroute?); retrying"
                )
                continue
            data = parse_llm_json(text)
            if isinstance(data, dict) and data:
                return data
            last_err = ValueError(f"empty/non-dict JSON: {text[:200]!r}")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"ToG LLM JSON failed: {last_err}")


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_INIT_SYSTEM = FORENSICS_SCENE + """You plan a Think-on-Graph exploration over a forensic knowledge graph.


Inputs provided to you:

- The question stem
- The reference answer (for disambiguation ONLY — the final answer must be grounded in graph properties, never copied over the graph)
- The live graph schema: instance labels with their layer (L1..L5), relation patterns between layers, and property keys per label

Seed selection

- Pick seed labels from the LIVE labels list that can hold the asked facts or lead to them. You may select labels from any layer; do not restrict yourself to a single layer.

Output JSON:
{
  "intent": "short snake_case question intent",
  "answer_type": "text | email | password | filename | md5 | count | ...",
  "separate_mode": false,
  "seeds": [{"label": "<live label>", "keyword": "<optional short keyword or ->", "why": "..."}],
  "why": "one sentence plan"
}
- separate_mode=true only when the answer needs to cite multiple entities.
- For a counting/inventory question ("how many ...", "几张 ...", "数量", "个数"),
  set answer_type="count" and separate_mode=true: each qualifying entity is one
  required object in the counted set.
- For a question asking several values together (e.g., account AND password),
  set answer_type="text" and separate_mode=false; one entity may carry all values.
"""

_JUDGE_SYSTEM = FORENSICS_SCENE + """You judge whether ONE candidate graph entity can answer a forensic question.

You receive: the question stem, the reference answer (disambiguation ONLY; never
copy it — the final answer must be literally grounded in the supplied graph
facts), answer type, and a JSON context for ONE candidate entity containing:
  - candidate_entity: uri, entity_type, layer, ALL its graph properties
  - explored_path_from_seed: nodes visited so far
Decide whether THIS candidate entity, relying only on the supplied facts,
actually answers the question stem — answerability, not string matching.
The result must be directly inferable from observation; no tool-assisted
decoding, hash computation, or similar operations are required.
Output JSON:
{
  "can_answer": true,
  "answer": {
    "field": "<property key on the current candidate entity>",
    "value": "<literal substring of that property>",
    "answer_uri": "<current candidate entity uri>",
    "supports": [{"constraint": "<question qualifier>", "evidence": "<fact from JSON>", "node_uri": "<supplied uri>"}],
    "why": "one sentence"
  },
  "next": {"uri": "<supplied neighbour uri or ->", "relation": "<edge>", "why": "..."},
  "missing": ["facts still missing if can_answer is false"],
  "why": "one sentence verdict"
}
If can_answer=true, answer must be present; if can_answer=false, explain why.

Extra rules:
- If the question asks for several values together (e.g., an account AND a
  password), answer.value must include ALL requested values, not just one.
  Extract the bare requested values and join them with " / " (e.g.
  "value1 / value2"); every component must literally appear in the same
  property. Do not include surrounding form field labels unless a value is
  only present as part of a longer literal substring.
- Never return only part of a multi-part answer when the candidate supports more.
- For a counting question, an entity may prove ONE qualifying instance without
  containing the total count by itself; membership of the counted class is enough.
"""

_COUNT_JUDGE_RULE = """
Counting-question mode:
- This is a counting/inventory question. Decide whether THIS candidate entity is
  ONE qualifying instance of the exact class being counted (role, type, and
  qualifiers must all be supported by graph facts).
- Do not reject an entity merely because it cannot show the total count alone.
- An entity that merely requests, links to, or mentions such an object is NOT
  itself an instance; the entity's own properties must prove it IS that object
  (content type, artifact kind, decoded content, extension with object facts).
- If this entity qualifies, set can_answer=true and give answer.field/answer.value
  as an identifying literal property of this instance (prefer hasFileName /
  filename / name / md5 / code). The program counts distinct qualifying objects.
"""

_PACK_SYSTEM = FORENSICS_SCENE + """You verify the final answer pack for a forensic question.
Several entity-grounded candidate answers were accepted by per-entity checks.
Given the question stem, the reference answer (comparison only), and the
candidates (each with entity, field, literal value, supports, why, chain), pick
the candidate chains that truly answer the question, and the single answer
value. Never prefer an encoded variant over literal plaintext; reject answers
whose supports do not satisfy the question qualifiers.

Output JSON:
{"selected_ids": [0], "answer_value": "...", "why": "..."}
"""

_ANSWER_EQUIV_SYSTEM = FORENSICS_SCENE + """You compare a graph-derived answer with a reference answer for a forensic question.

Output JSON only (no Markdown):
{
  "answer_tier": "full | half | missing",
  "answer_evidence": "short supporting excerpt from the graph-derived answer (<=120 chars)",
  "answer_feedback": "one sentence explaining the tier (<=160 chars)"
}

Rubric:
- full: semantically equivalent to the reference (homoglyph/OCR noise, whitespace,
  punctuation, casing, synonyms, extra surrounding wording, and field-label
  differences allowed); the graph-derived answer conveys the core facts required
  by the reference. Exact string match is NOT required.
- half: partially correct or missing a required core fact.
- missing: wrong, irrelevant, or empty.
- Never reward an answer that merely restates the question without the asked facts.
"""


# ---------------------------------------------------------------------------
# Context gathering
# ---------------------------------------------------------------------------


def _full_props(props: dict[str, Any] | None) -> dict[str, str]:
    """ALL graph properties of a node (no clipping, no omission)."""
    out: dict[str, str] = {}
    for key, val in (props or {}).items():
        if key == "uri":
                continue
        s = _prop_str(val)
        if s.strip():
            out[str(key)] = s
    return out


def _build_entity_context(
    kb: Neo4jKB,
    node: GraphNode,
    path: list[tuple[GraphNode, str | None]],
) -> tuple[dict[str, Any], set[str], dict[str, tuple[GraphNode, str]]]:
    """Build the judge context strictly per _JUDGE_SYSTEM.

    Only two context sections are sent to the LLM:
      - candidate_entity: uri, entity_type, layer, ALL its graph properties
      - explored_path_from_seed: nodes visited so far (seed → … → candidate),
        each with its properties and the relation edge into it, so that role /
        ownership qualifiers (e.g. Email —fromPerson→ Person) are proven by the
        explored path itself.

    Neighbours are kept only in-memory as ``neighbor_index`` to validate a
    ``next`` hop requested by the LLM against real graph edges; they are not
    injected into the prompt context.
    """
    neighbor_index: dict[str, tuple[GraphNode, str]] = {}
    try:
        for edge in kb.neighbors(node.uri, limit=16):
            nb = edge.neighbor
            if nb.uri not in neighbor_index:
                neighbor_index[nb.uri] = (nb, edge.relation)
    except Exception:  # noqa: BLE001
        neighbor_index = {}

    context = {
        "candidate_entity": {
            "uri": node.uri,
            "entity_type": node.entity_type,
            "layer": node.layer,
            "properties": _full_props(node.props),
        },
        "explored_path_from_seed": [
            {
                "uri": n.uri,
                "entity_type": n.entity_type,
                "layer": n.layer,
                "relation_into": rel or "",
                "properties": _props_for_llm(n.props, short_cap=400, long_cap=1500),
            }
            for n, rel in path
        ],
    }
    allowed: set[str] = {node.uri}
    allowed.update(n.uri for n, _ in path)
    allowed.discard("")
    return context, allowed, neighbor_index


# ---------------------------------------------------------------------------
# Answer validation helpers
# ---------------------------------------------------------------------------


def _ground_value(
    node: GraphNode,
    field: str,
    value: str,
    *,
    official_answer: str,
) -> tuple[bool, str, str]:
    """Verify the answer is directly observable on the candidate entity.

    Prompt contract: answer.field is a property key on the current candidate
    entity and answer.value is a literal substring of that property's value.
    No decoding / hash computation / similar derived operation is accepted.
    """
    val = (value or "").strip()
    if not val:
        return False, "", "empty answer value"
    if len(val) > 2000:
        return False, "", "answer value too long (looks like a payload blob, not an answer)"
    if official_answer and is_encoding_variant(val, official_answer):
        return False, "", "answer value is only an encoding variant, not literal plaintext on the node"
    field_name = (field or "").strip()
    if not field_name:
        return False, "", "missing answer.field"
    matched_key = ""
    for key in node.props:
        if str(key).strip().lower() == field_name.lower():
            matched_key = str(key)
            break
    if not matched_key:
        return False, "", f"answer.field {field_name!r} is not a property of {node.uri}"
    raw = _prop_str(node.props.get(matched_key))
    if val not in raw:
        # Multi-part answer: every component must still literally occur in the
        # same property (e.g. "account / password" extracted from hasPostData).
        parts = [p.strip() for p in re.split(r"\s*/\s*|;|\n", val) if p.strip()]
        if len(parts) >= 2 and all(p in raw for p in parts):
            return True, matched_key, ""
        return False, "", (
            f"answer.value is not a literal substring of {matched_key!r} on {node.uri}"
        )
    return True, matched_key, ""


def _validate_supports(
    supports: Any,
    allowed_uris: set[str],
) -> tuple[bool, str, list[dict[str, str]]]:
    if not isinstance(supports, list) or not supports:
        return False, "no supporting evidence supplied", []
    clean: list[dict[str, str]] = []
    for item in supports:
        if not isinstance(item, dict):
                continue
        evidence = str(item.get("evidence") or "").strip()
        node_uri = str(item.get("node_uri") or "").strip()
        constraint = str(item.get("constraint") or "").strip()
        if not evidence or not node_uri:
            continue
        if node_uri not in allowed_uris:
            return False, f"support cites a node outside the supplied context: {node_uri}", []
        clean.append(
            {
                "constraint": constraint[:300],
                "evidence": evidence[:500],
                "node_uri": node_uri,
            }
        )
    if not clean:
        return False, "no valid grounded supports", []
    return True, "", clean


# ---------------------------------------------------------------------------
# Step 1: init
# ---------------------------------------------------------------------------


_COUNT_Q_RE = re.compile(
    r"(?:几|多少)\s*(?:张|个|份|封|条|段|项|位|次|台|名|幅|页|件)"
    r"|how\s+many|\bcount\b|数量|总数|张数|个数",
    re.I,
)
_COMPOUND_Q_RE = re.compile(r"分别|各自|两者|以及|同时|respective|and\s+both", re.I)


def _llm_init(
    question_text: str,
    schema: dict[str, Any],
    llm_config: LLMConfig,
    *,
    official_answer: str,
) -> dict[str, Any]:
    labels = list(schema.get("labels") or [])
    layers = {lab: LAYER_OF.get(lab, "L?") for lab in labels}
    user = (
        f"Question stem:\n{question_text}\n\n"
        f"Reference answer (disambiguation only):\n{official_answer or '(none)'}\n\n"
        f"Live graph labels with layers:\n{json.dumps(layers, ensure_ascii=False, indent=2)}\n\n"
        f"Relation patterns:\n{json.dumps(schema.get('relation_patterns') or {}, ensure_ascii=False, indent=2)}\n\n"
        f"Property keys per label:\n{json.dumps(schema.get('properties') or schema.get('prop_keys') or {}, ensure_ascii=False, indent=2)}\n\n"
        "Choose seed labels (and optional keywords) for entity exploration."
    )
    data = _chat_json(llm_config, _INIT_SYSTEM, user, retries=2, max_tokens=1024)
    live = set(labels)
    seeds: list[dict[str, str]] = []
    for s in data.get("seeds") or []:
        if not isinstance(s, dict):
            continue
        label = str(s.get("label") or "").strip()
        if label not in live:
            continue
        keyword = str(s.get("keyword") or "").strip()
        if keyword.lower() in {"-", "none", "null", "n/a", "na", "any", "*"}:
            keyword = ""
        if any(x["label"] == label and x["keyword"] == keyword for x in seeds):
            continue
        seeds.append(
            {
                "label": label,
                "keyword": keyword,
                "why": str(s.get("why") or "")[:200],
            }
        )
    if not seeds:
        l5 = [lab for lab in labels if layers.get(lab) == "L5"]
        seeds = [{"label": lab, "keyword": "", "why": "fallback: L5 label"} for lab in l5[:4]]
    llm_at = str(data.get("answer_type") or "").strip()
    # Use the LLM's answer_type; if it falls back to generic "text", keep the
    # structural answer-type hint for downstream literal comparison only.
    heuristic_at = infer_answer_type(question_text)
    if not llm_at or (llm_at.lower() == "text" and heuristic_at != "text"):
        answer_type = heuristic_at
    else:
        answer_type = llm_at
    separate_mode = bool(data.get("separate_mode"))
    q_text = question_text or ""
    if _COUNT_Q_RE.search(q_text):
        answer_type = "count"
        separate_mode = True
    elif _COMPOUND_Q_RE.search(q_text) and str(answer_type).lower() in {
        "password",
        "email",
        "filename",
        "md5",
    }:
        # A composite question (e.g. account AND password) is not a single
        # identity-like value; keep it as free text so all requested parts
        # are included by the judge.
        answer_type = "text"
    return {
        "intent": str(data.get("intent") or "question").strip() or "question",
        "answer_type": answer_type,
        "separate_mode": separate_mode,
        "seeds": seeds,
        "why": str(data.get("why") or ""),
    }


# ---------------------------------------------------------------------------
# Step 2: candidate entities (one node = one candidate)
# ---------------------------------------------------------------------------


def _enumerate_candidates(
    kb: Neo4jKB,
    seeds: list[dict[str, str]],
    *,
    per_seed: int = 24,
    top_k: int = 64,
) -> list[dict[str, Any]]:
    """Query the graph from seed labels and collect candidate entity NODES.

    Each seed label yields its instance nodes AND their directly related
    neighbours (queried relation results), because an entity that can answer
    the question often sits at an edge from the seed (e.g. Email
    —extractedAsEml→ SMTPMailDataEvent, Email —hasDocxArtifact→ DocxArtifact).
    A candidate keeps one ``explored_path_from_seed``; the same node is never
    duplicated across candidates.
    """
    chosen: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    def _score(path: list[tuple[GraphNode, str | None]], seed: dict[str, str]) -> tuple[int, int, int]:
        has_keyword = 1 if str(seed.get("keyword") or "").strip() else 0
        has_relation = 1 if len(path) > 1 else 0
        return (has_keyword, has_relation, -len(path))

    def _register(
        node: GraphNode,
        path: list[tuple[GraphNode, str | None]],
        seed: dict[str, str],
    ) -> None:
        if node.uri not in chosen:
            if len(chosen) >= top_k:
                return
            order.append(node.uri)
            chosen[node.uri] = {}
        cur = chosen[node.uri]
        sc = _score(path, seed)
        if "score" in cur and sc <= cur["score"]:
            return
        cur.update(
            {
                "uri": node.uri,
                "entity_type": node.entity_type,
                "layer": node.layer,
                "node": node,
                "path": list(path),
                "seed_label": str(seed.get("label") or "").strip(),
                "seed_keyword": str(seed.get("keyword") or "").strip(),
                "seed_why": str(seed.get("why") or ""),
                "score": sc,
            }
        )

    for seed in seeds:
        label = str(seed.get("label") or "").strip()
        keyword = str(seed.get("keyword") or "").strip()
        if not label:
            continue
        nodes = kb.find_seeds(label, keyword=keyword, limit=per_seed)
        if not nodes and keyword:
            nodes = kb.find_seeds(label, keyword="", limit=per_seed)
        for node in nodes:
            _register(node, [(node, None)], seed)
            try:
                edges = kb.neighbors(node.uri, limit=16)
            except Exception:  # noqa: BLE001
                edges = []
            for edge in edges:
                nb = edge.neighbor
                if nb.uri == node.uri:
                    continue
                _register(nb, [(node, None), (nb, edge.relation)], seed)
    out = [chosen[u] for u in order if chosen[u].get("node") is not None]
    return out


# ---------------------------------------------------------------------------
# Step 3: entity-by-entity answerability judgement (with <=max_depth hops)
# ---------------------------------------------------------------------------


def _explore_entity(
    kb: Neo4jKB,
    node: GraphNode,
    *,
    question_text: str,
    official_answer: str,
    answer_type: str,
    llm_config: LLMConfig,
    max_depth: int = 2,
    initial_path: list[tuple[GraphNode, str | None]] | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    path: list[tuple[GraphNode, str | None]] = (
        list(initial_path) if initial_path else [(node, None)]
    )
    trace: list[dict[str, Any]] = []

    for depth in range(max_depth + 1):
        current, rel_in = path[-1]
        context, allowed_uris, neighbor_index = _build_entity_context(kb, current, path)
        user = (
            f"Question stem:\n{question_text}\n\n"
            f"Reference answer (disambiguation ONLY; never copy it):\n{official_answer or '(none)'}\n\n"
            f"Answer type: {answer_type}\n\n"
            f"Candidate entity context (JSON):\n"
            f"{json.dumps(context, ensure_ascii=False, indent=2)}"
        )
        judge_system = _JUDGE_SYSTEM
        if str(answer_type or "").strip().lower() == "count":
            judge_system = _JUDGE_SYSTEM + _COUNT_JUDGE_RULE
        data = _chat_json(llm_config, judge_system, user, retries=2, max_tokens=2048)
        step: dict[str, Any] = {
            "phase": "entity_judge",
            "depth": depth,
            "uri": current.uri,
            "entity_type": current.entity_type,
            "layer": current.layer,
            "relation_into": rel_in or "",
            "can_answer": bool(data.get("can_answer")),
            "why": str(data.get("why") or "")[:400],
        }
        trace.append(step)

        next_info = data.get("next") if isinstance(data.get("next"), dict) else {}
        next_uri = str(next_info.get("uri") or "").strip()
        fallback_next: tuple[GraphNode, str] | None = None
        if next_uri and next_uri in neighbor_index and depth < max_depth:
            nb, rel = neighbor_index[next_uri]
            if nb.uri not in {n.uri for n, _ in path}:
                fallback_next = (nb, rel)

        if data.get("can_answer"):
            ans = data.get("answer") if isinstance(data.get("answer"), dict) else {}
            answer_uri = str(ans.get("answer_uri") or data.get("answer_uri") or current.uri).strip()
            answer_uri = answer_uri or current.uri
            if answer_uri != current.uri:
                # Prompt contract: answer_uri must be the current candidate entity uri.
                step["action"] = "rejected_answer_uri"
                step["error"] = (
                    f"answer_uri {answer_uri} is not the current candidate entity {current.uri}"
                )
                if fallback_next:
                    step["next_uri"] = fallback_next[0].uri
                    path.append(fallback_next)
                continue

            field = str(ans.get("field") or "").strip()
            value = str(ans.get("value") or data.get("value") or "").strip()
            grounded_ok, grounded_field, err = _ground_value(
                current, field, value, official_answer=official_answer
            )
            supports_raw = ans.get("supports") or data.get("supports") or []
            sup_ok, sup_err, clean_supports = _validate_supports(supports_raw, allowed_uris)
            if grounded_ok and sup_ok:
                hit = {
                    "anchor": current,
                    "anchor_uri": current.uri,
                    "entity_type": current.entity_type,
                    "layer": current.layer,
                    "field": grounded_field,
                    "value": value,
                    "supports": clean_supports,
                    "why": str(ans.get("why") or data.get("why") or "")[:500],
                    "path": list(path),
                    "seed_uri": node.uri,
                }
                step["action"] = "accepted"
                step["field"] = grounded_field
                step["value"] = value
                step["n_supports"] = len(clean_supports)
                return hit, trace

            step["action"] = "rejected_ungrounded"
            step["field"] = field
            step["value"] = value
            step["error"] = err or sup_err
            if fallback_next:
                step["next_uri"] = fallback_next[0].uri
                path.append(fallback_next)
                continue
            break

        # can_answer = false → follow requested neighbour if valid
        if fallback_next:
            step["action"] = "follow_next"
            step["next_uri"] = fallback_next[0].uri
            path.append(fallback_next)
            continue
        step["action"] = "rejected"
        step["missing"] = [str(x)[:200] for x in (data.get("missing") or [])][:5]
        break

    return None, trace


# ---------------------------------------------------------------------------
# Step 4: backtrack to capture root, dedup, materialise hops
# ---------------------------------------------------------------------------


def _normalize_path(
    path: list[tuple[GraphNode, str | None]],
    anchor: GraphNode,
) -> list[tuple[GraphNode, str | None]]:
    norm: list[tuple[GraphNode, str | None]] = []
    seen: set[str] = set()
    for n, r in path:
        if n.uri in seen:
            continue
        seen.add(n.uri)
        norm.append((n, None if not norm else r))
    if anchor.uri not in {n.uri for n, _ in norm}:
        norm.append((anchor, None if not norm else "relatedTo"))
    return norm


def _path_relevance_score(
    path: list[tuple[GraphNode, str | None]],
    *,
    field: str,
    value: str,
) -> int:
    """Rank candidate branches to the same root by how well intermediate props match the answer field/value."""
    fl = (field or "").strip().lower()
    vl = (value or "").strip().lower()
    score = 0
    for node, _rel in path:
        for key, raw in node.props.items():
            if key == "uri":
                continue
            s = _prop_str(raw).lower()
            if fl and len(fl) >= 3 and (fl in s or fl in str(key).lower()):
                score += 2
            if vl and len(vl) >= 3 and vl in s:
                score += 1
    return score


def _attrs_for_hop(
    node: GraphNode,
    *,
    answer_field: str = "",
    answer: str = "",
    is_answer: bool = False,
) -> list[FlowAttr]:
    attrs: list[FlowAttr] = []
    seen: set[str] = set()
    for key, raw in node.props.items():
        if key == "uri":
                        continue
        s = _prop_str(raw).strip()
        if not s:
            continue
        if len(s) > 240:
            s = s[:240]
        attrs.append(FlowAttr(field=str(key), value=s, how="graph property"))
        seen.add(str(key))
    if is_answer and answer_field:
        replaced = False
        for i, a in enumerate(attrs):
            if a.field == answer_field:
                attrs[i] = FlowAttr(
                    field=answer_field, value=str(answer)[:240], how="ToG anchored property"
                )
                replaced = True
                break
        if not replaced and answer_field not in seen:
            attrs.insert(
                0,
                FlowAttr(
                    field=answer_field, value=str(answer)[:240], how="ToG anchored property"
                ),
            )
    return attrs


def _hop_dict(hop: FlowHop) -> dict[str, Any]:
    def _link_dict(link: FlowNextLink) -> dict[str, Any]:
        return {
            "relation": link.relation,
            "how": link.how,
            "to_hop": link.to_hop,
            "to_layer": link.to_layer,
            "to_entity_type": link.to_entity_type,
            "to_field": link.to_field,
        }

    return {
        "layer": hop.layer,
        "entity_type": hop.entity_type,
        "entity_id": hop.entity_id,
        "attrs": [
            {
                "field": a.field,
                "value": a.value,
                "how": a.how,
                "nexts": [_link_dict(n) for n in a.nexts],
            }
            for a in hop.attrs
        ],
        "nexts": [_link_dict(n) for n in hop.nexts],
        "relation_to_next": hop.relation_to_next,
        "relation_how": hop.relation_how,
    }


_ROLE_RELS = {"fromPerson", "decodedByBase64"}


def _link_chain_text(link: dict[str, Any]) -> str:
    to_layer = str(link.get("to_layer") or "")
    to_et = str(link.get("to_entity_type") or "")
    tgt = f"{to_layer}:{to_et}" if to_layer else "?"
    to_field = str(link.get("to_field") or "")
    if to_field:
        tgt += f".{to_field}"
    rel = str(link.get("relation") or "")
    how = str(link.get("how") or "")
    if how:
        return f"—{rel}〔{how}〕→{tgt}"
    return f"—{rel}→{tgt}"


def _chain_text_from_hop_dicts(hops: list[dict[str, Any]]) -> str:
    """Render hops as the same readable chain string as ``EvidenceFlow.as_chain``."""
    parts: list[str] = []
    for h in hops:
        if not isinstance(h, dict):
            continue
        node = f"{h.get('layer') or ''}:{h.get('entity_type') or ''}"
        attrs = [a for a in (h.get("attrs") or []) if isinstance(a, dict)]
        if attrs:
            bits: list[str] = []
            for a in attrs:
                v = str(a.get("value") or "")
                if len(v) > 40:
                    v = v[:37] + "…"
                bit = f"{a.get('field') or ''}={v}"
                for lnk in a.get("nexts") or []:
                    if isinstance(lnk, dict):
                        bit += _link_chain_text(lnk)
                bits.append(bit)
            node += "{" + "; ".join(bits) + "}"
        nexts = [n for n in (h.get("nexts") or []) if isinstance(n, dict)]
        if nexts:
            node += "".join(_link_chain_text(n) for n in nexts)
        elif h.get("relation_to_next"):
            if h.get("relation_how"):
                node += f"—{h['relation_to_next']}〔{h['relation_how']}〕→"
            else:
                node += f"—{h['relation_to_next']}→"
        parts.append(node)
    return " ".join(parts)


def attach_answer_attribute_hop(
    hop_dicts: list[dict[str, Any]],
    *,
    anchor_uri: str = "",
    answer_field: str = "",
    answer_value: str = "",
) -> list[dict[str, Any]]:
    """Insert a terminal data-attribute hop right after the anchor entity hop.

    The answer field lives on the anchor entity as a data property.  Modelling
    it as an explicit hop + edge (anchor entity —answer_field→ attribute value)
    makes it a first-class evidence edge: it enters edge coverage scoring and
    gets its own reference step.

    The helper is idempotent and works on serialized hop dicts (used both by
    fresh ToG generation and by migrating previously frozen flows).
    """
    if not isinstance(hop_dicts, list) or not hop_dicts:
        return hop_dicts
    hops = json.loads(json.dumps(hop_dicts, ensure_ascii=False))
    if not answer_field:
        return hops
    field = str(answer_field)
    # Idempotency: an attribute hop for the same field already exists.
    for h in hops:
        if isinstance(h, dict) and h.get("is_attribute") and str(h.get("attribute_field") or "") == field:
            return hops

    anchor_idx: int | None = None
    if anchor_uri:
        for i, h in enumerate(hops):
            if isinstance(h, dict) and not h.get("is_attribute") and str(h.get("entity_id") or "") == anchor_uri:
                anchor_idx = i
                break
    if anchor_idx is None:
        for i in range(len(hops) - 1, -1, -1):
            h = hops[i]
            if not isinstance(h, dict):
                continue
            if any(
                isinstance(a, dict) and str(a.get("field") or "") == field
                for a in (h.get("attrs") or [])
            ):
                anchor_idx = i
                break
    if anchor_idx is None:
        anchor_idx = len(hops) - 1
    anchor_hop = hops[anchor_idx]
    if not isinstance(anchor_hop, dict):
        return hops

    insert_idx = anchor_idx + 1
    # Shift existing link targets after the insertion position.
    for h in hops:
        if not isinstance(h, dict):
            continue
        for link in h.get("nexts") or []:
            if not isinstance(link, dict):
                continue
            to = link.get("to_hop")
            if isinstance(to, int) and to >= insert_idx:
                link["to_hop"] = to + 1
        for a in h.get("attrs") or []:
            if not isinstance(a, dict):
                continue
            for link in a.get("nexts") or []:
                if not isinstance(link, dict):
                    continue
                to = link.get("to_hop")
                if isinstance(to, int) and to >= insert_idx:
                    link["to_hop"] = to + 1

    anchor_id = str(anchor_hop.get("entity_id") or anchor_uri or "")
    anchor_et = str(anchor_hop.get("entity_type") or "")
    anchor_layer = str(anchor_hop.get("layer") or "")
    attr_et = f"{anchor_et}.{field}" if anchor_et else field
    attr_id = f"{anchor_id}#attr:{field}" if anchor_id else f"attr:{field}"

    # Collect the anchored attribute value from the anchor hop, then drop it
    # from the entity hop (the attribute hop now carries it).
    anchored_how = "ToG anchored property"
    kept_attrs: list[dict[str, Any]] = []
    for a in anchor_hop.get("attrs") or []:
        if not isinstance(a, dict):
                continue
        if str(a.get("field") or "") == field:
            anchored_how = str(a.get("how") or anchored_how)
            if not answer_value:
                answer_value = str(a.get("value") or "")
            continue
        kept_attrs.append(a)
    anchor_hop["attrs"] = kept_attrs
    if not answer_value:
        answer_value = ""
    attr_hop: dict[str, Any] = {
        "layer": anchor_layer,
        "entity_type": attr_et,
        "entity_id": attr_id,
        "attrs": [
            {
                "field": field,
                "value": str(answer_value)[:240],
                "how": anchored_how,
                "nexts": [],
            }
        ],
        "nexts": [],
        "relation_to_next": "",
        "relation_how": "",
        "is_attribute": True,
        "attribute_of": anchor_id,
        "attribute_field": field,
    }
    attr_link = {
        "relation": field,
        "how": "graph data property",
        "to_hop": insert_idx,
        "to_layer": anchor_layer,
        "to_entity_type": attr_et,
        "to_field": field,
    }
    anchor_hop["nexts"] = [attr_link, *(anchor_hop.get("nexts") or [])]
    anchor_hop["relation_to_next"] = field
    anchor_hop["relation_how"] = "graph data property"
    hops.insert(insert_idx, attr_hop)
    return hops


def _path_flow_dict(
    path: list[tuple[GraphNode, str | None]],
    *,
    anchor: GraphNode,
    answer_field: str,
    answer_value: str,
) -> dict[str, Any]:
    hops: list[FlowHop] = []
    for i, (node, _rel_in) in enumerate(path):
        nxt = path[i + 1] if i + 1 < len(path) else None
        is_answer = node.uri == anchor.uri
        attrs = _attrs_for_hop(
            node,
            answer_field=answer_field,
            answer=answer_value,
            is_answer=is_answer,
        )
        links: list[FlowNextLink] = []
        if nxt is not None:
            nxt_node, nxt_rel = nxt
            rel = str(nxt_rel or "relatedTo")
            how = (
                f"role/address binding relation {rel}"
                if rel in _ROLE_RELS
                else "graph object property"
            )
            links.append(
                FlowNextLink(
                    relation=rel,
                    how=how,
                    to_hop=i + 1,
                    to_layer=nxt_node.layer,
                    to_entity_type=nxt_node.entity_type,
                    to_field=answer_field if nxt_node.uri == anchor.uri else "",
                )
            )
        hops.append(
            FlowHop(
                layer=node.layer,
                entity_type=node.entity_type,
                entity_id=node.uri,
                attrs=attrs,
                nexts=links,
                relation_to_next=links[0].relation if links else "",
                relation_how=links[0].how if links else "",
            )
        )
    hop_dicts = attach_answer_attribute_hop(
        [_hop_dict(h) for h in hops],
        anchor_uri=anchor.uri,
        answer_field=answer_field,
        answer_value=str(answer_value),
    )
    chain = _chain_text_from_hop_dicts(hop_dicts)
    path_nodes = [n.uri for n, _ in path]
    path_relations = [r for _, r in path]
    attr_hop = next((h for h in hop_dicts if isinstance(h, dict) and h.get("is_attribute")), None)
    if attr_hop is not None:
        try:
            ins = hop_dicts.index(attr_hop)
        except ValueError:
            ins = len(hop_dicts) - 1
        path_nodes.insert(min(ins, len(path_nodes)), str(attr_hop.get("entity_id") or ""))
        path_relations.insert(min(ins, len(path_relations)), answer_field)
    return {
        "anchor_uri": anchor.uri,
        "anchor_entity_type": anchor.entity_type,
        "anchor_field": answer_field,
        "anchor_value": str(answer_value),
        "n_hops": len(hop_dicts),
        "chain": chain,
        "hops": hop_dicts,
        "path_nodes": path_nodes,
        "path_relations": path_relations,
    }


def _weave_support_bindings(
    kb: Neo4jKB,
    path: list[tuple[GraphNode, str | None]],
    *,
    anchor: GraphNode,
    supports: list[dict[str, Any]],
) -> list[tuple[GraphNode, str | None]]:
    """Weave support nodes into the evidence chain using real graph edges.

    A qualified answer's supporting qualifier must be proven *inside* the
    evidence chain, not only by a neighbour shown to the judge.  E.g. for an
    Email anchor, ``Email —fromPerson→ Person`` proves the sender's identity.
    """
    out = list(path)
    for sup in supports or []:
        if not isinstance(sup, dict):
            continue
        uri = str(sup.get("node_uri") or "")
        if not uri or any(n.uri == uri for n, _ in out):
            continue
        try:
            sn = kb.get_node(uri)
            edges = kb.neighbors(uri, limit=30) if sn is not None else []
        except Exception:  # noqa: BLE001
            sn, edges = None, []
        if sn is None:
                continue
        if sn.entity_type == "Person" and anchor.entity_type == "Email":
            is_from = any(
                e.relation == "fromPerson"
                and e.direction == "in"
                and e.neighbor.uri == anchor.uri
                for e in edges
            )
            if is_from and out and out[-1][0].uri == anchor.uri:
                out = out + [(sn, "fromPerson")]
                continue
    return out


def _first_prop_value(props: dict[str, Any] | None, names: tuple[str, ...]) -> str:
    wanted = {n.lower() for n in names}
    for key, raw in (props or {}).items():
        if str(key).strip().lower() not in wanted:
            continue
        s = _prop_str(raw).strip()
        if s:
            return s
    return ""


def _layer_rank(layer: Any) -> int:
    m = re.search(r"(\d+)", str(layer or ""))
    return int(m.group(1)) if m else 0


def _count_identities(hit: dict[str, Any]) -> list[tuple[str, str]]:
    """Aliases identifying one counted object (merges event/artifact views)."""
    anchor: GraphNode = hit["anchor"]
    props = anchor.props or {}
    aliases: list[tuple[str, str]] = []
    md5 = _first_prop_value(props, ("hasMd5", "md5", "hasHash")).lower()
    if md5:
        aliases.append(("md5", md5))
    fn = _first_prop_value(
        props, ("hasFileName", "filename", "fileName", "hasName", "name")
    ).lower()
    url = _first_prop_value(props, ("hasURL", "url", "hasUrl")).lower()
    if not fn and url:
        base = url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
        if "." in base:
            fn = base.lower()
    if fn:
        fn = fn.replace("\\", "/").rsplit("/", 1)[-1]
        aliases.append(("filename", fn))
    if url:
        aliases.append(("url", url))
    if not aliases:
        aliases.append(("value", _norm_value(str(hit.get("value") or ""))))
    return aliases


def _llm_answer_equivalent(
    llm_config: LLMConfig,
    *,
    question_text: str,
    predicted_answer: str,
    official_answer: str,
    answer_type: str = "",
) -> dict[str, Any]:
    """LLM semantic equivalence check for a graph-derived answer vs reference."""
    user = (
        f"Question: {question_text}\n"
        f"Answer type: {answer_type or 'text'}\n"
        f"Reference answer: {official_answer}\n"
        f"Graph-derived answer: {predicted_answer}\n\n"
        "Return JSON only."
    )
    data = _chat_json(
        llm_config, _ANSWER_EQUIV_SYSTEM, user, retries=2, max_tokens=512
    )
    tier = str(data.get("answer_tier") or "").strip().lower()
    if tier not in {"full", "half", "missing"}:
        low = json.dumps(data, ensure_ascii=False).lower()
        tier = "full" if '"full"' in low else ("half" if "half" in low else "missing")
    return {
        "answer_tier": tier,
        "answer_evidence": str(data.get("answer_evidence") or "")[:200],
        "answer_feedback": str(data.get("answer_feedback") or "")[:300],
    }


def _dedupe_count_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One qualifying counted object = one hit, preferring the most derived view."""
    groups: list[dict[str, Any]] = []  # {"aliases": set, "hits": list, "order": int}
    for idx, hit in enumerate(hits):
        aliases = set(_count_identities(hit))
        matched = [g for g in groups if g["aliases"] & aliases]
        if not matched:
            groups.append({"aliases": set(aliases), "hits": [hit], "order": idx})
            continue
        first = matched[0]
        for other in matched[1:]:
            first["aliases"] |= other["aliases"]
            first["hits"].extend(other["hits"])
            first["order"] = min(first["order"], other["order"])
            groups.remove(other)
        first["aliases"] |= aliases
        first["hits"].append(hit)

    def _rank(hit: dict[str, Any]) -> tuple[int, int, int]:
        anchor: GraphNode = hit["anchor"]
        field = str(hit.get("field") or "").lower()
        filename_field = 1 if field in {"hasfilename", "filename", "name"} else 0
        has_id = 1 if _first_prop_value(
            anchor.props, ("hasFileName", "filename", "hasName", "name")
        ) else 0
        return (_layer_rank(anchor.layer), filename_field, has_id)

    groups.sort(key=lambda g: g["order"])
    return [max(g["hits"], key=_rank) for g in groups]


def _backtrack_hit_to_drafts(
    kb: Neo4jKB, hit: dict[str, Any], draft_id_start: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    anchor: GraphNode = hit["anchor"]
    raw_paths: list[list[tuple[GraphNode, str | None]]] = []
    try:
        raw_paths = kb.paths_to_packet_root(anchor.uri) or []
    except Exception:  # noqa: BLE001
        raw_paths = []
    if not raw_paths:
        try:
            single = kb.path_to_packet_root(anchor.uri) or []
        except Exception:  # noqa: BLE001
            single = []
        if single:
            raw_paths = [single]
    if not raw_paths:
        raw_paths = [hit["path"]]

    # Collapse branches sharing the same capture root → keep the most relevant one.
    best_by_root: dict[str, tuple[int, list[tuple[GraphNode, str | None]]]] = {}
    for raw in raw_paths:
        norm = _normalize_path(list(raw), anchor)
        root_uri = norm[0][0].uri if norm else ""
        score = _path_relevance_score(norm, field=hit["field"], value=hit["value"])
        cur = best_by_root.get(root_uri)
        if cur is None or score > cur[0] or (score == cur[0] and len(norm) > len(cur[1])):
            best_by_root[root_uri] = (score, norm)

    support_uris = [
        str(s.get("node_uri") or "")
        for s in (hit.get("supports") or [])
        if isinstance(s, dict) and str(s.get("node_uri") or "")
    ]
    drafts: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    seen_paths: set[tuple[str, ...]] = set()
    next_id = draft_id_start
    for root_uri, (_score, raw_path) in sorted(
        best_by_root.items(), key=lambda kv: (-kv[1][0], kv[0])
    ):
        path = _weave_support_bindings(
            kb, raw_path, anchor=anchor, supports=hit.get("supports") or []
        )
        path_uris = {n.uri for n, _ in path}
        unresolved = [u for u in support_uris if u not in path_uris]
        if unresolved:
            dropped.append({"root": root_uri, "unresolved_supports": unresolved})
            continue
        sig = tuple(n.uri for n, _ in path)
        if sig in seen_paths:
            continue
        seen_paths.add(sig)
        flow_path = _path_flow_dict(
            path,
            anchor=anchor,
            answer_field=hit["field"],
            answer_value=hit["value"],
        )
        drafts.append(
            {
                "id": next_id,
                "uri": anchor.uri,
                "entity_type": anchor.entity_type,
                "layer": anchor.layer,
                "field": hit["field"],
                "value": hit["value"],
                "supports": hit["supports"],
                "why": hit["why"],
                "seed_uri": hit.get("seed_uri") or "",
                "_path": path,
                "_anchor": anchor,
                "flow_path": flow_path,
                "chain": flow_path["chain"],
                "n_hops": flow_path["n_hops"],
            }
        )
        next_id += 1
    return drafts, dropped


# ---------------------------------------------------------------------------
# Step 5: pack qualified chains into flows + Π={R}
# ---------------------------------------------------------------------------


def _llm_pick_candidates(
    question_text: str,
    *,
    official_answer: str,
    answer_type: str,
    drafts: list[dict[str, Any]],
    llm_config: LLMConfig,
) -> tuple[list[int], str, str]:
    rows = [
        {
            "id": d["id"],
            "entity_type": d["entity_type"],
            "layer": d["layer"],
            "uri": d["uri"],
            "field": d["field"],
            "value": d["value"],
            "supports": d["supports"],
            "why": d["why"],
            "chain": str(d["chain"])[:600],
        }
        for d in drafts
    ]
    user = (
        f"Question stem:\n{question_text}\n\n"
        f"Reference answer (comparison only):\n{official_answer or '(none)'}\n\n"
        f"Answer type: {answer_type}\n\n"
        f"Candidate grounded answers (JSON):\n{json.dumps(rows, ensure_ascii=False, indent=2)}\n\n"
        "Select the chains that truly answer the question and give the single answer value."
    )
    data = _chat_json(llm_config, _PACK_SYSTEM, user, retries=2, max_tokens=1024)
    valid_ids = {d["id"] for d in drafts}
    picked: list[int] = []
    for x in data.get("selected_ids") or []:
        try:
            i = int(x)
        except (TypeError, ValueError):
            continue
        if i in valid_ids and i not in picked:
            picked.append(i)
    answer_value = str(data.get("answer_value") or "").strip()
    why = str(data.get("why") or "")[:400]
    if not picked:
        picked = [d["id"] for d in drafts]
    if not answer_value:
        answer_value = str(drafts[0]["value"])
    return picked, answer_value, why


def _norm_value(v: str) -> str:
    return re.sub(r"\s+", " ", str(v or "").strip().lower())


def _canonicalize_selected(
    drafts: list[dict[str, Any]],
    selected_ids: list[int],
    answer_value: str,
) -> tuple[list[int], str]:
    """Keep the final answer value a literal grounded substring of every kept draft."""
    sel = [d for d in drafts if d["id"] in selected_ids] or list(drafts)
    av = str(answer_value or "").strip()
    if not av or not any(av.lower() in d["value"].lower() for d in sel):
        # LLM answer_value was paraphrased/normalised: fall back to the shortest literal value
        av = min((d["value"] for d in sel), key=len)
    kept = [d for d in sel if av.lower() in d["value"].lower()]
    if not kept:
        kept = sel
        av = min((d["value"] for d in kept), key=len)
        kept = [d for d in kept if av.lower() in d["value"].lower()] or kept
    for d in kept:
        if d["value"] == av:
            continue
        d["value"] = av
        path = d.get("_path") or []
        if path:
            anchor = d.get("_anchor") or path[-1][0]
            fp = _path_flow_dict(
                path,
                anchor=anchor,
                answer_field=d["field"],
                answer_value=av,
            )
            d["flow_path"] = fp
            d["chain"] = fp["chain"]
            d["n_hops"] = fp["n_hops"]
    return [d["id"] for d in kept], av


def _build_flows(
    drafts: list[dict[str, Any]],
    *,
    selected_ids: list[int],
    answer_value: str,
    separate_mode: bool,
    intent: str,
    count_mode: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    chosen = [d for d in drafts if d["id"] in selected_ids] or list(drafts)
    # Prompt semantics: separate_mode=true ⇔ the answer needs to cite multiple
    # entities (all selected entity chains are jointly required). It never
    # means "the answer value is the number of entities". For counting
    # questions, every qualifying object chain is one member of the same R*.
    all_required = bool(separate_mode or count_mode)
    if all_required:
        flow_set_mode = "all_required"
        anchor_grouping = "separate"
    else:
        flow_set_mode = "alternative" if len(chosen) > 1 else "single"
        anchor_grouping = "merged"

    flows: list[dict[str, Any]] = []
    for i, d in enumerate(chosen):
        flow_id = f"tog:graph:pi:{i}:{d['entity_type']}:{d['id']}"
        fp = d["flow_path"]
        flow = {
            "flow_id": flow_id,
            "draft_chain_id": i,
            "strategy_id": "think_on_graph_entity_grounded",
            "hypothesis": f"intent={intent}; entity-grounded answer from {d['entity_type']}",
            "answer": str(d["value"] if count_mode else answer_value),
            "answer_field": d["field"],
            "rationale": d["why"],
            "required_anchors": [
                {
                    "uri": d["uri"],
                    "entity_type": d["entity_type"],
                    "layer": d["layer"],
                    "field": d["field"],
                    "value": d["value"],
                }
            ],
            "feasible_paths": [fp],
            "n_feasible_paths": 1,
            "chain": fp["chain"],
            "hops": fp["hops"],
            "flow_set_mode": flow_set_mode,
            "anchor_grouping": anchor_grouping,
            "supports": d["supports"],
            "qualified_value": d["value"],
            "dataset": "graph",
        }
        flows.append(flow)

    if all_required:
        possibilities = [
            {
                "id": 0,
                "role": "all_required_objects" if count_mode else "all_required_entities",
                "required_chain_ids": [f["draft_chain_id"] for f in flows],
                "required_flow_ids": [f["flow_id"] for f in flows],
                "values": [f["qualified_value"] for f in flows],
                "uris": [f["required_anchors"][0]["uri"] for f in flows],
            }
        ]
    else:
        possibilities = [
            {
                "id": i,
                "role": "single" if len(flows) == 1 else "alternative_same_value",
                "required_chain_ids": [f["draft_chain_id"]],
                "required_flow_ids": [f["flow_id"]],
                "values": [f["qualified_value"]],
                "uris": [f["required_anchors"][0]["uri"]],
            }
            for i, f in enumerate(flows)
        ]
    for f in flows:
        f["feasible_possibilities"] = [dict(p) for p in possibilities]
    return flows, possibilities


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_think_on_graph(
    question_text: str,
    kb: Neo4jKB,
    llm_config: LLMConfig,
    *,
    official_answer: str = "",
    max_depth: int = 2,
    beam_width: int = 3,
    generate_reference_steps: bool = True,
    **_unused: Any,
) -> dict[str, Any]:
    """Run the entity-centric Think-on-Graph pipeline for one question."""
    schema = kb.schema_summary()
    init = _llm_init(
        question_text, schema, llm_config, official_answer=official_answer
    )
    intent = init["intent"]
    answer_type = init["answer_type"]
    separate_mode = init["separate_mode"]
    seeds = init["seeds"]

    trace: list[dict[str, Any]] = [
        {"phase": "init", **{k: init[k] for k in ("intent", "answer_type", "separate_mode", "seeds", "why")}}
    ]

    candidates = _enumerate_candidates(kb, seeds)
    trace.append(
        {
            "phase": "candidate_list",
            "n": len(candidates),
            "per_type": {
                et: sum(1 for c in candidates if c["entity_type"] == et)
                for et in sorted({c["entity_type"] for c in candidates})
            },
            "seeds": seeds,
            "candidates": [
                {
                    "uri": c["uri"],
                    "entity_type": c["entity_type"],
                    "layer": c["layer"],
                    "seed_label": c["seed_label"],
                }
                for c in candidates
            ],
        }
    )

    hits: list[dict[str, Any]] = []
    seen_hits: set[tuple[str, str, str]] = set()
    for cand in candidates:
        node: GraphNode = cand["node"]
        hit, judge_trace = _explore_entity(
            kb,
            node,
            question_text=question_text,
            official_answer=official_answer,
            answer_type=answer_type,
            llm_config=llm_config,
            max_depth=min(max_depth, max(1, int(beam_width or 2))),
            initial_path=cand.get("path"),
        )
        for step in judge_trace:
            trace.append(
                {
                    **step,
                    "candidate_seed": {"label": cand["seed_label"], "keyword": cand["seed_keyword"]},
                }
            )
        if hit is not None:
            key = (hit["anchor_uri"], hit["field"], _norm_value(hit["value"]))
            if key not in seen_hits:
                seen_hits.add(key)
                hits.append(hit)

    count_mode = str(answer_type or "").strip().lower() == "count"
    if count_mode and hits:
        hits = _dedupe_count_hits(hits)

    trace.append(
        {
            "phase": "entity_hits",
            "n_hits": len(hits),
            "hits": [
                {
                    "uri": h["anchor_uri"],
                    "entity_type": h["entity_type"],
                    "layer": h["layer"],
                    "field": h["field"],
                    "value": h["value"],
                    "n_supports": len(h["supports"]),
                    "why": h["why"],
                }
                for h in hits
            ],
        }
    )

    # Step 4: backtrack each accepted hit to capture root.
    drafts: list[dict[str, Any]] = []
    dropped_backtracks: list[dict[str, Any]] = []
    for hit in hits:
        hit_drafts, hit_dropped = _backtrack_hit_to_drafts(
            kb, hit, draft_id_start=len(drafts)
        )
        if count_mode and len(hit_drafts) > 1:
            # One counted object contributes one chain to R* (best capture root).
            hit_drafts = hit_drafts[:1]
        drafts.extend(hit_drafts)
        if hit_dropped:
            dropped_backtracks.append(
                {
                    "hit_uri": hit["anchor_uri"],
                    "field": hit["field"],
                    "value": hit["value"],
                    "dropped": hit_dropped,
                }
            )

    trace.append(
        {
            "phase": "backtrack",
            "n_hits": len(hits),
            "n_draft_chains": len(drafts),
            "dropped_support_chain": dropped_backtracks,
            "drafts": [
                {
                    "id": d["id"],
                    "uri": d["uri"],
                    "entity_type": d["entity_type"],
                    "field": d["field"],
                    "value": d["value"],
                    "n_hops": d["n_hops"],
                    "chain": str(d["chain"])[:400],
                }
                for d in drafts
            ],
        }
    )

    flows: list[dict[str, Any]] = []
    possibilities: list[dict[str, Any]] = []
    predicted_answer = ""
    answer_field = ""
    pack_decision: dict[str, Any] = {}
    rationale = ""

    if drafts:
        distinct_values = {_norm_value(d["value"]) for d in drafts}
        if count_mode:
            # Counting question: every distinct qualifying object is required;
            # the graph-derived answer is the number of admitted objects.
            selected_ids = [d["id"] for d in drafts]
            count_value = str(len(drafts))
            pack_why = (
                f"Counting question: {len(drafts)} distinct qualifying object(s) "
                "packed into one all-required set R*; graph-derived answer is the object count."
            )
            flows, possibilities = _build_flows(
                drafts,
                selected_ids=selected_ids,
                answer_value=count_value,
                separate_mode=True,
        intent=intent,
                count_mode=True,
            )
            predicted_answer = count_value
            answer_field = str(flows[0].get("answer_field") or "") if flows else ""
            pack_decision = {
                "mode": "count_all_required",
                "selected_ids": selected_ids,
                "answer_value": count_value,
                "n_objects": len(drafts),
                "why": pack_why,
            }
            rationale = pack_why
        elif len(distinct_values) > 1:
            selected_ids, answer_value, pack_why = _llm_pick_candidates(
                question_text,
                official_answer=official_answer,
                answer_type=answer_type,
                drafts=drafts,
                llm_config=llm_config,
            )
            selected_ids, answer_value = _canonicalize_selected(
                drafts, selected_ids, answer_value
            )
            pack_decision = {
                "mode": "llm_pack_multi_value",
                "selected_ids": selected_ids,
                "answer_value": answer_value,
                "why": pack_why,
            }
            rationale = pack_why
            flows, possibilities = _build_flows(
                drafts,
                selected_ids=selected_ids,
                answer_value=answer_value,
                separate_mode=separate_mode,
                intent=intent,
            )
            predicted_answer = str(answer_value)
            answer_field = str(flows[0].get("answer_field") or "") if flows else ""
        else:
            selected_ids = [d["id"] for d in drafts]
            answer_value = drafts[0]["value"]
            selected_ids, answer_value = _canonicalize_selected(
                drafts, selected_ids, answer_value
            )
            rationale = str(drafts[0].get("why") or "")
            pack_decision = {
                "mode": "all_same_value",
                "selected_ids": selected_ids,
                "answer_value": answer_value,
                "n_distinct_values": 1,
            }
            flows, possibilities = _build_flows(
                drafts,
                selected_ids=selected_ids,
                answer_value=answer_value,
                separate_mode=separate_mode,
                intent=intent,
            )
            predicted_answer = str(answer_value)
            answer_field = str(flows[0].get("answer_field") or "") if flows else ""
        trace.append({"phase": "pack", **pack_decision})
    else:
        pack_decision = {"mode": "no_qualified_entity", "why": "no candidate entity passed answerability + grounding"}
        rationale = "No candidate entity could answer the question with grounded graph facts."
        trace.append({"phase": "pack", **pack_decision})

    answer_match_literal = bool(
        predicted_answer
        and official_answer
        and _match_answer(predicted_answer, official_answer, answer_type)
    )
    answer_match = answer_match_literal
    answer_match_mode = "literal" if answer_match_literal else "none"
    answer_llm_judge: dict[str, Any] | None = None
    if not answer_match_literal and predicted_answer and official_answer:
        try:
            judged = _llm_answer_equivalent(
                llm_config,
        question_text=question_text,
                predicted_answer=predicted_answer,
        official_answer=official_answer,
                answer_type=answer_type,
            )
            answer_llm_judge = judged
            tier = str(judged.get("answer_tier") or "missing").strip().lower()
            answer_match_mode = f"llm_{tier}"
            answer_match = tier == "full"
        except Exception as exc:  # noqa: BLE001
            answer_match_mode = "llm_error"
            answer_llm_judge = {"error": str(exc)[:300]}

    anchors = []
    for f in flows:
        for a in f.get("required_anchors") or []:
            anchors.append(
                {
                    **a,
                    "draft_chain_id": f.get("draft_chain_id"),
                    "chain": str(f.get("chain") or "")[:500],
                }
            )

    row: dict[str, Any] = {
        "question_text": question_text,
        "method": "think-on-graph",
        "resolve_mode": "graph",
        "intent": intent,
        "answer_type": answer_type,
        "separate_mode": separate_mode,
        "predicted_answer": predicted_answer,
        "official_answer": official_answer,
        "answer_match": answer_match,
        "answer_match_literal": answer_match_literal,
        "answer_match_mode": answer_match_mode,
        "answer_llm_judge": answer_llm_judge,
        "n_flows": len(flows),
        "anchor_uri": anchors[0]["uri"] if anchors else "",
        "answer_field": answer_field,
        "anchors": anchors,
        "n_required_anchors": len(anchors),
        "rationale": rationale,
        "pack_ok": bool(flows),
        "seeds": seeds,
        "trace": trace,
        "flows": flows,
        "feasible_possibilities": possibilities,
        "n_candidate_entities": len(candidates),
        "n_candidate_hits": len(hits),
        "n_draft_chains": len(drafts),
        "draft_chains": [
        {
            "id": d["id"],
            "uri": d["uri"],
                "entity_type": d["entity_type"],
                "field": d["field"],
                "value": d["value"],
            "chain": d["chain"],
            }
            for d in drafts
        ],
        "pack_decision": pack_decision,
        "anchor_qualification": {
            "n_hits": len(hits),
            "n_drafts": len(drafts),
            "hits": [
                {
                    "uri": h["anchor_uri"],
                    "entity_type": h["entity_type"],
                    "field": h["field"],
                    "value": h["value"],
                    "why": h["why"],
                }
                for h in hits
            ],
        },
    }

    if generate_reference_steps and flows:
        try:
            from .reference_steps_llm import attach_reference_steps_to_flows

            attach_reference_steps_to_flows(row, llm_config=llm_config)
        except Exception as exc:  # noqa: BLE001
            row["reference_steps_error"] = str(exc)

    return row


# ---------------------------------------------------------------------------
# Compatibility helper used by scripts/enrich_tog_flow_attrs.py
# ---------------------------------------------------------------------------


def enrich_hop_attrs_from_props(
    hops: list[dict[str, Any]],
    *,
    props_by_uri: dict[str, dict[str, Any]],
    answer_field: str = "",
    answer: str = "",
    answer_uri: str = "",
) -> list[dict[str, Any]]:
    """Fill in graph object properties for already materialised hops."""
    out: list[dict[str, Any]] = []
    for hop in hops:
        if not isinstance(hop, dict):
            continue
        hop = dict(hop)
        uri = str(hop.get("entity_id") or "")
        props = props_by_uri.get(uri) or {}
        existing = [
            a for a in (hop.get("attrs") or []) if isinstance(a, dict) and a.get("field")
        ]
        by_field = {str(a.get("field")): dict(a) for a in existing}
        for key, val in _props_for_llm(props, short_cap=200, long_cap=400).items():
            if key not in by_field:
                by_field[key] = {"field": key, "value": val, "how": "graph property", "nexts": []}
        is_answer = bool(answer_uri) and uri == answer_uri
        if is_answer and answer_field and answer:
            by_field[answer_field] = {
                "field": answer_field,
                "value": str(answer)[:240],
                "how": "ToG anchored property",
                "nexts": [],
            }
        ordered: list[dict[str, Any]] = []
        seen: set[str] = set()
        for a in existing:
            f = str(a.get("field") or "")
            if f in by_field and f not in seen:
                item = dict(by_field[f])
                item.setdefault("nexts", [])
                ordered.append(item)
                seen.add(f)
        for f, a in by_field.items():
            if f not in seen:
                item = dict(a)
                item.setdefault("nexts", [])
                ordered.append(item)
                seen.add(f)
        hop["attrs"] = ordered
        out.append(hop)
    return out
