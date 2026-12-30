"""Student lab report: shared process graph + ordered path per question (overlapping nodes allowed)."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from .entity_resolver import artifact_entity_key

NODE_ACTION = "action"
NODE_OBSERVATION = "observation"
NODE_INFERENCE = "inference"

REL_PRODUCES = "produces"
REL_USES = "uses"
REL_SUPPORTS = "supports"
REL_LEADS_TO = "leadsTo"

_SCHEMA = "student-process-graph/1"


def _norm_key(text: str) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip().lower())
    return t[:120]


def _nid(prefix: str, text: str) -> str:
    h = hashlib.md5(_norm_key(text).encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{h}"


def _source_from(src: dict[str, Any] | None) -> dict[str, Any]:
    s = src or {}
    return {
        "kind": s.get("kind") or "unknown",
        "section": s.get("section") or "",
        "text_quote": (s.get("text_quote") or "")[:200],
        "figure_refs": list(s.get("figure_refs") or []),
        "note": (s.get("note") or "")[:200],
        "verified": bool(s.get("verified")),
    }


class _GraphBuilder:
    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []
        self._registry: dict[tuple[str, str], str] = {}

    def _add_node(
        self,
        *,
        ntype: str,
        label: str,
        scope: str,
        source: dict[str, Any] | None = None,
        facts: list[str] | None = None,
        entity_key: str | None = None,
        dedupe_scope: str | None = None,
        properties: dict[str, str] | None = None,
    ) -> str:
        if ntype == NODE_OBSERVATION and entity_key:
            key = (ntype, entity_key)
        elif ntype == NODE_ACTION and dedupe_scope:
            key = (ntype, _norm_key(label), dedupe_scope)
        else:
            key = (ntype, _norm_key(label))
        if key in self._registry and self._registry[key] in self.nodes:
            nid = self._registry[key]
            node = self.nodes[nid]
            scopes = set(node.get("scopes") or [node.get("scope", "")])
            scopes.add(scope)
            node["scopes"] = sorted(scopes)
            if ntype == NODE_OBSERVATION:
                old_facts = set(node.get("facts") or [])
                new_facts = set(facts or [])
                if new_facts - old_facts:
                    node["facts"] = sorted(old_facts | new_facts)
                if properties:
                    merged = dict(node.get("properties") or {})
                    merged.update(properties)
                    node["properties"] = merged
            if entity_key:
                node["entity_key"] = entity_key
            elif ntype == NODE_OBSERVATION:
                ek = artifact_entity_key(label, facts)
                if ek:
                    node["entity_key"] = ek
                old_src = node.get("source") or {}
                new_src = _source_from(source)
                old_figs = set(old_src.get("figure_refs") or [])
                new_figs = set(new_src.get("figure_refs") or [])
                merged_figs = sorted(old_figs | new_figs)
                if merged_figs:
                    old_src = dict(old_src)
                    old_src["figure_refs"] = merged_figs
                    node["source"] = old_src
                if "=" in label and "=" not in str(node.get("label") or ""):
                    node["label"] = label.strip()
            return nid

        prefix = {"global": "g", "action": "a", "observation": "o", "inference": "i"}.get(
            scope if scope == "global" else ntype, "n"
        )
        if scope.startswith("Q"):
            prefix = f"q{scope[1:]}_{ntype[0]}"
        nid = _nid(prefix, label)
        while nid in self.nodes:
            nid = nid + "x"

        self.nodes[nid] = {
            "id": nid,
            "type": ntype,
            "label": label.strip(),
            "scope": scope,
            "scopes": [scope],
            "source": _source_from(source),
            "facts": list(facts or []),
            "entity_key": entity_key or "",
            "properties": dict(properties or {}),
        }
        self._registry[key] = nid
        return nid

    def _edge(self, fr: str, to: str, relation: str) -> None:
        if not fr or not to or fr == to:
            return
        sig = (fr, to, relation)
        if any(e["from"] == fr and e["to"] == to and e["relation"] == relation for e in self.edges):
            return
        self.edges.append({"from": fr, "to": to, "relation": relation})

    def add_quad(
        self,
        quad: dict[str, Any],
        *,
        scope: str,
    ) -> tuple[str | None, list[str], str | None]:
        """purpose→action, intermediates→observations, analysis→inference."""
        sources = quad.get("sources") or {}
        action_id = None
        obs_ids: list[str] = []

        purpose = (quad.get("purpose") or "").strip()
        if purpose:
            action_id = self._add_node(
                ntype=NODE_ACTION,
                label=purpose,
                scope=scope,
                source=sources.get("purpose"),
            )

        for i, inter in enumerate(quad.get("intermediates") or []):
            text = str(inter).strip()
            if not text:
                continue
            src_list = sources.get("intermediates") or []
            src = src_list[i] if i < len(src_list) else {}
            facts = re.findall(
                r"[\w.+-]+@[\w.-]+\.\w+|\b[a-f0-9]{32}\b|\b103[68]\b|587|\.docx",
                text,
                re.I,
            )
            oid = self._add_node(
                ntype=NODE_OBSERVATION,
                label=text,
                scope=scope,
                source=src,
                facts=facts,
            )
            obs_ids.append(oid)
            if obs_ids[:-1]:
                self._edge(obs_ids[-2], oid, REL_PRODUCES)
            elif action_id:
                self._edge(action_id, oid, REL_PRODUCES)

        inference_id = None
        analysis = (quad.get("analysis") or "").strip()
        if analysis:
            inference_id = self._add_node(
                ntype=NODE_INFERENCE,
                label=analysis,
                scope=scope,
                source=sources.get("analysis"),
            )
            for oid in obs_ids:
                self._edge(oid, inference_id, REL_SUPPORTS)

        return action_id, obs_ids, inference_id


def build_process_graph_from_extraction(extraction: dict[str, Any]) -> dict[str, Any]:
    """Build shared graph + ordered chain per question from ingest extraction."""
    gb = _GraphBuilder()

    g_action, g_obs, g_inf = gb.add_quad(
        extraction.get("global_process_quad") or {},
        scope="global",
    )

    per_q: dict[int, dict[str, Any]] = {}
    for q in extraction.get("questions") or []:
        idx = int(q.get("index", 0))
        if idx < 1 or idx > 8:
            continue
        scope = f"Q{idx}"
        quad = q.get("process_quad") or {}
        a_id, o_ids, i_id = gb.add_quad(quad, scope=scope)

        ordered: list[str] = []
        seen: set[str] = set()

        def _push(nid: str | None) -> None:
            if nid and nid not in seen:
                ordered.append(nid)
                seen.add(nid)

        # Global upstream: if this question shares screenshots/filtered SMTP with global, insert shared nodes at chain start
        q_figs = set()
        for src in (quad.get("sources") or {}).values():
            if isinstance(src, dict):
                q_figs.update(src.get("figure_refs") or [])
            elif isinstance(src, list):
                for item in src:
                    if isinstance(item, dict):
                        q_figs.update(item.get("figure_refs") or [])

        g_quad = extraction.get("global_process_quad") or {}
        g_figs: set[str] = set()
        for src in (g_quad.get("sources") or {}).values():
            if isinstance(src, dict):
                g_figs.update(src.get("figure_refs") or [])
            elif isinstance(src, list):
                for item in src:
                    if isinstance(item, dict):
                        g_figs.update(item.get("figure_refs") or [])

        if g_figs & q_figs or idx <= 2:
            _push(g_action)
            for oid in g_obs:
                _push(oid)

        _push(a_id)
        for oid in o_ids:
            _push(oid)
        _push(i_id)

        per_q[idx] = {
            "index": idx,
            "answer": (q.get("text_answer") or "").strip(),
            "ordered_node_ids": ordered,
            "action_id": a_id,
            "observation_ids": o_ids,
            "inference_id": i_id,
        }

    nodes = list(gb.nodes.values())
    shared = [
        n["id"]
        for n in nodes
        if len(n.get("scopes") or []) > 1
        or (
            n.get("scope") == "global"
            and any(
                n["id"] in (per_q[i].get("ordered_node_ids") or [])
                for i in per_q
                if i != int(n.get("scope", "Q0")[1:] if str(n.get("scope", "")).startswith("Q") else 0)
            )
        )
    ]
    # Nodes appearing in multiple chains
    use_count: dict[str, int] = {}
    for qc in per_q.values():
        for nid in qc.get("ordered_node_ids") or []:
            use_count[nid] = use_count.get(nid, 0) + 1
    shared = sorted(nid for nid, c in use_count.items() if c >= 2)

    validations = {
        str(idx): validate_question_chain(qc, gb.nodes, gb.edges, q_index=idx)
        for idx, qc in per_q.items()
    }

    summary = summarize_process_graph(nodes, per_q, validations, shared)
    summary["edge_count"] = len(gb.edges)

    return {
        "schema": _SCHEMA,
        "student_id": extraction.get("student_id", ""),
        "student_name": extraction.get("student_name", ""),
        "source_file": extraction.get("source_file", ""),
        "nodes": nodes,
        "edges": gb.edges,
        "question_chains": {str(k): v for k, v in per_q.items()},
        "shared_node_ids": shared,
        "validation": validations,
        "summary": summary,
    }


def _split_context_and_specific(
    ordered: list[str],
    nodes: dict[str, dict[str, Any]],
    q_index: int,
) -> tuple[list[str], list[str]]:
    """Shared global prefix + question-specific suffix."""
    q_scope = f"Q{q_index}"
    split_at = len(ordered)
    for i, nid in enumerate(ordered):
        n = nodes.get(nid, {})
        scopes = n.get("scopes") or [n.get("scope", "")]
        if q_scope in scopes or n.get("scope") == q_scope:
            split_at = i
            break
    return ordered[:split_at], ordered[split_at:]


def _chain_node_holds_answer(n: dict[str, Any], answer: str, q_index: int) -> bool:
    """Check whether a node carries the answer for the question (consistent with prov chain construction)."""
    src = n.get("source") or {}
    blob = " ".join(
        p
        for p in (
            n.get("label") or "",
            " ".join(n.get("facts") or []),
            src.get("text_quote") or "",
            src.get("note") or "",
        )
        if p
    ).lower()
    ans = answer.lower().strip()
    if q_index == 4:
        return bool(re.search(r"passport|护照", blob, re.I)) and bool(
            re.search(r"bathing|泳装|泳衣", blob, re.I)
        )
    if q_index in (6, 8):
        md5s = re.findall(r"\b[a-f0-9]{32}\b", ans, re.I)
        if md5s:
            return md5s[0].lower() in blob
    return ans in blob or any(part.strip() in blob for part in ans.split("、"))


def chain_step_reachable(
    prev: str,
    curr: str,
    nodes: dict[str, dict[str, Any]],
    edge_set: set[tuple[str, str, str]],
    *,
    edges: list[dict[str, Any]] | None = None,
) -> bool:
    """Whether adjacent chain steps can connect: entity→uses→action→produces→entity (uses may connect multiple entities)."""
    producers_of: dict[str, set[str]] = {nid: set() for nid in nodes}
    users_of: dict[str, set[str]] = {nid: set() for nid in nodes}
    if edges:
        for e in edges:
            if e.get("relation") == REL_PRODUCES:
                producers_of.setdefault(e["to"], set()).add(e["from"])
            elif e.get("relation") == REL_USES:
                users_of.setdefault(e["to"], set()).add(e["from"])
    else:
        for f, t, r in edge_set:
            if r == REL_PRODUCES:
                producers_of.setdefault(t, set()).add(f)
            elif r == REL_USES:
                users_of.setdefault(t, set()).add(f)
    if (
        (prev, curr, REL_PRODUCES) in edge_set
        or (prev, curr, REL_SUPPORTS) in edge_set
        or (curr, prev, REL_USES) in edge_set
    ):
        return True
    pt, ct = nodes[prev]["type"], nodes[curr]["type"]
    if pt == NODE_OBSERVATION and ct == NODE_OBSERVATION:
        if producers_of.get(prev, set()) & producers_of.get(curr, set()):
            return True
        if users_of.get(prev, set()) & users_of.get(curr, set()):
            return True
        if producers_of.get(prev, set()) & users_of.get(curr, set()):
            return True
    if pt == NODE_OBSERVATION and ct == NODE_ACTION:
        return (curr, prev, REL_USES) in edge_set
    if pt == NODE_ACTION and ct == NODE_OBSERVATION:
        return (prev, curr, REL_PRODUCES) in edge_set
    return False


def _resolve_chain_node_id(
    label: str,
    ntype: str,
    nodes: dict[str, dict[str, Any]],
    node_block: dict[str, int],
    prefer_block: int,
    taken: set[str],
    *,
    properties: dict[str, Any] | None = None,
) -> str | None:
    props = {str(k): str(v) for k, v in (properties or {}).items() if v is not None}
    canon = str(props.get("canonical_key") or "").strip()
    if canon:
        for nid, node in nodes.items():
            if node.get("type") != ntype or nid in taken:
                continue
            np = node.get("properties") or {}
            if str(np.get("canonical_key") or "") == canon or node.get("entity_key") == canon:
                return nid

    for key in ("filename", "email", "value", "figure"):
        val = props.get(key, "").strip().lower()
        if not val:
            continue
        scored: list[tuple[int, int, str]] = []
        for nid, node in nodes.items():
            if node.get("type") != ntype or nid in taken:
                continue
            np = node.get("properties") or {}
            blob = (node.get("label") or "").lower()
            if str(np.get(key) or "").strip().lower() == val or val in blob:
                bi = node_block.get(nid, 0)
                scored.append((abs(bi - prefer_block), bi, nid))
        if scored:
            scored.sort()
            return scored[0][2]

    lab = (label or "").strip().lower()
    if not lab:
        return None
    scored: list[tuple[int, int, str]] = []
    for nid, node in nodes.items():
        if node.get("type") != ntype or nid in taken:
            continue
        blob = (node.get("label") or "").lower()
        if lab not in blob and blob not in lab:
            ek = str(node.get("entity_key") or "").lower()
            if lab not in ek and ek not in lab:
                continue
        bi = node_block.get(nid, 0)
        scored.append((abs(bi - prefer_block), bi, nid))
    if not scored:
        return None
    scored.sort()
    return scored[0][2]


def _chain_entity_ids_from_entry(
    entry: dict[str, Any],
    action_id: str,
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    bucket: str,
    relation: str,
) -> list[str]:
    """Resolve entity ids from the action's edges with the specified relation, following process_chain entry order (semantically consistent)."""
    if not action_id:
        return []
    want_keys: list[str] = []
    for ent in entry.get(bucket) or []:
        if not isinstance(ent, dict):
            continue
        props = ent.get("properties") if isinstance(ent.get("properties"), dict) else {}
        ck = str(props.get("canonical_key") or "").strip()
        if ck:
            want_keys.append(ck)
    if not want_keys:
        return []
    by_key: dict[str, str] = {}
    for e in edges:
        if e.get("from") != action_id or e.get("relation") != relation:
            continue
        nid = e["to"]
        node = nodes.get(nid) or {}
        nprops = node.get("properties") or {}
        ck = str(nprops.get("canonical_key") or node.get("entity_key") or "").strip()
        if ck and ck not in by_key:
            by_key[ck] = nid
    return [by_key[k] for k in want_keys if k in by_key]


def build_global_timeline_chain(
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    node_block: dict[str, int],
    *,
    process_chain: list[dict[str, Any]] | None = None,
    span_to_block: dict[str, int] | None = None,
) -> dict[str, Any]:
    """
    Global timeline chain: entity →(uses)→ action →(produces)→ entity, connected by order.
    Each step's uses may contain multiple entities; flat_node_ids is a linear expansion for visualization.
    """
    span_to_block = span_to_block or {}
    segments: list[dict[str, Any]] = []
    taken_actions: set[str] = set()

    if process_chain:
        for entry in sorted(process_chain, key=lambda e: e.get("order", 0)):
            sid = str(entry.get("span_id") or "")
            gids = entry.get("_graph_ids") or {}
            if entry.get("semantic_sync") and gids.get("action_id"):
                action_id = str(gids["action_id"])
                uses_ids = list(gids.get("uses_ids") or [])
                produces_ids = list(gids.get("produces_ids") or [])
                screenshot_ids = list(gids.get("screenshot_ids") or [])
            else:
                bi = span_to_block.get(sid, 0)
                action_id = _resolve_chain_node_id(
                    str(entry.get("action") or ""),
                    NODE_ACTION,
                    nodes,
                    node_block,
                    bi,
                    taken_actions,
                )
                if action_id:
                    taken_actions.add(action_id)
                if gids.get("action_id"):
                    action_id = gids["action_id"]
                uses_ids = list(gids.get("uses_ids") or [])
                produces_ids = list(gids.get("produces_ids") or [])
                screenshot_ids = list(gids.get("screenshot_ids") or [])
                if not uses_ids:
                    for u in entry.get("uses") or []:
                        if isinstance(u, dict):
                            lab = u.get("label")
                            uprops = u.get("properties")
                        else:
                            lab, uprops = str(u), None
                        oid = _resolve_chain_node_id(
                            lab,
                            NODE_OBSERVATION,
                            nodes,
                            node_block,
                            bi,
                            set(),
                            properties=uprops if isinstance(uprops, dict) else None,
                        )
                        if oid and oid not in uses_ids:
                            uses_ids.append(oid)
                if not produces_ids:
                    for p in entry.get("produces") or []:
                        if isinstance(p, dict):
                            lab = p.get("label")
                            pprops = p.get("properties")
                        else:
                            lab, pprops = str(p), None
                        oid = _resolve_chain_node_id(
                            lab,
                            NODE_OBSERVATION,
                            nodes,
                            node_block,
                            bi,
                            set(),
                            properties=pprops if isinstance(pprops, dict) else None,
                        )
                        if oid and oid not in produces_ids:
                            produces_ids.append(oid)
                if not screenshot_ids:
                    for sh in entry.get("screenshot_evidence") or []:
                        if isinstance(sh, dict):
                            lab = sh.get("label")
                            sprops = sh.get("properties")
                        else:
                            lab, sprops = str(sh), None
                        oid = _resolve_chain_node_id(
                            lab,
                            NODE_OBSERVATION,
                            nodes,
                            node_block,
                            bi,
                            set(),
                            properties=sprops if isinstance(sprops, dict) else None,
                        )
                        if oid and oid not in screenshot_ids:
                            screenshot_ids.append(oid)
            segments.append(
                {
                    "order": int(entry.get("order") or len(segments) + 1),
                    "span_id": sid,
                    "uses_entity_ids": uses_ids,
                    "action_id": action_id or "",
                    "produces_entity_ids": produces_ids,
                    "screenshot_entity_ids": screenshot_ids,
                }
            )
    else:
        actions = sorted(
            [n for n in nodes.values() if n.get("type") == NODE_ACTION],
            key=lambda n: node_block.get(n["id"], 0),
        )
        for i, act in enumerate(actions, 1):
            aid = act["id"]
            uses_ids = sorted(
                {
                    e["to"]
                    for e in edges
                    if e["from"] == aid and e.get("relation") == REL_USES
                },
                key=lambda x: node_block.get(x, 0),
            )
            produces_ids = sorted(
                {
                    e["to"]
                    for e in edges
                    if e["from"] == aid and e.get("relation") == REL_PRODUCES
                },
                key=lambda x: node_block.get(x, 0),
            )
            segments.append(
                {
                    "order": i,
                    "span_id": "",
                    "uses_entity_ids": uses_ids,
                    "action_id": aid,
                    "produces_entity_ids": produces_ids,
                }
            )

    flat: list[str] = []
    direct_edges: list[dict[str, str]] = []
    for seg in segments:
        aid = seg.get("action_id") or ""
        for uid in seg.get("uses_entity_ids") or []:
            direct_edges.append({"from": aid, "to": uid, "relation": REL_USES})
        for pid in seg.get("produces_entity_ids") or []:
            direct_edges.append({"from": aid, "to": pid, "relation": REL_PRODUCES})
        # Evidence screenshots: action produces screenshots (not uses)
        for sid in seg.get("screenshot_entity_ids") or []:
            direct_edges.append({"from": aid, "to": sid, "relation": REL_PRODUCES})
        flat.extend(seg["uses_entity_ids"])
        if aid:
            flat.append(aid)
        flat.extend(seg["produces_entity_ids"])
        flat.extend(seg.get("screenshot_entity_ids") or [])

    validation = validate_global_timeline_chain(segments, direct_edges, nodes, edges)
    return {
        "segments": segments,
        "flat_node_ids": flat,
        "direct_edges": direct_edges,
        "validation": validation,
    }


def validate_global_timeline_chain(
    segments: list[dict[str, Any]],
    direct_edges: list[dict[str, str]],
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate that each step has only direct action↔entity edges, with no cross-entity/cross-operation stray connections."""
    issues: list[str] = []
    edge_set = {(e["from"], e["to"], e["relation"]) for e in edges}
    graph_direct = {
        (e["from"], e["to"], e["relation"]) for e in direct_edges if e.get("from") and e.get("to")
    }

    for seg in segments:
        order = seg.get("order")
        aid = seg.get("action_id") or ""
        if not aid:
            issues.append(f"Step {order} is missing an action node")
            continue
        if not seg.get("uses_entity_ids") and not seg.get("produces_entity_ids"):
            issues.append(f"Step {order} action has no uses objects")
        for uid in seg.get("uses_entity_ids") or []:
            if (aid, uid, REL_USES) not in edge_set:
                issues.append(
                    f"Step {order} is missing uses: {nodes.get(aid, {}).get('label', '')[:24]}"
                )
        for pid in seg.get("produces_entity_ids") or []:
            if (aid, pid, REL_PRODUCES) not in edge_set:
                issues.append(
                    f"Step {order} is missing produces: {nodes.get(pid, {}).get('label', '')[:24]}"
                )
        for sid in seg.get("screenshot_entity_ids") or []:
            if (aid, sid, REL_PRODUCES) not in edge_set:
                issues.append(
                    f"Step {order} is missing screenshot evidence: {nodes.get(sid, {}).get('label', '')[:24]}"
                )

    for de in direct_edges:
        fr, to, rel = de.get("from"), de.get("to"), de.get("relation")
        if not fr or not to:
            continue
        if (fr, to, rel) not in edge_set:
            issues.append(
                f"Missing direct edge {rel}: {nodes.get(fr, {}).get('label', fr)[:20]} → "
                f"{nodes.get(to, {}).get('label', to)[:20]}"
            )

    return {
        "valid": not issues,
        "issues": issues,
        "step_count": len(segments),
        "direct_edge_count": len(graph_direct),
    }


_SPAN_REF_RE = re.compile(r"t_\d+")


def _semantic_ref_matches_answer(
    ref: dict[str, Any],
    answer: str,
    q_index: int,
    *,
    trust_tags: bool = True,
) -> bool:
    if not isinstance(ref, dict):
        return False
    if trust_tags:
        afq = ref.get("answer_for_questions") or []
        if afq and q_index in afq:
            return True
    return _semantic_ref_matches_answer_content(ref, answer, q_index)


def _semantic_ref_matches_answer_content(
    ref: dict[str, Any],
    answer: str,
    q_index: int,
) -> bool:
    """Match report answers by entity content, ignoring existing answer_for_questions tags."""
    if not isinstance(ref, dict) or not answer:
        return False
    virtual = {
        "label": str(ref.get("name") or ref.get("label") or ""),
        "properties": {"canonical_key": str(ref.get("canonical_key") or "")},
        "facts": [],
        "source": {"note": str(ref.get("detail") or "")},
    }
    if _chain_node_holds_answer(virtual, answer, q_index):
        return True
    ck = str(ref.get("canonical_key") or "")
    ans_l = answer.lower().strip()
    if ck.startswith("email:"):
        em = ck.split(":", 1)[1].lower()
        if em in ans_l or ans_l in em:
            return True
    if ck.startswith("md5:"):
        h = ck.split(":", 1)[1].lower()
        if h in ans_l:
            return True
    if ck.startswith(("cred:", "password:")):
        pw = ck.split(":", 1)[1]
        if pw.lower() in ans_l or ans_l in pw.lower():
            return True
    if ck.startswith("file:"):
        fn = ck.split(":", 1)[1].lower()
        if fn in ans_l:
            return True
    return False


_MD5_IN_TEXT = re.compile(r"\b[a-f0-9]{32}\b", re.I)


def _infer_semantic_entry_type(entry: dict[str, Any]) -> str:
    ck = str(entry.get("canonical_key") or "")
    kind = str(entry.get("kind") or "")
    name = str(entry.get("name") or entry.get("answer") or "")
    blob = f"{ck} {kind} {name}".lower()
    if ck.startswith(("cred:", "password:")) or kind in ("口令", "password"):
        return "password"
    if ck.startswith("email:") or kind == "邮箱" or "@" in name:
        return "email"
    if ck.startswith("md5:") or _MD5_IN_TEXT.search(name):
        return "md5"
    if ck.startswith("file:") and (".docx" in blob or ".doc" in blob):
        return "filename"
    if ck.startswith("place:") or "location" in ck or kind in ("地点", "location"):
        return "location"
    if kind in ("物品", "item") or (
        re.search(r"passport|护照", blob, re.I) and re.search(r"bathing|泳|泳衣", blob, re.I)
    ):
        return "item_pair"
    return "text"


def _build_semantic_type_slots(question_specs: dict[int, dict[str, str]]) -> dict[str, list[int]]:
    from .question_spec_utils import question_indices

    slots: dict[str, list[int]] = {
        "password": [],
        "item_pair": [],
        "filename": [],
        "location": [],
        "email": [],
        "md5": [],
    }
    for i in question_indices(question_specs):
        at = (question_specs.get(i, {}).get("answer_type") or "text").strip().lower()
        if at == "password":
            slots["password"].append(i)
        elif at == "item_pair":
            slots["item_pair"].append(i)
        elif at == "filename":
            slots["filename"].append(i)
        elif at == "location":
            slots["location"].append(i)
        elif at == "md5":
            slots["md5"].append(i)
        elif at in ("email", "text") and i in (1, 3):
            slots["email"].append(i)
    for key in slots:
        slots[key] = sorted(set(slots[key]))
    return slots


def _report_text_chunks(graph: dict[str, Any]) -> list[str]:
    """Collect raw report text blocks stored on the process-graph."""
    chunks: list[str] = []
    for key in ("fused_steps", "text_spans", "segments"):
        for item in graph.get(key) or []:
            if not isinstance(item, dict):
                continue
            for field in ("fused_narrative", "text"):
                t = str(item.get(field) or "").strip()
                if t:
                    chunks.append(t)
    return chunks


_LABELED_REPORT_PATTERNS: list[tuple[int, re.Pattern[str]]] = [
    (1, re.compile(r"Ann(?:的)?(?:电邮|邮件)(?:地址)?[：:<>\s]+([^\n<>]+)", re.I)),
    (2, re.compile(r"(?:Ann(?:的)?)?(?:邮箱)?(?:口令|密码)[：:\s]+(\S+)", re.I)),
    (3, re.compile(r"情人(?:的)?(?:电邮|邮件)(?:地址)?[：:\s]+([^\n<>]+)", re.I)),
    (4, re.compile(r"携带的两个东西[：:\s]+(.+?)(?:\.?\s*附件名称|$)", re.I)),
    (5, re.compile(r"附件名称[：:\s]+([\w.-]+\.\w+)", re.I)),
    (6, re.compile(r"附件\s*md5[^：:\n]*[：:]\s*([a-f0-9]{32})", re.I)),
    (7, re.compile(r"约会地点[：:\s]+([^\n]+)", re.I)),
    (8, re.compile(r"图片\s*的?\s*md5[^：:\n]*[：:]\s*([a-f0-9]{32})", re.I)),
]


def extract_report_answers_from_graph(graph: dict[str, Any]) -> dict[int, str]:
    """Parse labeled answer lines from fused_steps / text_spans (report ground truth)."""
    answers: dict[int, str] = {}
    for chunk in _report_text_chunks(graph):
        for q, pat in _LABELED_REPORT_PATTERNS:
            m = pat.search(chunk)
            if not m:
                continue
            val = m.group(1).strip().strip("<>").strip()
            if q == 4:
                val = re.sub(r"\s*附件名称.*$", "", val, flags=re.I).strip(" .，,")
            if val and q not in answers:
                answers[q] = val
    return answers


def _collect_md5_by_question(
    semantic_steps: list[dict[str, Any]],
) -> dict[int, str]:
    """Map MD5 hashes to Q6/Q8 using obtain metadata (not alphabetical order)."""
    assigned: dict[int, str] = {}
    for step in semantic_steps:
        for ref in step.get("obtains") or []:
            if not isinstance(ref, dict):
                continue
            blob = " ".join(
                str(ref.get(p) or "")
                for p in ("name", "detail", "canonical_key", "kind")
            )
            hashes = re.findall(r"\b[a-f0-9]{32}\b", blob, re.I)
            if not hashes:
                continue
            h = hashes[0].lower()
            hint = _md5_question_hint(ref)
            if hint and hint not in assigned:
                assigned[hint] = h
    return assigned


def _collect_semantic_answer_candidates(understanding: dict[str, Any]) -> list[dict[str, Any]]:
    steps = understanding.get("semantic_steps") or []
    order_by_sid = {str(s.get("span_id") or ""): int(s.get("order") or 0) for s in steps}
    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, Any]] = []

    def _add(entry: dict[str, Any], span_id: str) -> None:
        ck = str(entry.get("canonical_key") or "")
        name = str(entry.get("name") or entry.get("answer") or "")
        key = (span_id, ck, name.lower())
        if key in seen:
            return
        seen.add(key)
        out.append(
            {
                "span_id": span_id,
                "canonical_key": ck,
                "name": name,
                "answer": str(entry.get("answer") or name),
                "kind": str(entry.get("kind") or ""),
                "detail": str(entry.get("detail") or ""),
                "order": order_by_sid.get(span_id, 9999),
            }
        )

    for qa in understanding.get("question_answers") or []:
        if isinstance(qa, dict):
            _add(qa, str(qa.get("span_id") or ""))
    for step in steps:
        sid = str(step.get("span_id") or "")
        for ref in step.get("obtains") or []:
            if isinstance(ref, dict):
                _add(ref, sid)
    out.sort(key=lambda c: (c["order"], c["span_id"], c.get("canonical_key") or ""))
    return out


def _clear_obtain_question_tags(understanding: dict[str, Any]) -> None:
    for step in understanding.get("semantic_steps") or []:
        for ref in step.get("obtains") or []:
            if isinstance(ref, dict):
                ref.pop("answer_for_questions", None)


def _obtain_matches_question_ref(
    ref: dict[str, Any],
    *,
    ck: str,
    name: str,
    answer: str,
    q: int,
) -> bool:
    if not isinstance(ref, dict):
        return False
    rck = str(ref.get("canonical_key") or "").strip()
    rname = str(ref.get("name") or "").strip()
    rname_l = rname.lower()
    name_l = name.lower().strip()
    ans = (answer or name or "").strip()
    if ck and rck == ck:
        return True
    if name_l and (name_l == rname_l or name_l in rname_l or rname_l in name_l):
        return True
    if ans and _semantic_ref_matches_answer_content(ref, ans, q):
        return True
    return False


def _tag_obtain_for_question(
    understanding: dict[str, Any],
    span_id: str,
    ck: str,
    name: str,
    q: int,
    *,
    answer: str = "",
) -> None:
    steps = understanding.get("semantic_steps") or []
    preferred = [s for s in steps if str(s.get("span_id") or "") == span_id]
    for step in preferred + [s for s in steps if s not in preferred]:
        for ref in step.get("obtains") or []:
            if not _obtain_matches_question_ref(ref, ck=ck, name=name, answer=answer, q=q):
                continue
            afq = list(ref.get("answer_for_questions") or [])
            if q not in afq:
                afq.append(q)
            ref["answer_for_questions"] = sorted(set(afq))
            return


def sync_question_answers_to_obtains(understanding: dict[str, Any]) -> None:
    """Sync question_answers to matching obtains across all semantic_steps."""
    qas = understanding.get("question_answers") or []
    if not qas:
        return
    for qa in qas:
        if not isinstance(qa, dict):
            continue
        q = int(qa.get("question") or 0)
        if q <= 0:
            continue
        ck = str(qa.get("canonical_key") or "").strip()
        name = str(qa.get("name") or qa.get("answer") or "").strip()
        ans = str(qa.get("answer") or name).strip()
        for step in understanding.get("semantic_steps") or []:
            for ref in step.get("obtains") or []:
                if not _obtain_matches_question_ref(ref, ck=ck, name=name, answer=ans, q=q):
                    continue
                afq = list(ref.get("answer_for_questions") or [])
                if q not in afq:
                    afq.append(q)
                ref["answer_for_questions"] = sorted(set(afq))


def reconcile_semantic_question_answers(
    understanding: dict[str, Any],
    *,
    question_specs: dict[int, dict[str, str]] | None = None,
    report_answers: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Reconcile question_answers and obtains question-number tags using report answers and answer_type slots."""
    pu = dict(understanding or {})
    if not pu.get("semantic_steps"):
        return pu

    specs = question_specs or {i: {} for i in range(1, 9)}
    report_answers = {int(k): (v or "").strip() for k, v in (report_answers or {}).items() if (v or "").strip()}
    cands = _collect_semantic_answer_candidates(pu)
    if not cands:
        return pu

    _clear_obtain_question_tags(pu)
    type_slots = _build_semantic_type_slots(specs)
    assignments: dict[int, dict[str, Any]] = {}
    used: set[int] = set()

    for q in sorted(report_answers):
        ans = report_answers[q]
        for i, cand in enumerate(cands):
            if i in used:
                continue
            if _semantic_ref_matches_answer_content(cand, ans, q):
                assignments[q] = cand
                used.add(i)
                break

    by_type: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for i, cand in enumerate(cands):
        if i in used:
            continue
        sem = _infer_semantic_entry_type(cand)
        by_type.setdefault(sem, []).append((i, cand))

    _assign_by_type_slots(type_slots, by_type, assignments, used)

    qas: list[dict[str, Any]] = []
    for q in sorted(assignments):
        cand = assignments[q]
        sid = str(cand.get("span_id") or "")
        ck = str(cand.get("canonical_key") or "")
        ans_text = report_answers.get(q) or str(cand.get("answer") or cand.get("name") or "")
        name = str(cand.get("name") or ans_text)[:160]
        entry: dict[str, Any] = {
            "question": q,
            "span_id": sid,
            "name": name,
            "answer": ans_text[:160],
        }
        if ck:
            entry["canonical_key"] = ck
        qas.append(entry)
        _tag_obtain_for_question(pu, sid, ck, name, q, answer=ans_text)

    if qas:
        pu["question_answers"] = qas
    sync_question_answers_to_obtains(pu)
    return pu


def _md5_question_hint(entry: dict[str, Any]) -> int | None:
    blob = " ".join(
        str(entry.get(p) or "")
        for p in ("detail", "name", "answer", "canonical_key", "kind")
    ).lower()
    if re.search(r"pcap|抓包文件|capture file", blob):
        return None
    if re.search(r"嵌入|图片|image|地图|embedded|photo", blob):
        return 8
    if re.search(r"附件|attachment|docx|secretrendezvous|文件 md5|附件 md5", blob):
        return 6
    return None


def _email_question_hint(entry: dict[str, Any]) -> int | None:
    """Map email entities to Q1 (Ann) vs Q3 (lover) using SMTP role hints."""
    blob = " ".join(
        str(entry.get(p) or "")
        for p in ("detail", "name", "answer", "canonical_key", "kind")
    ).lower()
    ck = str(entry.get("canonical_key") or "").lower()
    if "sneakyg33k" in ck or "sneakyg33k" in blob:
        return 1
    if "mistersecretx" in ck or "mistersecretx" in blob:
        return 3
    if re.search(r"mail from|发件|sender|from.*ann|ann.*发", blob):
        return 1
    if re.search(r"rcpt|收件|情人|secret|lover|mister", blob):
        return 3
    return None


def _assign_by_type_slots(
    type_slots: dict[str, list[int]],
    by_type: dict[str, list[tuple[int, dict[str, Any]]]],
    assignments: dict[int, dict[str, Any]],
    used: set[int],
) -> None:
    for sem_type, q_indices in type_slots.items():
        pool = by_type.get(sem_type, [])
        if sem_type == "md5":
            for i, cand in pool:
                if i in used:
                    continue
                hint = _md5_question_hint(cand)
                if hint and hint in q_indices and hint not in assignments:
                    assignments[hint] = cand
                    used.add(i)
        if sem_type == "email":
            for i, cand in pool:
                if i in used:
                    continue
                hint = _email_question_hint(cand)
                if hint and hint in q_indices and hint not in assignments:
                    assignments[hint] = cand
                    used.add(i)
        for q, (i, cand) in zip(q_indices, pool):
            if q in assignments or i in used:
                continue
            assignments[q] = cand
            used.add(i)


def _node_entity_key(node: dict[str, Any]) -> str:
    props = node.get("properties") or {}
    return str(node.get("entity_key") or props.get("canonical_key") or "").strip()


def _resolve_answer_node_ids_from_semantic_annotations(
    q_index: int,
    answer: str,
    *,
    question_answers: list[dict[str, Any]] | None,
    semantic_steps: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    nodes: dict[str, dict[str, Any]],
    inferences: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Prefer LLM semantic question_answers / answer_for_questions to resolve answer graph nodes."""
    ids: list[str] = []
    by_span = {str(s.get("span_id") or ""): s for s in segments if s.get("span_id")}

    def _match_produces(seg: dict[str, Any], ck: str, name: str) -> list[str]:
        found: list[str] = []
        for pid in seg.get("produces_entity_ids") or []:
            node = nodes.get(pid) or {}
            nek = _node_entity_key(node)
            if ck and nek == ck:
                found.append(pid)
            elif name and _chain_node_holds_answer(node, name, q_index):
                found.append(pid)
            elif answer and _chain_node_holds_answer(node, answer, q_index):
                found.append(pid)
        return found

    for qa in question_answers or []:
        if int(qa.get("question") or 0) != q_index:
            continue
        sid = str(qa.get("span_id") or "").strip()
        ck = str(qa.get("canonical_key") or "").strip()
        name = str(qa.get("name") or qa.get("answer") or answer or "").strip()
        if sid and sid in by_span:
            ids.extend(_match_produces(by_span[sid], ck, name))
        if not ids:
            for seg in reversed(segments):
                if sid and str(seg.get("span_id") or "") != sid:
                    continue
                ids.extend(_match_produces(seg, ck, name))
                if ids:
                    break
        if not ids and sid:
            inf_nid = _resolve_inference_node_id(sid, nodes, inferences=inferences)
            if inf_nid:
                node = nodes.get(inf_nid) or {}
                if (
                    _chain_node_holds_answer(node, answer, q_index)
                    or _chain_node_holds_answer(node, name, q_index)
                ):
                    ids.append(inf_nid)
        if ids:
            return list(dict.fromkeys(ids))

    for step in semantic_steps:
        sid = str(step.get("span_id") or "").strip()
        seg = by_span.get(sid)
        if not seg:
            continue
        for ref in step.get("obtains") or []:
            if not isinstance(ref, dict):
                continue
            if q_index not in (ref.get("answer_for_questions") or []):
                continue
            ck = str(ref.get("canonical_key") or "").strip()
            name = str(ref.get("name") or "").strip()
            ids.extend(_match_produces(seg, ck, name or answer))
        if ids:
            return list(dict.fromkeys(ids))

    return list(dict.fromkeys(ids))


def backfill_question_answers_in_understanding(
    understanding: dict[str, Any],
    answers_by_q: dict[int, str],
    *,
    question_specs: dict[int, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Keep the LLM's question_answers / answer_for_questions, only syncing obtains tags."""
    del answers_by_q, question_specs
    pu = dict(understanding or {})
    if pu.get("semantic_steps"):
        sync_question_answers_to_obtains(pu)
    return pu


def _seed_orders_from_semantic_annotations(
    q_index: int,
    *,
    question_answers: list[dict[str, Any]] | None,
    semantic_steps: list[dict[str, Any]],
) -> set[int]:
    by_sid = {str(s.get("span_id") or ""): s for s in semantic_steps if s.get("span_id")}
    for qa in question_answers or []:
        if int(qa.get("question") or 0) != q_index:
            continue
        sid = str(qa.get("span_id") or "").strip()
        step = by_sid.get(sid)
        if step:
            order = int(step.get("order") or 0)
            if order:
                return {order}
    for step in semantic_steps:
        for ref in step.get("obtains") or []:
            if not isinstance(ref, dict):
                continue
            if q_index not in (ref.get("answer_for_questions") or []):
                continue
            order = int(step.get("order") or 0)
            if order:
                return {order}
    return set()


def _prior_span_ids_from_step(step: dict[str, Any]) -> set[str]:
    refs: set[str] = set()
    for note in step.get("uses_from_prior") or []:
        refs.update(_SPAN_REF_RE.findall(str(note)))
    return refs


def _semantic_step_closure_orders(
    semantic_steps: list[dict[str, Any]],
    seed_orders: set[int],
) -> list[int]:
    """Trace back from answer-related steps along uses_from_prior to obtain the full prefix process chain."""
    by_span = {str(s.get("span_id") or ""): s for s in semantic_steps if s.get("span_id")}
    by_order = {
        int(s.get("order") or 0): s for s in semantic_steps if s.get("order")
    }
    orders: set[int] = set(seed_orders)
    queue = list(seed_orders)
    while queue:
        order = queue.pop()
        step = by_order.get(order)
        if not step:
            continue
        for sid in _prior_span_ids_from_step(step):
            prior = by_span.get(sid)
            if not prior:
                continue
            po = int(prior.get("order") or 0)
            if po and po not in orders:
                orders.add(po)
                queue.append(po)
    return sorted(orders)


def _is_synthesis_semantic_step(step: dict[str, Any]) -> bool:
    op = str(step.get("operation") or "")
    return bool(re.search(r"综合|汇总|一并|整体|得出结论|推断结论", op))


def _primary_seed_orders(
    candidates: list[tuple[int, int, bool]],
) -> set[int]:
    """Prefer non-synthesis steps, earliest occurrence, and fewest obtains for answer steps."""
    if not candidates:
        return set()
    non_syn = [c for c in candidates if not c[2]]
    pool = non_syn if non_syn else candidates
    min_order = min(c[0] for c in pool)
    at_min = [c for c in pool if c[0] == min_order]
    best = min(at_min, key=lambda c: c[1])
    return {best[0]}


_Q_OP_HINTS: dict[int, list[str]] = {
    1: [r"smtp", r"mail\s*from", r"过滤.*smtp", r"follow\s*tcp"],
    2: [r"auth", r"base64", r"口令", r"follow\s*tcp"],
    3: [r"follow\s*tcp", r"rcpt", r"mister", r"第二", r"重复"],
    4: [r"物品", r"passport", r"泳装", r"正文", r"携带"],
    5: [r"docx", r"secretrendezvous", r"附件", r"email\d"],
    6: [r"md5", r"图标", r"哈希"],
    7: [r"地图", r"地点", r"google", r"docx", r"约见"],
    8: [r"md5", r"图片", r"png", r"嵌入"],
}


def _seed_orders_for_question(
    q_index: int,
    answer: str,
    semantic_steps: list[dict[str, Any]],
    inferences: list[dict[str, Any]],
    *,
    global_timeline_chain: dict[str, Any] | None = None,
    nodes: dict[str, dict[str, Any]] | None = None,
    question_answers: list[dict[str, Any]] | None = None,
) -> set[int]:
    annotated = _seed_orders_from_semantic_annotations(
        q_index,
        question_answers=question_answers,
        semantic_steps=semantic_steps,
    )
    if annotated:
        return annotated

    candidates: list[tuple[int, int, bool]] = []
    for step in semantic_steps:
        order = int(step.get("order") or 0)
        if not order:
            continue
        obtains = [r for r in (step.get("obtains") or []) if isinstance(r, dict)]
        matched = any(_semantic_ref_matches_answer(ref, answer, q_index) for ref in obtains)
        if matched:
            candidates.append((order, len(obtains), _is_synthesis_semantic_step(step)))
        op = str(step.get("operation") or "").lower()
        if q_index == 2 and re.search(r"auth|口令|密码|base64", op, re.I):
            if re.search(r"558|口令|密码", answer, re.I) or "558" in op:
                candidates.append((order, len(obtains), _is_synthesis_semantic_step(step)))
        if q_index == 4 and re.search(r"passport|护照|bathing|泳装|物品", op, re.I):
            candidates.append((order, len(obtains), _is_synthesis_semantic_step(step)))
        if q_index in (6, 8) and re.search(r"md5|哈希|图标|图片|png", op, re.I):
            candidates.append((order, len(obtains), _is_synthesis_semantic_step(step)))

    if global_timeline_chain and nodes:
        for seg in global_timeline_chain.get("segments") or []:
            order = int(seg.get("order") or 0)
            if not order:
                continue
            for pid in seg.get("produces_entity_ids") or []:
                node = nodes.get(pid) or {}
                if _chain_node_holds_answer(node, answer, q_index):
                    candidates.append((order, 1, False))

    for inf in inferences:
        stmt = str(inf.get("statement") or "")
        inf_virtual = {
            "label": stmt,
            "properties": {},
            "facts": [],
            "source": {},
        }
        if not _chain_node_holds_answer(inf_virtual, answer, q_index):
            continue
        rqs = inf.get("related_questions") or []
        if rqs and q_index not in rqs:
            continue
        inf_sid = str(inf.get("span_id") or "")
        for step in semantic_steps:
            order = int(step.get("order") or 0)
            if not order:
                continue
            if str(step.get("span_id") or "") == inf_sid:
                candidates.append(
                    (
                        order,
                        len(step.get("obtains") or []),
                        _is_synthesis_semantic_step(step),
                    )
                )
            op = str(step.get("operation") or "")
            if q_index in (1, 2, 3) and re.search(
                r"follow\s*tcp|smtp|mail\s*from|auth|base64", op, re.I
            ):
                candidates.append((order, 2, _is_synthesis_semantic_step(step)))
            elif q_index == 5 and re.search(r"email|eml|docx|附件", op, re.I):
                candidates.append((order, 3, _is_synthesis_semantic_step(step)))
            elif q_index == 7 and re.search(r"docx|地图|google|地点", op, re.I):
                candidates.append((order, 3, _is_synthesis_semantic_step(step)))

    for inf in inferences:
        if q_index not in (inf.get("related_questions") or []):
            continue
        sid = str(inf.get("span_id") or "")
        for step in semantic_steps:
            if str(step.get("span_id") or "") == sid:
                order = int(step.get("order") or 0)
                if order:
                    candidates.append(
                        (
                            order,
                            len(step.get("obtains") or []),
                            _is_synthesis_semantic_step(step),
                        )
                    )

    seeds = _primary_seed_orders(candidates)
    if seeds or not (answer or "").strip():
        return seeds

    hints = _Q_OP_HINTS.get(q_index, [])
    for step in semantic_steps:
        order = int(step.get("order") or 0)
        if not order:
            continue
        op = str(step.get("operation") or "")
        if any(re.search(h, op, re.I) for h in hints):
            candidates.append(
                (
                    order,
                    len(step.get("obtains") or []),
                    _is_synthesis_semantic_step(step),
                )
            )
    return _primary_seed_orders(candidates)


def infer_answer_from_semantic(
    q_index: int,
    semantic_steps: list[dict[str, Any]],
    inferences: list[dict[str, Any]] | None = None,
    *,
    answer_type: str = "",
    question_types: dict[int, str] | None = None,
) -> str:
    """Return only the answer explicitly tagged by the LLM (no regex/type-slot inference)."""
    del answer_type, question_types
    for step in semantic_steps:
        for ref in step.get("obtains") or []:
            if not isinstance(ref, dict):
                continue
            if q_index not in (ref.get("answer_for_questions") or []):
                continue
            val = str(ref.get("name") or ref.get("label") or "").strip()
            if val:
                return val
    for inf in inferences or []:
        if not isinstance(inf, dict):
            continue
        if q_index in (inf.get("related_questions") or []):
            val = str(inf.get("statement") or inf.get("label") or "").strip()
            if val:
                return val
    return ""


def _segments_to_flat(
    segments: list[dict[str, Any]],
    edges: list[dict[str, Any]] | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    flat: list[str] = []
    direct_edges: list[dict[str, str]] = []
    seen_nodes: set[str] = set()
    edge_set = (
        {(e["from"], e["to"], e.get("relation")) for e in (edges or [])}
        if edges
        else None
    )

    def _append_nid(nid: str) -> None:
        if nid and nid not in seen_nodes:
            seen_nodes.add(nid)
            flat.append(nid)

    def _add_direct(fr: str, to: str, rel: str) -> None:
        if not fr or not to:
            return
        if edge_set is not None and (fr, to, rel) not in edge_set:
            return
        direct_edges.append({"from": fr, "to": to, "relation": rel})

    for seg in segments:
        aid = seg.get("action_id") or ""
        for uid in seg.get("uses_entity_ids") or []:
            _add_direct(aid, uid, REL_USES)
        for pid in seg.get("produces_entity_ids") or []:
            _add_direct(aid, pid, REL_PRODUCES)
        for sid in seg.get("screenshot_entity_ids") or []:
            _add_direct(aid, sid, REL_PRODUCES)
        for uid in seg.get("uses_entity_ids") or []:
            _append_nid(uid)
        _append_nid(aid)
        for pid in seg.get("produces_entity_ids") or []:
            _append_nid(pid)
        for sid in seg.get("screenshot_entity_ids") or []:
            _append_nid(sid)
    return flat, direct_edges


def _validate_semantic_question_segments(
    segments: list[dict[str, Any]],
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
) -> list[str]:
    """Per-step question chain validation: uses/produces must have direct edges; screenshot evidence only warns."""
    issues: list[str] = []
    edge_set = {(e["from"], e["to"], e.get("relation")) for e in edges}
    for seg in segments:
        order = seg.get("order")
        aid = seg.get("action_id") or ""
        if not aid:
            issues.append(f"Step {order} is missing an action node")
            continue
        if not seg.get("uses_entity_ids") and not seg.get("produces_entity_ids"):
            issues.append(f"Step {order} action has no uses operands")
        for uid in seg.get("uses_entity_ids") or []:
            if (aid, uid, REL_USES) not in edge_set:
                issues.append(
                    f"Step {order} is missing uses: {nodes.get(aid, {}).get('label', '')[:24]}"
                )
        for pid in seg.get("produces_entity_ids") or []:
            if (aid, pid, REL_PRODUCES) not in edge_set:
                issues.append(
                    f"Step {order} is missing produces: {nodes.get(pid, {}).get('label', '')[:24]}"
                )
    return issues


def _resolve_inference_node_id(
    span_id: str,
    nodes: dict[str, dict[str, Any]],
    *,
    inferences: list[dict[str, Any]] | None = None,
) -> str | None:
    if not span_id:
        return None
    for nid, node in nodes.items():
        if node.get("type") != NODE_INFERENCE:
            continue
        src = node.get("source") or {}
        if str(src.get("span_id") or "") == span_id:
            return nid
        if span_id in str(node.get("label") or ""):
            return nid
    if inferences:
        stmt = ""
        for inf in inferences:
            if str(inf.get("span_id") or "") == span_id:
                stmt = str(inf.get("statement") or inf.get("label") or "")
                break
        if stmt:
            for nid, node in nodes.items():
                if node.get("type") != NODE_INFERENCE:
                    continue
                label = str(node.get("label") or "")
                if label == stmt or stmt[:48] in label or label[:48] in stmt:
                    return nid
    return None


def build_question_chain_from_semantic(
    q_index: int,
    answer: str,
    *,
    semantic_steps: list[dict[str, Any]],
    inferences: list[dict[str, Any]],
    global_timeline_chain: dict[str, Any],
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]] | None = None,
    question_answers: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """
    Extract a complete question chain from the semantic process: stepwise segments with multiple operands; returns None if there is no answer.
    """
    answer = (answer or "").strip()
    if not answer:
        return None

    seeds = _seed_orders_for_question(
        q_index,
        answer,
        semantic_steps,
        inferences,
        global_timeline_chain=global_timeline_chain,
        nodes=nodes,
        question_answers=question_answers,
    )
    if not seeds:
        return None

    orders = _semantic_step_closure_orders(semantic_steps, seeds)
    if not orders:
        return None

    all_segments = global_timeline_chain.get("segments") or []
    segments = [s for s in all_segments if int(s.get("order") or 0) in orders]
    if not segments:
        return None

    flat, direct_edges = _segments_to_flat(segments, edges=edges)

    answer_node_ids = _resolve_answer_node_ids_from_semantic_annotations(
        q_index,
        answer,
        question_answers=question_answers,
        semantic_steps=semantic_steps,
        segments=segments,
        nodes=nodes,
        inferences=inferences,
    )
    if not answer_node_ids:
        for seg in reversed(segments):
            for pid in seg.get("produces_entity_ids") or []:
                node = nodes.get(pid) or {}
                if _chain_node_holds_answer(node, answer, q_index):
                    answer_node_ids.append(pid)
            if answer_node_ids:
                break

    inf_id: str | None = None
    for inf in inferences:
        if q_index not in (inf.get("related_questions") or []):
            continue
        sid = str(inf.get("span_id") or "")
        nid = _resolve_inference_node_id(sid, nodes, inferences=inferences)
        if nid and nid not in flat:
            flat.append(nid)
            inf_id = nid
            if not answer_node_ids:
                node = nodes.get(nid) or {}
                if _chain_node_holds_answer(node, answer, q_index):
                    answer_node_ids.append(nid)
        break

    action_ids = [s.get("action_id") for s in segments if s.get("action_id")]
    obs_ids: list[str] = []
    for seg in segments:
        obs_ids.extend(seg.get("uses_entity_ids") or [])
        obs_ids.extend(seg.get("produces_entity_ids") or [])
        obs_ids.extend(seg.get("screenshot_entity_ids") or [])

    return {
        "index": q_index,
        "answer": answer,
        "segments": segments,
        "flat_node_ids": flat,
        "direct_edges": direct_edges,
        "ordered_node_ids": flat,
        "answer_node_ids": answer_node_ids,
        "action_id": action_ids[-1] if action_ids else None,
        "observation_ids": list(dict.fromkeys(obs_ids)),
        "inference_id": inf_id,
        "step_count": len(segments),
        "has_result": True,
        "source": "semantic_process",
    }


def format_process_understanding_markdown(understanding: dict[str, Any]) -> str:
    """LLM stage 1 semantic process (human-readable)."""
    steps = understanding.get("semantic_steps") or []
    if not steps and not understanding.get("experiment_summary"):
        return ""

    lines = ["## LLM Semantic Process Understanding", ""]
    summary = str(understanding.get("experiment_summary") or "").strip()
    if summary:
        lines.append(f"> {summary}")
        lines.append("")

    lines.append(f"- Total **{len(steps)}** semantic steps")
    warnings = understanding.get("_warnings") or []
    if warnings:
        lines.append(f"- ⚠ {'; '.join(warnings)}")
    lines.append("")

    for step in steps:
        order = step.get("order", "?")
        sid = step.get("span_id") or ""
        op = step.get("operation") or ""
        fig_refs = step.get("figure_refs") or []
        lines.append(f"### Step {order} `{sid}`")
        if fig_refs:
            lines.append(f"**Screenshot**: {', '.join(fig_refs)}")
            lines.append("")
        lines.append(f"**Operation**: {op}")
        lines.append("")

        for sh in step.get("screenshot_evidence") or []:
            figure = sh.get("figure") or ""
            shows = sh.get("shows") or ""
            if figure or shows:
                lines.append(f"- 📷 **{figure}**: {shows}")
        if step.get("screenshot_evidence"):
            lines.append("")

        operates = step.get("operates_on") or []
        if operates:
            lines.append("**Operands** (operates_on; screenshots appear only when they are an information source):")
            for ref in operates:
                name = ref.get("name") or ""
                kind = ref.get("kind") or ""
                explicit = ref.get("explicit", True)
                detail = ref.get("detail") or ""
                ck = ref.get("canonical_key") or ""
                flag = "" if explicit else " · *inferred*"
                kind_part = f" ({kind})" if kind else ""
                ck_part = f" `{ck}`" if ck else ""
                lines.append(f"- {name}{kind_part}{ck_part}{flag}")
                if detail:
                    lines.append(f"  - {detail}")
            lines.append("")

        obtains = step.get("obtains") or []
        if obtains:
            lines.append("**Directly obtained** (obtains):")
            for ref in obtains:
                name = ref.get("name") or ""
                kind = ref.get("kind") or ""
                detail = ref.get("detail") or ""
                ck = ref.get("canonical_key") or ""
                kind_part = f" ({kind})" if kind else ""
                ck_part = f" `{ck}`" if ck else ""
                fs_part = f" ← {ref.get('from_screenshot')}" if ref.get("from_screenshot") else ""
                afq = ref.get("answer_for_questions") or []
                q_part = (
                    " · **Answer→" + ",".join(f"Q{q}" for q in afq) + "**"
                    if afq
                    else ""
                )
                lines.append(f"- {name}{kind_part}{ck_part}{fs_part}{q_part}")
                if detail:
                    lines.append(f"  - {detail}")
            lines.append("")

        prior = step.get("uses_from_prior") or []
        if prior:
            lines.append(f"**From previous step**: {'; '.join(prior)}")
            lines.append("")

        note = step.get("causal_note") or ""
        if note:
            lines.append(f"**Causal note**: {note}")
            lines.append("")

    inferences = understanding.get("inferences") or []
    if inferences:
        lines.append("### Inference Conclusions")
        lines.append("")
        for inf in inferences:
            stmt = inf.get("statement") or ""
            sid = inf.get("span_id") or ""
            rqs = inf.get("related_questions") or []
            rq = f" · Q{','.join(str(q) for q in rqs)}" if rqs else ""
            lines.append(f"- [{sid}]{rq} {stmt}")
        lines.append("")

    qas = understanding.get("question_answers") or []
    if qas:
        lines.append("### Question Answer Nodes")
        lines.append("")
        for qa in qas:
            q = qa.get("question", "?")
            sid = qa.get("span_id") or ""
            name = qa.get("name") or qa.get("answer") or ""
            ck = qa.get("canonical_key") or ""
            ck_part = f" `{ck}`" if ck else ""
            lines.append(f"- **Q{q}** [{sid}] {name}{ck_part}")
        lines.append("")

    return "\n".join(lines)


def format_global_timeline_chain_markdown(
    chain: dict[str, Any],
    nodes: dict[str, dict[str, Any]],
) -> str:
    lines = ["## Global Timeline Chain (entity → use → operation → produce → entity)", ""]
    val = chain.get("validation") or {}
    lines.append(f"- Status: **{'✓ valid' if val.get('valid') else '✗ has issues'}** · {val.get('step_count', 0)} steps")
    if val.get("issues"):
        lines.append(f"- Issues: {'; '.join(val['issues'][:5])}")
    lines.append("")

    for seg in chain.get("segments") or []:
        order = seg.get("order")
        lines.append(f"### Step {order}")
        for uid in seg.get("uses_entity_ids") or []:
            n = nodes.get(uid, {})
            lines.append(f"- [Entity] {n.get('label', uid)}")
        if seg.get("uses_entity_ids"):
            lines.append("- ↓ **Uses**")
        aid = seg.get("action_id")
        if aid:
            lines.append(f"- [Operation] {nodes.get(aid, {}).get('label', aid)}")
        if seg.get("produces_entity_ids"):
            lines.append("- ↓ **Produces**")
        for pid in seg.get("produces_entity_ids") or []:
            n = nodes.get(pid, {})
            lines.append(f"- [Output] {n.get('label', pid)}")
        if seg.get("screenshot_entity_ids"):
            lines.append("- ↓ **Screenshot evidence** (optional)")
        for sid in seg.get("screenshot_entity_ids") or []:
            n = nodes.get(sid, {})
            lines.append(f"- [📷] {n.get('label', sid)}")
        lines.append("")

    return "\n".join(lines)


def validate_question_chain(
    chain: dict[str, Any],
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    *,
    q_index: int = 0,
) -> dict[str, Any]:
    """Validate a single-question path; semantic question chains are validated step by step by segments, not by flat adjacency."""
    segments: list[dict[str, Any]] = list(chain.get("segments") or [])
    ordered: list[str] = list(chain.get("ordered_node_ids") or chain.get("flat_node_ids") or [])
    issues: list[str] = []
    warnings: list[str] = []
    idx = q_index or int(chain.get("index", 0))

    if segments:
        issues.extend(_validate_semantic_question_segments(segments, nodes, edges))
        has_action = any(seg.get("action_id") for seg in segments)
        has_obs = any(
            (seg.get("uses_entity_ids") or seg.get("produces_entity_ids") or seg.get("screenshot_entity_ids"))
            for seg in segments
        )
        has_inf = bool(chain.get("inference_id"))
        if not has_action:
            issues.append("This question segment is missing an action")
        if not has_obs:
            issues.append("This question segment is missing an intermediate fact (observation)")
        if not has_inf:
            warnings.append("This question segment is missing an analysis explanation (inference)")
        answer = (chain.get("answer") or "").strip()
        answer_nodes = list(chain.get("answer_node_ids") or [])
        if answer and not answer_nodes:
            issues.append("No answer node is marked at the end of the chain (answer_node_ids)")
        elif answer and answer_nodes and not any(
            nid in nodes and _chain_node_holds_answer(nodes[nid], answer, idx)
            for nid in answer_nodes
        ):
            issues.append(f"Answer node does not contain the final answer: {answer[:40]}")
        return {
            "valid": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "step_count": len(segments),
            "segment_steps": len(segments),
            "context_steps": 0,
            "specific_steps": len(segments),
            "context_node_ids": [],
            "specific_node_ids": ordered,
            "has_action": has_action,
            "has_observation": has_obs,
            "has_inference": has_inf,
        }

    if not ordered:
        issues.append("This question path is empty")
        return {"valid": False, "issues": issues, "warnings": warnings, "step_count": 0}

    edge_set = {(e["from"], e["to"], e["relation"]) for e in edges}
    context, specific = _split_context_and_specific(ordered, nodes, idx)
    check_seq = specific if specific else ordered

    types = [nodes[nid]["type"] for nid in check_seq if nid in nodes]
    has_action = NODE_ACTION in types
    has_obs = NODE_OBSERVATION in types
    has_inf = NODE_INFERENCE in types

    if not has_action:
        issues.append("This question segment is missing an action")
    if not has_obs:
        issues.append("This question segment is missing an intermediate fact (observation)")
    if not has_inf:
        warnings.append("This question segment is missing an analysis explanation (inference)")

    for i in range(1, len(check_seq)):
        prev, curr = check_seq[i - 1], check_seq[i]
        if prev not in nodes or curr not in nodes:
            issues.append(f"Unknown node {prev}→{curr}")
            continue
        if not chain_step_reachable(prev, curr, nodes, edge_set, edges=edges):
            issues.append(
                f"Broken sequence in this question: [{nodes[prev]['type']}] {nodes[prev]['label'][:28]} "
                f"→ [{nodes[curr]['type']}] {nodes[curr]['label'][:28]}"
            )

    if has_inf:
        inf_id = chain.get("inference_id")
        if inf_id and inf_id in nodes:
            supporters = [
                e["from"]
                for e in edges
                if e["to"] == inf_id and e["relation"] == REL_SUPPORTS
            ]
            prior_obs = [
                nid
                for nid in check_seq
                if nid in nodes and nodes[nid]["type"] == NODE_OBSERVATION
            ]
            if not any(s in prior_obs for s in supporters):
                issues.append("Analysis is not supported by an observation in this question chain")

    answer = (chain.get("answer") or "").strip()
    answer_nodes = list(chain.get("answer_node_ids") or [])
    if answer:
        if not answer_nodes:
            issues.append("No answer node is marked at the end of the chain (answer_node_ids)")
        elif not any(
            nid in nodes and _chain_node_holds_answer(nodes[nid], answer, idx)
            for nid in answer_nodes
        ):
            issues.append(f"Answer node does not contain the final answer: {answer[:40]}")

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "step_count": len(ordered),
        "context_steps": len(context),
        "specific_steps": len(specific),
        "context_node_ids": context,
        "specific_node_ids": specific,
        "has_action": has_action,
        "has_observation": has_obs,
        "has_inference": has_inf,
    }


def summarize_process_graph(
    nodes: list[dict[str, Any]],
    per_q: dict[int, dict[str, Any]],
    validations: dict[str, dict[str, Any]],
    shared: list[str],
) -> dict[str, Any]:
    valid_n = sum(1 for v in validations.values() if v.get("valid"))
    return {
        "node_count": len(nodes),
        "edge_count": 0,  # filled by caller if needed
        "shared_node_count": len(shared),
        "questions_with_chain": len(per_q),
        "valid_chains": valid_n,
        "invalid_chains": len(validations) - valid_n,
    }


def format_chain_demo_markdown(graph: dict[str, Any]) -> str:
    """Human-readable demo output."""
    nodes = {n["id"]: n for n in graph.get("nodes") or []}
    lines = [
        f"# Student process graph: {graph.get('student_name') or graph.get('student_id') or 'Unknown'}",
        "",
        f"- Node count: **{len(nodes)}**",
        f"- Shared nodes (reused across questions): **{len(graph.get('shared_node_ids') or [])}**",
        f"- Valid chains: **{graph.get('summary', {}).get('valid_chains', 0)}** / "
        f"{graph.get('summary', {}).get('questions_with_chain', 8)} questions",
        "",
    ]
    pu = graph.get("process_understanding") or {}
    pu_md = format_process_understanding_markdown(pu)
    if pu_md:
        lines.append(pu_md)
    gtc = graph.get("global_timeline_chain")
    if gtc:
        lines.append(format_global_timeline_chain_markdown(gtc, nodes))
    lines.extend(["## Shared node pool (excerpt)", ""])
    for nid in graph.get("shared_node_ids") or []:
        n = nodes.get(nid, {})
        scopes = ", ".join(n.get("scopes") or [n.get("scope", "")])
        lines.append(f"- `{nid}` [{n.get('type')}] {n.get('label', '')[:60]} (appears in {scopes})")

    if not graph.get("shared_node_ids"):
        lines.append("- (No cross-question reused nodes yet; they will increase after extraction is enhanced)")

    lines.extend(["", "## Ordered path per question", ""])
    type_icon = {"action": "Action", "observation": "Fact", "inference": "Analysis"}

    for idx in range(1, 9):
        qc = (graph.get("question_chains") or {}).get(str(idx), {})
        val = (graph.get("validation") or {}).get(str(idx), {})
        status = "✓" if val.get("valid") else "✗"
        lines.append(f"### Q{idx} {status} Answer: {qc.get('answer') or '(empty)'}")
        ans_nodes = set(qc.get("answer_node_ids") or [])
        if ans_nodes:
            lines.append(f"> Answer nodes: `{', '.join(sorted(ans_nodes))}`")
        if val.get("issues"):
            lines.append(f"> Issues: {'; '.join(val['issues'])}")
        if val.get("warnings"):
            lines.append(f"> Warnings: {'; '.join(val['warnings'])}")
        ctx = val.get("context_steps", 0)
        spec = val.get("specific_steps", 0)
        if ctx:
            lines.append(f"> Shared prefix {ctx} steps + question-specific {spec} steps")
        lines.append("")
        for step, nid in enumerate(qc.get("ordered_node_ids") or [], 1):
            n = nodes.get(nid, {})
            tag = type_icon.get(n.get("type"), n.get("type", "?"))
            shared_mark = " **[Shared]**" if nid in (graph.get("shared_node_ids") or []) else ""
            ans_mark = " **[Answer]**" if nid in ans_nodes else ""
            lines.append(f"{step}. [{tag}] {n.get('label', nid)}{shared_mark}{ans_mark}")
        lines.append("")

    return "\n".join(lines)
