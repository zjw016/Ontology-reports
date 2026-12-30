"""Neo4j case graph access (instance graph after n10s import)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

from neo4j import GraphDatabase


# Ontology/OWL noise edges, excluded from forensic exploration
SCHEMA_RELS = frozenset({
    "subClassOf",
    "subPropertyOf",
    "inverseOf",
    "domain",
    "range",
    "type",
})

# Deprecated skip-layer object properties (must not bridge non-adjacent layers).
# Canonical path: L1↔L2↔L3↔L4↔L5 only.
SKIP_LAYER_RELS = frozenset({
    "reconstructedFrom",  # was L4→L2
    "hasEvent",           # was L2→L4
    "belongsToSession",   # was L5→L3
})

# RDF/OWL / n10s bookkeeping labels — not instance entities for exploration.
# Entity types offered to the LLM come from the live graph, minus these.
SCHEMA_LABELS = frozenset({
    "Resource",
    "Class",
    "Datatype",
    "NamedIndividual",
    "Ontology",
    "Property",
    "_GraphConfig",
})

# Legacy alias: known forensic labels (layer map / helpers). NOT used to gate
# what the LLM may see — live db.labels() drives schema_summary / seeds.
INSTANCE_LABELS = frozenset({
    "NetworkPacket",
    "NetworkFlow",
    "SmtpSession",
    "HttpSession",
    "SMTPAuthEvent",
    "SMTPHeloEvent",
    "SMTPMailFromEvent",
    "SMTPRcptToEvent",
    "SMTPDataStartEvent",
    "SMTPMailDataEvent",
    "SMTPQuitEvent",
    "SMTPResponseEvent",
    "HTTPRequestEvent",
    "HTTPPostEvent",
    "HTTPResponseEvent",
    "Email",
    "Credential",
    "DocxArtifact",
    "Image",
    "HttpArtifact",
    "HtmlArtifact",
})

LAYER_OF = {
    "NetworkPacket": "L1",
    "NetworkFlow": "L2",
    "SmtpSession": "L3",
    "HttpSession": "L3",
    "SMTPAuthEvent": "L4",
    "SMTPHeloEvent": "L4",
    "SMTPMailFromEvent": "L4",
    "SMTPRcptToEvent": "L4",
    "SMTPDataStartEvent": "L4",
    "SMTPMailDataEvent": "L4",
    "SMTPQuitEvent": "L4",
    "SMTPResponseEvent": "L4",
    "HTTPRequestEvent": "L4",
    "HTTPPostEvent": "L4",
    "HTTPResponseEvent": "L4",
    "Email": "L5",
    "Credential": "L5",
    "DocxArtifact": "L5",
    "Image": "L5",
    "HttpArtifact": "L5",
    "HtmlArtifact": "L5",
}


def unwrap_prop(v: Any) -> Any:
    """n10s often stores literals as single-element lists."""
    if isinstance(v, list):
        if not v:
            return None
        if len(v) == 1:
            return unwrap_prop(v[0])
        return [unwrap_prop(x) for x in v]
    return v


def node_props(props: dict[str, Any]) -> dict[str, Any]:
    return {k: unwrap_prop(v) for k, v in (props or {}).items() if k != "uri"}


def primary_label(labels: list[str]) -> str:
    for lab in labels or []:
        if lab in INSTANCE_LABELS:
            return lab
    for lab in labels or []:
        if lab not in {"Resource", "Class", "Property", "Ontology", "_GraphConfig"}:
            return lab
    return (labels or ["Resource"])[0]


def layer_num(layer: str) -> int | None:
    """Parse ``L3`` → 3; unknown → None."""
    s = (layer or "").strip()
    if len(s) >= 2 and s[0] in {"L", "l"} and s[1:].isdigit():
        return int(s[1:])
    return None


def layers_adjacent_or_same(a_layer: str, b_layer: str) -> bool:
    """Ontology invariant: cross-layer object props only between adjacent layers (|Δ|=1).

    Same-layer L5↔L5 (hasSender / hasDocxArtifact / …) is allowed. Unknown layers are
    permitted so exploration does not silently drop novel labels.
    """
    la, lb = layer_num(a_layer), layer_num(b_layer)
    if la is None or lb is None:
        return True
    return abs(la - lb) <= 1


@dataclass
class GraphNode:
    uri: str
    labels: list[str]
    props: dict[str, Any] = field(default_factory=dict)

    @property
    def entity_type(self) -> str:
        return primary_label(self.labels)

    @property
    def layer(self) -> str:
        return LAYER_OF.get(self.entity_type, "L?")

    def summary(self, *, max_val: int = 160) -> dict[str, Any]:
        props = {}
        for k, v in self.props.items():
            if v is None:
                continue
            s = str(v)
            if len(s) > max_val:
                s = s[:max_val] + "…"
            props[k] = s
        return {
            "uri": self.uri,
            "labels": self.labels,
            "entity_type": self.entity_type,
            "layer": self.layer,
            "props": props,
        }


@dataclass
class GraphEdge:
    relation: str
    direction: str  # out | in
    neighbor: GraphNode


class Neo4jKB:
    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
    ) -> None:
        self.uri = uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.environ.get("NEO4J_USER", "neo4j")
        self.password = password or os.environ.get("NEO4J_PASSWORD", "12345678")
        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> Neo4jKB:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def run(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        with self._driver.session() as session:
            return [dict(r) for r in session.run(cypher, **params)]

    def schema_summary(self) -> dict[str, Any]:
        """Live graph vocabulary for the LLM — not a pre-declared ontology whitelist."""
        labels = [
            r["label"]
            for r in self.run("CALL db.labels() YIELD label RETURN label ORDER BY label")
            if r["label"] not in SCHEMA_LABELS and not str(r["label"]).startswith("_")
        ]
        # Prefer labels that actually have at least one instance node
        live: list[str] = []
        for lab in labels:
            rows = self.run(f"MATCH (n:`{lab}`) RETURN count(n) AS c")
            c = int((rows[0] or {}).get("c") or 0) if rows else 0
            if c > 0:
                live.append(lab)
        labels = live or labels
        rels = [
            r["relationshipType"]
            for r in self.run(
                "CALL db.relationshipTypes() YIELD relationshipType "
                "RETURN relationshipType ORDER BY relationshipType"
            )
            if r["relationshipType"] not in SCHEMA_RELS
        ]
        prop_samples: dict[str, list[str]] = {}
        for lab in labels:
            rows = self.run(
                f"MATCH (n:`{lab}`) RETURN keys(n) AS ks LIMIT 5"
            )
            keys: set[str] = set()
            for row in rows:
                for k in row.get("ks") or []:
                    if k != "uri":
                        keys.add(str(k))
            prop_samples[lab] = sorted(keys)

        # Ontology view for the LLM: which entity types connect through which relations
        # (live instance graph), plus the layer of each entity type. This lets the LLM
        # see the full schema structure — including how L4 protocol events link to
        # L3 sessions and L5 content entities — and decide where to explore.
        live_set = set(labels)
        pattern_rows = self.run(
            """
            MATCH (a)-[r]->(b)
            WHERE NOT type(r) IN $schema_rels AND NOT type(r) STARTS WITH '_'
            RETURN labels(a) AS la, type(r) AS rel, labels(b) AS lb
            LIMIT 2000
            """,
            schema_rels=list(SCHEMA_RELS),
        )
        pattern_counts: dict[tuple[str, str, str], int] = {}
        for row in pattern_rows:
            src_types = [
                x for x in (row.get("la") or [])
                if x in live_set and x not in SCHEMA_LABELS
            ]
            dst_types = [
                x for x in (row.get("lb") or [])
                if x in live_set and x not in SCHEMA_LABELS
            ]
            if not src_types or not dst_types:
                continue
            key = (src_types[0], str(row.get("rel") or ""), dst_types[0])
            pattern_counts[key] = pattern_counts.get(key, 0) + 1
        relation_patterns = [
            {
                "source": s,
                "relation": r,
                "target": t,
                "layer_source": LAYER_OF.get(s, "L?"),
                "layer_target": LAYER_OF.get(t, "L?"),
            }
            for (s, r, t), _ in sorted(
                pattern_counts.items(), key=lambda kv: (-kv[1], kv[0])
            )
        ][:120]
        layers = {lab: LAYER_OF.get(lab, "L?") for lab in labels}
        return {
            "labels": labels,
            "layers": layers,
            "relationships": rels,
            "relation_patterns": relation_patterns,
            "properties": prop_samples,
        }

    def _record_to_node(self, node: Any) -> GraphNode | None:
        if node is None:
            return None
        labels = list(node.labels)
        props = node_props(dict(node))
        uri = unwrap_prop(node.get("uri")) or ""
        if not uri:
            uri = f"neo4j:{node.element_id}"
        return GraphNode(uri=str(uri), labels=labels, props=props)

    def get_node(self, uri: str) -> GraphNode | None:
        """Fetch one instance node by URI."""
        rows = self.run("MATCH (n {uri: $uri}) RETURN n LIMIT 1", uri=uri)
        if not rows:
            return None
        return self._record_to_node(rows[0].get("n"))

    def find_nodes_by_prop_value(
        self,
        value: str,
        *,
        labels: list[str],
        limit: int = 8,
    ) -> list[GraphNode]:
        """Find nodes of the given labels having a (non-URI) property whose string value equals ``value``.

        Used for generic identifier-resolution context (e.g., Credential.username matching
        an EmailAddress.emailAddress).
        """
        val = str(value or "").strip()
        if not val or not labels:
            return []
        rows = self.run(
            """
            MATCH (n)
            WHERE any(l IN labels(n) WHERE l IN $labels)
            RETURN n
            """,
            labels=list(labels),
        )
        out: list[GraphNode] = []
        for row in rows:
            node = self._record_to_node(row.get("n"))
            if node is None:
                continue
            # Exact match on unwrapped property values (n10s stores literal/array forms).
            if any(
                k != "uri" and v is not None and str(v).strip() == val
                for k, v in node.props.items()
            ):
                out.append(node)
                if len(out) >= max(1, int(limit)):
                    break
        return out

    def find_seeds(
        self,
        label: str,
        *,
        keyword: str = "",
        limit: int = 8,
    ) -> list[GraphNode]:
        lab = (label or "").strip()
        if not lab or lab in SCHEMA_LABELS or lab.startswith("_"):
            return []
        # Accept any live instance label from the graph (not a pre-defined whitelist).
        # n10s properties are often StringArray, so keyword filtering is more reliable on the Python side
        fetch = max(limit * 6, 24)
        rows = self.run(
            f"MATCH (n:`{lab}`) RETURN n LIMIT $limit",
            limit=fetch,
        )
        out: list[GraphNode] = []
        kw = keyword.strip().lower()
        for row in rows:
            node = self._record_to_node(row.get("n"))
            if not node:
                continue
            if kw:
                blob = " ".join(str(v) for v in node.props.values() if v is not None).lower()
                if kw not in blob and kw not in node.uri.lower():
                    continue
            out.append(node)
            if len(out) >= limit:
                break
        return out

    def neighbors(
        self,
        uri: str,
        *,
        limit: int = 20,
    ) -> list[GraphEdge]:
        # Live graph neighbours: keep nodes that have ≥1 non-OWL instance label.
        # n10s nodes also carry Resource; do NOT reject on that alone.
        # Enforce adjacent-layer (or same-layer) object properties — no L5↔L3 / L4↔L2 jumps.
        src_rows = self.run("MATCH (n {uri: $uri}) RETURN n LIMIT 1", uri=uri)
        src = self._record_to_node(src_rows[0].get("n")) if src_rows else None
        src_layer = src.layer if src else "L?"
        rows = self.run(
            """
            MATCH (n {uri: $uri})-[r]-(m)
            WHERE NOT type(r) IN $schema_rels
              AND NOT type(r) IN $skip_layer_rels
              AND any(l IN labels(m) WHERE NOT l IN $schema_labels AND NOT l STARTS WITH '_')
            RETURN type(r) AS rel,
                   CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END AS dir,
                   m AS neighbor
            LIMIT $limit
            """,
            uri=uri,
            schema_rels=list(SCHEMA_RELS),
            schema_labels=list(SCHEMA_LABELS),
            skip_layer_rels=list(SKIP_LAYER_RELS),
            limit=max(limit * 3, 24),
        )
        edges: list[GraphEdge] = []
        for row in rows:
            nb = self._record_to_node(row.get("neighbor"))
            if not nb:
                continue
            if not layers_adjacent_or_same(src_layer, nb.layer):
                continue
            edges.append(
                GraphEdge(
                    relation=str(row.get("rel") or ""),
                    direction=str(row.get("dir") or "out"),
                    neighbor=nb,
                )
            )
            if len(edges) >= limit:
                break
        return edges

    def shortest_path(
        self,
        start_uri: str,
        end_uri: str,
        *,
        max_hops: int = 8,
    ) -> list[tuple[GraphNode, str | None]]:
        """Return [(node, relation_into_node), ...]; relation is None for the first node."""
        rows = self.run(
            f"""
            MATCH (s {{uri: $start}}), (t {{uri: $end}}),
                  p = shortestPath((s)-[*1..{int(max_hops)}]-(t))
            WHERE all(r IN relationships(p) WHERE NOT type(r) IN $schema_rels)
            RETURN [n IN nodes(p) | n] AS nodes,
                   [r IN relationships(p) | type(r)] AS rels
            LIMIT 1
            """,
            start=start_uri,
            end=end_uri,
            schema_rels=list(SCHEMA_RELS),
        )
        if not rows:
            return []
        nodes_raw = rows[0].get("nodes") or []
        rels = list(rows[0].get("rels") or [])
        path: list[tuple[GraphNode, str | None]] = []
        for i, n in enumerate(nodes_raw):
            gn = self._record_to_node(n)
            if not gn:
                continue
            rel = None if i == 0 else (rels[i - 1] if i - 1 < len(rels) else None)
            path.append((gn, rel))
        return path

    def representative_packet(self, flow_uri: str) -> GraphNode | None:
        """Get a representative packet (L1) on the flow, preferring the first packet."""
        rows = self.run(
            """
            MATCH (f:NetworkFlow {uri: $uri})-[:hasPacket]->(p:NetworkPacket)
            RETURN p ORDER BY coalesce(p.hasTimestamp, p.uri) ASC LIMIT 1
            """,
            uri=flow_uri,
        )
        if not rows:
            rows = self.run(
                """
                MATCH (p:NetworkPacket)-[:belongsToFlow]->(f:NetworkFlow {uri: $uri})
                RETURN p ORDER BY coalesce(p.hasTimestamp, p.uri) ASC LIMIT 1
                """,
                uri=flow_uri,
            )
        if not rows:
            return None
        return self._record_to_node(rows[0].get("p"))

    def path_to_packet_root(self, anchor_uri: str) -> list[tuple[GraphNode, str | None]]:
        """Anchor → … → NetworkFlow → prepend L1 NetworkPacket."""
        paths = self.paths_to_packet_root(anchor_uri)
        return paths[0] if paths else []

    def paths_to_packet_root(self, anchor_uri: str) -> list[list[tuple[GraphNode, str | None]]]:
        """All distinct adjacent-layer paths anchor → … → NetworkFlow, each prefixed with L1 NetworkPacket."""
        out: list[list[tuple[GraphNode, str | None]]] = []
        for path in self.paths_to_flow_root(anchor_uri):
            if not path:
                continue
            # If the packet layer is already present, keep directly
            if path[0][0].entity_type == "NetworkPacket":
                out.append(path)
                continue
            flow_node = next((n for n, _ in path if n.entity_type == "NetworkFlow"), None)
            if not flow_node:
                out.append(path)
                continue
            pkt = self.representative_packet(flow_node.uri)
            if not pkt:
                out.append(path)
                continue
            # Packet —belongsToFlow→ Flow —…
            rest: list[tuple[GraphNode, str | None]] = []
            for i, (n, rel) in enumerate(path):
                if n.uri == flow_node.uri:
                    rest.append((flow_node, "belongsToFlow"))
                    rest.extend(path[i + 1 :])
                    break
                rest.append((n, rel))
            else:
                rest = [(flow_node, "belongsToFlow")] + path
            out.append(_normalize_path([(pkt, None)] + rest))
        return out

    def find_answer_anchors(
        self,
        answer: str,
        *,
        answer_type: str = "",
        preferred_fields: list[str] | None = None,
        limit: int = 12,
    ) -> list[tuple[GraphNode, str, str]]:
        """Find anchors in the graph carrying the same answer: (node, field, value_on_node)."""
        ans = (answer or "").strip()
        if not ans:
            return []
        fields_by_type = {
            "email": [
                "emailAddress",
                "senderAddress",
                "recipientAddress",
                "mailFrom",
                "mailTo",
            ],
            "password": ["password", "hasPostData", "hasPlaintext"],
            "filename": ["hasFileName", "attachmentFileNames"],
            "md5": ["hasMd5"],
            "location": ["visualDescription", "visualText", "textContent", "hasTextExcerpt"],
            "items": ["mailBodyExcerpt", "textContent", "docxText", "hasTextExcerpt", "hasPostData"],
            "email": [
                "emailAddress",
                "senderAddress",
                "recipientAddress",
                "mailFrom",
                "mailTo",
                "hasPostData",
                "hasPlaintext",
            ],
            "text": [
                "emailAddress",
                "senderAddress",
                "recipientAddress",
                "mailFrom",
                "mailTo",
                "password",
                "hasFileName",
                "hasMd5",
                "hasHost",
                "hasURL",
                "hasPostData",
                "hasPlaintext",
                "textContent",
                "hasTextExcerpt",
                "visualDescription",
                "mailBodyExcerpt",
            ],
        }
        fields = preferred_fields or fields_by_type.get(answer_type, fields_by_type["text"])
        # Do not scan answer anchors on packet/response noise labels
        skip_labs = {
            "NetworkPacket",
            "SMTPResponseEvent",
            "SMTPHeloEvent",
            "SMTPQuitEvent",
            "SMTPDataStartEvent",
        }
        labels = sorted(INSTANCE_LABELS - skip_labs)
        candidates: list[GraphNode] = []
        for lab in labels:
            lim = 12 if lab in {"NetworkFlow", "SmtpSession"} else 40
            rows = self.run(f"MATCH (n:`{lab}`) RETURN n LIMIT $lim", lim=lim)
            for row in rows:
                node = self._record_to_node(row.get("n"))
                if node:
                    candidates.append(node)

        ans_l = ans.lower()
        # Email/password/md5: exact or contains; location: keyword
        out: list[tuple[GraphNode, str, str]] = []
        seen: set[str] = set()
        for node in candidates:
            for field in fields:
                raw = node.props.get(field)
                if raw is None:
                    # Case-insensitive field name
                    for k, v in node.props.items():
                        if k.lower() == field.lower():
                            raw = v
                            field = k
                            break
                if raw is None:
                    continue
                text = str(raw)
                text_l = text.lower()
                hit = False
                if answer_type == "location":
                    hit = ("playa del carmen" in text_l and "mexico" in text_l) or (
                        ans_l and ans_l in text_l
                    )
                elif answer_type == "items":
                    hit = ("fake passport" in text_l and "bathing suit" in text_l) or (
                        ans_l and ans_l in text_l
                    )
                elif answer_type in {"email", "password", "md5", "filename"}:
                    hit = ans_l == text_l or ans_l in text_l
                else:
                    hit = ans_l == text_l or ans_l in text_l
                if not hit:
                    continue
                key = f"{node.uri}|{field}"
                if key in seen:
                    continue
                seen.add(key)
                # Normalize final value display
                value = ans if answer_type in {"location", "items"} and ans else text
                if answer_type == "email" and "@" in text:
                    # Extract email if possible
                    m = re.search(
                        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text
                    )
                    if m:
                        value = m.group(0)
                out.append((node, field, value))
                if len(out) >= limit:
                    break
            if len(out) >= limit:
                break
        # Location/items: keep only one field per entity; email etc. keep multiple fields/entities
        if answer_type in {"location", "items"}:
            uniq: dict[str, tuple[GraphNode, str, str]] = {}
            for item in out:
                uniq.setdefault(item[0].uri, item)
            out = list(uniq.values())
        return out

    def paths_to_flow_root(self, anchor_uri: str) -> list[list[tuple[GraphNode, str | None]]]:
        """Enumerate all adjacent-layer backtrack paths anchor → … → NetworkFlow (L5→L4→L3→L2).

        L5 topology (no EmailAddress intermediate entity):
          Email —fromPerson→ Person
          Email —hasDocxArtifact→ DocxArtifact —hasImage→ Image
          Email —extractedAsEml→ L4 SMTPMailDataEvent
        Never uses deprecated skip edges (belongsToSession / reconstructedFrom / hasEvent).
        """
        rows = self.run(
            """
            MATCH (a {uri: $uri})
            OPTIONAL MATCH (da:DocxArtifact)-[:hasImage]->(a)
            OPTIONAL MATCH (em0:Email)-[:hasDocxArtifact]->(a)
            OPTIONAL MATCH (emD:Email)-[:hasDocxArtifact]->(da)
            OPTIONAL MATCH (a)<-[:fromPerson]-(em2:Email)
            // HTTP content layer → response event (adjacent L5→L4)
            OPTIONAL MATCH (a)-[:extractedAsHtml|extractedAsHttpObject]->(evHttp)
            WITH a, da, coalesce(em0, emD, em2) AS em, evHttp
            // Content layer → event (adjacent L5→L4 specialised bridges only)
            OPTIONAL MATCH (a)-[:extractedAsEml|decodedByBase64|extractedAsHtml|extractedAsHttpObject]->(ev1)
            OPTIONAL MATCH (em)-[:extractedAsEml]->(ev3)
            WITH a, da, em, evHttp,
                 CASE
                   WHEN any(l IN labels(a) WHERE l STARTS WITH 'SMTP' OR l STARTS WITH 'HTTP')
                     THEN a
                   ELSE coalesce(evHttp, ev1, ev3)
                 END AS ev
            // Session only via L4↔L3 (no L5→L3 belongsToSession)
            OPTIONAL MATCH (ev)-[:inSession]->(s2)
            OPTIONAL MATCH (ev)<-[:hasProtocolEvent]-(s3)
            OPTIONAL MATCH (a)-[:inSession]->(s4)
            OPTIONAL MATCH (a)<-[:hasProtocolEvent]-(s5)
            WITH a, da, em, ev,
                 coalesce(s2, s3, s4, s5) AS s
            // Flow only via L3↔L2 (no L4↔L2 reconstructedFrom/hasEvent)
            OPTIONAL MATCH (f1:NetworkFlow)-[:hasSession]->(s)
            RETURN a, da, em, s, ev, f1 AS f
            """,
            uri=anchor_uri,
        )
        if not rows:
            return []
        a = self._record_to_node(rows[0].get("a"))
        if not a:
            return []

        # If the anchor itself is an event/session/flow, compose by layer
        if a.entity_type == "NetworkFlow":
            return [[(a, None)]]

        out: list[list[tuple[GraphNode, str | None]]] = []
        seen_paths: set[tuple[tuple[str, str | None], ...]] = set()
        for row in rows:
            s = self._record_to_node(row.get("s"))
            ev = self._record_to_node(row.get("ev"))
            f = self._record_to_node(row.get("f"))
            doc_art = self._record_to_node(row.get("da"))
            em = self._record_to_node(row.get("em"))
            path_nodes: list[tuple[GraphNode, str | None]] = []

            if a.entity_type in {"SmtpSession", "HttpSession"}:
                if f:
                    path_nodes.append((f, None))
                    path_nodes.append((a, "hasSession"))
                else:
                    path_nodes.append((a, None))
            elif a.layer == "L4":
                # Require adjacent L4←L3←L2; do not shortcut to Flow without Session.
                if f and s:
                    path_nodes.append((f, None))
                    path_nodes.append((s, "hasSession"))
                    path_nodes.append((a, "hasProtocolEvent"))
                elif s:
                    path_nodes.append((s, None))
                    path_nodes.append((a, "hasProtocolEvent"))
                else:
                    path_nodes.append((a, None))
            else:
                # L5 content anchor: Flow → Session → Event → Email → DocxArtifact → Image / HttpArtifact
                # Only emit a hop when the adjacent lower layer is present (no skip-layer rel labels).
                if f and s:
                    path_nodes.append((f, None))
                    path_nodes.append((s, "hasSession"))
                elif s:
                    path_nodes.append((s, None))
                if ev:
                    path_nodes.append((ev, "hasProtocolEvent" if s else None))
                if a.entity_type == "Email":
                    path_nodes.append((a, "extractedAsEml" if ev else None))
                elif a.entity_type == "Person":
                    if em:
                        path_nodes.append((em, "extractedAsEml" if ev else None))
                    path_nodes.append((a, "fromPerson"))
                elif a.entity_type == "DocxArtifact":
                    if em:
                        path_nodes.append((em, "extractedAsEml" if ev else None))
                    path_nodes.append((a, "hasDocxArtifact"))
                elif a.entity_type == "Image":
                    if em:
                        path_nodes.append((em, "extractedAsEml" if ev else None))
                    if doc_art:
                        path_nodes.append((doc_art, "hasDocxArtifact"))
                    path_nodes.append((a, "hasImage"))
                elif a.entity_type == "Credential":
                    path_nodes.append((a, "decodedByBase64" if ev else None))
                elif a.entity_type in {"HtmlArtifact", "HttpArtifact"}:
                    kind = str(a.props.get("artifactKind") or "").lower()
                    rel = (
                        "extractedAsHtml"
                        if (a.entity_type == "HtmlArtifact" or kind == "html")
                        else "extractedAsHttpObject"
                    )
                    path_nodes.append((a, rel if ev else None))
                else:
                    path_nodes.append((a, None))

            norm = _normalize_path(path_nodes)
            if not norm:
                continue
            key = tuple((n.uri, r) for n, r in norm)
            if key in seen_paths:
                continue
            seen_paths.add(key)
            out.append(norm)
        out.sort(key=lambda p: tuple((n.uri, r or "") for n, r in p))
        return out

    def path_to_flow_root(self, anchor_uri: str) -> list[tuple[GraphNode, str | None]]:
        """Single representative backtrack path anchor → … → NetworkFlow (see paths_to_flow_root)."""
        paths = self.paths_to_flow_root(anchor_uri)
        return paths[0] if paths else []


def _normalize_path(
    items: list[tuple[GraphNode, str | None]],
) -> list[tuple[GraphNode, str | None]]:
    """Deduplicate URIs; set the first node's relation to None."""
    out: list[tuple[GraphNode, str | None]] = []
    seen: set[str] = set()
    for node, rel in items:
        if node.uri in seen:
            continue
        seen.add(node.uri)
        out.append((node, None if not out else rel))
    return out


def extract_emails(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text or "")


# Object properties for role binding / answer derivation (not arbitrary neighbors)
ROLE_BIND_RELS = frozenset({
    "fromPerson",
    "usesEmailAddress",
    "hasSender",
    "hasRecipient",
})
DERIVE_RELS = frozenset({
    "fromPerson",
    "usesEmailAddress",
    "hasSender",
    "hasRecipient",
    "extractedAsEml",
    "extractedAsHtml",
    "extractedAsHttpObject",
    "decodedByBase64",
    "hasDocxArtifact",
    "hasImage",
    "inSession",
    "hasProtocolEvent",
    "belongsToFlow",
    "hasPacket",
    "hasSession",
    "sameFileAs",
    "hasHttpResponse",
    "respondsTo",
})


def parse_question_roles(question_text: str) -> dict[str, Any]:
    """Extract role constraints from the question text (Ann / secret lover, etc.)."""
    q = question_text or ""
    ql = q.lower()
    has_ann = bool(re.search(r"\bann\b|安", q, flags=re.I))
    has_lover = bool(re.search(r"爱人|情人|lover|sweetheart|mistersecret", q, flags=re.I))
    # Ann's email/password → the answer subject is Ann
    ann_is_subject = has_ann and not has_lover and bool(
        re.search(
            r"ann\s*的|ann'?s|ann\s*邮箱|ann\s*电邮|ann\s*口令",
            q,
            flags=re.I,
        )
    )
    # Ann's lover... / attachment/location, etc. → Ann as sender constraint
    ann_is_sender = has_ann and (
        has_lover
        or bool(re.search(r"附件|docx|图片|地点|携带|嵌入", q, flags=re.I))
    )
    return {
        "has_ann": has_ann,
        "has_lover": has_lover,
        "ann_is_subject": ann_is_subject,
        "ann_is_sender": bool(ann_is_sender or (has_ann and not ann_is_subject)),
        "person_keywords": ["Ann", "Dercover"] if has_ann else [],
    }


@dataclass
class RoleBinding:
    """How the anchor relates to a Person via role binding."""

    person: GraphNode
    bind_rel: str
    via_email: GraphNode | None = None
    hops_from_person: list[tuple[str, str]] = field(default_factory=list)  # (rel, uri)


def collect_ann_person(kb: "Neo4jKB") -> GraphNode | None:
    for n in kb.find_seeds("Person", keyword="Ann", limit=5):
        name = str(n.props.get("personName") or n.uri)
        if re.search(r"ann", name, flags=re.I):
            return n
    return None


def expand_role_closure(kb: "Neo4jKB", person: GraphNode) -> dict[str, RoleBinding]:
    """Starting from Person, expand the closure of nodes "bound to this role" along derivable edges."""
    out: dict[str, RoleBinding] = {
        person.uri: RoleBinding(person=person, bind_rel="self", hops_from_person=[])
    }
    # Person → EmailAddress
    for e in kb.neighbors(person.uri, limit=20):
        if e.relation == "usesEmailAddress" and e.neighbor.entity_type == "EmailAddress":
            out[e.neighbor.uri] = RoleBinding(
                person=person,
                bind_rel="usesEmailAddress",
                hops_from_person=[("usesEmailAddress", e.neighbor.uri)],
            )
    # Email → fromPerson → Person
    emails: list[GraphNode] = []
    for e in kb.neighbors(person.uri, limit=30):
        if e.relation == "fromPerson" and e.neighbor.entity_type == "Email":
            emails.append(e.neighbor)
            out[e.neighbor.uri] = RoleBinding(
                person=person,
                bind_rel="fromPerson",
                via_email=e.neighbor,
                hops_from_person=[("fromPerson", e.neighbor.uri)],
            )
    for em in emails:
        for e in kb.neighbors(em.uri, limit=30):
            nb = e.neighbor
            if e.relation in {"hasSender", "hasRecipient"} and nb.entity_type == "EmailAddress":
                out.setdefault(
                    nb.uri,
                    RoleBinding(
                        person=person,
                        bind_rel=e.relation,
                        via_email=em,
                        hops_from_person=[("fromPerson", em.uri), (e.relation, nb.uri)],
                    ),
                )
            if e.relation == "extractedAsEml":
                out.setdefault(
                    nb.uri,
                    RoleBinding(
                        person=person,
                        bind_rel=e.relation,
                        via_email=em,
                        hops_from_person=[("fromPerson", em.uri), (e.relation, nb.uri)],
                    ),
                )
            if e.relation == "hasDocxArtifact" and nb.entity_type == "DocxArtifact":
                out.setdefault(
                    nb.uri,
                    RoleBinding(
                        person=person,
                        bind_rel="hasDocxArtifact",
                        via_email=em,
                        hops_from_person=[("fromPerson", em.uri), ("hasDocxArtifact", nb.uri)],
                    ),
                )
                for e2 in kb.neighbors(nb.uri, limit=12):
                    if e2.relation == "hasImage":
                        out.setdefault(
                            e2.neighbor.uri,
                            RoleBinding(
                                person=person,
                                bind_rel="hasImage",
                                via_email=em,
                                hops_from_person=[
                                    ("fromPerson", em.uri),
                                    ("hasDocxArtifact", nb.uri),
                                    ("hasImage", e2.neighbor.uri),
                                ],
                            ),
                        )
        # Adjacent only: Email → L4 event → L3 session → sibling L4 events
        for e in kb.neighbors(em.uri, limit=20):
            if e.relation != "extractedAsEml":
                continue
            if e.neighbor.layer != "L4":
                continue
            ev = e.neighbor
            out.setdefault(
                ev.uri,
                RoleBinding(
                    person=person,
                    bind_rel=e.relation,
                    via_email=em,
                    hops_from_person=[("fromPerson", em.uri), (e.relation, ev.uri)],
                ),
            )
            for e2 in kb.neighbors(ev.uri, limit=20):
                if e2.relation != "inSession" or e2.neighbor.entity_type not in {
                    "SmtpSession",
                    "HttpSession",
                }:
                    continue
                sess = e2.neighbor
                out.setdefault(
                    sess.uri,
                    RoleBinding(
                        person=person,
                        bind_rel="inSession",
                        via_email=em,
                        hops_from_person=[
                            ("fromPerson", em.uri),
                            (e.relation, ev.uri),
                            ("inSession", sess.uri),
                        ],
                    ),
                )
                for e3 in kb.neighbors(sess.uri, limit=40):
                    if e3.relation == "hasProtocolEvent" and e3.neighbor.layer == "L4":
                        out.setdefault(
                            e3.neighbor.uri,
                            RoleBinding(
                                person=person,
                                bind_rel="hasProtocolEvent",
                                via_email=em,
                                hops_from_person=[
                                    ("fromPerson", em.uri),
                                    (e.relation, ev.uri),
                                    ("inSession", sess.uri),
                                    ("hasProtocolEvent", e3.neighbor.uri),
                                ],
                            ),
                        )
    # Credential: username = Ann's email
    ann_addrs: set[str] = set()
    for uri in list(out.keys()):
        rows = kb.run("MATCH (n:EmailAddress {uri:$u}) RETURN n LIMIT 1", u=uri)
        if not rows:
            continue
        node = kb._record_to_node(rows[0]["n"])  # noqa: SLF001
        if node:
            ann_addrs.add(str(node.props.get("emailAddress") or "").lower())
    for cred in kb.find_seeds("Credential", keyword="", limit=10):
        user = str(cred.props.get("username") or "").lower()
        if user and user in ann_addrs:
            out[cred.uri] = RoleBinding(
                person=person,
                bind_rel="usesEmailAddress",
                hops_from_person=[("credentialOf", cred.uri)],
            )
    return out


def lover_email_uris(kb: "Neo4jKB", ann: GraphNode) -> set[str]:
    """Email URIs sent by Ann that can be identified as secret-lover communication."""
    out: set[str] = set()
    for e in kb.neighbors(ann.uri, limit=30):
        if e.relation != "fromPerson" or e.neighbor.entity_type != "Email":
            continue
        em = e.neighbor
        blob = " ".join(
            str(em.props.get(k) or "")
            for k in (
                "mailSubject",
                "mailBodyExcerpt",
                "attachmentFileNames",
                "recipientAddress",
            )
        ).lower()
        if any(
            k in blob
            for k in (
                "rendezvous",
                "sweetheart",
                "secretrendezvous",
                "mistersecret",
                "passport",
                "bathing",
            )
        ):
            out.add(em.uri)
    return out


def filter_anchors_by_role(
    kb: "Neo4jKB",
    anchors: list[tuple[GraphNode, str, str]],
    *,
    question_text: str,
    answer: str,
) -> list[tuple[GraphNode, str, str, RoleBinding | None]]:
    """Filter: anchors must connect to the question's person through role-derivable relationships."""
    roles = parse_question_roles(question_text)
    ann = collect_ann_person(kb) if roles.get("has_ann") else None
    if not ann:
        return [(n, f, v, None) for n, f, v in anchors]

    closure = expand_role_closure(kb, ann)
    lover_mails = lover_email_uris(kb, ann) if roles.get("has_lover") else set()

    kept: list[tuple[GraphNode, str, str, RoleBinding | None]] = []
    for node, field, val in anchors:
        bind = closure.get(node.uri)
        if roles.get("ann_is_subject"):
            # Ann's email/password: must be within Ann's role closure
            if not bind:
                continue
            # For email questions, do not incorrectly include the recipient side
            if field in {"recipientAddress", "mailTo", "to_address"}:
                continue
            if node.entity_type == "EmailAddress":
                # Must be usesEmailAddress or hasSender (outgoing)
                if bind.bind_rel not in {"usesEmailAddress", "hasSender", "fromPerson", "self"}:
                    # hasRecipient to Ann's own email is also possible (rare)
                    if bind.bind_rel != "hasSender":
                        pass
            kept.append((node, field, val, bind))
            continue

        if roles.get("has_lover"):
            # Lover email: the anchor belongs to the lover's email session and Ann is fromPerson
            if node.entity_type == "Email":
                if node.uri not in lover_mails:
                    continue
                if field not in {"recipientAddress", "to_address", "mailTo"}:
                    # Item/attachment questions allow body / attachment fields
                    if field not in {
                        "mailBodyExcerpt",
                        "attachmentFileNames",
                        "mailSubject",
                    }:
                        continue
            elif node.entity_type == "EmailAddress":
                # Must be hasRecipient of the lover's email
                ok = False
                for em_uri in lover_mails:
                    em_node = None
                    rows = kb.run("MATCH (n {uri:$u}) RETURN n LIMIT 1", u=em_uri)
                    if rows:
                        em_node = kb._record_to_node(rows[0]["n"])  # noqa: SLF001
                    for e in kb.neighbors(em_uri, limit=12):
                        if (
                            e.relation == "hasRecipient"
                            and e.neighbor.uri == node.uri
                        ):
                            ok = True
                            bind = RoleBinding(
                                person=ann,
                                bind_rel="hasRecipient",
                                via_email=em_node,
                                hops_from_person=[
                                    ("fromPerson", em_uri),
                                    ("hasRecipient", node.uri),
                                ],
                            )
                            break
                    if ok:
                        break
                if not ok:
                    continue
            elif node.entity_type in {"Image", "DocxArtifact"}:
                if not bind:
                    continue
                # DocxArtifact/Image must come from the lover's email
                if bind.via_email and bind.via_email.uri not in lover_mails:
                    continue
            elif node.layer == "L4":
                if not bind:
                    continue
                # RCPT/MAIL events must be in the same session as the lover's email
                if field in {"mailTo", "recipientAddress"} or "Rcpt" in node.entity_type:
                    if bind.via_email and bind.via_email.uri not in lover_mails:
                        continue
                elif "MailFrom" in node.entity_type or field == "mailFrom":
                    # Lover questions generally do not use MAIL FROM as the answer anchor
                    continue
            else:
                if not bind:
                    continue
            kept.append((node, field, val, bind))
            continue

        # Default: if there is an Ann constraint, it must be within the closure
        if roles.get("ann_is_sender") or roles.get("has_ann"):
            if not bind:
                continue
        kept.append((node, field, val, bind))
    return kept


def enrich_path_with_role(
    path: list[tuple[GraphNode, str | None]],
    *,
    anchor: GraphNode,
    bind: RoleBinding | None,
) -> list[tuple[GraphNode, str | None]]:
    """Weave Person and binding relationships such as fromPerson/usesEmailAddress into the evidence chain.

    Typical forms:
    - Email anchor: … → Email —fromPerson→ Person
    - EmailAddress anchor: … → Email —fromPerson→ Person —usesEmailAddress→ EmailAddress
    - L4 event anchor: … → Session → Email —fromPerson→ Person, while keeping the Event answer node
    """
    if not bind or not bind.person:
        return path
    person = bind.person
    via = bind.via_email
    base = [(n, r) for n, r in path if n.entity_type != "Person"]

    def _norm(
        items: list[tuple[GraphNode, str | None]],
    ) -> list[tuple[GraphNode, str | None]]:
        out: list[tuple[GraphNode, str | None]] = []
        seen: set[str] = set()
        for n, r in items:
            if n.uri in seen:
                continue
            seen.add(n.uri)
            out.append((n, None if not out else r))
        return out

    # EmailAddress
    if anchor.entity_type == "EmailAddress":
        # Prefix: remove the old anchor and Person
        out = [(n, r) for n, r in base if n.uri != anchor.uri]
        if via and via.uri not in {n.uri for n, _ in out}:
            out.append((via, "extractedAsEml"))
        if bind.bind_rel == "hasRecipient":
            # Lover: … → Email —fromPerson→ Person(Ann) — (narratively back to Email) —hasRecipient→ EmailAddress
            # Linearized as: … → Email → Person → EmailAddress(hasRecipient)
            out.append((person, "fromPerson"))
            out.append((anchor, "hasRecipient"))
            return _norm(out)
        # Ann herself: … → Email —fromPerson→ Person —usesEmailAddress→ EmailAddress
        out.append((person, "fromPerson"))
        out.append((anchor, "usesEmailAddress"))
        return _norm(out)

    # Email: … → Email → Person
    if anchor.entity_type == "Email":
        out = list(base)
        if not any(n.uri == anchor.uri for n, _ in out):
            out.append((anchor, "extractedAsEml"))
        out.append((person, "fromPerson"))
        return _norm(out)

    # L4: … → Session → Event(answer) → Email → Person
    if anchor.layer == "L4":
        out = list(base)
        if via and via.uri not in {n.uri for n, _ in out}:
            out.append((via, "extractedAsEml"))
        out.append((person, "fromPerson"))
        return _norm(out)

    # DocxArtifact/image, etc.: ensure via Email
    out = list(base)
    if via and via.uri not in {n.uri for n, _ in out}:
        # Insert before the anchor
        tmp: list[tuple[GraphNode, str | None]] = []
        for n, r in out:
            if n.uri == anchor.uri and via.uri not in {x.uri for x, _ in tmp}:
                tmp.append((via, "extractedAsEml"))
                tmp.append((person, "fromPerson"))
            tmp.append((n, r))
        out = tmp
    elif person.uri not in {n.uri for n, _ in out}:
        out.append((person, "fromPerson"))
    return _norm(out)
