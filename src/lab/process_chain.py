"""Structured description of student action chains — based on the 6-layer traffic ontology (L0–L5).

Design goals
------------
1. Abstract the "process text in student reports" uniformly into a `ProcessChain` — a sequence of
   `ProcessChainStep`s with layer labels; each step must be reverse-lookupable by Agent 2 using TTL URIs.
2. Share the same schema between Agent 1 (process description) and Agent 3 (scoring); subsequently Agent 1
   directly generates the ProcessChain dict, and Agent 3 scores according to the rubric fields.
3. Validation of 6 layers ↔ actions ↔ evidence is centrally maintained in this file; the `action` field is free text
   (a Chinese verb phrase is fine), and the ontology does not constrain verb naming — only the correspondence between
   layer and evidence.

Non-dependencies
----------------
- Does not read TTL (schema decoupled from data)
- Does not call an LLM (pure static validation)
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Literal


# =============================================================================
# 6-layer constants and typical action lists (based on L0–L5 classes in ontology/forensic-traffic.ttl)
# =============================================================================

LAYER_L0 = "L0"  # byte stream (the PCAP file itself)
LAYER_L1 = "L1"  # packet (fto:NetworkPacket)
LAYER_L2 = "L2"  # network flow (fto:NetworkFlow)
LAYER_L3 = "L3"  # session layer (fto:SmtpSession / HttpSession / FtpSession / DnsQuerySession / TlsHandshakeSession)
LAYER_L4 = "L4"  # protocol events (fto:ApplicationLayerEvent + 22 subclasses)
LAYER_L5 = "L5"  # content layer (fto:Email / DocxArtifact / Image / Credential / EmailAddress)

LAYERS = (LAYER_L0, LAYER_L1, LAYER_L2, LAYER_L3, LAYER_L4, LAYER_L5)

# Ontology class corresponding to each layer (consistent with ontology/forensic-traffic.ttl) — Agent 1 must
# specify in expected_class the ontology class corresponding to the Lx operated on in this step (down to the subclass), and Agent 2 performs
# the "uri a expected_class" validation accordingly.
#
# L0 byte stream has no ontology class (the operation object is the pcap file itself), so L0's expected_class
# may be empty or set to "fto:ByteStreamFile" (if the ontology later adds a file class).
#
# Note: the value of the following dict is "the set of expected_class values allowed for this layer", used by
# Agent 2 for whitelist validation; Agent 1 only needs to pick the single most precise subclass from it.
LAYER_EXPECTED_CLASSES: dict[str, tuple[str, ...]] = {
    LAYER_L0: (
        # L0 byte stream has no named class in the ontology yet; the operation object is the PCAP file or the bytes of an exported attachment.
        # expected_class may be empty (fto:ByteStreamFile is not registered in the ontology, so it is ignored separately).
        "fto:ByteStream",
        "fto:ByteStreamFile",
    ),
    LAYER_L1: (
        "fto:NetworkPacket",
    ),
    LAYER_L2: (
        "fto:NetworkFlow",
    ),
    LAYER_L3: (
        "fto:SmtpSession",
        "fto:HttpSession",
        "fto:FtpSession",
        "fto:DnsQuerySession",
        "fto:TlsHandshakeSession",
    ),
    LAYER_L4: (
        # SMTP sub-events
        "fto:SMTPHeloEvent",
        "fto:SMTPAuthEvent",
        "fto:SMTPMailFromEvent",
        "fto:SMTPMailToEvent",
        "fto:SMTPMailDataEvent",
        "fto:SMTPDataStartEvent",
        "fto:SMTPResponseEvent",
        "fto:SMTPQuitEvent",
        # HTTP sub-events
        "fto:HTTPRequestEvent",
        "fto:HTTPPostEvent",
        "fto:HTTPResponseEvent",
        # FTP sub-events
        "fto:FTPCommandEvent",
        "fto:FTPResponseEvent",
        # DNS sub-events
        "fto:DNSQueryEvent",
        "fto:DNSAnswerEvent",
        # TLS
        "fto:TLSConnectionEvent",
        # Telnet / YMSG
        "fto:TelnetCommandEvent",
        "fto:YMSGEvent",
        # fallback
        "fto:ApplicationLayerEvent",
    ),
    LAYER_L5: (
        "fto:Email",
        "fto:DocxArtifact",
        "fto:ProtocolSummary",
    ),
}

# Cross-layer bridges — aligned with object properties in the ontology
BRIDGE_L2_TO_L3 = "flow_to_session"          # corresponds to fto:hasSession
BRIDGE_L3_TO_L4 = "session_to_event"         # corresponds to fto:hasProtocolEvent
BRIDGE_L4_TO_L5 = "event_to_content"         # corresponds to fto:extractedAsEml / decodedByBase64 / extractedAsHttpObject
BRIDGE_L5_TO_L0 = "content_to_bytes"         # decompress / md5sum back to bytes
BRIDGE_L1_TO_L2 = "packet_to_flow"           # reverse of fto:belongsToFlow
BRIDGE_FOLLOW_STREAM = "follow_stream"       # L2 Follow TCP Stream → L3 session (most common)

CROSS_LAYER_BRIDGES = frozenset({
    BRIDGE_L1_TO_L2,
    BRIDGE_L2_TO_L3,
    BRIDGE_L3_TO_L4,
    BRIDGE_L4_TO_L5,
    BRIDGE_L5_TO_L0,
    BRIDGE_FOLLOW_STREAM,
})


# =============================================================================
# Failure mode table (layer misalignments Agent 2 must recognize)
# =============================================================================

LAYER_MISALIGNMENTS: dict[tuple[str, str], str] = {
    (LAYER_L1, LAYER_L2): (
        "Treating single-packet fields (IP/TCP headers) as flow-level evidence — 'TCP Flags=PSH,ACK' is L1, not L2"
    ),
    (LAYER_L2, LAYER_L3): (
        "Treating a 5-tuple flow as a session — 'saw 5 SMTP flows' is L2, not L3; an SMTP session = EHLO→QUIT"
    ),
    (LAYER_L3, LAYER_L4): (
        "Treating a session as a single event — 'the session contains MAIL FROM' should be L4 (MAIL FROM is an L4 event)"
    ),
    (LAYER_L4, LAYER_L5): (
        "Treating protocol commands as high-level entities — 'saw MAIL FROM:sneakyg33k@aol.com' is L4; email subject=... is L5"
    ),
    (LAYER_L5, LAYER_L0): (
        "Treating a content-layer entity as bytes — 'email attachment secretrendezvous.docx' is L5; decompressed word/media/image1.png is L0"
    ),
}


# =============================================================================
# Evidence fields and layer correspondence
# =============================================================================

# Required evidence fields per layer:
#   - v2: each layer must provide `description` (a string) — use **natural language to describe the evidence of this step**
#     (avoid URI placeholders causing Agent 2 to misjudge as unverifiable during reverse lookup because the TTL node cannot be found)
#   - optional `field_values` (dict) — records key field values observed by the student
#     (e.g. {"mailFrom": "sneakyg33k@aol.com"}, {"port": 587})
#   - optional `reference` (string) — citation source (e.g. "Figure 3", "main text", "Figure 7+Figure 8")
#   - L0 may still include `file_path` / `tool_called`
LAYER_REQUIRED_EVIDENCE: dict[str, tuple[str, ...]] = {
    LAYER_L1: ("description",),
    LAYER_L2: ("description",),
    LAYER_L3: ("description",),
    LAYER_L4: ("description",),
    LAYER_L5: ("description",),
}


# =============================================================================
# Data structures
# =============================================================================

Confidence = Literal["explicit", "inferred", "unclear"]


@dataclass
class ProcessChainStep:
    """A single step in the student action chain.

    v2 (lab-process-chain/2-global) adds the ``question_keys`` field: it indicates which questions'
    conclusions this step supports. One step can support multiple questions at the same time (e.g. "filter SMTP flows" supports
    Q1/Q2/Q3 simultaneously); when splitting R_i, membership is used, and a step can go into multiple questions and be scored separately.
    """

    step: int
    layer: str  # "L0" .. "L5"
    action: str  # verb phrase, e.g. "filter_flow" / "follow_stream" / "md5sum_file"
    expected_class: str = ""  # ontology class corresponding to the Lx object operated on in this step (down to subclass), e.g. "fto:SmtpSession" / "fto:SMTPMailFromEvent" / "fto:Email"
    evidence: dict[str, Any] = field(default_factory=dict)
    cross_layer_bridge: str | None = None  # one of CROSS_LAYER_BRIDGES
    confidence: Confidence = "explicit"
    question_keys: list[str] = field(default_factory=list)  # v2: ["Q1","Q5"] etc.

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Do not write question_keys when empty (save storage, align with older versions)
        if not d.get("question_keys"):
            d.pop("question_keys", None)
        return d


@dataclass
class ProcessChain:
    """The action process chain for one question from a student.

    v1 (lab-process-chain/1): single-question chain, one per question (extracted per question).
    v2 (lab-process-chain/2-global): global chain, one per report; steps[].question_keys
        indicates the question numbers supported by each step; when scoring, Agent 3 splits into R_i per question according to question_keys.
    """

    schema_version: str = "lab-process-chain/1"
    question_index: str = ""  # required for v1; empty for v2 (global chain does not bind to a single question)
    student_answer: str = ""
    steps: list[ProcessChainStep] = field(default_factory=list)
    layer_coverage: dict[str, bool] = field(default_factory=dict)
    cross_layer_jumps: int = 0
    weak_steps: list[int] = field(default_factory=list)
    # ---- v2 only ----
    global_question_count: int = 0  # number of questions in the case (e.g. 8)
    question_to_steps: dict[str, list[int]] = field(default_factory=dict)  # {"Q1":[1,3,5], ...}

    def to_dict(self) -> dict[str, Any]:
        d = {
            "schema": self.schema_version,
            "question_index": self.question_index,
            "student_answer": self.student_answer,
            "steps": [s.to_dict() for s in self.steps],
            "layer_coverage": dict(self.layer_coverage),
            "cross_layer_jumps": self.cross_layer_jumps,
            "weak_steps": list(self.weak_steps),
        }
        if self.schema_version == "lab-process-chain/2-global":
            d["global_question_count"] = self.global_question_count
            d["question_to_steps"] = dict(self.question_to_steps)
        return d


# =============================================================================
# Validation
# =============================================================================


class ProcessChainValidationError(ValueError):
    """Specific error when ProcessChain does not satisfy the ontology model."""


def normalize_evidence(evidence: dict[str, Any] | None, *, action: str = "") -> dict[str, Any]:
    """Normalize legacy URI-array evidence into a v2 description string.

    Agent 1 occasionally still outputs packet_uris/flow_uris/...; Agent 2 should not rely on these placeholders.
    If description is missing, synthesize a natural-language description from the URI lists / filter / field_values / action.
    """
    ev = dict(evidence or {})
    desc = ev.get("description")
    if isinstance(desc, str) and desc.strip():
        return ev

    parts: list[str] = []
    if action and str(action).strip():
        parts.append(str(action).strip())

    uri_keys = (
        ("packet_uris", "packets"),
        ("flow_uris", "flows"),
        ("session_uris", "sessions"),
        ("event_uris", "events"),
        ("content_uris", "content"),
    )
    for key, label in uri_keys:
        arr = ev.get(key)
        if isinstance(arr, list) and arr:
            # Do not write fake URIs into description (avoid misleading Agent 2); record only the count and layer label
            parts.append(f"{label}×{len(arr)}")
            # Drop fake URIs to avoid downstream misuse
            ev.pop(key, None)

    if ev.get("filter"):
        parts.append(f"filter={ev['filter']}")
    if ev.get("protocol"):
        parts.append(f"protocol={ev['protocol']}")
    if ev.get("file_path"):
        parts.append(f"file={ev['file_path']}")
    if ev.get("tool_called"):
        parts.append(f"tool={ev['tool_called']}")

    fv = ev.get("field_values")
    if isinstance(fv, dict) and fv:
        kv = "; ".join(f"{k}={v}" for k, v in list(fv.items())[:5])
        if kv:
            parts.append(kv)

    if not parts:
        parts.append("(evidence description missing; only layer/class information retained)")

    ev["description"] = "; ".join(parts)
    return ev


def validate_step(step: ProcessChainStep) -> None:
    """Validate a single step: layer is valid, evidence matches layer, bridge is in the enum."""
    if step.layer not in LAYERS:
        raise ProcessChainValidationError(
            f"step {step.step}: layer={step.layer!r} not in L0..L5"
        )

    # Compatible old URI evidence → description
    step.evidence = normalize_evidence(step.evidence, action=step.action)

    required = LAYER_REQUIRED_EVIDENCE.get(step.layer, ())
    for field_name in required:
        value = step.evidence.get(field_name)
        if value is None or value == "" or value == [] or value == {}:
            raise ProcessChainValidationError(
                f"step {step.step} (layer {step.layer}): "
                f"evidence.{field_name} is required and must be a non-empty value"
            )
        # description must be a string; field_values/reference/file_path etc. may be multiple types
        if field_name == "description" and not isinstance(value, str):
            raise ProcessChainValidationError(
                f"step {step.step} (layer {step.layer}): "
                f"evidence.description must be a string (got {type(value).__name__})"
            )

    # expected_class: L1–L5 required and must be in the LAYER_EXPECTED_CLASSES whitelist
    # L0 is file/byte operation, ontology does not yet provide a dedicated class, so empty is allowed, as are "fto:ByteStream" / "fto:ByteStreamFile", etc.
    if step.layer == LAYER_L0:
        if step.expected_class and step.expected_class not in LAYER_EXPECTED_CLASSES[LAYER_L0]:
            raise ProcessChainValidationError(
                f"step {step.step} (layer L0): "
                f"expected_class={step.expected_class!r} not in L0 whitelist "
                f"(leave empty or use {list(LAYER_EXPECTED_CLASSES[LAYER_L0])})"
            )
    elif step.layer in LAYER_EXPECTED_CLASSES:
        allowed = LAYER_EXPECTED_CLASSES[step.layer]
        if not step.expected_class:
            raise ProcessChainValidationError(
                f"step {step.step} (layer {step.layer}): expected_class is required"
            )
        if step.expected_class not in allowed:
            raise ProcessChainValidationError(
                f"step {step.step} (layer {step.layer}): "
                f"expected_class={step.expected_class!r} not in {list(allowed)}"
            )

    if step.cross_layer_bridge is not None:
        if step.cross_layer_bridge not in CROSS_LAYER_BRIDGES:
            raise ProcessChainValidationError(
                f"step {step.step}: bridge={step.cross_layer_bridge!r} "
                f"not in {sorted(CROSS_LAYER_BRIDGES)}"
            )

    if step.confidence not in ("explicit", "inferred", "unclear"):
        raise ProcessChainValidationError(
            f"step {step.step}: confidence={step.confidence!r} invalid"
        )


def validate_chain(chain: ProcessChain) -> None:
    """Validate the whole chain and compute layer_coverage / weak_steps / cross_layer_jumps.

    Supports two schemas:
      - v1 (lab-process-chain/1): question_index required, question_keys not required
      - v2 (lab-process-chain/2-global): question_index empty, steps must fill question_keys
    """
    if chain.schema_version not in ("lab-process-chain/1", "lab-process-chain/2-global"):
        raise ProcessChainValidationError(
            f"schema_version={chain.schema_version!r} not in "
            "('lab-process-chain/1', 'lab-process-chain/2-global')"
        )

    is_global = chain.schema_version == "lab-process-chain/2-global"

    if not is_global and not chain.question_index:
        raise ProcessChainValidationError("question_index is empty (required for v1)")

    if is_global and chain.global_question_count <= 0:
        raise ProcessChainValidationError(
            "v2 global chain must fill global_question_count (number of questions in the case)"
        )

    seen_steps: set[int] = set()
    for step in chain.steps:
        if step.step in seen_steps:
            raise ProcessChainValidationError(
                f"duplicate step number: {step.step}"
            )
        seen_steps.add(step.step)
        # v2: question_keys may be empty (shared/unlabeled steps do not go into any R_i); if non-empty, validate format
        if is_global:
            for q in step.question_keys:
                t = str(q).strip().upper()
                if t and not (t.startswith("Q") and t[1:].isdigit()):
                    raise ProcessChainValidationError(
                        f"step {step.step}: question_keys contains an invalid question number {q!r} (should be Q1..Qn)"
                    )
        validate_step(step)

    # Derived metrics (recompute even if the caller already provided them, to ensure consistency)
    coverage = {layer: False for layer in LAYERS}
    weak: list[int] = []
    jumps = 0
    q2s: dict[str, list[int]] = {}
    for step in chain.steps:
        coverage[step.layer] = True
        if step.confidence == "unclear":
            weak.append(step.step)
        if step.cross_layer_bridge is not None:
            jumps += 1
        if is_global and step.question_keys:
            # Multiple labels: one step can be attached to all supported questions (consistent with member attribution in split_chain_for_q)
            for q in step.question_keys:
                t = str(q).strip().upper()
                if t.isdigit():
                    t = f"Q{t}"
                elif t and not t.startswith("Q"):
                    t = f"Q{t}"
                if t.startswith("Q") and t[1:].isdigit():
                    q2s.setdefault(t, []).append(step.step)
    chain.layer_coverage = coverage
    chain.weak_steps = weak
    chain.cross_layer_jumps = jumps
    if is_global:
        chain.question_to_steps = q2s


# =============================================================================
# Utility functions
# =============================================================================


def describe_misalignment(wrong_layer: str, right_layer: str) -> str | None:
    """If (wrong_layer, right_layer) is a common misalignment, return its description; otherwise None."""
    return LAYER_MISALIGNMENTS.get((wrong_layer, right_layer))


__all__ = [
    # constants
    "LAYERS",
    "LAYER_L0", "LAYER_L1", "LAYER_L2", "LAYER_L3", "LAYER_L4", "LAYER_L5",
    "BRIDGE_L1_TO_L2", "BRIDGE_L2_TO_L3", "BRIDGE_L3_TO_L4",
    "BRIDGE_L4_TO_L5", "BRIDGE_L5_TO_L0", "BRIDGE_FOLLOW_STREAM",
    "CROSS_LAYER_BRIDGES",
    "LAYER_MISALIGNMENTS",
    "LAYER_EXPECTED_CLASSES",
    # data structures
    "ProcessChainStep",
    "ProcessChain",
    "ProcessChainValidationError",
    # validation / utilities
    "validate_step",
    "validate_chain",
    "describe_misalignment",
]
