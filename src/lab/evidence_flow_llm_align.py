#!/usr/bin/env python
"""Evidence-flow coverage judgment.

The checklist is generated from the evidence chain (one item per edge). The LLM
only decides which contiguous sub-paths the student process (Gamma or fused
report) covers. Weak operators must not stand in for save-.eml / Base64-decode /
hash / embedded-image steps.

Public output is a span list; paint_edge_scores_from_spans marks covered edges as 1.
"""
from __future__ import annotations

import json
import re
from typing import Any

from ..agent.config import LLMConfig
from .forensics_context import FORENSICS_SCENE, prepend_forensics_user_context
from .span_llm_json import chat_json_object

_JUDGE_INTRO = "Judge which sub-chains of the evidence chain are covered by the student's operations.\n"

_COVERAGE_RULES = """Coverage is judged by sub-chain: determine which contiguous sub-chains of the evidence chain the student's operations cover. An edge-by-edge match is not required. Coverage of a span from the start to the end of the chain is established as long as the student performs a concrete operation on a definite object and obtains the required result; the operation must be reproducible, and the result it produces must be the very entity that the question asks for, not merely an entity of the same kind. Listing answer values, abstract generalizations, or reverse-engineering from answers does not count.
"""

_TASK_GAMMA = """Input: one evidence chain (entities with 0-based hop indices + edges + an illustrative reference_procedure) and the student process steps.
First write a text describing the student's steps for this question, then report every covered sub-chain as a contiguous hop range [start_hop, end_hop]; a sub-chain covers all edges whose endpoints lie within that range, so its end_hop must be the last hop whose entity the student's operation actually reached with matching identity. Do NOT enumerate or judge edges one by one. If some part of the chain is not reached, list those edges in uncovered with a reason.
"""

_TASK_FUSED_REPORT_STEPS = """Input: one evidence chain (entities with 0-based hop indices + edges + an illustrative reference_procedure) and the student report.
First write a text describing the student's steps for this question, then report every covered sub-chain as a contiguous hop range [start_hop, end_hop]; a sub-chain covers all edges whose endpoints lie within that range, so its end_hop must be the last hop whose entity the student's operation actually reached with matching identity. Do NOT enumerate or judge edges one by one. If some part of the chain is not reached, list those edges in uncovered with a reason.
"""

_TASK_FUSED_REPORT_RAW_CHAIN = """Input: one evidence chain (entities with 0-based hop indices + edges) and the student report.
First write a text describing the student's steps for this question, then report every covered sub-chain as a contiguous hop range [start_hop, end_hop]; a sub-chain covers all edges whose endpoints lie within that range, so its end_hop must be the last hop whose entity the student's operation actually reached with matching identity. Do NOT enumerate or judge edges one by one. If some part of the chain is not reached, list those edges in uncovered with a reason.
"""

_OUTPUT_FORMAT = """Output JSON only, in this key order:
{"student_steps":"text describing the student's steps for this question",
 "covered_subchains":[{"start_hop":0,"end_hop":3,"reason":"short reason"}],
 "uncovered":[{"edge_id":"e4","reason":"short reason"}]}
Each covered_subchains entry is one contiguous hop range [start_hop, end_hop] of the chain that the student's operations reach; include a short reason for each. Do not list every edge separately. "uncovered" is optional and only needed for edges the student did not reach. Edges not inside any covered sub-chain are treated as not covered.
Use "step":0 when citing the report.
"""

_FLOW_TARGET_HEADER = ""

_USER_PREAMBLE_COMMON = "First describe the student's steps for this question, then report covered sub-chains as JSON; uncovered edges need a reason.\n"

def build_coverage_user_preamble(*, coverage_ref: str, student_input: str) -> str:
    return "Judge sub-chain coverage from the input below. First describe the student's steps for this question, then report every covered sub-chain as a hop range [start_hop, end_hop]; uncovered edges need a reason.\n"

build_stage_b_user_preamble = build_coverage_user_preamble

_USER_PREAMBLE_GAMMA = build_coverage_user_preamble(coverage_ref="", student_input="")
_USER_PREAMBLE_FUSED_STEPS = _USER_PREAMBLE_GAMMA
_USER_PREAMBLE_FUSED_RAW_CHAIN = _USER_PREAMBLE_GAMMA

_SYSTEM = _JUDGE_INTRO + _COVERAGE_RULES + _TASK_GAMMA + _OUTPUT_FORMAT
SYSTEM_REPORT_STEPS = _JUDGE_INTRO + _COVERAGE_RULES + _TASK_FUSED_REPORT_STEPS + _OUTPUT_FORMAT
SYSTEM_REPORT_RAW_CHAIN = _JUDGE_INTRO + _COVERAGE_RULES + _TASK_FUSED_REPORT_RAW_CHAIN + _OUTPUT_FORMAT


def parse_student_steps_text(data: dict[str, Any]) -> str:
    """Extract the LLM's text description of the student's steps for this question."""
    if not isinstance(data, dict):
        return ""
    for key in (
        "student_steps",
        "student_steps_text",
        "steps_text",
        "student_process",
        "process_text",
    ):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, list):
            parts = [str(x).strip() for x in val if str(x).strip()]
            if parts:
                return "\n".join(parts)
    return ""


def parse_covered_edge_judgment(
    data: dict[str, Any],
    *,
    by_id: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse LLM output {"student_steps": "...", "judgments": [...]}.

    Also tolerates the legacy {"covered": [...], "uncovered": [...]} and
    {"spans": [...]} shapes.
    """
    _ = edges

    def _eid(x: Any) -> str:
        s = str(x or "").strip()
        if s.isdigit():
            s = f"e{s}"
        return s

    def _as_step(raw: Any) -> int | None:
        try:
            return int(raw) if raw not in (None, "") else None
        except (TypeError, ValueError):
            return None

    def _is_true(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        return str(v or "").strip().lower() in {"1", "1.0", "true", "yes", "covered"}

    spans: list[dict[str, Any]] = []
    covered: set[str] = set()
    uncovered: list[dict[str, Any]] = []
    seen_u: set[str] = set()

    raw_subchains = data.get("covered_subchains")
    if raw_subchains is None:
        raw_subchains = data.get("subchains")
    if isinstance(raw_subchains, list) and (
        "covered_subchains" in data or "subchains" in data
    ):
        for item in raw_subchains:
            if not isinstance(item, dict):
                continue
            try:
                sh = int(item.get("start_hop"))
                eh = int(item.get("end_hop"))
            except (TypeError, ValueError):
                continue
            if sh < 0 or eh <= sh:
                continue
            in_ids = [
                eid
                for eid, it in by_id.items()
                if int(it["src_hop"]) >= sh and int(it["dst_hop"]) <= eh
            ]
            if not in_ids:
                continue
            reason = str(item.get("reason") or "").strip()
            spans.append(
                {
                    "edge_id": in_ids[0],
                    "start_hop": sh,
                    "end_hop": eh,
                    "matched_step": _as_step(item.get("step", item.get("matched_step"))),
                    "use_score": 1.0,
                    "op_score": 1.0,
                    "prod_score": 1.0,
                    "edge_score": 1.0,
                    "reason": reason,
                }
            )
            covered.update(in_ids)
        for item in data.get("uncovered") or []:
            if not isinstance(item, dict):
                continue
            eid = _eid(item.get("edge_id") or item.get("edge") or item.get("id"))
            reason = str(item.get("reason") or "").strip()
            if eid in by_id and eid not in covered and eid not in seen_u:
                uncovered.append({"edge_id": eid, "reason": reason or "not covered"})
                seen_u.add(eid)
        for eid in by_id:
            if eid not in covered and eid not in seen_u:
                uncovered.append({"edge_id": eid, "reason": "not covered"})
        return spans, uncovered

    raw_judgments = data.get("judgments")
    if isinstance(raw_judgments, list):
        for item in raw_judgments:
            if not isinstance(item, dict):
                continue
            eid = _eid(item.get("edge_id") or item.get("edge") or item.get("id"))
            it = by_id.get(eid)
            if it is None or eid in covered or eid in seen_u:
                continue
            reason = str(item.get("reason") or "").strip()
            if _is_true(item.get("covered")):
                spans.append(
                    {
                        "edge_id": eid,
                        "start_hop": int(it["src_hop"]),
                        "end_hop": int(it["dst_hop"]),
                        "matched_step": _as_step(item.get("step", item.get("matched_step"))),
                        "use_score": 1.0,
                        "op_score": 1.0,
                        "prod_score": 1.0,
                        "edge_score": 1.0,
                        "reason": reason,
                    }
                )
                covered.add(eid)
            else:
                uncovered.append({"edge_id": eid, "reason": reason or "not covered"})
                seen_u.add(eid)
        for eid in by_id:
            if eid not in covered and eid not in seen_u:
                uncovered.append({"edge_id": eid, "reason": "not covered"})
        return spans, uncovered

    raw_covered = data.get("covered")
    if isinstance(raw_covered, list):
        for item in raw_covered:
            if isinstance(item, str):
                item = {"edge_id": item}
            if not isinstance(item, dict):
                continue
            eid = _eid(item.get("edge_id") or item.get("edge") or item.get("id"))
            it = by_id.get(eid)
            if it is None or eid in covered:
                continue
            step_raw = item.get("step", item.get("matched_step"))
            try:
                step = int(step_raw) if step_raw not in (None, "") else None
            except (TypeError, ValueError):
                step = None
            spans.append(
                {
                    "edge_id": eid,
                    "start_hop": int(it["src_hop"]),
                    "end_hop": int(it["dst_hop"]),
                    "matched_step": step,
                    "use_score": 1.0,
                    "op_score": 1.0,
                    "prod_score": 1.0,
                    "edge_score": 1.0,
                    "reason": str(item.get("reason") or ""),
                }
            )
            covered.add(eid)
    else:
        # Tolerate legacy {"spans":[...]} output.
        for item in data.get("spans") or []:
            if not isinstance(item, dict):
                continue
            eid = _eid(item.get("edge_id"))
            ids = [eid] if eid in by_id else []
            if not ids:
                for x in item.get("edge_ids") or []:
                    if _eid(x) in by_id:
                        ids.append(_eid(x))
            if not ids and item.get("start_hop") is not None and item.get("end_hop") is not None:
                try:
                    sh, eh = int(item["start_hop"]), int(item["end_hop"])
                except (TypeError, ValueError):
                    sh = eh = -1
                for k, it in by_id.items():
                    if int(it["src_hop"]) >= sh and int(it["dst_hop"]) <= eh:
                        ids.append(k)
            for eid in ids:
                if eid in covered:
                    continue
                it = by_id[eid]
                spans.append(
                    {
                        "edge_id": eid,
                        "start_hop": int(it["src_hop"]),
                        "end_hop": int(it["dst_hop"]),
                        "matched_step": item.get("matched_step"),
                        "use_score": 1.0,
                        "op_score": 1.0,
                        "prod_score": 1.0,
                        "edge_score": 1.0,
                        "reason": str(item.get("reason") or ""),
                    }
                )
                covered.add(eid)

    for item in data.get("uncovered") or []:
        if not isinstance(item, dict):
            continue
        eid = _eid(item.get("edge_id") or item.get("edge") or item.get("id"))
        reason = str(item.get("reason") or "").strip()
        if eid in by_id and eid not in covered and eid not in seen_u:
            uncovered.append({"edge_id": eid, "reason": reason or "not covered"})
            seen_u.add(eid)
    for eid in by_id:
        if eid not in covered and eid not in seen_u:
            uncovered.append({"edge_id": eid, "reason": "not covered"})
    return spans, uncovered


def _parse_uncovered_items(
    data: dict[str, Any],
    *,
    by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    edge_ids = set(by_id.keys())
    out: list[dict[str, Any]] = []
    for item in data.get("uncovered") or []:
        if not isinstance(item, dict):
            continue
        eid = str(item.get("edge_id") or "").strip()
        if eid.isdigit() and f"e{eid}" in edge_ids:
            eid = f"e{eid}"
        reason = str(item.get("reason") or "").strip()
        if eid in edge_ids and reason:
            row = {"edge_id": eid, "reason": reason}
            for k in ("use_score", "op_score", "prod_score"):
                if item.get(k) is not None:
                    row[k] = item.get(k)
            out.append(row)
    return out


def _ok01(raw: Any) -> bool:
    try:
        return float(raw) >= 0.999
    except (TypeError, ValueError):
        return str(raw or "").strip().lower() in {"1", "1.0", "true", "yes"}


def _norm_rel(rel: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(rel or "").lower())


def _step_screenshot_text(step: dict[str, Any]) -> str:
    """单步截图转写/操作界面描述。"""
    if not isinstance(step, dict):
        return ""
    ev = step.get("evidence") if isinstance(step.get("evidence"), dict) else {}
    parts: list[str] = []
    for se in ev.get("screenshot_evidence") or []:
        if not isinstance(se, dict):
            continue
        parts.append(str(se.get("label") or ""))
        props = se.get("properties") if isinstance(se.get("properties"), dict) else {}
        parts.append(str(props.get("summary") or ""))
    for key in ("uses", "operates_on"):
        items = step.get(key) or ev.get(key) or []
        if not isinstance(items, list):
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            props = it.get("properties") if isinstance(it.get("properties"), dict) else {}
            role = str(props.get("role") or "").lower()
            kind = str(props.get("type") or it.get("type") or "").lower()
            if kind == "screenshot" or "screenshot" in role:
                parts.append(str(it.get("label") or ""))
                parts.append(str(props.get("summary") or ""))
    return " ".join(parts)


def _collect_judgment_step_ids(judgment: dict[str, Any]) -> set[int]:
    """从 matched_step / matched_steps / reason 中的「步N」收集参与步编号。"""
    ids: set[int] = set()
    raw_ms = judgment.get("matched_steps")
    if isinstance(raw_ms, list):
        for x in raw_ms:
            try:
                ids.add(int(x))
            except (TypeError, ValueError):
                continue
    try:
        ms = judgment.get("matched_step")
        if ms is not None and str(ms).strip() != "":
            ids.add(int(ms))
    except (TypeError, ValueError):
        pass
    for m in re.finditer(r"步\s*(\d+)", str(judgment.get("reason") or "")):
        try:
            ids.add(int(m.group(1)))
        except (TypeError, ValueError):
            continue
    return ids


def judgment_steps_blob(
    steps: list[dict[str, Any]],
    judgment: dict[str, Any],
    *,
    include_reason: bool = False,
) -> str:
    """参与步 action/evidence 拼接文本，供通用 strict-op 校验。"""
    ids = _collect_judgment_step_ids(judgment)
    parts: list[str] = []
    if include_reason:
        parts.append(str(judgment.get("reason") or ""))
    for st in steps:
        if not isinstance(st, dict):
            continue
        sid = st.get("step")
        if ids and not (isinstance(sid, int) and sid in ids):
            continue
        parts.append(str(st.get("action") or st.get("statement") or ""))
        ev = st.get("evidence") if isinstance(st.get("evidence"), dict) else {}
        parts.append(str((ev or {}).get("description") or ""))
        parts.append(_step_screenshot_text(st))
        for key in ("obtains", "produces", "operates_on", "uses"):
            items = st.get(key) or (ev or {}).get(key) or []
            if not isinstance(items, list):
                continue
            for it in items:
                parts.append(
                    json.dumps(it, ensure_ascii=False) if isinstance(it, dict) else str(it)
                )
    return " ".join(parts).lower()


def _edge_id_by_hop_pair(edges: list[dict[str, Any]]) -> dict[tuple[int, int], str]:
    out: dict[tuple[int, int], str] = {}
    for i, edge in enumerate(edges):
        if not isinstance(edge, dict):
            continue
        try:
            si = int(edge.get("src_index", -1))
            di = int(edge.get("dst_index", -1))
        except (TypeError, ValueError):
            continue
        if si >= 0 and di >= 0:
            out[(si, di)] = f"e{i}"
    return out


def edge_ids_claimed_by_span(
    span: dict[str, Any],
    edges: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
) -> set[str]:
    """span 声称覆盖的 checklist 边（edge_id / edge_ids / hop 段内全部边）。"""
    out: set[str] = set()
    eid = str(span.get("edge_id") or "").strip()
    if eid in by_id:
        out.add(eid)
    for x in span.get("edge_ids") or []:
        xs = str(x).strip()
        if xs in by_id:
            out.add(xs)
    try:
        sh, eh = int(span["start_hop"]), int(span["end_hop"])
    except (KeyError, TypeError, ValueError):
        return out
    from .evidence_flow_coverage import edges_on_span

    hop_map = _edge_id_by_hop_pair(edges)
    for e in edges_on_span(edges, sh, eh):
        try:
            si = int(
                e.get("src_index")
                if e.get("src_index") is not None
                else (e.get("src") or {}).get("index", -1)
            )
            di = int(
                e.get("dst_index")
                if e.get("dst_index") is not None
                else (e.get("dst") or {}).get("index", -1)
            )
        except (TypeError, ValueError):
            continue
        ck = hop_map.get((si, di))
        if ck and ck in by_id:
            out.add(ck)
    return out


def complete_judgment_partition(
    spans: list[dict[str, Any]],
    uncovered: list[dict[str, Any]],
    *,
    by_id: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """保证 checklist 每条边恰在 spans（已覆盖）或 uncovered（未覆盖）之一。"""
    covered: set[str] = set()
    for sp in spans:
        if isinstance(sp, dict):
            covered.update(edge_ids_claimed_by_span(sp, edges, by_id))

    out_uncovered: list[dict[str, Any]] = []
    seen_u: set[str] = set()
    for item in uncovered:
        if not isinstance(item, dict):
            continue
        eid = str(item.get("edge_id") or "").strip()
        if eid.isdigit() and f"e{eid}" in by_id:
            eid = f"e{eid}"
        if not eid or eid not in by_id or eid in covered or eid in seen_u:
            continue
        reason = str(item.get("reason") or "").strip()
        if not reason:
            continue
        out_uncovered.append(dict(item))
        seen_u.add(eid)

    missing = sorted(
        set(by_id.keys()) - covered - seen_u,
        key=lambda x: int(x[1:]) if len(x) > 1 and x[1:].isdigit() else 0,
    )
    for eid in missing:
        item = by_id.get(eid) or {}
        rel = str(item.get("relation") or "")
        rop = str(item.get("required_op") or "")[:100]
        out_uncovered.append(
            {
                "edge_id": eid,
                "reason": (
                    f"model listed neither covered span nor uncovered reason "
                    f"(edge {rel}; required_op: {rop})"
                ),
            }
        )
    return spans, out_uncovered


def _hop_identity_attrs(hop: dict[str, Any], *, limit: int = 8) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for a in hop.get("attrs") or []:
        if not isinstance(a, dict):
            continue
        f = str(a.get("field") or "").strip()
        v = str(a.get("value") or "").strip()
        if not f and not v:
            continue
        row = {"field": f, "value": v[:200]}
        how = str(a.get("how") or "").strip()
        if how:
            row["how"] = how[:80]
        out.append(row)
        if len(out) >= limit:
            break
    return out


# 文案里几乎总是噪音的属性（过长/旁支）
_DISPLAY_ATTR_DENY: set[str] = {
    "mailbodyexcerpt",
    "attachmentfilenames",
    "raw",
    "payload",
    "body",
    "content",
}

# 定位对象用的属性（可展示具体值）；答案产物属性不要把图谱里的值写进文案冒充「已得到」
_LOCATOR_ATTR_FIELDS: set[str] = {
    "hassourceip",
    "hasdestip",
    "hassourceport",
    "hasdestport",
    "hasfilename",
    "mailsubject",
    "personname",
}

# 典型「答案/产物」字段：文案中不写图谱里的具体值
_PRODUCT_ATTR_FIELDS: set[str] = {
    "password",
    "username",
    "senderaddress",
    "recipientaddress",
    "emailaddress",
    "mailfrom",
    "mailto",
    "hasmd5",
    "md5",
    "visualdescription",
    "hashedas",
}

# 按实体类型：定位优先
_DISPLAY_ATTR_PREFER: dict[str, tuple[str, ...]] = {
    "networkpacket": ("hassourceip", "hasdestip", "hassourceport", "hasdestport"),
    "networkflow": ("hassourceip", "hasdestip", "hassourceport", "hasdestport"),
    "smtpsession": (),
    "smtpauthevent": ("hassourceip",),
    "smtpmaildataevent": ("hassourceip", "mailsubject"),
    "email": ("mailsubject",),
    "credential": (),
    "attachment": ("hasfilename",),
    "image": ("hasfilename",),
    "person": ("personname",),
    "emailaddress": (),
}

# 关系 → 终点侧定位字段
_REL_DST_ATTR_HINT: dict[str, tuple[str, ...]] = {
    "decodedbybase64": (),
    "extractedaseml": ("mailsubject",),
    "hasattachment": ("hasfilename",),
    "hashedas": ("hasfilename",),
    "hasmd5": ("hasfilename",),
    "hasimage": ("hasfilename",),
    "hasembeddedimage": ("hasfilename",),
    "readbyvision": ("hasfilename",),
    "openedasdocx": ("hasfilename",),
    "hasprotocolevent": ("hassourceip",),
    "hassession": (),
    "belongstoflow": ("hassourceip", "hasdestip"),
}


def _field_key(f: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (f or "").lower())


def _is_answer_product_attr(
    a: dict[str, str],
    *,
    answer: str,
    answer_field: str,
) -> bool:
    """该属性是「答案产物」：图谱有值 ≠ 学生已得到；文案不得用具体值冒充完成。"""
    fk = _field_key(str(a.get("field") or ""))
    v = str(a.get("value") or "").strip()
    afk = _field_key(answer_field)
    if afk and fk == afk:
        return True
    if answer and v and (v == answer or (len(answer) >= 4 and answer in v) or (len(v) >= 4 and v in answer)):
        return True
    if fk in _PRODUCT_ATTR_FIELDS:
        return True
    return False


def _attr_relevant_for_display(
    a: dict[str, str],
    *,
    entity_type: str,
    relation: str,
    role: str,
    answer: str,
    answer_field: str,
    allow_product_values: bool = False,
) -> int:
    """返回相关性分数；<=0 表示文案里可省略。默认不展示答案产物的具体值。"""
    f = str(a.get("field") or "")
    v = str(a.get("value") or "")
    fk = _field_key(f)
    if not fk and not v:
        return -1
    if fk in _DISPLAY_ATTR_DENY:
        return -1
    if len(v) > 120:
        return -1

    is_product = _is_answer_product_attr(a, answer=answer, answer_field=answer_field)
    if is_product and not allow_product_values:
        return -1

    score = 1
    if fk in _LOCATOR_ATTR_FIELDS:
        score += 5

    et = _field_key(entity_type)
    prefer = list(_DISPLAY_ATTR_PREFER.get(et) or ())
    rel_n = _norm_rel(relation)
    if role == "dst":
        prefer = list(_REL_DST_ATTR_HINT.get(rel_n) or ()) + prefer

    if prefer:
        if fk in prefer:
            score += 6 + max(0, 4 - prefer.index(fk))
        elif fk == "hassourceip" and any(p != "hassourceip" for p in prefer):
            score -= 1
    return score


def _select_display_attrs(
    hop: dict[str, Any],
    *,
    relation: str = "",
    role: str = "src",
    answer: str = "",
    answer_field: str = "",
    limit: int = 2,
    allow_product_values: bool = False,
) -> list[dict[str, str]]:
    """文案用：只保留定位相关属性；默认不含答案产物的具体值。"""
    et = str(hop.get("entity_type") or "")
    scored: list[tuple[int, dict[str, str]]] = []
    for a in _hop_identity_attrs(hop, limit=12):
        s = _attr_relevant_for_display(
            a,
            entity_type=et,
            relation=relation,
            role=role,
            answer=answer,
            answer_field=answer_field,
            allow_product_values=allow_product_values,
        )
        if s > 0:
            scored.append((s, a))
    scored.sort(key=lambda x: (-x[0], str(x[1].get("field") or "")))
    return [a for _, a in scored[: max(0, limit)]]


def _fmt_hop_identity(
    hop: dict[str, Any],
    *,
    relation: str = "",
    role: str = "src",
    answer: str = "",
    answer_field: str = "",
    limit: int = 2,
) -> str:
    """定位用身份串：可带 IP/文件名等；不写答案字段的具体值。"""
    et = str(hop.get("entity_type") or "?").strip() or "?"
    parts: list[str] = []
    for a in _select_display_attrs(
        hop,
        relation=relation,
        role=role,
        answer=answer,
        answer_field=answer_field,
        limit=limit,
        allow_product_values=False,
    ):
        f = str(a.get("field") or "").strip()
        v = str(a.get("value") or "").strip()
        if len(v) > 80:
            v = v[:77] + "…"
        if f and v:
            parts.append(f"{f}={v}")
        elif v:
            parts.append(v)
    if parts:
        return f"{et}{{{'; '.join(parts)}}}"
    layer = str(hop.get("layer") or "").strip()
    return f"{layer}:{et}" if layer else et


def _is_attribute_hop(hop: dict[str, Any]) -> bool:
    return bool(isinstance(hop, dict) and (hop.get("is_attribute") or hop.get("attribute_field")))




def _hop_full_entity(hop: dict[str, Any]) -> dict[str, Any]:
    """Complete entity info (all attributes, id, type, layer) for the coverage judge."""
    if not isinstance(hop, dict):
        return {}
    attrs: list[dict[str, Any]] = []
    for a in hop.get("attrs") or []:
        if not isinstance(a, dict):
            continue
        row: dict[str, Any] = {}
        for k in ("field", "value", "how"):
            v = a.get(k)
            if v not in (None, ""):
                row[k] = str(v)
        if row:
            attrs.append(row)
    ent: dict[str, Any] = {
        "layer": hop.get("layer"),
        "entity_type": hop.get("entity_type"),
        "entity_id": hop.get("entity_id"),
        "attrs": attrs,
    }
    if hop.get("is_attribute") or hop.get("attribute_field"):
        ent["is_attribute"] = True
        ent["attribute_field"] = str(hop.get("attribute_field") or "")
    return ent


_ANCHOR_FIELDS = (
    "hasURL",
    "hasFileName",
    "hasMd5",
    "hashedAs",
    "hasHost",
    "hasContentType",
    "textContent",
    "hasTextExcerpt",
    "hasFocusExcerpt",
    "hasPostData",
    "httpMethod",
    "hasStatusCode",
    "sizeBytes",
)


_COUNT_IDENTITY_FIELDS = frozenset(
    {"hasContentType", "hasProtocol", "httpMethod", "hasStatusCode"}
)


def _hop_identity_anchor(
    hop: dict[str, Any],
    *,
    count_mode: bool = False,
) -> dict[str, str]:
    """Identifying attributes that tell this exact entity apart from same-type siblings.

    For a count question the student is only asked how many such objects exist, so
    instance-level identifiers (file name, URL, MD5, excerpt) are not required;
    only the type-level attributes that make the objects countable are kept.
    """
    fields = _COUNT_IDENTITY_FIELDS if count_mode else _ANCHOR_FIELDS
    out: dict[str, str] = {}
    for a in hop.get("attrs") or []:
        if not isinstance(a, dict):
            continue
        f = str(a.get("field") or "")
        v = str(a.get("value") or "")
        if f in fields and v and len(v) <= 200:
            out[f] = v[:160]
    if hop.get("is_attribute") or hop.get("attribute_field"):
        f = str(hop.get("attribute_field") or "")
        if f and f not in out:
            for a in hop.get("attrs") or []:
                if isinstance(a, dict) and str(a.get("field") or "") == f:
                    out[f] = str(a.get("value") or "")[:160]
    return out


def build_evidence_chain_view(
    hops: list[dict[str, Any]],
    checklist: list[dict[str, Any]],
    reference_procedure: str = "",
    count_mode: bool = False,
) -> dict[str, Any]:
    """Single-chain input: full entities + edges (+ optional chain-level reference procedure)."""
    entities = []
    for i, h in enumerate(hops):
        if not isinstance(h, dict):
            continue
        if count_mode and (h.get("is_attribute") or h.get("attribute_field")):
            # Count questions never require naming one specific instance.
            continue
        ent = _hop_full_entity(h)
        ent["hop"] = i
        ident = _hop_identity_anchor(h, count_mode=count_mode)
        if ident:
            ent["identity"] = ident
        entities.append(ent)
    chain_edges = []
    proc = str(reference_procedure or "").strip()
    if not proc:
        for it in checklist:
            if isinstance(it, dict) and str(it.get("flow_reference_procedure") or "").strip():
                proc = str(it.get("flow_reference_procedure") or "").strip()
                break
    for it in checklist:
        if not isinstance(it, dict):
            continue
        row: dict[str, Any] = {
            "edge_id": it.get("edge_id"),
            "src_hop": it.get("src_hop"),
            "dst_hop": it.get("dst_hop"),
            "relation": it.get("relation"),
        }
        if str(it.get("required_op") or "").strip():
            row["required_op"] = it.get("required_op")
        if str(it.get("how_student_gets_result") or "").strip():
            row["how_student_gets_result"] = it.get("how_student_gets_result")
        chain_edges.append(row)
    view: dict[str, Any] = {"entities": entities, "edges": chain_edges}
    if proc:
        view["reference_procedure"] = proc[:600]
    return view


def build_required_checklist(
    hops: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    flow_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One item per evidence edge with complete source/target entity info."""
    items: list[dict[str, Any]] = []
    meta = flow_meta or {}
    flow_id = str(meta.get("flow_id") or "")
    edge_i = 0
    for i, edge in enumerate(edges):
        if not isinstance(edge, dict):
            continue
        try:
            si = int(edge.get("src_index", -1))
            di = int(edge.get("dst_index", -1))
        except (TypeError, ValueError):
            continue
        if si < 0 or di < 0 or si >= len(hops) or di >= len(hops):
            continue
        src = hops[si] if isinstance(hops[si], dict) else {}
        dst = hops[di] if isinstance(hops[di], dict) else {}
        rel = str(edge.get("relation") or "")
        item: dict[str, Any] = {
            "edge_id": f"e{i}",
            "flow_id": flow_id,
            "src_hop": si,
            "dst_hop": di,
            "relation": rel,
            "required_op": rel,
            "how_student_gets_result": "",
            "src": _hop_full_entity(src),
            "dst": _hop_full_entity(dst),
        }
        if _is_attribute_hop(dst):
            item["dst_is_attribute"] = True
            item["attribute_field"] = str(dst.get("attribute_field") or rel)
        items.append(item)
        edge_i += 1
    return items


def overlay_reference_steps(
    checklist: list[dict[str, Any]],
    steps: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Overlay LLM/frozen reference-step text onto the structural checklist."""
    by_id = {
        str(s.get("edge_id") or "").strip(): s
        for s in (steps or [])
        if isinstance(s, dict) and str(s.get("edge_id") or "").strip()
    }
    out: list[dict[str, Any]] = []
    for it in checklist:
        row = dict(it)
        alt = by_id.get(str(row.get("edge_id") or "")) or {}
        for k in ("required_op", "how_student_gets_result"):
            v = str(alt.get(k) or "").strip()
            if v:
                row[k] = v[:400]
        if alt.get("generated_by"):
            row["generated_by"] = alt["generated_by"]
        out.append(row)
    return out


def resolve_checklist_for_judge(
    hops: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    flow_meta: dict[str, Any] | None = None,
    *,
    llm_config: LLMConfig | None = None,
) -> list[dict[str, Any]]:
    """Use frozen LLM reference steps; otherwise generate them with one LLM call."""
    meta = dict(flow_meta or {})
    skeleton = build_required_checklist(hops, edges, meta)
    if not skeleton:
        return []
    n = len(skeleton)
    proc = str(meta.get("reference_procedure") or "").strip()
    if not proc:
        frozen = meta.get("reference_steps")
        if isinstance(frozen, list) and len(frozen) == n:
            want = [f"e{i}" for i in range(n)]
            got = [str(x.get("edge_id") or "") for x in frozen if isinstance(x, dict)]
            if got == want:
                return overlay_reference_steps(skeleton, frozen)
        elif llm_config is not None:
            try:
                from .reference_steps_llm import llm_reference_procedure

                proc = llm_reference_procedure(
                    llm_config, hops=hops, edges=edges, meta=meta
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"  [checklist] LLM reference procedure failed: {exc}",
                    flush=True,
                )
    if proc:
        for row in skeleton:
            row["flow_reference_procedure"] = proc[:600]
    return skeleton


def build_raw_chain_checklist(
    hops: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    flow_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """BL-Chain：把证据链节点/边属性原样交给对照，不改写成参考实验步骤。"""
    items: list[dict[str, Any]] = []
    meta = flow_meta or {}
    flow_id = str(meta.get("flow_id") or "")
    chain_text = str(meta.get("chain") or "")[:800]
    for i, edge in enumerate(edges):
        if not isinstance(edge, dict):
            continue
        try:
            si = int(edge.get("src_index", -1))
            di = int(edge.get("dst_index", -1))
        except (TypeError, ValueError):
            continue
        if si < 0 or di < 0 or si >= len(hops) or di >= len(hops):
            continue
        src = hops[si] if isinstance(hops[si], dict) else {}
        dst = hops[di] if isinstance(hops[di], dict) else {}
        rel = str(edge.get("relation") or "")
        src_attrs = [
            {"field": a.get("field"), "value": a.get("value"), "how": a.get("how")}
            for a in (src.get("attrs") or [])
            if isinstance(a, dict)
        ]
        dst_attrs = [
            {"field": a.get("field"), "value": a.get("value"), "how": a.get("how")}
            for a in (dst.get("attrs") or [])
            if isinstance(a, dict)
        ]
        item: dict[str, Any] = {
            "edge_id": f"e{i}",
            "flow_id": flow_id,
            "src_hop": si,
            "dst_hop": di,
            "relation": rel,
            "relation_how": str(edge.get("how") or src.get("relation_how") or ""),
            "src": {
                "layer": src.get("layer"),
                "entity_type": src.get("entity_type"),
                "entity_id": src.get("entity_id"),
                "attrs": src_attrs,
            },
            "dst": {
                "layer": dst.get("layer"),
                "entity_type": dst.get("entity_type"),
                "entity_id": dst.get("entity_id"),
                "attrs": dst_attrs,
            },
        }
        if chain_text:
            item["chain_excerpt"] = chain_text
        items.append(item)
    return items


def finalize_span_judgment(item: dict[str, Any], *, n_hops: int) -> dict[str, Any] | None:
    from .evidence_flow_coverage import normalize_span_hops

    if not (
        _ok01(item.get("use_score"))
        and _ok01(item.get("op_score"))
        and _ok01(item.get("prod_score"))
    ):
        return None
    try:
        start_h = int(item.get("start_hop"))
        end_h = int(item.get("end_hop"))
    except (TypeError, ValueError):
        return None
    bounds = normalize_span_hops(start_h, end_h, n_hops)
    if bounds is None:
        return None
    start_h, end_h = bounds

    matched_step: int | None
    try:
        ms = item.get("matched_step")
        matched_step = int(ms) if ms is not None and str(ms).strip() != "" else None
    except (TypeError, ValueError):
        matched_step = None

    matched_steps: list[int] = []
    raw_ms = item.get("matched_steps")
    if isinstance(raw_ms, list):
        for x in raw_ms:
            try:
                matched_steps.append(int(x))
            except (TypeError, ValueError):
                continue
    if matched_step is not None and matched_step not in matched_steps:
        matched_steps = [matched_step, *matched_steps]
    elif matched_steps and matched_step is None:
        matched_step = matched_steps[-1]

    out: dict[str, Any] = {
        "matched_step": matched_step,
        "start_hop": start_h,
        "end_hop": end_h,
        "use_score": 1.0,
        "op_score": 1.0,
        "prod_score": 1.0,
        "edge_score": 1.0,
        "reason": str(item.get("reason") or ""),
    }
    eid = str(item.get("edge_id") or "").strip()
    if eid:
        out["edge_id"] = eid
    raw_ids = item.get("edge_ids")
    if isinstance(raw_ids, list) and raw_ids:
        out["edge_ids"] = [str(x).strip() for x in raw_ids if str(x).strip()]
    if matched_steps:
        out["matched_steps"] = matched_steps
    return out


def finalize_edge_judgment(item: dict[str, Any]) -> dict[str, Any]:
    covered = (
        _ok01(item.get("use_score"))
        and _ok01(item.get("op_score"))
        and _ok01(item.get("prod_score"))
    ) or float(item.get("edge_score") or 0) >= 0.999
    edge_score = 1.0 if covered else 0.0
    ms = item.get("matched_step")
    try:
        matched_step = int(ms) if ms is not None and str(ms).strip() != "" else None
    except (TypeError, ValueError):
        matched_step = None
    if edge_score <= 0:
        matched_step = None
    return {
        "use_score": 1.0 if covered else 0.0,
        "op_score": 1.0 if covered else 0.0,
        "prod_score": 1.0 if covered else 0.0,
        "edge_score": edge_score,
        "covered": covered,
        "partial": False,
        "matched_step": matched_step,
        "reason": str(item.get("reason") or ""),
        "use_ok": covered,
        "op_ok": covered,
        "prod_ok": covered,
    }


def _normalize_subpath_span(
    span: dict[str, Any],
    *,
    checklist_by_id: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    n_hops: int,
) -> dict[str, Any] | None:
    """允许连续子路径 [start_hop→end_hop]；单边或跨多边均可。"""
    from .evidence_flow_coverage import edges_on_span, normalize_span_hops

    span = dict(span)
    eid = str(span.get("edge_id") or "").strip()
    item = checklist_by_id.get(eid) if eid else None

    # 显式 edge_ids：取覆盖子链的 hop 范围
    raw_ids = span.get("edge_ids")
    if isinstance(raw_ids, list) and raw_ids:
        hops_s: list[int] = []
        hops_e: list[int] = []
        ok_ids: list[str] = []
        for x in raw_ids:
            it = checklist_by_id.get(str(x).strip())
            if not it:
                continue
            hops_s.append(int(it["src_hop"]))
            hops_e.append(int(it["dst_hop"]))
            ok_ids.append(str(it["edge_id"]))
        if ok_ids:
            span["edge_ids"] = ok_ids
            span["start_hop"] = min(hops_s)
            span["end_hop"] = max(hops_e)
            if len(ok_ids) == 1:
                span["edge_id"] = ok_ids[0]

    # 仅给了 edge_id → 先落成该边，若 LLM 同时给了更大 start/end 则保留更大连续段
    if item is not None and "start_hop" not in span and "end_hop" not in span:
        span["start_hop"] = int(item["src_hop"])
        span["end_hop"] = int(item["dst_hop"])

    try:
        sh = int(span.get("start_hop"))
        eh = int(span.get("end_hop"))
    except (TypeError, ValueError):
        if item is not None:
            sh, eh = int(item["src_hop"]), int(item["dst_hop"])
        else:
            return None

    bounds = normalize_span_hops(sh, eh, n_hops)
    if bounds is None:
        return None
    sh, eh = bounds
    path = edges_on_span(edges, sh, eh)
    if not path:
        # 非邻接 hop：退回单边（若有 edge_id）
        if item is not None:
            sh, eh = int(item["src_hop"]), int(item["dst_hop"])
            path = edges_on_span(edges, sh, eh)
        if not path:
            return None

    span["start_hop"] = sh
    span["end_hop"] = eh
    # 标注子路径上的清单边，便于 veto / 前端
    covered_ids: list[str] = []
    for e in path:
        si, di = int(e["src_index"]), int(e["dst_index"])
        for it in checklist_by_id.values():
            if int(it["src_hop"]) == si and int(it["dst_hop"]) == di:
                covered_ids.append(str(it["edge_id"]))
                break
    if covered_ids:
        span["edge_ids"] = covered_ids
        if len(covered_ids) == 1:
            span["edge_id"] = covered_ids[0]
    return span


def _hop_brief(hop: dict[str, Any]) -> dict[str, Any]:
    attrs = []
    for a in hop.get("attrs") or []:
        if not isinstance(a, dict):
            continue
        field = str(a.get("field") or "")
        value = str(a.get("value") or "")
        if not field and not value:
            continue
        row: dict[str, Any] = {"field": field, "value": value[:320]}
        how = str(a.get("how") or "")
        if how:
            row["how"] = how[:120]
        attrs.append(row)
    out: dict[str, Any] = {
        "layer": hop.get("layer"),
        "entity_type": hop.get("entity_type"),
        "attrs": attrs,
    }
    if hop.get("relation_to_next"):
        out["relation_to_next"] = hop.get("relation_to_next")
        out["relation_how"] = str(hop.get("relation_how") or "")[:120]
    return out


def _step_entity_view(it: Any) -> dict[str, Any]:
    if not isinstance(it, dict):
        return {"name": str(it or "")}
    props = it.get("properties") if isinstance(it.get("properties"), dict) else {}
    out: dict[str, Any] = {}
    name = it.get("name") or it.get("label") or props.get("filename") or props.get("email") or ""
    if name:
        out["name"] = str(name)
    kind = it.get("kind") or it.get("type") or props.get("type") or ""
    if kind:
        out["kind"] = str(kind)
    for k in ("canonical_key", "detail", "explicit", "answer_for_questions"):
        v = it.get(k) if it.get(k) not in (None, "") else props.get(k)
        if v not in (None, "", [], {}):
            out[k] = v
    for src in (it, props):
        for k, v in src.items():
            if k in out or k in {"properties", "nexts"}:
                continue
            if isinstance(v, (str, int, float, bool)) and v not in ("", None):
                out.setdefault(k, v)
        return out


def _step_brief(step: dict[str, Any]) -> dict[str, Any]:
    st = dict(step)
    ev = st.get("evidence") if isinstance(st.get("evidence"), dict) else {}
    uses = st.get("operates_on") or st.get("uses") or ev.get("uses") or []
    obtains = st.get("obtains") or st.get("produces") or ev.get("produces") or []
    sid = st.get("step")
    if sid is None:
        sid = st.get("semantic_order") or st.get("order")
    out: dict[str, Any] = {
        "step": int(sid) if isinstance(sid, int) else sid,
        "action": str(st.get("action") or st.get("operation") or st.get("statement") or ""),
        "operates_on": [_step_entity_view(x) for x in uses if isinstance(x, (dict, str))],
        "obtains": [_step_entity_view(x) for x in obtains if isinstance(x, (dict, str))],
    }
    if st.get("causal_note"):
        out["causal_note"] = str(st["causal_note"])
    if st.get("span_id"):
        out["span_id"] = str(st["span_id"])
    if ev.get("description"):
        out["evidence_note"] = str(ev["description"])
    return out


# ── 唯一边键（供 aggregate_unique_edge_process）──────────────────────────

_TERMINAL_DST_TYPES = frozenset(
    {
        "Email",
        "Credential",
        "HashDigest",
        "VisualText",
        "DocxArtifact",
        "Image",
        "EmailAddress",
    }
)
_FP_SKIP = frozenset({"true", "false", "none", "null", "unknown", "n/a"})


def _concrete_fingerprint(entity_type: str, value: str, field: str = "") -> str:
    field_l = str(field or "").strip().lower()
    value_s = str(value or "").strip()
    parts: list[str] = []

    def _add(tag: str, raw: str) -> None:
        v = str(raw or "").strip().lower()
        if v and v not in _FP_SKIP:
            parts.append(f"{tag}:{v[:64]}")

    pairs: list[tuple[str, str]] = []
    if value_s:
        for chunk in re.split(r"\s*;\s*", value_s):
            if "=" in chunk:
                fk, fv = chunk.split("=", 1)
                if fk.strip() and fv.strip():
                    pairs.append((fk.strip().lower(), fv.strip()))
    if field_l and value_s and "=" not in value_s.split(";", 1)[0]:
        pairs.append((field_l, value_s))

    for fk, fv in pairs:
        fkn = fk.replace("_", "")
        if "password" in fkn or fkn in {"passwd", "口令", "密码"}:
            _add("pw", fv)
        elif "md5" in fkn or fkn in {"hash", "hasmd5"}:
            _add("md5", re.sub(r"[^a-f0-9]", "", fv.lower())[:32] or fv)
        elif any(x in fkn for x in ("email", "mailto", "mailfrom", "sender", "recipient", "address")):
            for m in re.findall(r"[\w.+-]+@[\w.-]+\.\w+", fv.lower()):
                _add("email", m)
        elif "filename" in fkn or fkn in {"hasfilename", "name"}:
            _add("file", fv)
        elif fkn in {"mailsubject", "subject"}:
            _add("subj", fv)
        elif fkn in {"visualdescription", "location", "place", "shows"}:
            _add("vis", fv)
        elif fkn.endswith("b64") or "passwordb64" in fkn:
            _add("b64", fv)
        elif fv and len(fv) >= 3:
            _add(f"f:{fkn}", fv)

    blob = f"{field_l} {value_s}".lower()
    for m in re.findall(r"\b[a-f0-9]{32}\b", blob):
        _add("md5", m)
    for m in re.findall(r"[\w.+-]+@[\w.-]+\.\w+", blob):
        _add("email", m)

    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return "|".join(out)


def scoring_edge_key(
    *,
    src_entity_type: str,
    relation: str,
    dst_entity_type: str,
    dst_value: str = "",
    dst_field: str = "",
    src_value: str = "",
    src_field: str = "",
) -> str:
    src_et = str(src_entity_type or "").strip()
    dst_et = str(dst_entity_type or "").strip()
    rel = str(relation or "").strip()
    dst_fp = _concrete_fingerprint(dst_et, str(dst_value or ""), str(dst_field or ""))
    src_fp = _concrete_fingerprint(src_et, str(src_value or ""), str(src_field or ""))
    strong = any(
        dst_fp.startswith(p) or f"|{p}" in f"|{dst_fp}"
        for p in ("pw:", "md5:", "email:", "file:", "subj:", "vis:", "b64:")
    )
    if dst_et in _TERMINAL_DST_TYPES and not strong:
        raw = str(dst_value or "").strip().lower()
        if str(dst_field or "").strip():
            dst_fp = "|".join(
                x
                for x in (
                    f"df:{str(dst_field).strip().lower()}",
                    f"raw:{raw[:64]}" if raw else "",
                    dst_fp,
                )
                if x
            )
        elif raw:
            dst_fp = f"raw:{raw[:64]}"
    payload: dict[str, str] = {"s": src_et, "r": rel, "d": dst_et}
    if src_fp:
        payload["sv"] = src_fp
    if dst_fp:
        payload["dv"] = dst_fp
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def scoring_edge_key_from_coverage_row(row: dict[str, Any]) -> str:
    return scoring_edge_key(
        src_entity_type=str(row.get("src_entity_type") or ""),
        relation=str(row.get("relation") or ""),
        dst_entity_type=str(row.get("dst_entity_type") or ""),
        dst_value=str(row.get("dst_value") or ""),
        dst_field=str(row.get("dst_field") or ""),
        src_value=str(row.get("src_value") or ""),
        src_field=str(row.get("src_field") or ""),
    )


def scoring_edge_key_from_edge(edge: dict[str, Any]) -> str:
    src = edge.get("src") if isinstance(edge.get("src"), dict) else {}
    dst = edge.get("dst") if isinstance(edge.get("dst"), dict) else {}

    def _blob(hop: dict[str, Any]) -> tuple[str, str]:
        attrs = hop.get("attrs") if isinstance(hop.get("attrs"), list) else []
        parts = []
        field0 = ""
        for a in attrs:
            if not isinstance(a, dict):
                continue
            f = str(a.get("field") or "")
            v = str(a.get("value") or "")
            if not field0 and f:
                field0 = f
            if f or v:
                parts.append(f"{f}={v}" if f else v)
        return field0, "; ".join(parts)

    sf, sv = _blob(src)
    df, dv = _blob(dst)
    return scoring_edge_key(
        src_entity_type=str(src.get("entity_type") or ""),
        relation=str(edge.get("relation") or ""),
        dst_entity_type=str(dst.get("entity_type") or ""),
        dst_value=dv,
        dst_field=df,
        src_value=sv,
        src_field=sf,
    )


class LlmEdgeAligner:
    """对照 checklist 判定 Γ 对一条证据链的边覆盖。"""

    def __init__(self, llm_config: LLMConfig, *, temperature: float = 0.0) -> None:
        self.llm_config = llm_config
        self.temperature = temperature
        self._span_cache: dict[str, dict[str, Any]] = {}
        self._client: Any | None = None

    def _ensure_client(self) -> Any:
        if self._client is None:
            self.llm_config.require()
            self._client = self.llm_config.create_client()
        return self._client

    def _flow_cache_key(
        self,
        steps: list[dict[str, Any]],
        hops: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        flow_meta: dict[str, Any] | None = None,
    ) -> str:
        step_sig = [
            {
                "step": s.get("step"),
                "action": str(s.get("action") or "")[:160],
                "obtains": str(
                    (s.get("obtains") or s.get("produces") or (s.get("evidence") or {}).get("produces") or "")
                )[:200],
            }
            for s in steps
            if isinstance(s, dict)
        ]
        hop_sig = [
            {
                "i": i,
                "t": str(h.get("entity_type") or ""),
                "a": [
                    f"{a.get('field')}={str(a.get('value') or '')[:80]}"
                    for a in (h.get("attrs") or [])
                    if isinstance(a, dict)
                ][:6],
            }
            for i, h in enumerate(hops)
        ]
        edge_sig = [{"s": e.get("src_index"), "d": e.get("dst_index"), "r": e.get("relation")} for e in edges]
        meta = {
            "answer": str((flow_meta or {}).get("answer") or "")[:120],
            "answer_field": str((flow_meta or {}).get("answer_field") or ""),
            "question_text": str((flow_meta or {}).get("question_text") or "")[:160],
            "reference_procedure": str((flow_meta or {}).get("reference_procedure") or "")[:300],
        }
        return json.dumps(
            {"steps": step_sig, "hops": hop_sig, "edges": edge_sig, "meta": meta, "v": 9},
            ensure_ascii=False,
            sort_keys=True,
        )

    def judge_flow_spans(
        self,
        steps: list[dict[str, Any]],
        hops: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        flow_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """返回 {"student_steps_text","spans": [...], "uncovered": [{"edge_id","reason"}, ...]}。"""
        if not edges or not hops:
            return {"student_steps_text": "", "spans": [], "uncovered": []}
        key = self._flow_cache_key(steps, hops, edges, flow_meta)
        if key in self._span_cache:
            cached = self._span_cache[key]
            return {
                "student_steps_text": str(cached.get("student_steps_text") or ""),
                "spans": [dict(x) for x in cached.get("spans") or []],
                "uncovered": [dict(x) for x in cached.get("uncovered") or []],
            }
        result = self._llm_judge_checklist(steps, hops, edges, flow_meta=flow_meta)
        self._span_cache[key] = result
        return {
            "student_steps_text": str(result.get("student_steps_text") or ""),
            "spans": [dict(x) for x in result.get("spans") or []],
            "uncovered": [dict(x) for x in result.get("uncovered") or []],
        }

    def judge_edges(
        self,
        steps: list[dict[str, Any]],
        edges: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not edges:
            return []
        hops_by_i: dict[int, dict[str, Any]] = {}
        for e in edges:
            si = int(e.get("src_index", -1))
            di = int(e.get("dst_index", -1))
            if si >= 0 and isinstance(e.get("src"), dict):
                hops_by_i[si] = e["src"]
            if di >= 0 and isinstance(e.get("dst"), dict):
                hops_by_i[di] = e["dst"]
        if not hops_by_i:
            return [finalize_edge_judgment({"reason": "no_hops"}) for _ in edges]
        max_i = max(hops_by_i)
        hops = [hops_by_i.get(i, {"layer": "L1", "entity_type": "?"}) for i in range(max_i + 1)]
        judgment = self.judge_flow_spans(steps, hops, edges)
        spans = list(judgment.get("spans") or [])
        from .evidence_flow_coverage import paint_edge_scores_from_spans

        painted = paint_edge_scores_from_spans(edges, spans, binary=True)
        return [finalize_edge_judgment(row) for row in painted]

    def _llm_judge_checklist(
        self,
        steps: list[dict[str, Any]],
        hops: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        flow_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        checklist = resolve_checklist_for_judge(
            hops, edges, flow_meta, llm_config=self.llm_config
        )
        if not checklist:
            return {"student_steps_text": "", "spans": [], "uncovered": []}
        by_id = {str(it["edge_id"]): it for it in checklist}
        step_rows = [_step_brief(st) for st in steps if isinstance(st, dict)]
        payload = {
            "question": str((flow_meta or {}).get("question_text") or "").strip(),
            "evidence_chain": build_evidence_chain_view(
                hops, checklist, count_mode=bool((flow_meta or {}).get("count_mode"))
            ),
            "student_steps": step_rows,
        }
        user = prepend_forensics_user_context(json.dumps(payload, ensure_ascii=False))
        data = chat_json_object(
            self._ensure_client(),
            llm_config=self.llm_config,
            system=FORENSICS_SCENE + _SYSTEM,
            user=user,
            temperature=self.temperature,
            label="evidence-flow edge coverage",
        )
        kept, uncovered = self._parse_covered_spans(
            data, steps=steps, by_id=by_id, n_hops=len(hops), edges=edges
        )
        student_steps_text = parse_student_steps_text(data)

        def _blank_payload(d: dict[str, Any]) -> bool:
            if d.get("_parse_error"):
                return True
            if "covered_subchains" in d or "subchains" in d:
                return False
            if "judgments" in d or "covered" in d:
                return False
            return not (d.get("spans") or []) and not (d.get("uncovered") or [])

        if _blank_payload(data) and step_rows:
            retry_user = prepend_forensics_user_context(
                "Return JSON only: {\"student_steps\":\"...\",\"covered_subchains\":[{\"start_hop\":0,\"end_hop\":2,\"reason\":\"...\"}],\"uncovered\":[{\"edge_id\":\"e3\",\"reason\":\"...\"}]}\n"
                + json.dumps(payload, ensure_ascii=False)
            )
            data2 = chat_json_object(
                self._ensure_client(),
                llm_config=self.llm_config,
                system=FORENSICS_SCENE + _SYSTEM,
                user=retry_user,
                temperature=self.temperature,
                label="evidence-flow edge coverage retry",
            )
            if _blank_payload(data2):
                err = data2.get("_parse_error") or data.get("_parse_error") or "empty coverage result"
                raise ValueError(f"invalid evidence-flow coverage JSON: {err}")
            kept, uncovered = self._parse_covered_spans(
                data2, steps=steps, by_id=by_id, n_hops=len(hops), edges=edges
            )
            student_steps_text = parse_student_steps_text(data2) or student_steps_text
        return {
            "student_steps_text": student_steps_text,
            "spans": kept,
            "uncovered": uncovered,
        }

    def _parse_covered_spans(
        self,
        data: dict[str, Any],
        *,
        steps: list[dict[str, Any]],
        by_id: dict[str, dict[str, Any]],
        n_hops: int,
        edges: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        _ = steps, n_hops, edges
        return parse_covered_edge_judgment(data, by_id=by_id)
