"""Process scoring: purpose step → intermediate results → final result → analysis."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .rubric_templates import QUESTION_RUBRIC

# Fine-grained step regexes (used only for diagnostic hits, not the main process criterion)
STEP_PATTERNS: dict[str, list[str]] = {
    "global_step_2": [
        r"587|SMTP|邮件.*流|tcp\.port|会话|筛选|过滤",
    ],
    "Q1_step_1": [r"From|发件|邮箱|MAIL"],
    "Q2_step_1": [r"AUTH|Base64|口令|认证"],
    "Q3_step_1": [r"To|收件|爱人|RCPT"],
    "Q4_step_1": [r"rendezvous|邮件|正文|提取"],
    "Q4_step_2": [r"正文|携带|护照|泳装"],
    "Q5_step_1": [r"附件|MIME|filename|docx"],
    "Q6_step_1": [r"附件|导出|MD5|哈希"],
    "Q7_step_1": [r"地点|地图|约会|docx"],
    "Q8_step_1": [r"docx|嵌入|图片|media|MD5"],
}

CORE_GLOBAL = {"global_step_2"}

STEP_LABEL_OVERRIDES: dict[str, str] = {
    "global_step_2": "Filter out mail-related session streams (purpose: locate SMTP/mail traffic)",
}

# Loose "purpose" terms for each question's evidence collection (student wording may differ; similar intent is enough)
_TOPIC_GOALS: dict[int, list[str]] = {
    1: [r"发件|From|邮箱|电邮|MAIL|地址|Ann|发件人"],
    2: [r"AUTH|认证|口令|密码|Base64|登录|解码|334"],
    3: [r"收件|To|爱人|秘密|RCPT|mister|rendezvous"],
    4: [r"邮件|正文|rendezvous|提取|定位|查看|阅读|携带|物品|护照|泳装|bring"],
    5: [r"附件|filename|MIME|Disposition|docx|secretrendezvous|导出|对象"],
    6: [r"附件|导出|还原|解码|MD5|哈希|md5|计算"],
    7: [r"地点|约会|地图|城市|国家|Address|docx|附件|打开|查看"],
    8: [r"docx|zip|嵌入|图片|media|MD5|解压|容器|内嵌"],
}

_GLOBAL_GOALS = [
    r"邮件|SMTP|587|25|会话|流|筛选|过滤|pcap|Wireshark|捕获|打开",
]

_SKIP_CN = frozenset(
    {"所有", "实验", "捕获", "文件", "其中", "以及", "便于", "后续", "是否", "存在", "命令"}
)

_ANALYSIS_MARKERS = re.compile(
    r"(?:^|\n)\s*分析\s*[：:]|(?:^|\n)\s*说明\s*[：:]|"
    r"可以看出|综上|因此|推断|解释|原因",
    re.I | re.M,
)

_STEP_SECTION_LABEL = re.compile(
    r"(?:^|\n)\s*步骤\s*[：:]|(?:^|\n)\s*操作\s*[：:]|实验步骤|实验方法",
    re.I | re.M,
)

_TOOLING_LOOSE = re.compile(
    r"Wireshark|Follow|流跟踪|跟流|追踪|\.eml|\.pcap|截图|图\s*\d|"
    r"export|导出|筛选|过滤|显示过滤器|追踪流",
    re.I,
)

_GLOBAL_RESULT_LOOSE = re.compile(
    r"发现|找到|共有|筛选|邮件|SMTP|587|会话|流",
    re.I,
)


def _build_reference_answer_keys(data: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Build result-verification keys from generated_answer in report-answers.json."""
    from .grading import DEFAULT_ANSWER_KEY

    keys: dict[int, dict[str, Any]] = {
        k: dict(v) for k, v in DEFAULT_ANSWER_KEY.items()
    }
    for q in data.get("questions", []):
        idx = int(q["index"])
        raw = (q.get("generated_answer") or "").strip()
        if not raw:
            continue
        keys[idx] = dict(keys.get(idx, {}))
        keys[idx]["reference_raw"] = raw
        if idx in (1, 2, 3, 5):
            keys[idx]["answer_type"] = keys[idx].get("answer_type", "text")
            if idx in (1, 3):
                keys[idx]["answer_type"] = "email"
                keys[idx]["expected"] = raw
            elif idx == 2:
                keys[idx]["answer_type"] = "password"
                keys[idx]["expected"] = raw
            elif idx == 5:
                keys[idx]["answer_type"] = "filename"
                keys[idx]["expected"] = raw
        elif idx in (6, 8):
            keys[idx]["answer_type"] = "md5"
            keys[idx]["expected"] = raw.lower()
        elif idx == 4:
            keys[idx]["answer_type"] = "item_pair"
            keys[idx]["expected"] = ["fake passport", "bathing suit"]
            keys[idx]["aliases"] = [
                ["passport", "护照", "假护照"],
                ["bathing", "泳装", "泳衣", "浴装"],
            ]
        elif idx == 7:
            keys[idx]["answer_type"] = "location"
            keys[idx]["expected"] = raw
            keys[idx]["city_aliases"] = [
                "playa del carmen", "普拉亚", "卡门", "carmen", "playa",
            ]
            keys[idx]["country_aliases"] = ["mexico", "墨西哥"]
    return keys


def _fuzzy_goal_patterns(descriptions: list[str], extra: list[str] | None = None) -> list[str]:
    """Extract loose goal terms from reference step descriptions (specific Wireshark menu names not required)."""
    pats: list[str] = list(extra or [])
    seen: set[str] = set()
    for desc in descriptions:
        for w in re.findall(r"[\u4e00-\u9fff]{2,8}", desc):
            if w in _SKIP_CN or w in seen:
                continue
            seen.add(w)
            pats.append(re.escape(w))
        for w in re.findall(r"[A-Za-z]{3,}", desc):
            wl = w.lower()
            if wl not in seen:
                seen.add(wl)
                pats.append(re.escape(w))
    return pats[:18]


def load_reference_plan(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    steps: list[dict[str, Any]] = []
    step_goals: dict[int, list[str]] = {}
    analysis_reference: dict[int, str] = {}
    reference_answers: dict[int, str] = {}

    for gs in data.get("global_steps", []):
        sid = gs["step_id"]
        desc = gs.get("description", "")
        steps.append(
            {
                "id": sid,
                "phase": "global",
                "order": int(gs.get("order", 0)),
                "label": STEP_LABEL_OVERRIDES.get(sid, desc),
                "questions": list(range(1, 9)),
                "required": sid in CORE_GLOBAL,
                "patterns": STEP_PATTERNS.get(sid, _fuzzy_goal_patterns([desc], _GLOBAL_GOALS)),
            }
        )

    global_goal_patterns = _fuzzy_goal_patterns(
        [gs.get("description", "") for gs in data.get("global_steps", [])],
        _GLOBAL_GOALS,
    )

    for q in data.get("questions", []):
        qidx = int(q["index"])
        reference_answers[qidx] = (q.get("generated_answer") or "").strip()
        q_descs = [s.get("description", "") for s in q.get("steps", [])]
        step_goals[qidx] = _fuzzy_goal_patterns(
            q_descs,
            _TOPIC_GOALS.get(qidx, []),
        )
        analysis_reference[qidx] = "；".join(d for d in q_descs if d)

        for s in q.get("steps", []):
            sid = s["step_id"]
            steps.append(
                {
                    "id": sid,
                    "phase": "question",
                    "order": int(s.get("order", 0)),
                    "label": s.get("description", ""),
                    "questions": [qidx],
                    "required": True,
                    "patterns": STEP_PATTERNS.get(
                        sid,
                        _fuzzy_goal_patterns([s.get("description", "")]),
                    ),
                }
            )

    return {
        "source": str(Path(path).resolve()),
        "lab_id": data.get("lab_id", ""),
        "title": data.get("title", ""),
        "steps": steps,
        "step_goals": step_goals,
        "global_goal_patterns": global_goal_patterns,
        "reference_answers": reference_answers,
        "reference_answer_keys": _build_reference_answer_keys(data),
        "analysis_reference": analysis_reference,
        "global_count": sum(1 for x in steps if x["phase"] == "global"),
        "question_step_count": sum(1 for x in steps if x["phase"] == "question"),
        "required_global_ids": sorted(CORE_GLOBAL),
    }


def _has_step_loose(text: str, goal_patterns: list[str]) -> bool:
    """Steps may be written very vaguely: as long as they show 'some operation/attempt related to this question's purpose was performed'."""
    if not text or len(text.strip()) < 8:
        return False
    if any(re.search(p, text, re.I) for p in goal_patterns):
        return True
    if _STEP_SECTION_LABEL.search(text):
        return True
    if _TOOLING_LOOSE.search(text) and len(text) > 25:
        return True
    return False


def _check_reference_result(
    text: str,
    text_answer: str,
    ref_key: dict[str, Any],
) -> tuple[bool, float, str]:
    """The result must be verifiable against generated_answer in report-answers.json."""
    from .grading import compare_answer

    candidate = (text_answer or "").strip() or text
    if not candidate.strip():
        return False, 0.0, "No result was written for this question"
    _ok, score, detail = compare_answer(candidate, ref_key)
    if score >= 0.5:
        return True, score, detail
    if text_answer.strip() and text.strip():
        _ok2, score2, detail2 = compare_answer(text, ref_key)
        if score2 > score:
            return score2 >= 0.5, score2, detail2
    return False, score, detail


def _has_analysis_in_text(text: str) -> bool:
    return bool(text and _ANALYSIS_MARKERS.search(text))


def _first_pos(patterns: list[str | re.Pattern], text: str) -> int | None:
    positions: list[int] = []
    for p in patterns:
        if isinstance(p, str):
            m = re.search(p, text, re.I)
        else:
            m = p.search(text)
        if m:
            positions.append(m.start())
    return min(positions) if positions else None


def _order_step_before_result(text: str, goal_patterns: list[str], ref_key: dict[str, Any]) -> bool:
    if not text:
        return True
    step_pos = _first_pos(goal_patterns, text)
    if step_pos is None:
        step_pos = _first_pos([_STEP_SECTION_LABEL, _TOOLING_LOOSE], text)
    raw = ref_key.get("reference_raw") or str(ref_key.get("expected", ""))
    result_patterns: list[str] = []
    if raw:
        for part in re.split(r"[,、\s]+", raw):
            part = part.strip()
            if len(part) >= 3:
                result_patterns.append(re.escape(part[:24]))
    result_pos = _first_pos(result_patterns, text) if result_patterns else None
    if result_pos is None:
        result_pos = _first_pos(
            [re.compile(r"结果|答案|答[：:]", re.I)],
            text,
        )
    if step_pos is None or result_pos is None:
        return True
    return step_pos <= result_pos


def _match_any(text: str, patterns: list[str]) -> bool:
    return bool(text and any(re.search(p, text, re.I) for p in patterns))


def _has_purpose_step(text: str, rubric: dict[str, Any]) -> tuple[bool, str]:
    for p in rubric.get("purposes", []):
        if _match_any(text, p.get("patterns", [])):
            return True, p.get("label", "")
    if _TOOLING_LOOSE.search(text) and len(text.strip()) > 30:
        return True, "(detected student operations such as Wireshark/eml)"
    return False, ""


def _score_intermediates(text: str, rubric: dict[str, Any]) -> tuple[float, list[dict], list[dict]]:
    items = rubric.get("intermediate_results", [])
    hits: list[dict] = []
    misses: list[dict] = []
    for item in items:
        ok = _match_any(text, item.get("patterns", []))
        rec = {
            "label": item.get("label", ""),
            "required": item.get("required", True),
            "hit": ok,
        }
        if ok:
            hits.append(rec)
        else:
            misses.append(rec)
    required = [i for i in items if i.get("required", True)]
    req_hit = sum(1 for i in required if _match_any(text, i.get("patterns", [])))
    ratio = req_hit / len(required) if required else 1.0
    min_ratio = float(rubric.get("intermediate_min_ratio", 0.5))
    if ratio < min_ratio:
        ratio = ratio * 0.5
    return ratio, hits, misses


def _has_analysis(text: str, rubric: dict[str, Any]) -> bool:
    if _has_analysis_in_text(text):
        return True
    return bool(
        text
        and re.search(
            r"图\s*\d|如图|截图.*说明|可见|表明|说明.*得到|因此|判定|确认",
            text,
            re.I,
        )
    )


_ANALYSIS_QUAD_MARKERS = re.compile(
    r"(?:^|\n)\s*分析\s*[：:]|(?:^|\n)\s*说明\s*[：:]|"
    r"可以看出|综上|因此|推断|解释|原因|判定|确认|表明",
    re.I | re.M,
)


def _quad_intermediate_text(quad: dict[str, Any]) -> str:
    parts = [str(quad.get("purpose") or "").strip()]
    parts.extend(str(x).strip() for x in (quad.get("intermediates") or []) if str(x).strip())
    return "\n".join(p for p in parts if p)


def _has_analysis_from_quad(analysis_text: str) -> bool:
    """LLM quad path: only look at the analysis field, excluding vague statements like 'Figure 5 / see screenshot'."""
    t = (analysis_text or "").strip()
    if len(t) < 6:
        return False
    if re.fullmatch(r"(?:图\s*\d+|见截图|截图|如图)+", t, re.I):
        return False
    if _ANALYSIS_QUAD_MARKERS.search(t):
        return True
    stripped = re.sub(r"图\s*\d+|截图|如图", "", t, flags=re.I).strip()
    return len(stripped) >= 12 and bool(
        re.search(r"因此|综上|说明|推断|可见|表明|如何|因为", stripped, re.I)
    )


def _score_process_cycle_quad(
    quad: dict[str, Any],
    rubric: dict[str, Any],
    ref_key: dict[str, Any] | None,
    weights: dict[str, float],
    *,
    text_answer: str = "",
) -> dict[str, Any]:
    """Score using LLM-extracted quad fields plus gold-standard rubric rules."""
    purpose_text = str(quad.get("purpose") or "").strip()
    inter_text = _quad_intermediate_text(quad)
    analysis_text = str(quad.get("analysis") or "").strip()

    has_purpose, purpose_label = _has_purpose_step(purpose_text, rubric)
    if not has_purpose and len(purpose_text) >= 8:
        has_purpose = True
        purpose_label = purpose_text[:40]

    inter_ratio, inter_hits, inter_misses = _score_intermediates(inter_text, rubric)
    has_result = False
    result_score = 0.0
    result_detail = ""
    if ref_key:
        has_result, result_score, result_detail = _check_reference_result(
            "", text_answer, ref_key
        )
    has_analysis = _has_analysis_from_quad(analysis_text)

    cycle_score = (
        weights.get("purpose_step", 0.30) * (1.0 if has_purpose else 0.0)
        + weights.get("intermediate_results", 0.20) * inter_ratio
        + weights.get("final_result", 0.40) * result_score
        + weights.get("analysis", 0.10) * (1.0 if has_analysis else 0.0)
    )

    min_inter = float(rubric.get("intermediate_min_ratio", 0.5))
    if has_purpose and inter_ratio >= min_inter and has_result and has_analysis:
        pattern = "complete"
    elif has_purpose and has_result:
        pattern = "partial"
    elif has_result:
        pattern = "result_only"
    elif has_purpose:
        pattern = "step_only"
    else:
        pattern = "missing"

    return {
        "has_purpose_step": has_purpose,
        "purpose_label": purpose_label or purpose_text[:40],
        "intermediate_ratio": round(inter_ratio, 2),
        "intermediate_hits": inter_hits,
        "intermediate_misses": inter_misses,
        "has_result": has_result,
        "result_score": round(result_score, 2),
        "result_detail": result_detail,
        "has_analysis": has_analysis,
        "analysis_hint": rubric.get("analysis_hint", ""),
        "cycle_score": round(cycle_score, 2),
        "pattern": pattern,
        "process_quad": quad,
    }


def _score_process_cycle(
    text: str,
    rubric: dict[str, Any],
    ref_key: dict[str, Any] | None,
    weights: dict[str, float],
    *,
    text_answer: str = "",
) -> dict[str, Any]:
    """Purpose step + intermediate results + final result + analysis (four dimensions)."""
    has_purpose, purpose_label = _has_purpose_step(text, rubric)
    inter_ratio, inter_hits, inter_misses = _score_intermediates(text, rubric)
    has_result = False
    result_score = 0.0
    result_detail = ""
    if ref_key:
        has_result, result_score, result_detail = _check_reference_result(
            text, text_answer, ref_key
        )
    has_analysis = _has_analysis(text, rubric)

    cycle_score = (
        weights.get("purpose_step", 0.30) * (1.0 if has_purpose else 0.0)
        + weights.get("intermediate_results", 0.20) * inter_ratio
        + weights.get("final_result", 0.40) * result_score
        + weights.get("analysis", 0.10) * (1.0 if has_analysis else 0.0)
    )

    min_inter = float(rubric.get("intermediate_min_ratio", 0.5))
    if has_purpose and inter_ratio >= min_inter and has_result and has_analysis:
        pattern = "complete"
    elif has_purpose and has_result:
        pattern = "partial"
    elif has_result:
        pattern = "result_only"
    elif has_purpose:
        pattern = "step_only"
    else:
        pattern = "missing"

    return {
        "has_purpose_step": has_purpose,
        "purpose_label": purpose_label,
        "intermediate_ratio": round(inter_ratio, 2),
        "intermediate_hits": inter_hits,
        "intermediate_misses": inter_misses,
        "has_result": has_result,
        "result_score": round(result_score, 2),
        "result_detail": result_detail,
        "has_analysis": has_analysis,
        "analysis_hint": rubric.get("analysis_hint", ""),
        "cycle_score": round(cycle_score, 2),
        "pattern": pattern,
    }


def split_question_chunks(full_text: str, process_section: str = "") -> dict[int, str]:
    src = "\n".join(p for p in (process_section, full_text) if p).strip()
    if not src:
        return {}

    markers: list[tuple[int, int]] = []
    for m in re.finditer(
        r"[（(]\s*([1-8])\s*[）)]|(?:^|\n)\s*([1-8])\s*[.、．](?=\s)",
        src,
        re.I | re.M,
    ):
        idx = int(m.group(1) or m.group(2))
        if 1 <= idx <= 8:
            markers.append((m.start(), idx))
    markers.sort(key=lambda x: x[0])

    chunks: dict[int, str] = {}
    for i, (start, idx) in enumerate(markers):
        end = markers[i + 1][0] if i + 1 < len(markers) else len(src)
        chunks[idx] = src[start:end]
    return chunks


def global_prelude_text(full_text: str, process_section: str, chunks: dict[int, str]) -> str:
    src = process_section or full_text
    if not src:
        return ""
    if chunks:
        first_start = min(
            (m.start() for m in re.finditer(r"[（(]\s*[1-8]\s*[）)]", src, re.I)),
            default=len(src),
        )
        return src[:first_start]
    return src[:4000]


def _has_llm_process_quad(extraction: dict[str, Any] | None) -> bool:
    """The LLM extraction path always scores with quad + rubric rules (process_quad requires re-ingest)."""
    return bool(extraction and extraction.get("extraction_method") == "llm")


def evaluate_process_from_quad(
    plan: dict[str, Any],
    extraction: dict[str, Any],
) -> dict[str, Any]:
    """LLM quad extraction + gold-standard rubric rules (does not scan body fragments)."""
    questions = extraction.get("questions") or []
    qmap = {int(q.get("index", 0)): q for q in questions if q.get("index")}
    ref_keys = plan.get("reference_answer_keys") or {}
    ref_raw = plan.get("reference_answers") or {}
    q_cycles_rubric = plan.get("question_cycles") or {}
    weights = (plan.get("weights") or {}).get("cycle_components") or {
        "purpose_step": 0.30,
        "intermediate_results": 0.20,
        "final_result": 0.40,
        "analysis": 0.10,
    }
    w_global = plan.get("weights") or {}
    global_weight = float(w_global.get("global_cycle", 0.12))

    global_quad = extraction.get("global_process_quad") or {}
    global_rubric = plan.get("global_cycle") or {}
    global_cycle = _score_process_cycle_quad(global_quad, global_rubric, None, weights)
    g_min = float(global_rubric.get("intermediate_min_ratio", 1.0))
    global_cycle["pattern"] = (
        "complete"
        if global_cycle.get("has_purpose_step")
        and global_cycle.get("intermediate_ratio", 0) >= g_min
        else "partial"
    )

    per_question: list[dict[str, Any]] = []
    analysis_count = sum(1 for p in [global_cycle] if p.get("has_analysis"))

    for idx in range(1, 9):
        sq = qmap.get(idx, {})
        quad = sq.get("process_quad") or {}
        text_answer = (sq.get("text_answer") or "").strip()
        expected = ref_raw.get(idx, "")
        rubric = q_cycles_rubric.get(idx) or QUESTION_RUBRIC.get(idx, {})

        if not quad and not text_answer:
            per_question.append(
                {
                    "index": idx,
                    "expected_result": expected,
                    "agent_reference_steps": rubric.get("agent_reference_steps", ""),
                    "has_purpose_step": False,
                    "has_result": False,
                    "has_analysis": False,
                    "intermediate_ratio": 0.0,
                    "cycle_score": 0.0,
                    "pattern": "empty",
                }
            )
            continue

        cycle = _score_process_cycle_quad(
            quad,
            rubric,
            ref_keys.get(idx),
            weights,
            text_answer=text_answer,
        )
        if cycle.get("has_analysis"):
            analysis_count += 1

        per_question.append(
            {
                "index": idx,
                "expected_result": expected,
                "agent_reference_steps": rubric.get("agent_reference_steps", ""),
                **cycle,
            }
        )

    q_avg = sum(p.get("cycle_score", 0) for p in per_question) / 8
    structure_score = global_weight * global_cycle.get("cycle_score", 0) + (
        1.0 - global_weight
    ) * q_avg

    complete_cycles = sum(1 for p in per_question if p.get("pattern") == "complete") + (
        1 if global_cycle.get("pattern") == "complete" else 0
    )

    return {
        "grading_mode": "llm_quad",
        "structure_score": round(min(1.0, structure_score), 2),
        "analysis_count": analysis_count,
        "complete_cycles": complete_cycles,
        "global_cycle": global_cycle,
        "per_question": per_question,
        "cycle_avg": round(q_avg, 2),
    }


def quad_narrative_text(extraction: dict[str, Any]) -> str:
    """Concatenate LLM quad text for reference-step hit diagnostics."""
    parts: list[str] = []
    gp = extraction.get("global_process_quad") or {}
    if gp:
        parts.append(_quad_intermediate_text(gp))
        if gp.get("analysis"):
            parts.append(str(gp["analysis"]))
    for q in extraction.get("questions") or []:
        quad = q.get("process_quad") or {}
        if quad:
            parts.append(_quad_intermediate_text(quad))
            if quad.get("analysis"):
                parts.append(str(quad["analysis"]))
        ans = (q.get("text_answer") or "").strip()
        if ans:
            parts.append(ans)
    return "\n".join(parts)


def evaluate_process_narrative(
    narrative: str,
    plan: dict[str, Any],
    questions: list[dict] | None,
    *,
    full_text: str = "",
    process_section: str = "",
) -> dict[str, Any]:
    """
    Student process: purpose step (brief) → key intermediate results → final result → analysis.
    The student's path may differ from the agent's (Wireshark/eml/mail client, etc.).
    """
    qmap = {int(q.get("index", 0)): q for q in (questions or []) if q.get("index")}
    ref_keys = plan.get("reference_answer_keys") or {}
    ref_raw = plan.get("reference_answers") or {}
    q_cycles_rubric = plan.get("question_cycles") or {}
    weights = (plan.get("weights") or {}).get("cycle_components") or {
        "purpose_step": 0.30,
        "intermediate_results": 0.20,
        "final_result": 0.40,
        "analysis": 0.10,
    }
    w_global = plan.get("weights") or {}
    global_weight = float(w_global.get("global_cycle", 0.12))

    chunks = split_question_chunks(full_text, process_section)
    prelude = global_prelude_text(full_text, process_section, chunks)
    if not prelude.strip():
        prelude = narrative[:4000]

    global_rubric = plan.get("global_cycle") or {}
    global_cycle = _score_process_cycle(prelude, global_rubric, None, weights)
    g_min = float(global_rubric.get("intermediate_min_ratio", 1.0))
    global_cycle["pattern"] = (
        "complete"
        if global_cycle.get("has_purpose_step")
        and global_cycle.get("intermediate_ratio", 0) >= g_min
        else "partial"
    )

    per_question: list[dict[str, Any]] = []
    analysis_count = sum(1 for p in [global_cycle] if p.get("has_analysis"))

    for idx in range(1, 9):
        sq = qmap.get(idx, {})
        chunk = chunks.get(idx, "")
        extra = (sq.get("section_preview") or "") + " " + " ".join(
            sq.get("answer_candidates") or []
        )
        text = (chunk + "\n" + extra).strip()
        text_answer = (sq.get("text_answer") or "").strip()
        expected = ref_raw.get(idx, "")
        rubric = q_cycles_rubric.get(idx) or QUESTION_RUBRIC.get(idx, {})

        if not text and not text_answer:
            per_question.append(
                {
                    "index": idx,
                    "expected_result": expected,
                    "agent_reference_steps": rubric.get("agent_reference_steps", ""),
                    "has_purpose_step": False,
                    "has_result": False,
                    "has_analysis": False,
                    "intermediate_ratio": 0.0,
                    "cycle_score": 0.0,
                    "pattern": "empty",
                }
            )
            continue

        cycle = _score_process_cycle(
            text,
            rubric,
            ref_keys.get(idx),
            weights,
            text_answer=text_answer,
        )
        if cycle.get("has_analysis"):
            analysis_count += 1

        per_question.append(
            {
                "index": idx,
                "expected_result": expected,
                "agent_reference_steps": rubric.get("agent_reference_steps", ""),
                **cycle,
            }
        )

    q_avg = sum(p.get("cycle_score", 0) for p in per_question) / 8
    structure_score = global_weight * global_cycle.get("cycle_score", 0) + (
        1.0 - global_weight
    ) * q_avg

    complete_cycles = sum(1 for p in per_question if p.get("pattern") == "complete") + (
        1 if global_cycle.get("pattern") == "complete" else 0
    )

    return {
        "structure_score": round(min(1.0, structure_score), 2),
        "analysis_count": analysis_count,
        "complete_cycles": complete_cycles,
        "global_cycle": global_cycle,
        "per_question": per_question,
        "cycle_avg": round(q_avg, 2),
    }


def match_reference_steps(
    text: str,
    plan: dict[str, Any],
    *,
    questions: list[dict] | None = None,
) -> dict[str, Any]:
    """Fine-grained reference-step hits (auxiliary diagnostics; the v2 rubric is based mainly on process_cycle)."""
    steps = plan.get("steps") or []
    if not steps:
        return {
            "hits": [],
            "misses": [],
            "required_total": 0,
            "required_hit": 0,
            "coverage": 0.0,
            "global_coverage": 0.0,
            "per_question": [],
            "per_question_avg": 0.0,
            "optional_hit": 0,
        }

    qmap = {q.get("index"): q for q in (questions or [])}
    hits: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []

    for step in steps:
        sid = step["id"]
        patterns = step.get("patterns") or []
        matched = any(re.search(p, text, re.I) for p in patterns)
        record = {
            "id": sid,
            "phase": step["phase"],
            "label": step["label"],
            "questions": step["questions"],
            "required": step["required"],
            "matched": matched,
        }
        if matched:
            hits.append(record)
        else:
            misses.append(record)

    required_steps = [s for s in plan["steps"] if s["required"]]
    required_hits = [h for h in hits if h["required"]]

    per_question: list[dict[str, Any]] = []
    for idx in range(1, 9):
        q_steps = [s for s in plan["steps"] if idx in s["questions"] and s["phase"] == "question"]
        q_required = [s for s in q_steps if s["required"]]
        q_hit = [s for s in q_required if any(h["id"] == s["id"] for h in hits)]
        has_answer = bool((qmap.get(idx) or {}).get("text_answer", "").strip())
        q_score = len(q_hit) / len(q_required) if q_required else 0.0
        if not has_answer:
            q_score = 0.0
        per_question.append(
            {
                "index": idx,
                "required_steps": len(q_required),
                "hit_steps": len(q_hit),
                "process_score": round(q_score, 2),
                "step_ids_hit": [s["id"] for s in q_hit],
                "step_ids_miss": [
                    s["id"]
                    for s in q_required
                    if s["id"] not in {h["id"] for h in q_hit}
                ],
            }
        )

    global_required = [s for s in plan["steps"] if s["phase"] == "global" and s["required"]]
    global_hit = [s for s in global_required if any(h["id"] == s["id"] for h in hits)]

    coverage = len(required_hits) / len(required_steps) if required_steps else 0.0
    global_cov = len(global_hit) / len(global_required) if global_required else 0.0
    per_q_avg = sum(p["process_score"] for p in per_question) / 8

    return {
        "hits": hits,
        "misses": misses,
        "required_total": len(required_steps),
        "required_hit": len(required_hits),
        "coverage": round(coverage, 2),
        "global_coverage": round(global_cov, 2),
        "per_question": per_question,
        "per_question_avg": round(per_q_avg, 2),
        "optional_hit": len([h for h in hits if not h["required"]]),
    }
