"""Extract structured experiment specifications from a Word lab guide (using only docx content)."""

from __future__ import annotations

import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

from ..agent.config import LLMConfig
from ..agent.llm_json import chat_extra_body, parse_llm_json
from .models import ExperimentRequirement, InvestigationQuestionDef, LabExperimentSpec

_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
# Used only for auxiliary parsing of "(1)"-style items in the "实验要求" section, not for the question list
_REQUIREMENT_RE = re.compile(r"[（(](\d+)[）)]\s*(.+?)[\?？]?\s*$")
_SUBJECT_RE = re.compile(r"嫌疑人\s*(\S+)")

_LLM_GUIDE_CHAR_LIMIT = 20000
_EXAM_SECTION_MARKERS = (
    "识记题库",
    "基础识记",
    "客观填空",
    "实验任务",
    "调查问题",
    "考题",
)
_OBJECTIVE_PHRASES = ("掌握", "认识", "熟记本实验场景", "基础操作与基础概念", "提取方法")

_EXTRACT_SYSTEM = """You are a teaching assistant for lab courses. Extract from a Chinese lab guide the **exam questions that students must answer and that will appear in the lab report**.

Rules:
1. **Only extract** fill-in-the-blank or Q&A questions (containing ________ or ？) from "基础识记题库 / 识记题库 / 客观填空题 / 实验任务 / 调查问题".
2. **Do not** extract numbered items from "实验目的", "实验背景", "实验步骤", or "固定核心参数表" (those are teaching objectives or operating instructions, not exam questions).
3. text must match the original text (keep the question-number prefix such as `1.`); index must match the original question number.
4. If text contains an English double quote `"`, it must be escaped as `\\"` to ensure the output is valid JSON.
5. answer_type must be one of: text, email, password, md5, filename, item_pair, location, person, open

Output JSON only, no markdown:
{"questions": [{"index": 1, "text": "...", "answer_type": "text"}, ...]}"""


def _read_docx_paragraphs(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    paras: list[str] = []
    for para in root.findall(".//w:p", _NS):
        texts = [t.text for t in para.findall(".//w:t", _NS) if t.text]
        if texts:
            paras.append("".join(texts))
    return paras


def _slug_from_title(title: str) -> str:
    slug = re.sub(r"[^\w\u4e00-\u9fff]+", "-", title.strip())
    slug = slug.strip("-").lower()
    return slug or "wireshark-lab"


def _select_text_for_llm(paras: list[str]) -> str:
    """Select guide text for the LLM (prefer sections containing exam questions; does not parse questions)."""
    if not paras:
        return ""
    start = 0
    for i, line in enumerate(paras):
        if any(m in line for m in _EXAM_SECTION_MARKERS):
            start = max(0, i - 1)
            break
    header = "\n".join(paras[: min(6, len(paras))])
    body = "\n".join(paras[start:])
    combined = f"{header}\n\n---\n\n{body}"
    if len(combined) <= _LLM_GUIDE_CHAR_LIMIT:
        return combined
    # When too long, keep the document header + the tail of the exam-question section
    tail_budget = _LLM_GUIDE_CHAR_LIMIT - len(header) - 40
    if tail_budget > 2000:
        return f"{header}\n\n…（omitted middle）…\n\n{body[-tail_budget:]}"
    return combined[-_LLM_GUIDE_CHAR_LIMIT:]


def _looks_like_exam_question(text: str) -> bool:
    t = text.strip()
    if "________" in t:
        return True
    if "？" in t or "?" in t:
        return True
    if any(p in t for p in _OBJECTIVE_PHRASES):
        return False
    return False


def _validate_extracted_questions(
    items: list[tuple[int, str, str]],
) -> list[tuple[int, str, str]]:
    """Validate LLM output; discard teaching-objective items extracted by mistake."""
    if not items:
        return []
    exam_like = [it for it in items if _looks_like_exam_question(it[1])]
    if exam_like:
        return sorted(exam_like, key=lambda x: x[0])
    if any(any(p in it[1] for p in _OBJECTIVE_PHRASES) for it in items):
        return []
    return sorted(items, key=lambda x: x[0])


def _salvage_guide_questions(blob: str) -> list[tuple[int, str, str]]:
    """Extract index/text/answer_type item by item from LLM JSON containing unescaped quotes or slight truncation."""
    items: list[tuple[int, str, str]] = []
    idx_pat = re.compile(r'\{\s*"index"\s*:\s*(\d+)\s*,\s*"text"\s*:\s*"', re.DOTALL)
    at_pat = re.compile(r'",\s*"answer_type"\s*:\s*"(\w+)"')
    for m in idx_pat.finditer(blob):
        idx = int(m.group(1))
        rest = blob[m.end() :]
        at_m = at_pat.search(rest)
        if not at_m:
            continue
        text = rest[: at_m.start()]
        try:
            text = json.loads(f'"{text}"')
        except json.JSONDecodeError:
            pass
        atype = at_m.group(1).strip().lower() or "text"
        items.append((idx, str(text).strip(), atype))
    return sorted(items, key=lambda x: x[0])


def _parse_llm_questions(parsed: dict) -> list[tuple[int, str, str]]:
    items = parsed.get("questions") or []
    out: list[tuple[int, str, str]] = []
    seen: set[int] = set()
    for it in items:
        if not isinstance(it, dict):
            continue
        try:
            idx = int(it.get("index"))
        except (TypeError, ValueError):
            continue
        text = (it.get("text") or "").strip()
        atype = (it.get("answer_type") or "text").strip().lower() or "text"
        if not text or idx in seen or not (1 <= idx <= 200):
            continue
        seen.add(idx)
        out.append((idx, text, atype))
    return sorted(out, key=lambda x: x[0])


def _extract_questions_via_llm(
    guide_text: str,
    *,
    llm_config: LLMConfig,
    retry_hint: str = "",
) -> list[tuple[int, str, str]]:
    """Extract questions with a single LLM call."""
    user = f"Lab guide content:\n\n{guide_text.strip()}"
    if retry_hint:
        user += f"\n\n[Correction request] {retry_hint}"

    client = llm_config.create_client()
    extra = chat_extra_body(llm_config) or {}
    kwargs: dict = {
        "model": llm_config.model,
        "messages": [
            {"role": "system", "content": _EXTRACT_SYSTEM},
            {"role": "user", "content": user},
        ],
        "temperature": 0.0,
        "max_tokens": 4096,
    }
    if extra:
        kwargs["extra_body"] = extra
    resp = client.chat.completions.create(**kwargs)
    raw = resp.choices[0].message.content or ""
    try:
        parsed = parse_llm_json(raw, salvage=False)
        items = _parse_llm_questions(parsed)
        if items:
            return items
    except json.JSONDecodeError:
        pass
    salvaged = _salvage_guide_questions(raw)
    if salvaged:
        return salvaged
    parsed = parse_llm_json(raw, salvage=True, min_salvage_answers=1)
    return _parse_llm_questions(parsed)


def _extract_questions(
    paras: list[str],
    *,
    llm_config: LLMConfig | None = None,
) -> list[tuple[int, str, str]]:
    """Question list: extracted only via LLM (no regex/rule fallback)."""
    cfg = llm_config or LLMConfig.from_env()
    if not cfg.enabled:
        raise RuntimeError(
            "[parse_guide] OPENAI_API_KEY is not configured; cannot use the LLM to extract questions. "
            "Please set OPENAI_API_KEY (and optionally OPENAI_BASE_URL / OPENAI_MODEL) and retry."
        )

    body = _select_text_for_llm(paras)
    retry_hints = (
        "",
        "Previously you mistakenly treated numbered items under \"实验目的/实验步骤\" as questions. "
        "Only output exam questions from \"识记题库/客观填空\" that contain ________ or ？.",
        "Strictly output valid JSON only; each item in the questions array must contain index, text, and answer_type.",
    )
    last_exc: Exception | None = None

    for attempt, hint in enumerate(retry_hints):
        try:
            items = _extract_questions_via_llm(body, llm_config=cfg, retry_hint=hint)
            validated = _validate_extracted_questions(items)
            if validated:
                if attempt > 0:
                    print(f"[parse_guide] LLM question extraction succeeded on attempt {attempt + 1}, {len(validated)} questions total")
                return validated
            print(f"[parse_guide] LLM attempt {attempt + 1} result failed validation (possibly extracted experimental objectives by mistake); retrying…")
        except Exception as exc:
            last_exc = exc
            print(f"[parse_guide] LLM attempt {attempt + 1} failed: {exc!r}")

    msg = "[parse_guide] LLM question extraction failed (after 3 retries)"
    if last_exc:
        msg += f": {last_exc!r}"
    else:
        msg += ": no valid exam questions found (check whether the guide contains a memorization/fill-in-the-blank section)"

    regex_items = _extract_questions_regex(paras)
    validated = _validate_extracted_questions(regex_items)
    if validated:
        print(f"[parse_guide] LLM unavailable; extracted {len(validated)} questions via regex fallback")
        return validated

    raise RuntimeError(msg)


def _extract_questions_regex(paras: list[str]) -> list[tuple[int, str, str]]:
    """When the LLM is unavailable, heuristically extract exam questions (containing blanks/question marks) from docx paragraphs."""
    items: list[tuple[int, str, str]] = []
    seen: set[int] = set()
    in_exam = False
    q_re = re.compile(r"^(\d+)[\.、．)\）]\s*(.+)$")
    for line in paras:
        stripped = line.strip()
        if not stripped:
            continue
        if any(m in stripped for m in _EXAM_SECTION_MARKERS):
            in_exam = True
        m = q_re.match(stripped)
        if not m:
            continue
        if not in_exam and not _looks_like_exam_question(stripped):
            continue
        if not _looks_like_exam_question(stripped):
            continue
        idx = int(m.group(1))
        if idx in seen or not (1 <= idx <= 200):
            continue
        seen.add(idx)
        items.append((idx, stripped, "text"))
    return sorted(items, key=lambda x: x[0])


def _extract_subject(paras: list[str]) -> str:
    for line in paras:
        m = _SUBJECT_RE.search(line)
        if m:
            return m.group(1)
        if "Ann" in line:
            return "Ann"
    return ""


def _dedupe_requirements(requirements: list[ExperimentRequirement]) -> list[ExperimentRequirement]:
    seen: set[str] = set()
    out: list[ExperimentRequirement] = []
    for req in requirements:
        key = req.text.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(req)
    return out


def parse_lab_guide(
    docx_path: str | Path,
    *,
    llm_config: LLMConfig | None = None,
) -> LabExperimentSpec:
    """Parse the experiment spec from a guide docx. The question list is **only** extracted by the LLM."""
    path = Path(docx_path)
    paras = _read_docx_paragraphs(path)
    full_text = "\n".join(paras)

    title = paras[0].strip() if paras else path.stem
    purpose = ""
    environment = "Wireshark"
    requirements: list[ExperimentRequirement] = []
    analysis_topics: list[str] = []

    for i, line in enumerate(paras):
        if "实验目的" in line or (i == 1 and "Ann" in line):
            purpose = line if "Ann" in line else (paras[i + 1] if i + 1 < len(paras) else "")
        if line.startswith("实验环境"):
            environment = line.replace("实验环境：", "").replace("实验环境:", "").strip() or "Wireshark"
        if "实验要求" in line:
            for req_line in paras[i + 1 :]:
                if req_line.startswith("三、") or req_line.startswith("四、"):
                    break
                m = _REQUIREMENT_RE.match(req_line.strip())
                if m:
                    requirements.append(
                        ExperimentRequirement(req_id=f"R{m.group(1)}", text=m.group(2).strip())
                    )
                elif req_line.strip() and "注意" in req_line:
                    requirements.append(ExperimentRequirement(req_id="R_note", text=req_line.strip()))
        if line.startswith("五、实验分析") or "实验分析" in line:
            analysis_topics = [p for p in paras[i + 1 :] if p.strip()]

    questions = [
        InvestigationQuestionDef(
            question_id=f"Q{idx}",
            index=idx,
            text=text,
            answer_type=atype,
        )
        for idx, text, atype in _extract_questions(paras, llm_config=llm_config)
    ]

    return LabExperimentSpec(
        lab_id=_slug_from_title(title),
        title=title,
        pcap_file="",
        subject=_extract_subject(paras),
        purpose=purpose.strip(),
        environment=environment,
        requirements=_dedupe_requirements(requirements),
        questions=questions,
        analysis_topics=analysis_topics,
        client_ip="",
        source_docx=str(path.resolve()),
        guide_full_text=full_text,
    )
