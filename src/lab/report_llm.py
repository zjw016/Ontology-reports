"""Use an LLM (including multimodal) to extract results, process, and evidence from student Word lab reports."""

from __future__ import annotations

import base64
from typing import Any

from ..agent.config import LLMConfig
from ..agent.llm_json import chat_extra_body, count_answered_questions, is_extraction_usable, parse_llm_json
from ..agent.vision import _mime_for_path
from .extraction_source import normalize_sources_block, verify_sources_block
from .parse_report import (
    DocxBlock,
    QuestionExtraction,
    StudentReportExtraction,
    _PROCESS_PATTERNS,
    classify_image,
    extract_entities_from_text,
    filter_blocks_for_evidence,
    segment_questions,
)
from .process_scoring import extract_evidence_text
from .question_spec_utils import build_answer_type_rules, build_questions_block, question_indices

_MAX_TEXT_CHARS = 14_000
_MAX_IMAGES = 4

_PROCESS_KEYS = [k for k, _ in _PROCESS_PATTERNS]

_SYSTEM = """You are an expert at parsing network forensics lab reports. Extract structured information from the body text and screenshots of student-submitted lab reports.
Output only one JSON object: no Markdown code blocks, no explanations, no thinking/reasoning process; start directly with { and end with }."""

_USER_TEMPLATE = """The following is a student lab report for a network forensics/traffic analysis course.

## Lab questions (total {question_count} questions)
{questions_block}

## Report body (**only** "IV. Lab Process" and after: student steps, screenshots, answers at the end; **already removed** lab objectives/lab tasks and other instruction template sections)
[Figure N] denotes an embedded screenshot; see the multimodal input below the figure.
{document_text}

## Requirements
Extract from the body text and screenshots, and output JSON:
{{
  "student_id": "student ID or empty string",
  "student_name": "name or empty string",
  "process_chain": ["forensics steps actually present in the lab process section; choose from the following ids: open_pcap, locate_smtp, rebuild_session, decode_auth, analyze_mail, extract_attachment, hash_attachment, docx_and_map"],
  "global_process": {{
    "purpose": "overall forensics purpose (e.g., open the pcap and filter out the SMTP email stream)",
    "intermediates": ["key intermediate result 1", "key intermediate result 2"],
    "analysis": "analysis explaining how the email stream was filtered out (empty string if none)",
    "sources": {{
      "purpose": {{
        "kind": "text or screenshot or text_and_screenshot",
        "section": "section name, e.g., IV. Lab Process",
        "text_quote": "verbatim excerpt from the original text supporting this purpose (empty if none)",
        "figure_refs": ["Figure 1"],
        "note": "if from a screenshot, explain what is visible in the figure"
      }},
      "intermediates": [
        {{
          "kind": "text",
          "section": "IV. Lab Process",
          "text_quote": "verbatim excerpt corresponding to the intermediate result",
          "figure_refs": [],
          "note": ""
        }}
      ],
      "analysis": {{
        "kind": "text",
        "section": "",
        "text_quote": "",
        "figure_refs": [],
        "note": ""
      }}
    }}
  }},
  "entities": {{
    "emails": ["email list"],
    "md5": ["32-character lowercase hex"],
    "ips": [],
    "ports": [],
    "filenames": []
  }},
  "questions": [
    {{
      "index": 1,
      "answer": "final answer to this question (only the answer itself, one line)",
      "evidence_note": "brief evidence description (e.g., Wireshark screenshot AUTH decoding / summary at the end)",
      "from_screenshot": true or false,
      "purpose": "forensics purpose/operation intent for this question (brief; do not copy the question stem)",
      "intermediates": ["key intermediate results for this question, e.g., SMTP commands, field values, exported filename, etc."],
      "analysis": "analysis for this question (explain how the answer is obtained from the steps/intermediate results; empty string if none)",
      "sources": {{
        "answer": {{
          "kind": "text or screenshot or text_and_screenshot",
          "section": "e.g., IV. Lab Process / answer summary at the end",
          "text_quote": "verbatim excerpt from the original text where the answer appears (may be empty for screenshot questions)",
          "figure_refs": ["Figure 3"],
          "note": "explain how the answer is read from the original text or screenshot"
        }},
        "purpose": {{ "kind": "text", "section": "", "text_quote": "", "figure_refs": [], "note": "" }},
        "intermediates": [
          {{ "kind": "text", "section": "", "text_quote": "", "figure_refs": [], "note": "" }}
        ],
        "analysis": {{ "kind": "text", "section": "", "text_quote": "", "figure_refs": [], "note": "" }}
      }}
    }}
  ]
}}

Rules:
- questions must cover all question numbers above ({question_count} items in total); index must match the question number
- Format of answer for each question (format only; **do not** guess or fill in standard answers; must come from the report body/screenshots):
{answer_type_rules}
- If the answer is in a screenshot, be sure to read the image and set from_screenshot=true
- process_chain only counts analysis operations explicitly written in "IV. Lab Process"; do not count instruction/theory/Base64 handout sections
- Extract global_process from the opening/overview of "IV. Lab Process" (e.g., overall steps 1. open 2. smtp...); do not mix in the answer summary at the end
- For each question, write only the process relevant to that question in purpose/intermediates/analysis; if the student wrote the overall 8-step process at the beginning, split it into each question's intermediates according to the question meaning
- purpose should describe the operation intent actually performed by the student; do not repeat the original question stem
- analysis must be causal/explanatory text; merely writing "Figure 5" or "see screenshot" does not count as analysis; write an empty string instead
- intermediates should contain specific values/commands/fields that appear in the report; use [] if not found
- If not found, answer should be an empty string
- **JSON format**: write double quotes inside all strings as \\", and newlines as \\n; trailing commas are forbidden
- **sources may be abbreviated**: each text_quote is at most 60 characters; use an empty string if too long; use ["Figure N"] for figure_refs
- If the answer comes from a numbered summary at the end (e.g., "1.xxx: ..."), set section to "answer summary at the end"
- **Do not** extract answer/purpose/intermediates from question stems or template sentences in lab objectives, lab tasks, or lab environment (these are the same across reports and are not student evidence)
- purpose must not copy the original question stem; answer must not use instruction/standard answers and may only contain content given by the student in the report
"""


def _build_questions_block(specs: dict[int, dict[str, str]]) -> str:
    """Legacy import compatibility; prefer question_spec_utils.build_questions_block."""
    return build_questions_block(specs)


def _blocks_to_document_text(blocks: list[DocxBlock]) -> tuple[str, list[tuple[int, DocxBlock]]]:
    """Generate linear text with figure numbers, and return the list of images to upload."""
    lines: list[str] = []
    images: list[tuple[int, DocxBlock]] = []
    img_n = 0
    for b in blocks:
        if b.kind == "text":
            lines.append(b.text)
        else:
            img_n += 1
            lines.append(f"[Figure {img_n}:{b.image_name or 'image'}]")
            images.append((img_n, b))
    text = "\n".join(lines)
    if len(text) > _MAX_TEXT_CHARS:
        head = text[: _MAX_TEXT_CHARS // 2]
        tail = text[-_MAX_TEXT_CHARS // 2 :]
        text = head + "\n\n...(body too long, truncated)...\n\n" + tail
    return text, images


def _select_images_for_llm(images: list[tuple[int, DocxBlock]]) -> list[tuple[int, DocxBlock]]:
    if len(images) <= _MAX_IMAGES:
        return images
    ranked = sorted(images, key=lambda x: len(x[1].image_bytes), reverse=True)
    return sorted(ranked[:_MAX_IMAGES], key=lambda x: x[0])


def _call_llm(
    llm_config: LLMConfig,
    user_text: str,
    image_blocks: list[tuple[int, DocxBlock]],
) -> str:
    client = llm_config.create_client()
    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for idx, b in image_blocks:
        if not b.image_bytes:
            continue
        mime = _mime_for_path(b.image_name or "image.png")
        b64 = base64.b64encode(b.image_bytes).decode("ascii")
        content.append(
            {
                "type": "text",
                "text": f"--- Image above [Figure {idx}] ({classify_image(b.image_bytes)}) ---",
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            }
        )
    kwargs: dict[str, Any] = {
        "model": llm_config.model,
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": content},
        ],
        "max_tokens": 16384,
        "temperature": 0,
    }
    extra = chat_extra_body(llm_config)
    if extra:
        kwargs["extra_body"] = extra
    resp = client.chat.completions.create(**kwargs)
    return (resp.choices[0].message.content or "").strip()


def _parse_json_from_llm(raw: str) -> dict[str, Any]:
    return parse_llm_json(raw)


def extract_report_with_llm(
    blocks: list[DocxBlock],
    llm_config: LLMConfig,
    question_specs: dict[int, dict[str, str]],
) -> dict[str, Any]:
    doc_text, all_images = _blocks_to_document_text(filter_blocks_for_evidence(blocks))
    picked_images = _select_images_for_llm(all_images)
    indices = question_indices(question_specs)
    user_msg = _USER_TEMPLATE.format(
        question_count=len(indices),
        questions_block=build_questions_block(question_specs),
        answer_type_rules=build_answer_type_rules(question_specs),
        document_text=doc_text,
    )
    last_err: Exception | None = None
    best: dict[str, Any] | None = None
    best_n = -1
    for attempt_images in (picked_images, picked_images[:2], []):
        try:
            raw = _call_llm(llm_config, user_msg, attempt_images)
            if not raw.strip():
                continue
            data = _parse_json_from_llm(raw)
            n = count_answered_questions(data)
            if n > best_n:
                best, best_n = data, n
            if is_extraction_usable(data):
                return data
        except Exception as exc:
            last_err = exc
    if best is not None and best_n > 0:
        return best
    if last_err:
        raise last_err
    raise ValueError("LLM returned empty")


def apply_llm_extraction(
    result: StudentReportExtraction,
    blocks: list[DocxBlock],
    llm_data: dict[str, Any],
    question_types: dict[int, str],
) -> None:
    if llm_data.get("student_id"):
        result.student_id = str(llm_data["student_id"])
    if llm_data.get("student_name"):
        result.student_name = str(llm_data["student_name"])

    chain_ids = {
        "open_pcap", "locate_smtp", "rebuild_session", "decode_auth",
        "analyze_mail", "extract_attachment", "hash_attachment", "docx_and_map",
    }
    raw_chain = llm_data.get("process_chain") or llm_data.get("process_hits") or []
    result.process_hits = [h for h in raw_chain if h in chain_ids]

    doc_text = extract_evidence_text(
        result.full_document_text
        or "\n".join(b.text for b in blocks if b.kind == "text")
    )

    gp = llm_data.get("global_process") or {}
    gp_inters = [
        str(x).strip() for x in (gp.get("intermediates") or []) if str(x).strip()
    ]
    gp_sources = verify_sources_block(
        normalize_sources_block(
            gp.get("sources") or {},
            intermediate_count=len(gp_inters),
        ),
        doc_text,
    )
    result.global_process_quad = {
        "purpose": str(gp.get("purpose") or "").strip(),
        "intermediates": gp_inters,
        "analysis": str(gp.get("analysis") or "").strip(),
        "sources": gp_sources,
    }

    ents = llm_data.get("entities") or {}
    result.global_entities = {
        "emails": list(ents.get("emails") or []),
        "md5": [m.lower() for m in (ents.get("md5") or []) if isinstance(m, str)],
        "ips": list(ents.get("ips") or []),
        "ports": list(ents.get("ports") or []),
        "filenames": list(ents.get("filenames") or []),
        "filters": list(ents.get("filters") or []),
    }

    segmented = {q.index: q for q in segment_questions(blocks)}
    llm_questions = {int(q["index"]): q for q in (llm_data.get("questions") or []) if q.get("index")}

    indices = sorted(set(question_types) | set(segmented) | set(llm_questions))
    if not indices:
        indices = question_indices(None)

    questions: list[QuestionExtraction] = []
    for idx in indices:
        seg = segmented.get(idx) or QuestionExtraction(index=idx)
        lq = llm_questions.get(idx, {})
        answer = str(lq.get("answer") or "").strip()
        seg.text_answer = answer
        inters = [
            str(x).strip()
            for x in (lq.get("intermediates") or [])
            if str(x).strip()
        ]
        q_sources = verify_sources_block(
            normalize_sources_block(
                lq.get("sources") or {},
                intermediate_count=len(inters),
            ),
            doc_text,
        )
        if lq.get("from_screenshot") and not q_sources["answer"].get("figure_refs"):
            q_sources["answer"]["kind"] = q_sources["answer"].get("kind") or "screenshot"
            if q_sources["answer"]["kind"] == "unknown":
                q_sources["answer"]["kind"] = "screenshot"
        if lq.get("evidence_note"):
            note = str(lq["evidence_note"]).strip()
            seg.answer_candidates = [note]
            if not q_sources["answer"].get("note"):
                q_sources["answer"]["note"] = note
        seg.process_quad = {
            "purpose": str(lq.get("purpose") or "").strip(),
            "intermediates": inters,
            "analysis": str(lq.get("analysis") or "").strip(),
            "sources": q_sources,
        }
        seg.from_screenshot = bool(lq.get("from_screenshot"))
        seg.entities = extract_entities_from_text(seg.section_text + " " + answer)
        questions.append(seg)
    result.questions = questions


def run_llm_extraction(
    result: StudentReportExtraction,
    blocks: list[DocxBlock],
    *,
    llm_config: LLMConfig,
    question_specs: dict[int, dict[str, str]],
    question_types: dict[int, str],
    kb: Any = None,
) -> None:
    from .parse_report import backfill_missing_answers

    llm_data = extract_report_with_llm(blocks, llm_config, question_specs)
    apply_llm_extraction(result, blocks, llm_data, question_types)
    backfill_missing_answers(result, blocks, question_types=question_types)
    result.extraction_method = "llm"
