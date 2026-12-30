"""LLM/OCR：将实验报告截图详细转写为结构化字段（不构图、不推理实验答案）。"""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any

from ..agent.config import LLMConfig
from ..agent.llm_json import chat_extra_body, message_text, parse_llm_json
from ..agent.vision import _mime_for_path
from .forensics_context import FORENSICS_SCENE, chat_completions_create, prepend_forensics_user_context
from .parse_report import DocxBlock, classify_image, filter_blocks_for_evidence, iter_docx_blocks

_MAX_FIGURES = 0  # 0 表示不截断；>0 时仅转写前 N 张（调试用）
_BATCH_SIZE = 6  # 单次 LLM 请求最多几张图（过大易失败或超 token）

_SYSTEM = FORENSICS_SCENE + """You are an OCR transcription assistant for screenshots in network-traffic forensics laboratory reports.
Task: for each figure, transcribe visible text, fields, values, and UI elements for later assessment.

Requirements:
- Transcribe exhaustively: every visible header line, every visible table row, every
  visible form field, and every visible value. A grader will judge the student only
  from this transcription, so an unlisted value is effectively invisible.
- Tool context matters: record which window or pane is shown (packet list, packet
  details, Follow TCP Stream, Export Objects, browser view, text editor), and for
  stream views whether the display mode is Raw / UTF-8 and the byte count.
- Keep the ordering and structure of what is on screen: if a table lists objects, give
  each row; if a stream shows headers then a body, separate them.
- Do not solve the questions, judge correctness, or invent illegible content
- Write [unclear] when text is unreadable; do not guess
- Output JSON only (no Markdown, no explanation)"""

_USER_TEMPLATE = """Transcribe the attached laboratory-report screenshots (labelled [图N]).

## Output JSON
{{
  "transcripts": [
    {{
      "figure": "图2",
      "scene": "packet_list|filter|follow_stream|protocol_view|mail_client|document_view|hash_tool|map|other",
      "visible_summary": "2-4 sentences: what the UI shows and which operation it supports",
      "fields": [{{"name": "field_name", "value": "visible_value"}}],
      "emails": [],
      "md5": [],
      "filenames": [],
      "smtp_commands": [],
      "raw_lines": ["visible line 1", "visible line 2"]
    }}
  ]
}}

## Rules
1. figure must be exactly \"图N\" matching the input label (\"Figure N\" is also accepted and remapped)
2. visible_summary: what the UI shows and which operation it supports (up to 300 chars). Name the
   concrete tool/pane and what it proves: e.g. "Wireshark packet list filtered by http; row 52 is a
   GET /webapps/b68f0/websrc request to Host www.paypalaccountsloginn.myddns.com"
3. fields: every visible field name and value. Prefer copying verbatim (Host, Request, Title,
   Status, Form item, MD5, Filename, Content-Type, ...). Do not stop early; list at least 20
   when the pane shows that many.
4. raw_lines: key visible lines, up to 40 per figure, at most 200 chars each. Include:
   - filter expressions used;
   - request/status lines (e.g. "GET /myaccount HTTP/1.1", "HTTP/1.1 200 OK (PNG)");
   - object-list rows (e.g. "Object 3: Packet 409; ...; text/html; 337 bytes; verifychallenge");
   - the visible fields and values of any expanded HTTP frame or stream view.
5. emails/md5/filenames/smtp_commands: values read directly from the screenshot only
6. Do not invent gold answers or content outside the screenshot
"""



def canonicalize_figure_label(label: str) -> str:
    """Map ``Figure 1`` / ``Fig.1`` / ``图1`` → canonical ``图1`` used by fusion."""
    s = str(label or "").strip()
    m = re.search(r"(?:图|figure|fig\.?)\s*(\d+)", s, flags=re.I)
    if m:
        return f"图{int(m.group(1))}"
    return s


def _enumerate_figures(blocks: list[DocxBlock]) -> list[tuple[int, str, DocxBlock]]:
    """返回 (图序号, 图标签, block)。"""
    out: list[tuple[int, str, DocxBlock]] = []
    idx = 0
    for b in filter_blocks_for_evidence(blocks):
        if b.kind != "image" or not b.image_bytes:
            continue
        idx += 1
        out.append((idx, f"图{idx}", b))
    return out


def _call_transcript_llm(
    llm_config: LLMConfig,
    figures: list[tuple[int, str, DocxBlock]],
) -> str:
    client = llm_config.create_client()
    content: list[dict[str, Any]] = [
        {"type": "text", "text": prepend_forensics_user_context(_USER_TEMPLATE)},
    ]
    for _idx, label, b in figures:
        mime = _mime_for_path(b.image_name or "image.png")
        b64 = base64.b64encode(b.image_bytes).decode("ascii")
        kind = classify_image(b.image_bytes)
        cap = (b.text or "").strip()
        cap_line = f"（图下说明：{cap}）" if cap else ""
        content.append(
            {"type": "text", "text": f"--- [{label}]（{kind}）{cap_line} ---"}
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
    resp = chat_completions_create(client, **kwargs)
    return message_text(resp).strip()


def normalize_transcripts(raw: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in raw.get("transcripts") or []:
        figure = canonicalize_figure_label(str(t.get("figure") or "").strip())
        if not figure:
            continue
        fields = []
        for f in t.get("fields") or []:
            name = str(f.get("name") or "").strip()
            value = str(f.get("value") or "").strip()
            if name or value:
                fields.append({"name": name, "value": value})
        emails = sorted({e.lower() for e in (t.get("emails") or []) if "@" in str(e)})
        md5 = sorted({m.lower() for m in (t.get("md5") or []) if re.fullmatch(r"[a-f0-9]{32}", str(m), re.I)})
        filenames = sorted({str(x) for x in (t.get("filenames") or []) if str(x).strip()})
        smtp = sorted({str(x) for x in (t.get("smtp_commands") or []) if str(x).strip()})
        raw_lines = [str(x).strip() for x in (t.get("raw_lines") or []) if str(x).strip()][:12]
        scene = str(t.get("scene") or "other")
        visible_summary = str(t.get("visible_summary") or "")[:200]
        row = {
            "figure": figure,
            "scene": scene,
            "visible_summary": visible_summary,
            "fields": fields,
            "emails": emails,
            "md5": md5,
            "filenames": filenames,
            "smtp_commands": smtp,
            "raw_lines": raw_lines,
        }
        row["scene"] = correct_transcript_scene(row)
        out.append(row)
    return out


def format_transcript_detail(tr: dict[str, Any]) -> str:
    """将单条转写记录格式化为可读文本块（供融合正文）。"""
    parts: list[str] = []
    fig = tr.get("figure") or "图?"
    summary = str(tr.get("visible_summary") or "").strip()
    if summary:
        parts.append(f"[{fig} 截图] {summary}")
    for f in tr.get("fields") or []:
        name = str(f.get("name") or "").strip()
        value = str(f.get("value") or "").strip()
        if name and value:
            parts.append(f"  {name}: {value}")
        elif value:
            parts.append(f"  {value}")
    for key, label in (
        ("emails", "邮箱"),
        ("md5", "MD5"),
        ("filenames", "文件名"),
        ("smtp_commands", "SMTP"),
    ):
        vals = tr.get(key) or []
        if vals:
            parts.append(f"  {label}: {', '.join(str(v) for v in vals)}")
    for line in tr.get("raw_lines") or []:
        parts.append(f"  > {line}")
    return "\n".join(parts)


def correct_transcript_scene(tr: dict[str, Any]) -> str:
    """修正 LLM 误标 scene（如 SMTP+Base64 图被标成 map）。"""
    scene = str(tr.get("scene") or "other")
    fields = tr.get("fields") or []
    blob = " ".join(
        [
            tr.get("visible_summary") or "",
            " ".join(f"{f.get('name', '')} {f.get('value', '')}" for f in fields),
            " ".join(tr.get("smtp_commands") or []),
            " ".join(tr.get("raw_lines") or []),
        ]
    ).lower()
    has_base64 = bool(
        re.search(r"base64|解码", blob)
        or any(re.search(r"base64|解码", str(f.get("name", "")), re.I) for f in fields)
    )
    has_wireshark = bool(re.search(r"wireshark|tcp\.stream|跟流|追踪|smtp", blob, re.I))
    has_smtp = bool(tr.get("smtp_commands")) or bool(re.search(r"auth login|mail from|rcpt to", blob, re.I))
    has_md5 = bool(tr.get("md5")) or scene == "md5_tool"
    has_map = bool(re.search(r"playa|carmen|卡门|地图|mexico|墨西哥|经纬|坐标", blob, re.I))

    if has_base64 and (has_smtp or has_wireshark):
        return "wireshark_follow"
    if has_smtp and has_wireshark:
        return "wireshark_smtp"
    if has_md5:
        return "md5_tool"
    has_save = bool(
        re.search(r"保存|另存|save as|导出", blob, re.I)
        or any(re.search(r"保存|文件名", str(f.get("name", "")), re.I) for f in fields)
    )
    has_eml = bool(re.search(r"\.eml", blob)) or any(
        str(f.get("value", "")).lower().endswith(".eml") for f in fields
    )
    if has_save and has_eml:
        return "wireshark_save_eml"
    if scene == "map" and (has_wireshark or has_smtp or has_base64) and not has_map:
        return "wireshark_follow"
    return scene


def _figure_num(label: str) -> int:
    canon = canonicalize_figure_label(label)
    m = re.match(r"图(\d+)", canon)
    return int(m.group(1)) if m else 0


def _transcribe_one_batch(
    llm_config: LLMConfig,
    batch: list[tuple[int, str, DocxBlock]],
) -> list[dict[str, Any]]:
    """转写一批截图；失败时缩小本批重试，不丢弃其他批次的图。

    若模型只返回部分 figure，会对缺失的图继续缩小批次补转，避免「有图未转写」。
    """
    if not batch:
        return []
    pending = list(batch)
    collected: dict[str, dict[str, Any]] = {}
    last_err: Exception | None = None

    while pending:
        progressed = False
        for attempt in (pending, pending[:4], pending[:2], pending[:1]):
            if not attempt:
                continue
            try:
                raw = _call_transcript_llm(llm_config, attempt)
                data = parse_llm_json(raw)
                transcripts = normalize_transcripts(data)
                allowed = {label for _, label, _ in attempt}
                matched = [
                    t
                    for t in transcripts
                    if canonicalize_figure_label(str(t.get("figure") or "")) in allowed
                ]
                if not matched:
                    continue
                for tr in matched:
                    key = canonicalize_figure_label(str(tr["figure"]))
                    tr["figure"] = key
                    collected[key] = tr
                pending = [fig for fig in pending if fig[1] not in collected]
                progressed = True
                break
            except Exception as exc:
                last_err = exc
                continue
        if not progressed:
            # 本轮无法再推进：丢掉队首一张，避免死循环；其余继续
            if len(pending) <= 1:
                break
            pending = pending[1:]

    if not collected and last_err:
        raise last_err
    return [collected[k] for k in sorted(collected.keys(), key=_figure_num)]


def transcribe_figures_from_blocks(
    blocks: list[DocxBlock],
    llm_config: LLMConfig,
    *,
    limit: int = _MAX_FIGURES,
) -> list[dict[str, Any]]:
    """LLM 多模态：截图 → 详细结构化转写列表（分批请求，支持超过 10 张）。"""
    figures = _enumerate_figures(blocks)
    if limit > 0:
        figures = figures[:limit]
    if not figures:
        return []

    by_figure: dict[str, dict[str, Any]] = {}
    n_batches = (len(figures) + _BATCH_SIZE - 1) // _BATCH_SIZE
    print(
        f"  [vlm] figures={len(figures)} batch_size={_BATCH_SIZE} batches={n_batches}",
        flush=True,
    )
    for bi, start in enumerate(range(0, len(figures), _BATCH_SIZE), 1):
        chunk = figures[start : start + _BATCH_SIZE]
        labels = ",".join(lab for _, lab, _ in chunk)
        print(f"  [vlm] batch {bi}/{n_batches} [{labels}] …", flush=True)
        try:
            for tr in _transcribe_one_batch(llm_config, chunk):
                by_figure[str(tr["figure"])] = tr
            print(
                f"  [vlm] batch {bi}/{n_batches} ok transcribed={len(by_figure)}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  [vlm] batch {bi}/{n_batches} FAIL: {exc}", flush=True)
        # 批次仍缺的图：逐张补转
        missing = [fig for fig in chunk if fig[1] not in by_figure]
        for fig in missing:
            print(f"  [vlm] retry single {fig[1]} …", flush=True)
            try:
                got = list(_transcribe_one_batch(llm_config, [fig]))
                for tr in got:
                    by_figure[str(tr["figure"])] = tr
                if got and fig[1] in by_figure:
                    print(f"  [vlm] retry {fig[1]} ok", flush=True)
                else:
                    print(f"  [vlm] retry {fig[1]} empty", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"  [vlm] retry {fig[1]} FAIL: {exc}", flush=True)
                continue

    print(f"  [vlm] done transcribed={len(by_figure)}/{len(figures)}", flush=True)
    return [
        by_figure[key]
        for key in sorted(by_figure.keys(), key=_figure_num)
    ]


def transcribe_figures_from_docx(
    docx_path: str | Path,
    llm_config: LLMConfig,
) -> list[dict[str, Any]]:
    blocks = iter_docx_blocks(Path(docx_path))
    return transcribe_figures_from_blocks(blocks, llm_config)
