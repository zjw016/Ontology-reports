"""从学生 Word 实验报告抽取结果—过程—证据（图文顺序对齐）。"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
_BLIP_TAG = "{http://schemas.openxmlformats.org/drawingml/2006/main}blip"
_EMBED_ATTR = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
_QUESTION_HDR = re.compile(
    r"^[（(]?\s*([1-8])\s*[）)]\s*(?:Ann|他们|嵌入|附件|图片|约会)",
    re.I,
)
_ANSWER_LINE = re.compile(
    r"^[（(]?\s*([1-8])\s*[）).、:：]\s*(.+)$",
    re.I,
)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.\w+", re.I)
_MD5_RE = re.compile(r"\b([a-fA-F0-9]{32})\b")
_IP_PORT_RE = re.compile(
    r"\b(\d{1,3}(?:\.\d{1,3}){3})(?::(\d{2,5}))?\b",
)
_FILE_EXT = r"(?:eml|pcap|docx|png|jpg|jpeg)"


def extract_filenames_from_text(text: str) -> list[str]:
    """从任意文本抽取真实文件名，避免把整句中文误识别为文件名。"""
    if not text:
        return []
    found: list[str] = []
    ascii_name = rf"[A-Za-z0-9][A-Za-z0-9_.-]{{0,64}}\.{_FILE_EXT}"
    cjk_name = rf"[\u4e00-\u9fff]{{2,20}}\.{_FILE_EXT}"
    digit_name = rf"\d+\.{_FILE_EXT}"
    for pat in (
        rf"保存为\s*({digit_name}|{ascii_name}|{cjk_name})",
        rf"另存[^，。\n]{{0,40}}?({digit_name}|{ascii_name}|{cjk_name})",
        rf"文件名\s*[=:：]?\s*({digit_name}|{ascii_name}|{cjk_name})",
        rf"为\s*({digit_name}|{ascii_name})",
        rf"打开\s*({digit_name}|{ascii_name}|{cjk_name})",
        rf"fakepath\\([^\\]+\\.{_FILE_EXT})",
    ):
        for m in re.finditer(pat, text, re.I):
            found.append(m.group(1))
    for m in re.finditer(rf"\b({digit_name})\b", text, re.I):
        found.append(m.group(1))
    for m in re.finditer(rf"\b({ascii_name})\b", text, re.I):
        found.append(m.group(1))
    for m in re.finditer(rf"({cjk_name})", text):
        found.append(m.group(1))
    reject = re.compile(
        r"保存|另存|wireshark|tcp|stream|smtp|打开|查看|过滤|为\d|流为",
        re.I,
    )
    seen: set[str] = set()
    out: list[str] = []
    for fn in found:
        key = fn.strip().lower()
        if not key or key in seen or reject.search(key):
            continue
        seen.add(key)
        out.append(key)
    return sorted(out)

_PROCESS_PATTERNS: list[tuple[str, str]] = [
    ("smtp_587", r"tcp\.port\s*==\s*587|端口\s*587|587\s*端口"),
    ("wireshark_open", r"Wireshark\s*打开|打开.*\.pcap"),
    ("follow_stream", r"Follow\s*TCP\s*Stream|追踪\s*TCP\s*流|跟踪\s*TCP"),
    ("auth_login", r"AUTH\s*LOGIN|AUTH\s*认证|Base64.*(口令|密码|认证)"),
    ("export_attachment", r"export-objects|导出对象|导出.*附件|Extract\s*Objects"),
    ("rendezvous_mail", r"rendezvous|秘密.*邮件|约会.*邮件"),
    ("docx_attachment", r"secretrendezvous\.docx|\.docx"),
    ("md5_command", r"md5sum|md5\s*\(|计算.*md5|MD5\s*哈希"),
    ("docx_unzip", r"word/media|解压.*docx|unzip.*docx"),
    ("map_screenshot", r"Google\s*Maps|地图|Playa|rendezvous\.docx.*图"),
]


@dataclass
class DocxBlock:
    kind: str  # text | image
    text: str = ""
    image_name: str = ""
    image_bytes: bytes = b""


@dataclass
class QuestionExtraction:
    index: int
    text_answer: str = ""
    answer_candidates: list[str] = field(default_factory=list)
    image_count: int = 0
    image_types: list[str] = field(default_factory=list)
    section_text: str = ""
    entities: dict[str, list[str]] = field(default_factory=dict)
    grounded_event_ids: list[str] = field(default_factory=list)
    process_quad: dict[str, Any] = field(default_factory=dict)
    from_screenshot: bool = False


@dataclass
class StudentReportExtraction:
    source_file: str
    student_id: str = ""
    student_name: str = ""
    blocks_total: int = 0
    image_count: int = 0
    questions: list[QuestionExtraction] = field(default_factory=list)
    process_hits: list[str] = field(default_factory=list)
    global_entities: dict[str, list[str]] = field(default_factory=dict)
    grounded_event_ids: list[str] = field(default_factory=list)
    process_section_text: str = ""
    full_document_text: str = ""
    global_process_quad: dict[str, Any] = field(default_factory=dict)
    semantic_rubric: dict[str, Any] = field(default_factory=dict)
    process_grading_mode: str = ""
    extraction_method: str = "rules"
    errors: list[str] = field(default_factory=list)


def _resolve_embed_to_bytes(
    embed: str,
    rels: dict[str, str],
    media: dict[str, bytes],
) -> tuple[str, bytes]:
    if not embed or embed not in rels:
        return "", b""
    target = rels[embed].lstrip("/")
    if not target.startswith("word/"):
        target = "word/" + target.split("/")[-1]
    basename = target.split("/")[-1]
    for key, data in media.items():
        if key.endswith(basename):
            return key, data
    return "", b""


def _images_from_paragraph(
    para: ET.Element,
    rels: dict[str, str],
    media: dict[str, bytes],
    *,
    img_idx: int,
) -> tuple[list[tuple[str, str, bytes]], int]:
    """从段落中提取全部嵌入图（同一段落可含多张）。"""
    texts = [t.text for t in para.findall(".//w:t", _NS) if t.text]
    line = "".join(texts).strip()
    out: list[tuple[str, str, bytes]] = []
    seen_embeds: set[str] = set()
    for drawing in para.findall(".//w:drawing", _NS):
        for blip in drawing.findall(f".//{_BLIP_TAG}"):
            embed = blip.get(_EMBED_ATTR)
            if embed and embed in seen_embeds:
                continue
            if embed:
                seen_embeds.add(embed)
            img_name, img_bytes = _resolve_embed_to_bytes(embed or "", rels, media)
            if not img_bytes and img_idx < len(media):
                keys = sorted(media.keys())
                img_name = keys[img_idx]
                img_bytes = media[img_name]
            if img_bytes:
                img_idx += 1
                out.append((line, img_name or f"image_{img_idx}", img_bytes))
    return out, img_idx


def iter_docx_blocks(path: Path) -> list[DocxBlock]:
    """按文档顺序读取段落与嵌入图。"""
    blocks: list[DocxBlock] = []
    with zipfile.ZipFile(path) as zf:
        media = {
            name: zf.read(name)
            for name in zf.namelist()
            if name.startswith("word/media/") and not name.endswith("/")
        }
        rels: dict[str, str] = {}
        if "word/_rels/document.xml.rels" in zf.namelist():
            rel_root = ET.fromstring(zf.read("word/_rels/document.xml.rels"))
            for rel in rel_root:
                rid = rel.get("Id") or rel.get("{http://schemas.openxmlformats.org/package/2006/relationships}Id")
                target = rel.get("Target") or rel.get("{http://schemas.openxmlformats.org/package/2006/relationships}Target")
                if rid and target:
                    rels[rid] = target

        root = ET.fromstring(zf.read("word/document.xml"))
        img_idx = 0
        for para in root.findall(".//w:p", _NS):
            images, img_idx = _images_from_paragraph(para, rels, media, img_idx=img_idx)
            if images:
                for line, img_name, img_bytes in images:
                    blocks.append(
                        DocxBlock(
                            kind="image",
                            text=line,
                            image_name=img_name,
                            image_bytes=img_bytes,
                        )
                    )
            else:
                texts = [t.text for t in para.findall(".//w:t", _NS) if t.text]
                line = "".join(texts).strip()
                if line:
                    blocks.append(DocxBlock(kind="text", text=line))
    return blocks


def classify_image(image_bytes: bytes) -> str:
    """启发式截图类型（无需 OCR）。"""
    if not image_bytes:
        return "unknown"
    n = len(image_bytes)
    if n > 150_000:
        return "map_or_large_ui"
    if n < 40_000:
        return "small_ui"
    return "wireshark_or_terminal"


def extract_entities_from_text(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {
        "emails": [],
        "md5": [],
        "ips": [],
        "ports": [],
        "filters": [],
        "filenames": [],
    }
    for m in _EMAIL_RE.finditer(text):
        out["emails"].append(m.group(0).lower())
    for m in _MD5_RE.finditer(text):
        out["md5"].append(m.group(1).lower())
    out["filenames"] = extract_filenames_from_text(text)
    for m in _IP_PORT_RE.finditer(text):
        out["ips"].append(m.group(1))
        if m.group(2):
            out["ports"].append(m.group(2))
    if re.search(r"secretrendezvous\.docx", text, re.I):
        out["filenames"].append("secretrendezvous.docx")
    for pat in (
        r"tcp\.port\s*==\s*\d+",
        r"smtp\.req\.command",
        r"Follow\s*TCP\s*Stream",
        r"AUTH\s*LOGIN",
    ):
        for m in re.finditer(pat, text, re.I):
            out["filters"].append(m.group(0))
    for k in out:
        out[k] = sorted(set(out[k]))
    return out


def _detect_student_meta(blocks: list[DocxBlock]) -> tuple[str, str]:
    sid, name = "", ""
    for b in blocks[:30]:
        if b.kind != "text":
            continue
        m = re.search(r"学号\s*[:：]?\s*(\d{8,12})", b.text)
        if m:
            sid = m.group(1)
        m = re.search(r"姓名\s*[:：]?\s*(\S{2,8})", b.text)
        if m and "实验" not in m.group(1):
            name = m.group(1)
        m = re.search(r"(\d{11})\.docx", b.text)
    return sid, name


def _infer_answer_from_section(q: QuestionExtraction, answer_type: str) -> str:
    text = q.section_text
    candidates = list(q.answer_candidates)

    if answer_type == "email":
        combined = text + " " + " ".join(candidates)
        emails = _EMAIL_RE.findall(combined)
        if q.index == 1:
            for e in emails:
                if "sneaky" in e.lower():
                    return e.lower()
            return emails[0].lower() if emails else ""
        if q.index == 3:
            for e in emails:
                if "mister" in e.lower() or "secret" in e.lower():
                    return e.lower()
            return emails[-1].lower() if len(emails) > 1 else (emails[0].lower() if emails else "")
        return emails[0].lower() if emails else ""

    if answer_type == "password":
        combined = text + " " + " ".join(candidates)
        for line in combined.splitlines():
            if "口令" in line or "密码" in line:
                m = re.search(r"[：:]\s*(\S{4,32})", line)
                if m and "@" not in m.group(1):
                    val = m.group(1)
                    if not (val.startswith("000") and len(val) > 20):
                        return val
        for c in candidates:
            if re.fullmatch(r"[A-Za-z0-9]{6,16}", c.strip()):
                return c.strip()
        return ""

    if answer_type == "md5":
        combined = text + " " + " ".join(candidates)
        md5s = _MD5_RE.findall(combined)
        if not md5s:
            return ""
        md5s = [x.lower() for x in md5s]
        if q.index == 8:
            return md5s[-1]
        if q.index == 6:
            return md5s[0]
        return md5s[0]

    if answer_type == "filename":
        m = re.search(r"secretrendezvous\.docx", text, re.I)
        return m.group(0) if m else ""

    if answer_type == "item_pair":
        items = []
        if re.search(r"passport|护照", text, re.I):
            items.append("fake passport")
        if re.search(r"bathing|泳装|泳衣", text, re.I):
            items.append("bathing suit")
        return "、".join(items) if items else ""

    if answer_type == "location":
        combined = text + " " + " ".join(candidates)
        m = re.search(
            r"(Playa\s+del\s+Carmen|卡门|Carmen|墨西哥|Mexico|布拉格|Prague)",
            combined,
            re.I,
        )
        if m:
            return m.group(0)
        return ""

    if candidates:
        return candidates[0]
    return q.text_answer


def _process_section_started(text: str) -> bool:
    from .process_scoring import _PROCESS_START_RE

    return bool(_PROCESS_START_RE.search((text or "").strip()))


def filter_blocks_for_evidence(blocks: list[DocxBlock]) -> list[DocxBlock]:
    """仅保留「四、实验过程」及之后的图文块，供 LLM 抽取与评分。"""
    out: list[DocxBlock] = []
    in_evidence = False
    for b in blocks:
        if b.kind == "text":
            if not in_evidence:
                if _process_section_started(b.text):
                    in_evidence = True
                else:
                    continue
            from .process_scoring import is_guide_boilerplate_line

            if is_guide_boilerplate_line(b.text):
                continue
        if in_evidence:
            out.append(b)
    return out if out else blocks


def extract_global_numbered_answers(full_text: str, *, evidence_only: bool = True) -> dict[int, str]:
    """扫描编号答案行（常见于过程末尾/实验结果）；默认仅在实验过程之后搜索。"""
    from .process_scoring import extract_evidence_text, is_guide_boilerplate_line

    src = extract_evidence_text(full_text) if evidence_only else full_text
    answers: dict[int, str] = {}
    patterns = [
        re.compile(rf"^{i}\s*[.、．:：]\s*(.+)$", re.I | re.M)
        for i in range(1, 9)
    ]
    for i, pat in enumerate(patterns, start=1):
        for m in pat.finditer(src):
            line = m.group(1).strip()
            if len(line) < 3:
                continue
            if _QUESTION_HDR.search(line) or is_guide_boilerplate_line(line):
                continue
            if re.search(r"是什么[？?]?\s*$", line):
                continue
            answers[i] = line
    # 尖括号邮箱行：1.Ann的邮件地址：<email>
    for i in range(1, 9):
        for m in re.finditer(
            rf"{i}\s*[.、．]\s*[^\n<]{{0,40}}<([^>]+)>",
            src,
            re.I,
        ):
            answers[i] = m.group(1).strip()
        for m in re.finditer(
            rf"{i}\s*[.、．]\s*[^\n：:]{{0,30}}[：:]\s*(\S+)",
            src,
            re.I,
        ):
            val = m.group(1).strip()
            if val and "实验" not in val:
                answers.setdefault(i, val)
    return answers


def segment_questions(
    blocks: list[DocxBlock],
    question_texts: dict[int, str] | None = None,
) -> list[QuestionExtraction]:
    """按题号将图文块分段。"""
    sections: dict[int, list[DocxBlock]] = {i: [] for i in range(1, 9)}
    current = 0
    answer_lines: dict[int, list[str]] = {i: [] for i in range(1, 9)}

    evidence_blocks = filter_blocks_for_evidence(blocks)
    for b in evidence_blocks:
        if b.kind == "text":
            from .process_scoring import is_guide_boilerplate_line

            if is_guide_boilerplate_line(b.text):
                continue
            m = _QUESTION_HDR.search(b.text)
            if m:
                current = int(m.group(1))
            am = _ANSWER_LINE.match(b.text.strip())
            if am and not _QUESTION_HDR.search(b.text):
                idx = int(am.group(1))
                answer_lines[idx].append(am.group(2).strip())
            if re.match(r"^[1-8][.、．]\s*", b.text.strip()):
                lead = b.text.strip()[0]
                if lead.isdigit():
                    idx = int(lead)
                    rest = re.sub(r"^[1-8][.、．]\s*", "", b.text.strip())
                    if rest and idx in answer_lines:
                        answer_lines[idx].append(rest)
        if current and 1 <= current <= 8:
            sections[current].append(b)

    full_text = "\n".join(b.text for b in blocks if b.kind == "text")
    from .process_scoring import extract_evidence_text

    evidence_text = extract_evidence_text(full_text)
    for i in range(1, 9):
        for pat in (
            rf"{i}\s*[.、．]\s*Ann[^\n]{{0,120}}",
            rf"{i}\s*[.、．][^\n]{{5,200}}",
            rf"（{i}）[^\n]{{0,80}}答案[^\n]{{0,120}}",
        ):
            for m in re.finditer(pat, evidence_text, re.I):
                answer_lines[i].append(m.group(0))

    questions: list[QuestionExtraction] = []
    for idx in range(1, 9):
        sec = sections[idx]
        section_text = "\n".join(
            (b.text if b.kind == "text" else f"[图:{b.image_name}]") for b in sec
        )
        q = QuestionExtraction(index=idx, section_text=section_text)
        q.answer_candidates = answer_lines[idx]
        for b in sec:
            if b.kind == "image":
                q.image_count += 1
                q.image_types.append(classify_image(b.image_bytes))
            else:
                if "答案" in b.text or "：" in b.text or ":" in b.text:
                    q.text_answer = q.text_answer or b.text
        q.entities = extract_entities_from_text(section_text)
        questions.append(q)
    return questions


def extract_process_section(full_text: str) -> str:
    from .process_scoring import extract_process_section as _extract

    return _extract(full_text)


def extract_process_hits(full_text: str) -> list[str]:
    hits: list[str] = []
    for key, pat in _PROCESS_PATTERNS:
        if re.search(pat, full_text, re.I):
            hits.append(key)
    return hits


def ground_entities_to_kb(
    entities: dict[str, list[str]],
    kb: Any,
) -> list[str]:
    """将报告实体与流量本体事件对齐。"""
    ids: list[str] = []
    for e in kb.events:
        eid = str(e.get("event_id", ""))
        blob = json.dumps(e, ensure_ascii=False, default=str).lower()
        for email in entities.get("emails", []):
            if email.lower() in blob:
                ids.append(eid)
        for md5 in entities.get("md5", []):
            if md5 in blob:
                ids.append(eid)
        subj = (e.get("fields") or {}).get("subject") or e.get("subject") or ""
        if "rendezvous" in str(subj).lower():
            ids.append(eid)
    return sorted(set(ids))


def attach_question_grounding(result: StudentReportExtraction, kb: Any) -> None:
    """分题实体与 FTO 对齐；global grounded_event_ids 仅为各题并集（不参与评分）。"""
    if kb is None:
        for q in result.questions:
            q.grounded_event_ids = []
        result.grounded_event_ids = []
        return
    all_ids: list[str] = []
    for q in result.questions:
        blob = " ".join(
            [q.section_text, q.text_answer, *q.answer_candidates]
        )
        ents = extract_entities_from_text(blob)
        q.entities = {**q.entities, **{k: sorted(set((q.entities.get(k) or []) + (ents.get(k) or []))) for k in ents}}
        q.grounded_event_ids = ground_entities_to_kb(ents, kb)
        all_ids.extend(q.grounded_event_ids)
    result.grounded_event_ids = sorted(set(all_ids))


def _normalize_backfill_answer(raw: str, answer_type: str, full_text: str) -> str:
    from .grading import _norm_email, _norm_md5

    s = raw.strip()
    if not s:
        return ""
    if answer_type == "email":
        return _norm_email(s)
    if answer_type == "md5":
        return _norm_md5(s) or s
    if answer_type == "filename":
        m = re.search(r"[\w.-]+\.(?:docx|doc|pdf|zip|eml|pcap)\b", s, re.I)
        return m.group(0) if m else s
    if answer_type == "password":
        m = re.search(r"(?:口令|密码|password)[：:\s]*(\S+)", s, re.I)
        if m:
            return m.group(1).strip()
        return s
    if answer_type == "location":
        m = re.search(
            r"(Playa\s+del\s+Carmen|卡门|墨西哥|Mexico)",
            s + " " + full_text,
            re.I,
        )
        return m.group(0) if m else s
    return s


def backfill_missing_answers(
    result: StudentReportExtraction,
    blocks: list[DocxBlock],
    *,
    question_types: dict[int, str],
) -> None:
    """LLM 未填答案时，用实验过程及之后正文补全（不用实验目的/任务模板）。"""
    from .process_scoring import extract_evidence_text

    full_text = result.full_document_text or "\n".join(b.text for b in blocks if b.kind == "text")
    evidence_text = extract_evidence_text(full_text)
    global_answers = extract_global_numbered_answers(full_text, evidence_only=True)
    ge = extract_entities_from_text(evidence_text)
    if not result.global_entities.get("emails"):
        result.global_entities = {**result.global_entities, **ge}
    else:
        merged = dict(result.global_entities)
        for k, vals in ge.items():
            merged[k] = sorted(set((merged.get(k) or []) + (vals or [])))
        result.global_entities = merged
    ge = result.global_entities

    qmap = {q.index: q for q in result.questions}
    indices = sorted(set(qmap) | set(question_types))
    if not indices:
        from .question_spec_utils import question_indices

        indices = question_indices(None)

    md5_questions = sorted(idx for idx in indices if question_types.get(idx) == "md5")
    email_questions = sorted(idx for idx in indices if question_types.get(idx) == "email")

    for idx in indices:
        q = qmap.get(idx)
        if q is None:
            continue
        if q.text_answer.strip():
            continue
        atype = question_types.get(idx, "")
        if idx in global_answers:
            ans = global_answers[idx]
            if atype == "password" and "@" in ans and len(ans) > 30:
                pass  # 跳过 Message-ID 误填
            else:
                q.text_answer = _normalize_backfill_answer(ans, atype, evidence_text)
                if q.text_answer:
                    continue
        seg = segment_questions(filter_blocks_for_evidence(blocks))
        seg_q = next((x for x in seg if x.index == idx), None)
        if seg_q and atype:
            inferred = _infer_answer_from_section(seg_q, atype)
            if inferred:
                q.text_answer = inferred
                continue
        if atype == "md5":
            md5s = ge.get("md5", [])
            if md5s:
                slot = md5_questions.index(idx) if idx in md5_questions else 0
                q.text_answer = md5s[min(slot, len(md5s) - 1)]
        elif atype == "email":
            emails = ge.get("emails", [])
            if emails:
                slot = email_questions.index(idx) if idx in email_questions else 0
                q.text_answer = emails[min(slot, len(emails) - 1)]
        elif atype == "filename" and ge.get("filenames"):
            q.text_answer = ge["filenames"][0]
        elif atype == "password":
            m = re.search(r"(?:口令|密码|password)[：:\s]*(\S+)", evidence_text, re.I)
            if m:
                q.text_answer = m.group(1).strip()
        elif atype == "location":
            m = re.search(
                r"(Playa\s+del\s+Carmen|卡门|墨西哥|Mexico|mexico)",
                evidence_text,
                re.I,
            )
            if m:
                q.text_answer = m.group(0)


def _fill_report_with_rules(
    result: StudentReportExtraction,
    blocks: list[DocxBlock],
    *,
    question_types: dict[int, str],
    vision_config: Any = None,
) -> None:
    from .process_scoring import extract_evidence_text

    full_text = "\n".join(b.text for b in blocks if b.kind == "text")
    evidence_text = extract_evidence_text(full_text)
    result.process_hits = extract_process_hits(evidence_text)
    result.global_entities = extract_entities_from_text(evidence_text)
    questions = segment_questions(filter_blocks_for_evidence(blocks))
    qtypes = question_types
    global_answers = extract_global_numbered_answers(full_text, evidence_only=True)

    for q in questions:
        if q.index in global_answers:
            q.answer_candidates.insert(0, global_answers[q.index])
        atype = qtypes.get(q.index, "")
        inferred = _infer_answer_from_section(q, atype) if atype else ""
        if inferred:
            q.text_answer = inferred
        elif q.index in global_answers and not q.text_answer:
            q.text_answer = global_answers[q.index]

        if atype == "location" and vision_config and getattr(vision_config, "enabled", False):
            for b in blocks:
                if b.kind != "image" or classify_image(b.image_bytes) != "map_or_large_ui":
                    continue
                try:
                    from ..agent.vision import extract_location_from_image

                    loc = extract_location_from_image(
                        vision_config,
                        b.image_bytes,
                        mime_type="image/png",
                    )
                    if loc:
                        q.text_answer = loc
                        break
                except Exception:
                    pass

    ge = result.global_entities
    for q in questions:
        atype = qtypes.get(q.index, "")
        if not q.text_answer and atype == "md5":
            md5s = ge.get("md5", [])
            md5_qs = sorted(i for i in qtypes if qtypes.get(i) == "md5")
            if md5s and md5_qs:
                slot = md5_qs.index(q.index) if q.index in md5_qs else 0
                q.text_answer = md5s[min(slot, len(md5s) - 1)]
        if not q.text_answer and atype == "email":
            emails = ge.get("emails", [])
            email_qs = sorted(i for i in qtypes if qtypes.get(i) == "email")
            if emails and email_qs:
                slot = email_qs.index(q.index) if q.index in email_qs else 0
                q.text_answer = emails[min(slot, len(emails) - 1)]
        if not q.text_answer and atype == "filename" and ge.get("filenames"):
            q.text_answer = ge["filenames"][0]

    result.questions = questions
    result.extraction_method = "rules"


def parse_student_report(
    docx_path: str | Path,
    *,
    question_types: dict[int, str] | None = None,
    question_specs: dict[int, dict[str, str]] | None = None,
    kb: Any = None,
    llm_config: Any = None,
    use_llm: bool = True,
    use_rules: bool = False,
    vision_config: Any = None,
    scoring_standard_path: str | Path | None = None,
) -> StudentReportExtraction:
    path = Path(docx_path)
    if path.name.startswith("~$"):
        raise ValueError(f"跳过临时文件: {path.name}")

    result = StudentReportExtraction(source_file=str(path.resolve()))
    try:
        blocks = iter_docx_blocks(path)
    except Exception as exc:
        result.errors.append(str(exc))
        return result

    result.blocks_total = len(blocks)
    result.image_count = sum(1 for b in blocks if b.kind == "image")
    sid, name = _detect_student_meta(blocks)
    result.student_id = sid
    result.student_name = name
    result.full_document_text = "\n".join(b.text for b in blocks if b.kind == "text")
    result.process_section_text = extract_process_section(result.full_document_text)

    qtypes = question_types or {}
    specs = question_specs or {i: {"text": f"Q{i}", "answer_type": qtypes.get(i, "")} for i in range(1, 9)}

    prefer_llm = (
        use_llm
        and not use_rules
        and llm_config is not None
        and getattr(llm_config, "enabled", False)
    )

    if prefer_llm:
        try:
            from .report_llm import run_llm_extraction

            run_llm_extraction(
                result,
                blocks,
                llm_config=llm_config,
                question_specs=specs,
                question_types=qtypes,
                kb=kb,
            )
            if scoring_standard_path and Path(scoring_standard_path).is_file():
                try:
                    from .semantic_rubric import run_semantic_rubric_pipeline

                    bundle = run_semantic_rubric_pipeline(
                        blocks,
                        {
                            "student_id": result.student_id,
                            "student_name": result.student_name,
                            "questions": [
                                {
                                    "index": q.index,
                                    "text_answer": q.text_answer,
                                }
                                for q in result.questions
                            ],
                        },
                        scoring_standard_path=scoring_standard_path,
                        llm_config=llm_config,
                    )
                    result.semantic_rubric = bundle["semantic_rubric"]
                    result.process_grading_mode = "semantic_rubric"
                except Exception as exc:
                    result.errors.append(f"semantic_rubric:{exc}")
            if kb is not None:
                attach_question_grounding(result, kb)
            return result
        except Exception as exc:
            result.errors.append(f"llm_fallback:{exc}")

    _fill_report_with_rules(result, blocks, question_types=qtypes, vision_config=vision_config)
    if kb is not None:
        attach_question_grounding(result, kb)
    return result


def extraction_to_dict(ext: StudentReportExtraction) -> dict[str, Any]:
    from .process_scoring import score_forensic_process

    base = {
        "source_file": ext.source_file,
        "student_id": ext.student_id,
        "student_name": ext.student_name,
        "blocks_total": ext.blocks_total,
        "image_count": ext.image_count,
        "process_section_text": ext.process_section_text,
        "full_document_text": ext.full_document_text[:2000] if ext.full_document_text else "",
        "process_hits": ext.process_hits,
        "global_entities": ext.global_entities,
        "grounded_event_ids": ext.grounded_event_ids,
        "extraction_method": ext.extraction_method,
        "process_grading_mode": ext.process_grading_mode
        or ("semantic_rubric" if ext.semantic_rubric else ("llm_quad" if ext.extraction_method == "llm" else "narrative_regex")),
        "global_process_quad": ext.global_process_quad,
        "semantic_rubric": ext.semantic_rubric,
        "errors": ext.errors,
        "questions": [
            {
                "index": q.index,
                "text_answer": q.text_answer,
                "answer_candidates": q.answer_candidates,
                "image_count": q.image_count,
                "image_types": q.image_types,
                "entities": q.entities,
                "grounded_event_ids": q.grounded_event_ids,
                "section_preview": q.section_text[:500],
                "process_quad": q.process_quad,
                "from_screenshot": q.from_screenshot
                or any(
                    "截图" in c or "screenshot" in c.lower()
                    for c in q.answer_candidates
                ),
                "extraction_sources": (q.process_quad or {}).get("sources") or {},
            }
            for q in ext.questions
        ],
    }
    proc = score_forensic_process(base)
    base["process_score"] = proc["score"]
    base["process_grading"] = proc

    try:
        from .process_graph import build_process_graph_from_extraction

        base["process_graph"] = build_process_graph_from_extraction(base)
    except Exception as exc:
        base["process_graph_error"] = str(exc)

    return base
