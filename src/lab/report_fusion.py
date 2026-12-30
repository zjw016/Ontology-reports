"""实验报告正文 + 截图详细转写 → 融合文本（暂不使用语义过程图）。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..agent.config import LLMConfig
from .image_transcript import format_transcript_detail, transcribe_figures_from_blocks
from .parse_report import (
    DocxBlock,
    _detect_student_meta,
    extract_process_section,
    filter_blocks_for_evidence,
    iter_docx_blocks,
    parse_student_report,
)

_FUSION_SCHEMA = "fused-report/v1"
_FIGURE_BLOCK_RE = re.compile(r"^\[图\d+")


def strip_figure_transcripts_from_text(fused_text: str) -> str:
    """去掉融合文本中的 [图N …] 截图转写块，仅保留 docx 正文段落。"""
    lines = (fused_text or "").splitlines()
    out: list[str] = []
    skip_transcript = False
    for line in lines:
        stripped = line.strip()
        if _FIGURE_BLOCK_RE.match(stripped):
            skip_transcript = True
            continue
        if skip_transcript:
            if line.startswith("  ") or line.startswith("\t"):
                continue
            skip_transcript = False
        out.append(line)
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def resolve_docx_path(fused: dict[str, Any]) -> Path | None:
    """定位融合报告对应的源 docx（用于直接解析消融）。"""
    source = str(fused.get("source_file") or "").strip()
    name = str(fused.get("student_name") or "").strip()
    sid = str(fused.get("student_id") or "").strip()
    repo = Path(__file__).resolve().parents[2]

    def _existing_docx(path: Path) -> Path | None:
        if path.suffix.lower() == ".docx" and path.is_file() and not path.name.startswith("~$"):
            return path
        return None

    candidates: list[Path] = []
    if source:
        src = Path(source)
        candidates.append(src)
        if not src.is_absolute():
            candidates.append(Path.cwd() / src)
            candidates.append(repo / src)
    source_name = Path(source).name if source else ""
    for folder in (
        repo / "data" / "release" / "ann-smtp" / "reports-docx",
        repo / "data" / "release" / "http-lab" / "reports-docx",
    ):
        if source_name.lower().endswith(".docx"):
            candidates.append(folder / source_name)
        if sid:
            candidates.append(folder / f"{sid}.docx")
    seen: set[str] = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        hit = _existing_docx(path)
        if hit is not None:
            return hit

    for root in (
        Path(r"D:\lab-grading-tool\web\backend\media\uploads\reports\ana案件"),
        Path(r"D:\lab-grading-tool-new\web\backend\media\uploads\reports\ana案件"),
    ):
        if not root.is_dir():
            continue
        for p in sorted(root.glob("*.docx")):
            if p.name.startswith("~$"):
                continue
            stem = p.stem
            if name and name in stem:
                return p
            if sid and sid in stem:
                return p
    return None


def docx_only_text_from_fused(fused: dict[str, Any]) -> str:
    """消融：仅 docx 段落文字，不含截图转写或多模态输入。"""
    path = resolve_docx_path(fused)
    if path:
        ext = parse_student_report(path, use_llm=False)
        if ext.full_document_text:
            return ext.full_document_text
    fused_text = str(fused.get("fused_document_text") or fused.get("full_document_text") or "")
    return strip_figure_transcripts_from_text(fused_text)


def build_docx_direct_input(
    docx_path: str | Path,
) -> tuple[str, list[tuple[int, DocxBlock]]]:
    """直接解析 docx：正文含 [图N] 占位，截图作为多模态输入（同 B1 批阅）。"""
    from .report_llm import _blocks_to_document_text, _select_images_for_llm

    blocks = filter_blocks_for_evidence(iter_docx_blocks(Path(docx_path)))
    doc_text, images = _blocks_to_document_text(blocks)
    return doc_text, _select_images_for_llm(images)


def docx_direct_input_from_fused(fused: dict[str, Any]) -> tuple[str, list[tuple[int, DocxBlock]], Path]:
    """消融：自源 docx 构建正文 + 嵌入图片列表。"""
    path = resolve_docx_path(fused)
    if not path:
        raise FileNotFoundError(
            f"找不到 {fused.get('student_name') or '学生'} 的源 docx，无法做直接解析消融"
        )
    doc_text, images = build_docx_direct_input(path)
    return doc_text, images, path


def _global_figure_labels(blocks: list[DocxBlock]) -> dict[int, str]:
    """id(block) → 图N，编号与 transcribe_figures_from_blocks 一致。"""
    labels: dict[int, str] = {}
    idx = 0
    for b in filter_blocks_for_evidence(blocks):
        if b.kind == "image" and b.image_bytes:
            idx += 1
            labels[id(b)] = f"图{idx}"
    return labels


def build_fused_document_text(
    blocks: list[DocxBlock],
    transcripts: list[dict[str, Any]],
    *,
    figure_labels: dict[int, str] | None = None,
) -> str:
    """按文档顺序融合正文与截图转写。"""
    tr_by_figure = {t["figure"]: t for t in transcripts if t.get("figure")}
    labels = figure_labels if figure_labels is not None else _global_figure_labels(blocks)
    parts: list[str] = []

    for b in blocks:
        if b.kind == "text":
            text = (b.text or "").strip()
            if text:
                parts.append(text)
        elif b.kind == "image" and b.image_bytes:
            label = labels.get(id(b), "")
            tr = tr_by_figure.get(label) or {}
            if tr:
                parts.append(format_transcript_detail(tr))
            else:
                cap = (b.text or "").strip()
                parts.append(f"[{label or '截图'}] {cap or '（未转写）'}")

    return "\n\n".join(parts)


def _blocks_for_question(blocks: list[DocxBlock], question_index: int) -> list[DocxBlock]:
    """提取属于某题的证据块（正文 + 截图）。"""
    from .parse_report import _QUESTION_HDR
    from .process_scoring import is_guide_boilerplate_line

    current = 0
    out: list[DocxBlock] = []
    for b in filter_blocks_for_evidence(blocks):
        if b.kind == "text":
            if is_guide_boilerplate_line(b.text):
                continue
            m = _QUESTION_HDR.search(b.text)
            if m:
                current = int(m.group(1))
        if current == question_index:
            out.append(b)
    return out


def build_question_fused_sections(
    blocks: list[DocxBlock],
    transcripts: list[dict[str, Any]],
) -> dict[int, str]:
    """按题号分段，每题融合正文 + 所属截图转写。"""
    labels = _global_figure_labels(blocks)
    out: dict[int, str] = {}
    for idx in range(1, 9):
        sec_blocks = _blocks_for_question(blocks, idx)
        if not sec_blocks:
            continue
        fused = build_fused_document_text(sec_blocks, transcripts, figure_labels=labels)
        if fused.strip():
            out[idx] = fused
    return out


def get_question_report_excerpt(
    fused: dict[str, Any],
    question_index: int,
    *,
    fallback_full_text: str = "",
) -> str:
    """获取单题相关报告摘录（优先 question_sections）。"""
    sections = fused.get("question_sections") or {}
    if sections.get(question_index):
        return str(sections[question_index])
    if sections.get(str(question_index)):
        return str(sections[str(question_index)])
    return fallback_full_text


def build_fused_report_from_docx(
    docx_path: str | Path,
    llm_config: LLMConfig,
    *,
    question_types: dict[int, str] | None = None,
) -> dict[str, Any]:
    """从 Word 报告生成融合文本包（正文 + 详细截图转写）。"""
    path = Path(docx_path)
    if path.name.startswith("~$"):
        raise ValueError(f"跳过临时文件: {path.name}")

    blocks = iter_docx_blocks(path)
    sid, name = _detect_student_meta(blocks)
    transcripts = transcribe_figures_from_blocks(blocks, llm_config)
    figure_labels = _global_figure_labels(blocks)
    evidence = filter_blocks_for_evidence(blocks)
    fused_text = build_fused_document_text(
        evidence, transcripts, figure_labels=figure_labels
    )
    question_sections = build_question_fused_sections(blocks, transcripts)

    # 规则抽取学生答案与元数据（复用 parse_student_report）
    rule_ext = parse_student_report(
        path,
        question_types=question_types,
        use_llm=False,
        use_rules=True,
    )
    # 用融合文本覆盖全文，便于评估过程完整度
    questions = [
        {
            "index": q.index,
            "text_answer": q.text_answer,
            "answer_candidates": q.answer_candidates,
        }
        for q in rule_ext.questions
    ]

    return {
        "schema": _FUSION_SCHEMA,
        "student_id": sid or rule_ext.student_id,
        "student_name": name or rule_ext.student_name,
        "source_file": str(path.resolve()),
        "blocks_total": len(blocks),
        "image_count": sum(
            1 for b in filter_blocks_for_evidence(blocks) if b.kind == "image"
        ),
        "figures_transcribed": len(transcripts),
        "figure_transcripts": transcripts,
        "question_sections": question_sections,
        "fused_document_text": fused_text,
        "full_document_text": fused_text,
        "process_section_text": extract_process_section(fused_text) or fused_text,
        "body_text_only": "\n".join(b.text for b in blocks if b.kind == "text" and b.text.strip()),
        "questions": questions,
        "extraction_method": "fused_body_plus_transcripts",
        "_evaluation_source": "fused_report",
    }


def fused_report_to_extraction(fused: dict[str, Any]) -> dict[str, Any]:
    """转为 evaluate_extraction 兼容结构。"""
    text = str(
        fused.get("fused_document_text")
        or fused.get("full_document_text")
        or ""
    )
    return {
        "student_id": fused.get("student_id", ""),
        "student_name": fused.get("student_name", ""),
        "source_file": fused.get("source_file", ""),
        "full_document_text": text,
        "process_section_text": fused.get("process_section_text") or text,
        "questions": fused.get("questions") or [],
        "figure_transcripts": fused.get("figure_transcripts") or [],
        "_evaluation_source": "fused_report",
    }


def save_fused_report(fused: dict[str, Any], base: Path) -> dict[str, Path]:
    """写入 *-fused-report.json 与 *-transcripts.json。"""
    base.parent.mkdir(parents=True, exist_ok=True)
    out_json = base.with_name(f"{base.name}-fused-report.json")
    tr_json = base.with_name(f"{base.name}-transcripts.json")
    out_json.write_text(json.dumps(fused, ensure_ascii=False, indent=2), encoding="utf-8")
    tr_json.write_text(
        json.dumps(
            {
                "source_file": fused.get("source_file"),
                "figure_transcripts": fused.get("figure_transcripts"),
                "fused_text_length": len(fused.get("fused_document_text") or ""),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"json": out_json, "transcripts": tr_json}


def _name_from_docx_stem(path: Path) -> tuple[str, str]:
    stem = path.stem
    m = re.match(r"^(.+?)\s+(\d{8,12})$", stem)
    if m:
        return m.group(1).strip(), m.group(2)
    return stem, ""


def output_base_for_docx(out_dir: Path, path: Path, fused: dict[str, Any] | None = None) -> Path:
    name = str((fused or {}).get("student_name") or "").strip()
    if not name:
        name, _ = _name_from_docx_stem(path)
    prefix = name or path.stem[:80]
    return out_dir / prefix
