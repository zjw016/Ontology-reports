"""LLM 抽取字段的溯源：标明来自报告正文摘录或哪张截图。"""

from __future__ import annotations

import re
from typing import Any

SOURCE_KINDS = frozenset({"text", "screenshot", "text_and_screenshot", "unknown"})


def normalize_field_source(raw: Any) -> dict[str, Any]:
    """统一单字段溯源结构。"""
    if not isinstance(raw, dict):
        return {
            "kind": "unknown",
            "section": "",
            "text_quote": "",
            "figure_refs": [],
            "note": str(raw).strip() if raw else "",
            "verified": False,
        }
    kind = str(raw.get("kind") or raw.get("type") or "unknown").strip().lower()
    if kind not in SOURCE_KINDS:
        if raw.get("figure_refs") or raw.get("figures"):
            kind = "screenshot" if not raw.get("text_quote") else "text_and_screenshot"
        elif raw.get("text_quote") or raw.get("quote"):
            kind = "text"
        else:
            kind = "unknown"
    figures = raw.get("figure_refs") or raw.get("figures") or []
    if isinstance(figures, str):
        figures = [figures]
    figure_refs = []
    for f in figures:
        s = str(f).strip()
        if not s:
            continue
        if not s.startswith("图"):
            s = f"图{s}"
        figure_refs.append(s)
    quote = str(raw.get("text_quote") or raw.get("quote") or "").strip()
    note = str(raw.get("note") or raw.get("explanation") or "").strip()
    return {
        "kind": kind,
        "section": str(raw.get("section") or raw.get("location") or "").strip(),
        "text_quote": quote,
        "figure_refs": figure_refs,
        "note": note,
        "verified": False,
    }


def normalize_sources_block(raw: Any, *, intermediate_count: int = 0) -> dict[str, Any]:
    """统一四元 + 答案的溯源块。"""
    if not isinstance(raw, dict):
        raw = {}
    inter_raw = raw.get("intermediates") or raw.get("intermediate") or []
    if not isinstance(inter_raw, list):
        inter_raw = [inter_raw]
    inter_sources: list[dict[str, Any]] = []
    for i, item in enumerate(inter_raw):
        inter_sources.append(normalize_field_source(item))
    while len(inter_sources) < intermediate_count:
        inter_sources.append(normalize_field_source({}))
    if intermediate_count:
        inter_sources = inter_sources[:intermediate_count]
    return {
        "answer": normalize_field_source(raw.get("answer") or {}),
        "purpose": normalize_field_source(raw.get("purpose") or {}),
        "intermediates": inter_sources,
        "analysis": normalize_field_source(raw.get("analysis") or {}),
    }


def _norm_compact(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def verify_field_source(source: dict[str, Any], document_text: str) -> dict[str, Any]:
    """核对 text_quote 是否能在报告正文中找到（宽松空白匹配）。"""
    out = dict(source)
    quote = (out.get("text_quote") or "").strip()
    if not quote or not document_text:
        out["verified"] = False
        return out
    compact_q = _norm_compact(quote)
    compact_doc = _norm_compact(document_text)
    out["verified"] = (
        quote in document_text
        or compact_q in compact_doc
        or (len(compact_q) >= 8 and compact_q[: min(24, len(compact_q))] in compact_doc)
    )
    return out


def verify_sources_block(
    sources: dict[str, Any],
    document_text: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("answer", "purpose", "analysis"):
        if key in sources:
            out[key] = verify_field_source(sources[key], document_text)
    out["intermediates"] = [
        verify_field_source(s, document_text) for s in sources.get("intermediates") or []
    ]
    return out


def format_field_source(source: dict[str, Any] | None) -> str:
    """人类可读的溯源说明（用于 Excel / 明细）。"""
    if not source:
        return "—"
    parts: list[str] = []
    kind = source.get("kind") or "unknown"
    kind_label = {
        "text": "正文",
        "screenshot": "截图",
        "text_and_screenshot": "正文+截图",
        "unknown": "未标明",
    }.get(kind, kind)
    parts.append(f"来源:{kind_label}")
    section = (source.get("section") or "").strip()
    if section:
        parts.append(f"位置:{section}")
    figures = source.get("figure_refs") or []
    if figures:
        parts.append("截图:" + "、".join(figures))
    quote = (source.get("text_quote") or "").strip()
    if quote:
        q = quote if len(quote) <= 120 else quote[:117] + "..."
        parts.append(f"原文:「{q}」")
    note = (source.get("note") or "").strip()
    if note:
        parts.append(note)
    verified = source.get("verified")
    if verified is True:
        parts.append("✓原文已核对")
    elif verified is False and quote:
        parts.append("△原文未在正文中精确匹配")
    return "；".join(parts)


def format_quad_sources(sources: dict[str, Any] | None) -> str:
    """拼接一题全部字段溯源。"""
    if not sources:
        return "—"
    lines: list[str] = []
    for label, key in (
        ("答案", "answer"),
        ("目的", "purpose"),
        ("分析", "analysis"),
    ):
        src = sources.get(key)
        if src and (src.get("note") or src.get("text_quote") or src.get("figure_refs")):
            lines.append(f"{label}：{format_field_source(src)}")
    for i, src in enumerate(sources.get("intermediates") or [], 1):
        if src and (src.get("note") or src.get("text_quote") or src.get("figure_refs")):
            lines.append(f"中间{i}：{format_field_source(src)}")
    return "\n".join(lines) if lines else "—"
