#!/usr/bin/env python
"""Span 对齐共用：调用 LLM 并解析为 JSON 对象。

兼容：markdown 围栏、thinking、智能引号、尾逗号、截断、
reason 内未转义英文双引号；失败则本地 salvage，再 LLM 修复一次。
"""
from __future__ import annotations

import json
import re
from typing import Any

from ..agent.llm_json import (
    _close_json_suffix,
    _extract_balanced_object,
    _fix_json_noise,
    _fix_trailing_commas,
    chat_extra_body,
    extract_thinking_body,
    message_text,
    parse_llm_json,
)
from ..agent.vision import _strip_model_thinking
from .forensics_context import chat_completions_create

_REPAIR_USER = """你上次输出不是合法 JSON（常见原因：reason 里用了英文双引号 " 或换行）。
请把同一判定结果重新输出为**唯一一个**合法 JSON 对象。
硬性要求：
1. 不要 markdown 代码块，不要解释文字
2. reason 必须单行；字符串内禁止英文双引号 "，改用「」或 '
3. 保持原输出的字段结构（judgments 数组，或旧版 spans / uncovered 数组）
"""

_SPAN_NUM_KEYS = (
    "matched_step",
    "start_hop",
    "end_hop",
    "use_score",
    "op_score",
    "prod_score",
)


def _extract_span_blob(text: str) -> str:
    """优先抽出含 spans 的 JSON 对象。"""
    s = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.I)
    s = re.sub(r"\s*```\s*$", "", s)
    for pat in (r'\{\s*"spans"\s*:', r'\{\s*"uncovered"\s*:', r'\{\s*"judgments"\s*:'):
        m = re.search(pat, s)
        if not m:
            continue
        bal = _extract_balanced_object(s[m.start() :])
        if bal:
            return bal
    start = s.find("{")
    if start >= 0:
        bal = _extract_balanced_object(s[start:])
        if bal:
            return bal
        return _close_json_suffix(s[start:].rstrip())
    return s


def _escape_inner_quotes_in_field(blob: str, key: str) -> str:
    """将 "key": "....." 中字符串内部未转义的 " 换成 '（保留字段定界引号）。"""
    pat = re.compile(rf'("{re.escape(key)}"\s*:\s*")')
    out: list[str] = []
    pos = 0
    for m in pat.finditer(blob):
        out.append(blob[pos : m.end()])
        i = m.end()
        chars: list[str] = []
        while i < len(blob):
            ch = blob[i]
            if ch == "\\" and i + 1 < len(blob):
                chars.append(ch)
                chars.append(blob[i + 1])
                i += 2
                continue
            if ch == '"':
                rest = blob[i + 1 :].lstrip()
                # 真正结束：后接 , } ] 或下一个 "field":
                if (
                    not rest
                    or rest[0] in ",}]"
                    or re.match(r'"[a-zA-Z_][a-zA-Z0-9_]*"\s*:', rest)
                ):
                    break
                chars.append("'")
                i += 1
                continue
            if ch in "\r\n":
                chars.append(" ")
                i += 1
                continue
            chars.append(ch)
            i += 1
        out.append("".join(chars))
        out.append('"')
        pos = i + 1 if i < len(blob) and blob[i] == '"' else i
    out.append(blob[pos:])
    return "".join(out)


def _fix_span_json_noise(blob: str) -> str:
    s = _fix_json_noise(blob)
    s = _fix_trailing_commas(s)
    for key in ("reason", "matched_action", "how", "student_steps"):
        s = _escape_inner_quotes_in_field(s, key)
    return s


def _normalize_span_root(data: dict[str, Any]) -> dict[str, Any]:
    spans = data.get("spans")
    if not isinstance(spans, list):
        spans = []
    uncovered = data.get("uncovered")
    if not isinstance(uncovered, list):
        uncovered = []
    return {"spans": spans, "uncovered": uncovered, **{
        k: v for k, v in data.items() if k not in {"spans", "uncovered"}
    }}


def _parse_num(raw: Any) -> float | int | None:
    try:
        if isinstance(raw, bool):
            return None
        x = float(raw)
        if x == int(x) and abs(x) < 1e9:
            return int(x)
        return x
    except (TypeError, ValueError):
        s = str(raw or "").strip().lower()
        if s in {"1", "1.0", "true", "yes"}:
            return 1
        if s in {"0.5", "0.50", "half"}:
            return 0.5
        if s in {"0", "0.0", "false", "no"}:
            return 0
        return None


def _salvage_one_object(chunk: str) -> dict[str, Any] | None:
    """从单个疑似 {...} 片段捞出 span / uncovered 字段。"""
    chunk = _fix_span_json_noise(chunk)
    chunk = _close_json_suffix(chunk)
    try:
        obj = json.loads(chunk)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    out: dict[str, Any] = {}
    for key in _SPAN_NUM_KEYS:
        m = re.search(rf'"{re.escape(key)}"\s*:\s*([-\d.]+|true|false)', chunk, re.I)
        if m:
            val = _parse_num(m.group(1))
            if val is not None:
                out[key] = val
    # matched_steps 数组
    ms = re.search(r'"matched_steps"\s*:\s*\[([^\]]*)\]', chunk)
    if ms:
        nums = []
        for part in re.findall(r"[-\d.]+", ms.group(1)):
            v = _parse_num(part)
            if v is not None:
                nums.append(int(v))
        if nums:
            out["matched_steps"] = nums
    # reason / edge_id
    for key in ("reason", "edge_id"):
        # 容忍内部引号：取到下一 JSON 键或结束
        m = re.search(
            rf'"{re.escape(key)}"\s*:\s*"(.*?)"\s*(?:,|\}})',
            chunk,
            re.DOTALL,
        )
        if m:
            out[key] = re.sub(r"\s+", " ", m.group(1)).replace('\\"', "'").strip()
            continue
        m2 = re.search(rf'"{re.escape(key)}"\s*:\s*"(.*)$', chunk, re.DOTALL)
        if m2:
            raw = m2.group(1)
            raw = re.split(r'"\s*(?:,|\})', raw)[0]
            out[key] = re.sub(r"\s+", " ", raw).replace('"', "'").strip()
    if out:
        return out
    return None


def _salvage_object_list(blob: str, key: str) -> list[dict[str, Any]]:
    m = re.search(rf'"{re.escape(key)}"\s*:\s*\[', blob)
    if not m:
        return []
    i = m.end()
    depth = 0
    start: int | None = None
    chunks: list[str] = []
    in_str = False
    esc = False
    while i < len(blob):
        ch = blob[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                chunks.append(blob[start : i + 1])
                start = None
        elif ch == "]" and depth == 0:
            break
        i += 1
    out: list[dict[str, Any]] = []
    for c in chunks:
        obj = _salvage_one_object(c)
        if obj:
            out.append(obj)
    return out


def _salvage_span_root(raw: str) -> dict[str, Any] | None:
    texts: list[str] = []
    stripped = _strip_model_thinking(raw)
    if stripped.strip():
        texts.append(stripped)
    body = extract_thinking_body(raw)
    if body and body not in texts:
        texts.append(body)
    if raw.strip() and raw not in texts:
        texts.append(raw)

    for text in texts:
        blob = _extract_span_blob(text)
        if not blob.strip():
            continue
        spans = _salvage_object_list(blob, "spans")
        uncovered = _salvage_object_list(blob, "uncovered")
        if spans or uncovered or '"spans"' in blob:
            return {"spans": spans, "uncovered": uncovered}
    return None


def parse_span_align_json(raw: str) -> dict[str, Any]:
    """解析 span 对齐 JSON；多层本地修复 + salvage，尽量不抛错。"""
    texts: list[str] = []
    stripped = _strip_model_thinking(raw or "")
    if stripped.strip():
        texts.append(stripped)
    body = extract_thinking_body(raw or "")
    if body and body not in texts:
        texts.append(body)
    if (raw or "").strip() and (raw or "") not in texts:
        texts.append(raw or "")

    last_err: Exception | None = None
    for text in texts:
        blob = _extract_span_blob(text)
        if not blob.strip():
            continue
        candidates = [
            blob,
            _fix_json_noise(blob),
            _fix_span_json_noise(blob),
            _close_json_suffix(_fix_span_json_noise(blob)),
            _fix_trailing_commas(_close_json_suffix(_fix_span_json_noise(blob))),
        ]
        seen: set[str] = set()
        for attempt in candidates:
            if not attempt.strip() or attempt in seen:
                continue
            seen.add(attempt)
            try:
                data = json.loads(attempt)
                if isinstance(data, dict):
                    return _normalize_span_root(data)
            except json.JSONDecodeError as exc:
                last_err = exc
        # 通用 parse_llm_json（不含 span salvage）
        try:
            data = parse_llm_json(text, salvage=False)
            if isinstance(data, dict):
                return _normalize_span_root(data)
        except Exception as exc:  # noqa: BLE001
            last_err = exc

        salvaged = _salvage_span_root(text)
        if salvaged is not None:
            return _normalize_span_root(salvaged)

    if last_err:
        raise ValueError(f"span JSON 解析失败：{last_err}") from last_err
    raise ValueError("span JSON 解析失败：空内容")


def chat_json_object(
    client: Any,
    *,
    llm_config: Any,
    system: str,
    user: str,
    temperature: float = 0.0,
    label: str = "span对齐",
) -> dict[str, Any]:
    """调用 LLM，解析为 dict；本地修复 → LLM 修复 → salvage；尽量返回可用 spans。"""

    def _once(messages: list[dict[str, str]]) -> tuple[str, dict[str, Any] | None, Exception | None]:
        kwargs: dict[str, Any] = {
            "model": llm_config.model,
            "messages": messages,
            "temperature": temperature,
        }
        extra = chat_extra_body(llm_config)
        if extra:
            kwargs["extra_body"] = extra
        resp = chat_completions_create(client, **kwargs)
        raw = message_text(resp).strip()
        if not raw:
            return "", None, ValueError(f"{label}：LLM 返回空内容")
        try:
            data = parse_span_align_json(raw)
            return raw, data, None
        except Exception as exc:  # noqa: BLE001
            return raw, None, exc

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    raw, data, err = _once(messages)
    if data is not None:
        return data

    repair = (
        f"{_REPAIR_USER}\n"
        f"解析错误：{err}\n"
        f"上次输出前 800 字：\n{(raw or '')[:800]}\n"
    )
    messages2 = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": raw or ""},
        {"role": "user", "content": repair},
    ]
    raw2, data2, err2 = _once(messages2)
    if data2 is not None:
        return data2

    # 最后兜底：对两次原文再 salvage；仍无则空 spans（不中断整卷评分）
    for candidate in (raw2, raw):
        if not candidate:
            continue
        try:
            return parse_span_align_json(candidate)
        except Exception:  # noqa: BLE001
            salvaged = _salvage_span_root(candidate)
            if salvaged is not None:
                return _normalize_span_root(salvaged)

    return {
        "spans": [],
        "uncovered": [],
        "_parse_error": str(err2 or err or "unknown"),
        "_parse_raw_preview": (raw2 or raw or "")[:300],
    }
