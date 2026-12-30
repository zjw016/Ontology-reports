"""LLM 结构化 JSON 输出：关闭 thinking、解析与容错修复。"""

from __future__ import annotations

import json
import re
from typing import Any

from .config import LLMConfig
from .vision import _strip_model_thinking

_THINKING_BODY = re.compile(
    r"<\s*(?:redacted_)?think(?:ing)?\s*>(.*?)</\s*(?:redacted_)?think(?:ing)?\s*>",
    re.DOTALL | re.IGNORECASE,
)


import os


def thinking_requested() -> bool:
    """Whether to ask the gateway for reasoning output (LAB_LLM_THINKING=1/on/true)."""
    return os.environ.get("LAB_LLM_THINKING", "").strip().lower() in {"1", "on", "true", "yes", "enabled"}


def minimax_disable_thinking_extra() -> dict[str, Any]:
    # MiniMax accepts "adaptive" (let the model decide) or "disabled"; "enabled" is rejected.
    if thinking_requested():
        return {"thinking": {"type": "adaptive"}}
    return {"thinking": {"type": "disabled"}}


def dashscope_disable_thinking_extra() -> dict[str, Any]:
    """百炼 OpenAI 兼容：关闭 Qwen／Kimi 等模型的 thinking，保证结构化 JSON。"""
    return {"enable_thinking": False}


def is_minimax_model(model: str) -> bool:
    m = (model or "").lower()
    return "minimax" in m or m.endswith("-m3") or m == "m3"


def minimax_requires_adaptive_thinking(model: str) -> bool:
    """MiniMax-M3.1-Flash and MiniMax-M4 reject thinking.type=disabled."""
    m = (model or "").lower().replace("_", "-")
    return "m3.1-flash" in m or "minimax-m4" in m


def is_glm_model(model: str) -> bool:
    m = (model or "").lower().replace("_", "-")
    return "glm" in m or "zhipu" in m or "z-ai" in m


def is_mimo_model(model: str) -> bool:
    m = (model or "").lower().replace("_", "-")
    return "mimo" in m or "xiaomi" in m


def is_kimi_k3_model(model: str) -> bool:
    m = (model or "").lower().replace("_", "-")
    return "kimi-k3" in m or m.endswith("/kimi-k3")


def is_dashscope_thinking_model(model: str, base_url: str = "") -> bool:
    m = (model or "").lower()
    base = (base_url or "").lower()
    if "dashscope" in base or "compatible-mode" in base or "maas.aliyuncs" in base:
        return True
    return any(x in m for x in ("qwen", "kimi", "moonshot"))


def is_qianfan_thinking_model(model: str, base_url: str = "") -> bool:
    """千帆 ERNIE 等：可用 enable_thinking=false 关闭深度思考。"""
    m = (model or "").lower().replace("_", "-")
    base = (base_url or "").lower()
    if "qianfan" in base or "baidubce.com" in base:
        return True
    return "ernie" in m


def is_deepseek_model(model: str) -> bool:
    return "deepseek" in (model or "").lower()


def chat_extra_body(
    llm_config: LLMConfig,
    *,
    thinking: bool | None = None,
) -> dict[str, Any] | None:
    """Thinking switch.

    ``LAB_LLM_THINKING=1`` turns reasoning on where the gateway supports it.
    ``thinking=False`` forces it off regardless of the env var: tasks that must emit
    one large JSON object (process extraction) would otherwise spend the whole
    completion budget on reasoning tokens and return a truncated body.
    """
    if minimax_requires_adaptive_thinking(llm_config.model):
        body: dict[str, Any] = {"thinking": {"type": "adaptive"}}
        effort = os.environ.get("MINIMAX_REASONING_EFFORT", "").strip().lower()
        if effort in {"low", "medium", "high", "xhigh", "max"}:
            body["reasoning_effort"] = effort
        return body
    if thinking is False:
        if (
            is_minimax_model(llm_config.model)
            or is_glm_model(llm_config.model)
            or is_mimo_model(llm_config.model)
        ):
            return {"thinking": {"type": "disabled"}}
        if is_deepseek_model(llm_config.model):
            return {"thinking": {"type": "disabled"}}
        if is_dashscope_thinking_model(llm_config.model, llm_config.base_url):
            return dashscope_disable_thinking_extra()
    if (
        is_minimax_model(llm_config.model)
        or is_glm_model(llm_config.model)
        or is_mimo_model(llm_config.model)
    ):
        return minimax_disable_thinking_extra()
    if is_kimi_k3_model(llm_config.model):
        # 百炼文档：kimi/kimi-k3 仅思考；reasoning_effort 唯一取值 max
        return {"reasoning_effort": "max"}
    if is_dashscope_thinking_model(llm_config.model, llm_config.base_url):
        if thinking_requested():
            return {"enable_thinking": True}
        return dashscope_disable_thinking_extra()
    if is_qianfan_thinking_model(llm_config.model, llm_config.base_url):
        # 千帆文档：ernie-5.0 / ernie-5.0-thinking-* 用 enable_thinking 开关
        return {"enable_thinking": False}
    # OpenCode Go / deepseek-v4.1-flash: prefer content over reasoning-only empties
    if is_deepseek_model(llm_config.model):
        return {"thinking": {"type": "enabled" if thinking_requested() else "disabled"}}
    return None


def message_text(resp: Any) -> str:
    """Prefer message.content; fall back to reasoning_content when gateway misroutes the answer.

    deepseek-v4.1-flash via OpenCode Go intermittently returns content='' with the finished
    JSON sitting in reasoning_content (finish_reason=stop). Clients must read both.
    """
    msg = resp.choices[0].message
    content = (getattr(msg, "content", None) or "").strip()
    if content:
        return content
    for key in ("reasoning_content", "reasoning"):
        val = getattr(msg, key, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    extra = getattr(msg, "model_extra", None) or {}
    if isinstance(extra, dict):
        for key in ("reasoning_content", "reasoning"):
            val = extra.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def model_slug(model: str) -> str:
    """文件系统安全的模型目录名。"""
    return (model or "model").replace("/", "-").replace("\\", "-").strip() or "model"


def extract_thinking_body(raw: str) -> str:
    m = _THINKING_BODY.search(raw)
    return m.group(1).strip() if m else ""


def _extract_balanced_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def extract_json_object(text: str) -> str:
    text = re.sub(r"^```(?:json)?\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text)
    for anchor in (
        '{"spans"',
        '{"student_id"',
        '{"process_chain"',
        '{"process_hits"',
        '{"questions"',
        '{"entities"',
        '{"semantic_steps"',
        '{"experiment_summary"',
        '{"missing_by_question"',
    ):
        pos = text.find(anchor)
        if pos < 0:
            # 也匹配缩进/前置空白后的 key
            key = anchor.lstrip("{").strip('"')
            m = re.search(rf'\{{\s*"{re.escape(key)}"', text)
            if not m:
                continue
            pos = m.start()
        start = pos if text[pos] == "{" else text.rfind("{", 0, pos + 1)
        if start < 0:
            continue
        tail = text[start:]
        balanced = _extract_balanced_object(tail)
        if balanced and len(balanced) > 80:
            # 语义理解 / 缺失步：有关键数组即可
            if any(
                k in balanced
                for k in ('"semantic_steps"', '"missing_by_question"', '"questions"')
            ):
                return balanced
            if '"questions"' in balanced and len(balanced) > 500:
                return balanced
            return balanced
        return _close_json_suffix(tail.rstrip())
    start = text.find("{")
    if start >= 0:
        return _close_json_suffix(text[start:].rstrip())
    return text


def _fix_json_noise(blob: str) -> str:
    """常见噪声：BOM、智能引号、尾逗号、JSON 后多余文本已由 balanced 截断。"""
    s = blob.lstrip("\ufeff").strip()
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    s = _fix_trailing_commas(s)
    return s


def parse_process_understanding_json(raw: str) -> dict[str, Any]:
    """解析语义过程理解 JSON；优先完整 loads，失败则 salvage semantic_steps 等字段。"""
    texts: list[str] = []
    stripped = _strip_model_thinking(raw)
    if stripped.strip():
        texts.append(stripped)
    body = extract_thinking_body(raw)
    if body and body not in texts:
        texts.append(body)
    if raw.strip() and raw not in texts:
        texts.append(raw)

    last_err: json.JSONDecodeError | None = None
    for text in texts:
        blob = extract_json_object(text)
        if not blob.strip():
            continue
        candidates = [
            blob,
            _fix_json_noise(blob),
            _close_json_suffix(_fix_json_noise(blob)),
        ]
        seen: set[str] = set()
        for attempt in candidates:
            if attempt in seen or not attempt.strip():
                continue
            seen.add(attempt)
            try:
                data = json.loads(attempt)
                if isinstance(data, dict) and (
                    data.get("semantic_steps") is not None
                    or data.get("experiment_summary") is not None
                    or data.get("question_answers") is not None
                ):
                    return data
                if isinstance(data, dict) and data:
                    return data
            except json.JSONDecodeError as exc:
                last_err = exc

        salvaged = salvage_agent_json(
            text,
            string_fields=("experiment_summary",),
            list_fields=("semantic_steps", "question_answers", "inferences"),
        )
        steps = salvaged.get("semantic_steps")
        if isinstance(steps, list) and steps:
            return salvaged

    if last_err:
        raise last_err
    raise json.JSONDecodeError("语义理解未返回可解析 JSON", (raw or "")[:200], 0)


def _close_json_suffix(blob: str) -> str:
    """截断 JSON：补全未闭合的字符串与括号。"""
    out = blob.rstrip()
    if not out:
        return out
    in_str = False
    esc = False
    stack: list[str] = []
    for ch in out:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in "}]" and stack and stack[-1] == ch:
            stack.pop()
    if in_str:
        out += '"'
    while stack:
        out += stack.pop()
    return out


def _fix_trailing_commas(blob: str) -> str:
    return re.sub(r",(\s*[}\]])", r"\1", blob)


def _extract_json_string_value(blob: str, key: str) -> str:
    """从可能损坏的 JSON 中提取字符串字段（容忍未转义引号）。"""
    pat = rf'"{re.escape(key)}"\s*:\s*"'
    m = re.search(pat, blob)
    if not m:
        return ""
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
            if not rest or rest[0] in ",}" or re.match(r'"[a-zA-Z_]+"\s*:', rest):
                break
        chars.append(ch)
        i += 1
    raw = "".join(chars)
    try:
        return json.loads(f'"{raw}"')
    except json.JSONDecodeError:
        return raw.replace("\\n", "\n").replace('\\"', '"').replace("\\\\", "\\")


def _extract_json_string_list(blob: str, key: str) -> list[str]:
    m = re.search(rf'"{re.escape(key)}"\s*:\s*\[(.*?)\]', blob, re.DOTALL)
    if not m:
        return []
    inner = m.group(1)
    out: list[str] = []
    for sm in re.finditer(r'"((?:[^"\\]|\\.)*)"', inner):
        try:
            out.append(json.loads(f'"{sm.group(1)}"'))
        except json.JSONDecodeError:
            out.append(sm.group(1))
    return out


def _extract_json_dict_list(blob: str, key: str) -> list[dict[str, Any]]:
    """从可能损坏的 JSON 中抽取 list of dict 字段（如 step_verifications）。

    策略：定位 `"key": [`，平衡方括号 + 大括号切出整个数组，尝试 json.loads。
    """
    m = re.search(rf'"{re.escape(key)}"\s*:\s*\[', blob)
    if not m:
        return []
    i = m.end()  # '[' 之后
    depth_brace = 0
    start_obj: int | None = None
    objs: list[str] = []
    while i < len(blob):
        c = blob[i]
        if c == "{":
            if depth_brace == 0:
                start_obj = i
            depth_brace += 1
        elif c == "}":
            depth_brace -= 1
            if depth_brace == 0 and start_obj is not None:
                objs.append(blob[start_obj:i+1])
                start_obj = None
        elif c == "]" and depth_brace == 0:
            break
        i += 1
    out: list[dict[str, Any]] = []
    for s in objs:
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


def salvage_agent_json(
    raw: str,
    *,
    string_fields: tuple[str, ...] = (),
    bool_fields: tuple[str, ...] = (),
    number_fields: tuple[str, ...] = (),
    list_fields: tuple[str, ...] = (),
) -> dict[str, Any]:
    """从 LLM 返回中按字段名捞取结构化结果（JSON 损坏时的兜底）。"""
    texts: list[str] = []
    stripped = _strip_model_thinking(raw)
    if stripped.strip():
        texts.append(stripped)
    body = extract_thinking_body(raw)
    if body and body not in texts:
        texts.append(body)
    if raw.strip() and raw not in texts:
        texts.append(raw)

    out: dict[str, Any] = {}
    for text in texts:
        blob = extract_json_object(text)
        if not blob.strip():
            continue
        for key in string_fields:
            if key not in out or not str(out.get(key) or "").strip():
                val = _extract_json_string_value(blob, key)
                if val:
                    out[key] = val
        for key in bool_fields:
            if key not in out:
                m = re.search(rf'"{re.escape(key)}"\s*:\s*(true|false)', blob, re.I)
                if m:
                    out[key] = m.group(1).lower() == "true"
        for key in number_fields:
            if key not in out:
                m = re.search(rf'"{re.escape(key)}"\s*:\s*([\d.]+)', blob)
                if m:
                    try:
                        out[key] = float(m.group(1))
                    except ValueError:
                        pass
        for key in list_fields:
            if key not in out:
                # 优先尝试 list of dict（结构化字段如 step_verifications）
                dicts = _extract_json_dict_list(blob, key)
                if dicts:
                    out[key] = dicts
                    continue
                vals = _extract_json_string_list(blob, key)
                if vals:
                    out[key] = vals
    return out


def parse_agent_json(
    raw: str,
    *,
    string_fields: tuple[str, ...] = (),
    bool_fields: tuple[str, ...] = (),
    number_fields: tuple[str, ...] = (),
    list_fields: tuple[str, ...] = (),
) -> dict[str, Any]:
    """解析智能体 JSON；失败时按字段名 salvage。"""
    try:
        return parse_llm_json(raw, salvage=False)
    except json.JSONDecodeError:
        salvaged = salvage_agent_json(
            raw,
            string_fields=string_fields,
            bool_fields=bool_fields,
            number_fields=number_fields,
            list_fields=list_fields,
        )
        if salvaged:
            return salvaged
        raise


def _salvage_questions(blob: str) -> list[dict[str, Any]]:
    """从坏 JSON 中逐题捞 answer / purpose / intermediates。"""
    items: list[dict[str, Any]] = []
    for m in re.finditer(
        r'\{\s*"index"\s*:\s*(\d+)\s*,(.*?)(?=\{\s*"index"\s*:\s*\d+\s*,|\]\s*,|\]\s*\})',
        blob,
        re.DOTALL,
    ):
        idx = int(m.group(1))
        chunk = "{" + m.group(0).lstrip("{")
        chunk = _close_json_suffix(chunk)
        try:
            obj = json.loads(chunk)
        except json.JSONDecodeError:
            obj = {"index": idx}
            ans = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', chunk)
            if ans:
                obj["answer"] = json.loads(f'"{ans.group(1)}"')
            pur = re.search(r'"purpose"\s*:\s*"((?:[^"\\]|\\.)*)"', chunk)
            if pur:
                obj["purpose"] = json.loads(f'"{pur.group(1)}"')
        if obj.get("index"):
            items.append(obj)
    return sorted(items, key=lambda x: int(x.get("index", 0)))


def _salvage_extraction_dict(blob: str) -> dict[str, Any] | None:
    questions = _salvage_questions(blob)
    if not questions:
        return None
    out: dict[str, Any] = {"questions": questions}
    for key, pat in (
        ("student_id", r'"student_id"\s*:\s*"((?:[^"\\]|\\.)*)"'),
        ("student_name", r'"student_name"\s*:\s*"((?:[^"\\]|\\.)*)"'),
    ):
        m = re.search(pat, blob)
        if m:
            out[key] = json.loads(f'"{m.group(1)}"')
    em = re.search(r'"emails"\s*:\s*(\[[^\]]*\])', blob)
    if em:
        try:
            out["entities"] = {"emails": json.loads(em.group(1))}
        except json.JSONDecodeError:
            pass
    md = re.search(r'"md5"\s*:\s*(\[[^\]]*\])', blob)
    if md:
        try:
            out.setdefault("entities", {})["md5"] = json.loads(md.group(1))
        except json.JSONDecodeError:
            pass
    return out


def count_answered_questions(data: dict[str, Any]) -> int:
    n = 0
    for q in data.get("questions") or []:
        if str(q.get("answer") or "").strip():
            n += 1
    return n


def is_extraction_usable(data: dict[str, Any], *, min_answers: int = 6) -> bool:
    """LLM 抽取是否足够完整（避免 salvage 只捞到 1 题就当作成功）。"""
    qs = data.get("questions") or []
    filled = count_answered_questions(data)
    if len(qs) >= 8:
        return filled >= min_answers
    return filled >= min_answers and filled == len(qs)


def parse_llm_json(raw: str, *, salvage: bool = True, min_salvage_answers: int = 3) -> dict[str, Any]:
    """解析 LLM 返回的 JSON；依次尝试去 thinking、thinking 内 JSON、修复截断/逗号。"""
    texts: list[str] = []
    stripped = _strip_model_thinking(raw)
    if stripped.strip():
        texts.append(stripped)
    body = extract_thinking_body(raw)
    if body and body not in texts:
        texts.append(body)
    if raw.strip() and raw not in texts:
        texts.append(raw)

    last_err: json.JSONDecodeError | None = None
    for text in texts:
        blob = extract_json_object(text)
        if not blob.strip():
            continue
        attempts = [blob, _fix_trailing_commas(blob), _close_json_suffix(blob)]
        seen: set[str] = set()
        for attempt in attempts:
            if attempt in seen or not attempt.strip():
                continue
            seen.add(attempt)
            try:
                data = json.loads(attempt)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError as exc:
                last_err = exc
                if salvage:
                    salvaged = _salvage_extraction_dict(attempt)
                    if salvaged and count_answered_questions(salvaged) >= min_salvage_answers:
                        return salvaged
    if last_err:
        raise last_err
    raise json.JSONDecodeError("LLM 未返回可解析 JSON", raw[:200], 0)
