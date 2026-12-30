"""OpenAI 兼容多模态 Chat Completions：从图片中提取文本信息。"""

from __future__ import annotations

import base64
import re

from .config import LLMConfig

# MiniMax-M3 等模型会在 ... 中输出推理过程
_THINK_OPEN = "<" + "think" + ">"
_THINK_CLOSE = "</" + "think" + ">"
_THINKING_BLOCK = re.compile(
    re.escape(_THINK_OPEN) + r".*?" + re.escape(_THINK_CLOSE),
    re.DOTALL | re.IGNORECASE,
)

_LOCATION_PROMPT = (
    "这是 forensic 实验附件 secretrendezvous.docx 内嵌的地图或地址截图。"
    "请识别图中显示的约会地点，只输出一行，格式严格为：国家, 城市"
    "（使用英文地名，例如 Mexico, Playa del Carmen）。不要 Markdown 或其他说明。"
)

_DESCRIBE_PROMPT = (
    "你是网络取证分析助手。请用中文简洁描述这张取证相关图片中可见的关键信息"
    "（地点、地址、文字、人物、界面等）。只输出描述正文，不要标题或 Markdown。"
    "若能识别具体地点，请在描述末尾用一行写出：地点: 国家, 城市"
)


def _mime_for_path(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".jpg") or lower.endswith(".jpeg"):
        return "image/jpeg"
    if lower.endswith(".webp"):
        return "image/webp"
    if lower.endswith(".gif"):
        return "image/gif"
    return "image/png"


def _strip_model_thinking(raw: str) -> str:
    """去掉模型 thinking 块，保留最终答案行。"""
    text = _THINKING_BLOCK.sub("", raw).strip()
    if text and not text.lstrip().startswith("<"):
        return text

    close = re.escape(_THINK_CLOSE)
    m = re.search(close + r"\s*(.+)", raw, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()

    open_pat = re.escape(_THINK_OPEN)
    body = re.sub(r"^" + open_pat + r"\s*", "", raw, flags=re.IGNORECASE).strip()
    addr = re.search(
        r"([A-Za-z .'-]+,\s*\d{5},\s*[A-Za-z .'-]+,\s*[A-Za-z .'-]+)",
        body,
    )
    if addr:
        parts = [p.strip() for p in addr.group(1).split(",")]
        if len(parts) >= 2:
            return f"{parts[0]}, {parts[-1]}"
    return ""


def extract_location_from_image(
    llm_config: LLMConfig,
    image_bytes: bytes,
    *,
    mime_type: str = "image/png",
) -> str | None:
    """调用支持视觉的 Chat Completions，从地图截图识别国家与城市。"""
    if not llm_config.enabled or not image_bytes:
        return None

    b64 = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:{mime_type};base64,{b64}"
    client = llm_config.create_client()
    try:
        resp = client.chat.completions.create(
            model=llm_config.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _LOCATION_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            max_tokens=256,
        )
        text = _strip_model_thinking(resp.choices[0].message.content or "")
        return normalize_location_answer(text) if text else None
    except Exception:
        return None


def describe_image(
    llm_config: LLMConfig,
    image_bytes: bytes,
    *,
    mime_type: str = "image/png",
) -> str | None:
    """用视觉大模型描述图片内容，写入 Image.visualDescription。"""
    if not llm_config.enabled or not image_bytes:
        return None

    b64 = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:{mime_type};base64,{b64}"
    client = llm_config.create_client()
    try:
        resp = client.chat.completions.create(
            model=llm_config.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _DESCRIBE_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            max_tokens=512,
        )
        raw = resp.choices[0].message.content or ""
        text = _strip_model_thinking(raw)
        text = re.sub(r"```.*?```", "", text or "", flags=re.DOTALL).strip()
        if not text:
            # 保留未剥离思考块的原文末行，避免思考模型抽空答案
            text = next(
                (ln.strip() for ln in reversed(raw.splitlines()) if ln.strip() and not ln.strip().startswith("<")),
                "",
            )
        if not text:
            return None
        return text[:2000]
    except Exception as exc:
        raise RuntimeError(f"VLM describe_image failed: {exc}") from exc


def normalize_location_answer(raw: str) -> str | None:
    """将模型输出规范为「城市, 国家」英文格式。"""
    text = re.sub(r"```.*?```", "", raw, flags=re.DOTALL).strip()
    line = next(
        (ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("<")),
        text,
    )
    line = re.sub(r"^(国家|城市|country|city)[：:]\s*", "", line, flags=re.I)
    line = line.strip(" \"'")

    m = re.match(r"([^,，]+)[,，]\s*(.+)", line)
    if not m:
        return line if 0 < len(line) < 120 else None

    first, second = m.group(1).strip(), m.group(2).strip()
    countries = {
        "mexico",
        "czech republic",
        "czech",
        "usa",
        "united states",
        "france",
        "germany",
        "china",
        "uk",
        "united kingdom",
    }
    first_l, second_l = first.lower(), second.lower()
    if first_l in countries:
        return f"{second}, {first}"
    if second_l in countries:
        return f"{first}, {second}"
    if len(first) <= len(second):
        return f"{second}, {first}"
    return f"{first}, {second}"
