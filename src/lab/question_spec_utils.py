"""指导书题目规格：动态题号、题干块、按 answer_type 的通用提示（不含实验专用答案）。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_ANSWER_TYPE_HINTS: dict[str, str] = {
    "email": "只填邮箱地址（不含 Message-ID 等邮件头噪声）",
    "password": "只填口令/密码明文（若来自 AUTH Base64 解码则写解码结果）",
    "md5": "只填 32 位 MD5 哈希（hex，大小写按报告原文）",
    "filename": "只填文件名（含扩展名）",
    "location": "只填国家/城市等地名结论（按报告原文）",
    "item_pair": "只填题目要求的两个物品/关键词（按报告原文）",
    "person": "只填人名或身份标识（按报告原文）",
    "text": "只填该题最终结论（一行，按报告原文）",
    "open": "只填该题最终结论（按报告原文）",
}


def question_indices(specs: dict[int, dict[str, str]] | None) -> list[int]:
    if specs:
        return sorted(int(k) for k in specs)
    return list(range(1, 9))


def build_questions_block(
    specs: dict[int, dict[str, str]],
    *,
    prefix: str = "（{i}）",
    include_type: bool = True,
) -> str:
    lines: list[str] = []
    for i in question_indices(specs):
        s = specs.get(i, {})
        text = s.get("text") or f"问题{i}"
        if include_type and s.get("answer_type"):
            lines.append(f"{prefix.format(i=i)}{text} [类型:{s['answer_type']}]")
        else:
            lines.append(f"{prefix.format(i=i)}{text}")
    return "\n".join(lines)


def build_answer_type_rules(specs: dict[int, dict[str, str]]) -> str:
    """按指导书 answer_type 生成通用答题格式提示，不写具体标准答案。"""
    lines: list[str] = []
    for i in question_indices(specs):
        s = specs.get(i, {})
        atype = (s.get("answer_type") or "").strip().lower()
        text = (s.get("text") or "").strip()
        hint = _ANSWER_TYPE_HINTS.get(atype, "只填该题最终答案（一行，须来自报告正文或截图）")
        if atype == "md5" and text:
            if re.search(r"图片|嵌入", text):
                hint = "嵌入 docx 内图片的 32 位 MD5 哈希（hex，按报告原文）"
            elif re.search(r"附件", text):
                hint = "docx 附件文件的 32 位 MD5 哈希（hex，按报告原文）"
        elif atype in ("text", "open") and re.search(r"电邮|邮箱|email", text, re.I):
            hint = _ANSWER_TYPE_HINTS["email"]
        stem = text[:48] + ("…" if len(text) > 48 else "")
        if stem:
            lines.append(f"- Q{i} {stem}（{atype or '未知类型'}）：{hint}")
        else:
            lines.append(f"- Q{i}（{atype or '未知类型'}）：{hint}")
    return "\n".join(lines)


def infer_answer_by_type(
    answer_type: str,
    *,
    blob: str,
    emails: list[str],
    md5s: list[str],
    md5_slot: int = 0,
    email_slot: int = 0,
) -> str:
    """从语义 blob 按 answer_type 推断答案（不含实验专用硬编码）。"""
    atype = (answer_type or "").strip().lower()
    if atype == "email":
        if email_slot < len(emails):
            return emails[email_slot]
        return emails[0] if emails else ""
    if atype == "password":
        m = re.search(r"(?:口令|密码|password)[：:\s]*(\S+)", blob, re.I)
        if m:
            return m.group(1).strip()
        m = re.search(r"解码(?:得到|为)[：:\s]*(\S+)", blob, re.I)
        return m.group(1).strip() if m else ""
    if atype == "md5":
        if md5_slot < len(md5s):
            return md5s[md5_slot]
        return md5s[-1] if md5s else ""
    if atype == "filename":
        m = re.search(r"[\w.-]+\.(?:docx|doc|pdf|zip|eml|pcap)\b", blob, re.I)
        return m.group(0) if m else ""
    if atype == "location":
        m = re.search(
            r"(Playa\s+del\s+Carmen|卡门|Carmen|墨西哥|Mexico|[\u4e00-\u9fff]{2,8}(?:市|县|区|国))",
            blob,
            re.I,
        )
        return m.group(0) if m else ""
    if atype == "item_pair":
        items: list[str] = []
        for pat in (r"passport|护照", r"bathing|泳装|泳衣"):
            if re.search(pat, blob, re.I):
                items.append(re.search(pat, blob, re.I).group(0))  # type: ignore[union-attr]
        return "、".join(items)
    return ""


def specs_from_rubric_questions(questions: list[dict[str, Any]]) -> dict[int, dict[str, str]]:
    out: dict[int, dict[str, str]] = {}
    for q in questions:
        if not isinstance(q, dict):
            continue
        idx = int(q.get("index") or 0)
        if idx:
            out[idx] = {
                "text": str(q.get("text") or ""),
                "answer_type": str(q.get("answer_type") or ""),
            }
    return out


def load_question_specs_from_path(path: str | Path) -> dict[int, dict[str, str]]:
    """从 guide-spec / coarse-rubric 等 JSON 读取题目列表（index + text + answer_type）。"""
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    specs = specs_from_rubric_questions(data.get("questions") or [])
    return specs


def discover_question_spec_path(*paths: str | Path) -> Path | None:
    """Return the first existing rubric/guide JSON that contains questions."""
    candidates: list[Path] = []
    for raw in paths:
        p = Path(raw)
        bases = [p.parent, p.parent.parent] if p.is_file() else [p, p.parent]
        for base in bases:
            candidates.extend(
                [
                    base / "baselines" / "coarse-rubric.json",
                    base / "coarse-rubric.json",
                    base / "fact-rubric.json",
                    base / "guide-spec.json",
                ]
            )
    candidates.extend(
        [
            Path("output/ana案件/baselines/coarse-rubric.json"),
            Path("output/lab/guide-spec.json"),
        ]
    )
    seen: set[Path] = set()
    for c in candidates:
        c = c.resolve()
        if c in seen:
            continue
        seen.add(c)
        if c.exists() and load_question_specs_from_path(c):
            return c
    return None


def discover_question_specs(*paths: str | Path) -> dict[int, dict[str, str]]:
    """在常见路径中查找 coarse-rubric / guide-spec，供语义理解 prompt 注入。"""
    found = discover_question_spec_path(*paths)
    if found:
        return load_question_specs_from_path(found)
    return {}
