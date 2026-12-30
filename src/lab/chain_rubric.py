"""过程四元链式查点：动作→产物→推理，须同一题段先后成立。"""

from __future__ import annotations

import re
from typing import Any

_ACTION_VERBS = re.compile(
    r"打开|定位|查看|阅读|跟踪|跟流|Follow|过滤|筛选|解码|导出|提取|解压|"
    r"计算|识别|浏览|存储|保存|Wireshark|重建|追踪|存为|还原",
    re.I,
)

_DATA_MARKERS = re.compile(
    r"@|\.com|\.eml|587|1036|1038|192\.168|64\.12|AUTH|Base64|MD5|md5|"
    r"rendezvous|secretrendezvous|sec558|mistersecretx|sneakyg33k|"
    r"558r00lz|passport|bathing|Mexico|Playa|word/media|\.docx",
    re.I,
)


def _quote_overlap(a: str, b: str) -> bool:
    a = (a or "").strip()
    b = (b or "").strip()
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    short = a if len(a) <= len(b) else b
    long = b if short is a else a
    if len(short) >= 12:
        return short in long
    return False


def _figures_overlap(a: list, b: list) -> bool:
    fa = {str(x).strip() for x in (a or []) if str(x).strip()}
    fb = {str(x).strip() for x in (b or []) if str(x).strip()}
    return bool(fa & fb)


def _shared_fact_tokens(a: str, b: str) -> bool:
    """两段文字是否共享可核对事实 token（邮箱、哈希、流号等）。"""
    token_re = re.compile(r"[\w.@+-]{6,}")
    ta = {t for t in token_re.findall(a or "") if _DATA_MARKERS.search(t)}
    tb = {t for t in token_re.findall(b or "") if _DATA_MARKERS.search(t)}
    if ta & tb:
        return True
    for text in (a, b):
        for pat in (
            r"sec558@gmail\.com",
            r"mistersecretx@aol\.com|mistersecretx",
            r"sneakyg33k@aol\.com",
            r"558r00lz",
            r"rendezvous",
            r"secretrendezvous\.docx",
            r"9e423e11[a-f0-9]{24}",
            r"aadeace5[a-f0-9]{24}",
            r"1036|1038",
            r"192\.168\.1\.159",
        ):
            m = re.search(pat, text or "", re.I)
            if m and re.search(re.escape(m.group(0)), b if text is a else a, re.I):
                return True
    return False


def _analysis_linked(quote: str, figures: list, artifacts: list[dict[str, Any]]) -> bool:
    if not artifacts:
        return False
    if any(_figures_overlap(figures, (a.get("source") or {}).get("figure_refs", [])) for a in artifacts):
        return True
    for art in artifacts:
        aq = (art.get("source") or {}).get("text_quote", "")
        if _quote_overlap(quote, aq) or _shared_fact_tokens(quote, aq):
            return True
    return False


def _has_action_evidence(quote: str, figures: list) -> bool:
    if figures:
        return True
    return bool(_ACTION_VERBS.search(quote or ""))


def _has_artifact_evidence(
    quote: str,
    figures: list,
    patterns: list[str],
    *,
    require_all: bool = False,
) -> bool:
    if figures and _DATA_MARKERS.search(quote or ""):
        return True
    text = quote or ""
    if patterns:
        hits = [bool(re.search(p, text, re.I)) for p in patterns]
        return all(hits) if require_all else any(hits)
    return bool(_DATA_MARKERS.search(text))


def enforce_chain_constraints(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按模块链序收紧判定；返回 (items, chain_misses)。"""
    by_module: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_module.setdefault(it.get("module", ""), []).append(dict(it))

    chain_misses: list[dict[str, Any]] = []
    out: list[dict[str, Any]] = []

    for mod in sorted(by_module.keys(), key=lambda m: (m != "global", m)):
        mod_items = by_module[mod]
        ordered = sorted(
            mod_items,
            key=lambda x: (
                x.get("chain_order", 99),
                x.get("dimension", ""),
                str(x.get("id", "")),
            ),
        )
        satisfied: set[int] = set()
        present_by_role: dict[str, list[dict[str, Any]]] = {
            "action": [],
            "artifact": [],
            "reasoning": [],
        }

        for it in ordered:
            dim = it.get("dimension", "")
            role = it.get("role", "")
            src = it.get("source") or {}
            quote = (src.get("text_quote") or "").strip()
            figures = src.get("figure_refs") or []
            patterns = list(it.get("artifact_patterns") or [])
            reject = ""

            if dim == "evidence":
                out.append(it)
                continue

            deps = [int(d) for d in (it.get("depends_on") or [])]
            if it.get("present") and deps and not all(d in satisfied for d in deps):
                reject = "链路前置步骤未满足"

            if not reject and it.get("present") and role == "action":
                if not _has_action_evidence(quote, figures):
                    reject = "目的须体现具体操作（跟流/打开/查看等），不能仅重复题干"

            if not reject and it.get("present") and role == "artifact":
                if not _has_artifact_evidence(
                    quote,
                    figures,
                    patterns,
                    require_all=bool(it.get("require_all_patterns")),
                ):
                    reject = "中间结果须含可核对事实（邮箱/流号/字段/哈希等），不能只有操作描述"

            if not reject and it.get("present") and dim == "analysis":
                actions = present_by_role["action"]
                artifacts = present_by_role["artifact"]
                if not actions or not artifacts:
                    reject = "分析须建立在本题已写明的动作与中间结果之上"
                elif quote or figures:
                    if not _analysis_linked(quote, figures, artifacts):
                        reject = "分析证据须引用本题的中间结果（共享邮箱/流号/字段/哈希等事实）"

            if reject:
                chain_misses.append(
                    {
                        "id": it.get("id"),
                        "module": mod,
                        "label": it.get("label"),
                        "reason": reject,
                    }
                )
                it = {
                    **it,
                    "present": False,
                    "score": 0.0,
                    "reject_reason": reject,
                    "chain_break": True,
                }
            elif it.get("present"):
                co = it.get("chain_order")
                if isinstance(co, int):
                    satisfied.add(co)
                if role in present_by_role:
                    present_by_role[role].append(it)

            out.append(it)

    return out, chain_misses


def group_checklist_by_module(checklist: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in checklist:
        grouped.setdefault(row.get("module", ""), []).append(row)
    for mod, rows in grouped.items():
        grouped[mod] = sorted(
            rows,
            key=lambda x: (x.get("chain_order", 99), x.get("dimension", ""), str(x.get("id", ""))),
        )
    return grouped
