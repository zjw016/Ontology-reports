"""实验过程图：观测实体 canonical 化与跨图/跨表述合并（规则 + 可选 LLM）。"""

from __future__ import annotations

import re
from typing import Any

from ..agent.config import LLMConfig
from ..agent.llm_json import chat_extra_body, parse_llm_json

# 实验室内常见「同一文件、不同写法」
_STATIC_FILE_ALIASES: dict[str, str] = {
    "潜逃之谜.pcap": "逃逸事件.pcap",
    "潜逃之谜": "逃逸事件.pcap",
    "bde983b9e89c.pcap": "逃逸事件.pcap",
}

# 本实验（BDE983 / your.ttl）标准实体表：语义理解阶段即应对齐 canonical_key
EXPERIMENT_ENTITY_CATALOG: list[dict[str, Any]] = [
    {
        "canonical_key": "file:逃逸事件.pcap",
        "name": "逃逸事件.pcap",
        "kind": "pcap文件",
        "aliases": ["潜逃之谜.pcap", "潜逃之谜", "BDE983", "抓包文件", "pcap"],
    },
    {
        "canonical_key": "file:email1.eml",
        "name": "email1.eml",
        "kind": "eml文件",
        "aliases": ["1.eml", "第一封 eml", "rendezvous 邮件"],
    },
    {
        "canonical_key": "file:email2.eml",
        "name": "email2.eml",
        "kind": "eml文件",
        "aliases": ["2.eml", "第二封 eml", "lunch next week"],
    },
    {
        "canonical_key": "file:secretrendezvous.docx",
        "name": "secretrendezvous.docx",
        "kind": "附件",
        "aliases": ["secretrendezvous", "约见文档", "docx 附件"],
    },
    {
        "canonical_key": "email:sneakyg33k@aol.com",
        "name": "sneakyg33k@aol.com",
        "kind": "邮箱",
        "aliases": ["Ann", "发件人 Ann", "MAIL FROM Ann"],
    },
    {
        "canonical_key": "email:mistersecretx@aol.com",
        "name": "mistersecretx@aol.com",
        "kind": "邮箱",
        "aliases": ["sec558", "收件人 sec558", "Mr. Secret"],
    },
    {
        "canonical_key": "email:sec558@866-2-68-87-48-59-6-6-9-9-3-9.com",
        "name": "sec558@866-2-68-87-48-59-6-6-9-9-3-9.com",
        "kind": "邮箱",
        "aliases": ["sec558@866", "866-2"],
    },
    {
        "canonical_key": "md5:9e423e11db88f01bbff81172839e1923",
        "name": "9e423e11db88f01bbff81172839e1923",
        "kind": "哈希",
        "aliases": ["docx MD5", "附件 MD5"],
    },
    {
        "canonical_key": "md5:aadeace50997b1ba24b09ac2ef1940b7",
        "name": "aadeace50997b1ba24b09ac2ef1940b7",
        "kind": "哈希",
        "aliases": ["pcap MD5", "抓包 MD5"],
    },
    {
        "canonical_key": "tool:wireshark",
        "name": "Wireshark",
        "kind": "工具",
        "aliases": ["wireshark", "抓包分析工具"],
    },
]

_FIGURE_TOKEN_RE = re.compile(r"图\s*(\d+)")

_LLM_SYSTEM = """你是网络取证实验报告的过程图实体归一助手。
任务：判断哪些 observation 指向同一真实实体（同一邮箱、同一文件名、同一 MD5）。
只输出 JSON，不要 Markdown。"""

_LLM_USER = """以下 observation 节点来自同一份 Wireshark 实验报告过程图。
请合并指向**同一实体**的项，并给出 canonical entity_key。

## 合并规则
1. **同一邮箱地址**（如 sneakyg33k@aol.com）无论出现在哪张图、哪种字段，都是同一实体
2. **同一文件名**（如 1.eml、secretrendezvous.docx、逃逸事件.pcap）是同一实体；1.eml 与 11.eml **不是**同一实体
3. 学生笔误/截图差异：潜逃之谜.pcap 与 逃逸事件.pcap 在本实验中通常是**同一 pcap**
4. **不要合并**：邮件主题、正文、时间戳、SMTP 命令行等上下文事实（无稳定 entity_key 的）
5. canonical_key 格式：email:xxx@yy.zz / file:name.ext / md5:hex32

## 候选节点
{candidates}

## 输出 JSON
{{
  "groups": [
    {{
      "canonical_key": "file:逃逸事件.pcap",
      "canonical_label": "逃逸事件.pcap",
      "member_ids": ["o_abc", "o_def"]
    }}
  ],
  "key_aliases": {{
    "file:潜逃之谜.pcap": "file:逃逸事件.pcap"
  }}
}}
"""


_EMAIL_RE = re.compile(r"[a-zA-Z0-9._+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
_FILE_RE = re.compile(r"([\w.\u4e00-\u9fff-]+\.(?:eml|pcap|docx|png|jpg))", re.I)
_MD5_RE = re.compile(r"\b[a-f0-9]{32}\b", re.I)


def artifact_entity_key(label: str, facts: list[str] | None = None) -> str:
    """从 label/facts 抽取全局 canonical entity_key。"""
    blob = f"{label} {' '.join(facts or [])}"
    for m in _FILE_RE.finditer(blob):
        fn = m.group(1)
        fn = re.sub(
            r"^(?:打开|查看|保存|导出|另存|文件名\s*[=＝]?|文件\s*|保存文件\s*|eml\s*文件\s*|pcap\s*文件名\s*)",
            "",
            fn,
            flags=re.I,
        ).strip()
        if fn:
            fn = _STATIC_FILE_ALIASES.get(fn, fn)
            fn = _STATIC_FILE_ALIASES.get(fn.lower(), fn)
            return f"file:{fn.lower()}"
    for m in _EMAIL_RE.finditer(blob):
        return f"email:{m.group(0).lower()}"
    for m in _MD5_RE.finditer(blob):
        return f"md5:{m.group(0).lower()}"
    return ""


_FIG_SUFFIX_RE = re.compile(r"@(图\d+)$")


def _strip_figure_suffix(entity_key: str) -> str:
    m = _FIG_SUFFIX_RE.search(entity_key)
    if m:
        return entity_key[: m.start()]
    return entity_key


def _catalog_alias_index() -> dict[str, dict[str, Any]]:
    """alias/name 小写 → catalog 条目。"""
    idx: dict[str, dict[str, Any]] = {}
    for entry in EXPERIMENT_ENTITY_CATALOG:
        ck = str(entry.get("canonical_key") or "")
        if ck:
            idx[ck.lower()] = entry
            idx[str(entry.get("name") or "").lower()] = entry
            for alias in entry.get("aliases") or []:
                a = str(alias).strip().lower()
                if a:
                    idx[a] = entry
    return idx


_CATALOG_IDX = _catalog_alias_index()


def screenshot_canonical_key(figure: str) -> str:
    m = _FIGURE_TOKEN_RE.search(str(figure or ""))
    token = f"图{m.group(1)}" if m else str(figure or "").strip()
    return f"screenshot:{token}" if token else ""


def resolve_semantic_canonical_key(
    name: str,
    *,
    kind: str = "",
    detail: str = "",
    canonical_key: str = "",
) -> str:
    """语义阶段实体 → canonical_key（catalog 优先，再规则抽取）。"""
    preset = normalize_entity_key(str(canonical_key or "").strip())
    if preset:
        return preset

    kind_l = str(kind or "").strip().lower()
    if kind_l in ("截图", "screenshot"):
        sk = screenshot_canonical_key(name)
        if sk:
            return sk

    blob = f"{name} {detail}".strip().lower()
    for token, entry in _CATALOG_IDX.items():
        if len(token) >= 4 and token in blob:
            return str(entry["canonical_key"])
    for token, entry in _CATALOG_IDX.items():
        if token and (token == name.strip().lower() or token == blob):
            return str(entry["canonical_key"])

    sk = screenshot_canonical_key(name)
    if sk and ("截图" in kind_l or name.strip().startswith("图")):
        return sk

    derived = artifact_entity_key(name, [detail] if detail else None)
    return normalize_entity_key(derived) if derived else ""


def canonical_name_for_key(key: str) -> tuple[str, str]:
    """canonical_key → (标准 name, kind)。"""
    if not key:
        return "", ""
    entry = _CATALOG_IDX.get(key.lower())
    if entry:
        return str(entry.get("name") or ""), str(entry.get("kind") or "")
    if key.startswith("file:"):
        return key[5:], "文件"
    if key.startswith("email:"):
        return key[6:], "邮箱"
    if key.startswith("md5:"):
        return key[4:], "哈希"
    if key.startswith("screenshot:"):
        fig = key.split(":", 1)[-1]
        return fig, "截图"
    if key.startswith("tool:"):
        return key[5:], "工具"
    return "", ""


def format_entity_catalog_for_prompt() -> str:
    lines = ["本实验标准实体（语义理解时必须使用下列 canonical_key 与 name）："]
    for entry in EXPERIMENT_ENTITY_CATALOG:
        aliases = ", ".join(str(a) for a in (entry.get("aliases") or [])[:4])
        lines.append(
            f"- `{entry['canonical_key']}` → {entry['name']}（{entry.get('kind', '')}）"
            + (f"；别名：{aliases}" if aliases else "")
        )
    lines.append(
        "- 证据截图 screenshot_evidence → 行动**产生**；操作对象截图 operates_on kind=截图 → 行动**使用**"
    )
    lines.append(
        "- 仅当从截图阅读信息时 operates_on 加截图；纯配图只写 screenshot_evidence"
    )
    lines.append("- 学生写法与标准名不同时，用标准 name + 正确 canonical_key，detail 可保留原文")
    return "\n".join(lines)


def normalize_entity_key(entity_key: str, alias_map: dict[str, str] | None = None) -> str:
    """去掉 @图N 后缀并应用 alias。"""
    if not entity_key:
        return ""
    aliases = alias_map or {}
    key = _strip_figure_suffix(entity_key)
    key = aliases.get(key, key)
    if key.startswith("file:"):
        fn = key[5:]
        canon_fn = _STATIC_FILE_ALIASES.get(fn, _STATIC_FILE_ALIASES.get(fn.lower(), fn))
        if canon_fn != fn:
            key = f"file:{canon_fn.lower()}"
    return key


def _node_entity_key(node: dict[str, Any]) -> str:
    if node.get("type") != "observation":
        return ""
    recomputed = artifact_entity_key(node.get("label", ""), node.get("facts"))
    if recomputed:
        return recomputed
    return str(node.get("entity_key") or "")


def _pick_canonical_node(nodes: list[dict[str, Any]]) -> dict[str, Any]:
    def score(n: dict[str, Any]) -> tuple[int, int, int]:
        lab = str(n.get("label") or "")
        src = n.get("source") or {}
        s = 0
        if re.search(r"[\w.+-]+@[\w.-]+\.\w+", lab):
            s += 10
        if "=" in lab:
            s += 40
        if src.get("kind") == "screenshot":
            s += 25
        if src.get("verified"):
            s += 15
        s += min(len(n.get("facts") or []), 5) * 3
        s -= min(len(lab), 120)
        return (s, len(n.get("facts") or []), -len(lab))

    return max(nodes, key=score)


def _merge_node_metadata(keep: dict[str, Any], dup: dict[str, Any]) -> None:
    scopes = set(keep.get("scopes") or [keep.get("scope", "")])
    scopes.update(dup.get("scopes") or [dup.get("scope", "")])
    keep["scopes"] = sorted(s for s in scopes if s)

    facts = set(keep.get("facts") or [])
    facts.update(dup.get("facts") or [])
    keep["facts"] = sorted(facts)

    k_src = dict(keep.get("source") or {})
    d_src = dup.get("source") or {}
    figs = set(k_src.get("figure_refs") or [])
    figs.update(d_src.get("figure_refs") or [])
    if figs:
        k_src["figure_refs"] = sorted(figs)
        keep["source"] = k_src

    if "=" in str(dup.get("label") or "") and "=" not in str(keep.get("label") or ""):
        keep["label"] = dup["label"]


def _build_rule_alias_map(nodes: dict[str, dict[str, Any]]) -> dict[str, str]:
    """规则：静态别名 + 去掉 @图 后缀后同 key 对齐。"""
    alias: dict[str, str] = {}
    for ek in {_node_entity_key(n) for n in nodes.values() if n.get("type") == "observation"}:
        if not ek:
            continue
        base = normalize_entity_key(ek, {})
        if base != _strip_figure_suffix(ek):
            alias[ek] = base
        if base != ek:
            alias[ek] = base
    for fn, canon in _STATIC_FILE_ALIASES.items():
        alias[f"file:{fn.lower()}"] = f"file:{canon.lower()}"
    return alias


def _llm_resolve_aliases(
    nodes: dict[str, dict[str, Any]],
    llm_config: LLMConfig,
) -> dict[str, str]:
    """LLM：合并 alias 与确认同实体分组。"""
    obs = [n for n in nodes.values() if n.get("type") == "observation"]
    keyed = [n for n in obs if _node_entity_key(n)]
    if len(keyed) < 2:
        return {}

    lines: list[str] = []
    for n in keyed[:80]:
        ek = _node_entity_key(n)
        figs = (n.get("source") or {}).get("figure_refs") or []
        lines.append(
            f'- id={n["id"]} key={ek} fig={",".join(figs)} label={str(n.get("label") or "")[:80]}'
        )
    user = _LLM_USER.format(candidates="\n".join(lines))
    client = llm_config.create_client()
    kwargs: dict[str, Any] = {
        "model": llm_config.model,
        "messages": [
            {"role": "system", "content": _LLM_SYSTEM},
            {"role": "user", "content": user},
        ],
        "max_tokens": 4096,
        "temperature": 0,
    }
    extra = chat_extra_body(llm_config)
    if extra:
        kwargs["extra_body"] = extra
    resp = client.chat.completions.create(**kwargs)
    raw = resp.choices[0].message.content or ""
    data = parse_llm_json(raw)
    alias: dict[str, str] = {}
    for k, v in (data.get("key_aliases") or {}).items():
        if isinstance(k, str) and isinstance(v, str) and k and v:
            alias[k] = v
    for g in data.get("groups") or []:
        ck = str(g.get("canonical_key") or "").strip()
        if not ck:
            continue
        for mid in g.get("member_ids") or []:
            n = nodes.get(str(mid))
            if not n:
                continue
            ek = _node_entity_key(n)
            if ek and ek != ck:
                alias[ek] = ck
    return alias


def build_entity_merge_map(
    nodes: dict[str, dict[str, Any]],
    *,
    llm_config: LLMConfig | None = None,
) -> dict[str, str]:
    """dup_node_id → keep_node_id"""
    alias_map = _build_rule_alias_map(nodes)
    if llm_config is not None:
        alias_map.update(_llm_resolve_aliases(nodes, llm_config))

    obs_by_canon: dict[str, list[str]] = {}
    for nid, n in nodes.items():
        if n.get("type") != "observation":
            continue
        ek = normalize_entity_key(_node_entity_key(n), alias_map)
        if not ek:
            continue
        n["entity_key"] = ek
        obs_by_canon.setdefault(ek, []).append(nid)

    merge: dict[str, str] = {}
    for _ek, nids in obs_by_canon.items():
        if len(nids) < 2:
            continue
        group = [nodes[nid] for nid in nids]
        keep = _pick_canonical_node(group)["id"]
        for nid in nids:
            if nid != keep:
                merge[nid] = keep
    return merge


def apply_entity_merge(
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    merge_map: dict[str, str],
    *,
    node_block: dict[str, int] | None = None,
    node_scopes: dict[str, set[str]] | None = None,
    node_figures: dict[str, list[str]] | None = None,
    global_obs: list[str] | None = None,
) -> None:
    """就地合并重复实体节点并重连边。"""
    if not merge_map:
        return

    def resolve(nid: str) -> str:
        seen: set[str] = set()
        while nid in merge_map and nid not in seen:
            seen.add(nid)
            nid = merge_map[nid]
        return nid

    for dup, keep in list(merge_map.items()):
        if dup not in nodes or keep not in nodes:
            continue
        _merge_node_metadata(nodes[keep], nodes[dup])
        if node_block is not None:
            node_block[keep] = min(node_block.get(keep, 10**9), node_block.get(dup, 10**9))
        if node_scopes is not None:
            node_scopes.setdefault(keep, set()).update(node_scopes.get(dup, set()))
        if node_figures is not None and dup in node_figures:
            old = set(node_figures.get(keep, []))
            old.update(node_figures.get(dup, []))
            node_figures[keep] = sorted(old)

    new_edges: list[dict[str, Any]] = []
    seen_edge: set[tuple[str, str, str]] = set()
    for e in edges:
        fr = resolve(e["from"])
        to = resolve(e["to"])
        if fr == to:
            continue
        sig = (fr, to, e.get("relation") or "")
        if sig in seen_edge:
            continue
        seen_edge.add(sig)
        new_edges.append({"from": fr, "to": to, "relation": e.get("relation")})

    edges.clear()
    edges.extend(new_edges)

    for dup in merge_map:
        nodes.pop(dup, None)
        if node_block is not None:
            node_block.pop(dup, None)
        if node_scopes is not None:
            node_scopes.pop(dup, None)
        if node_figures is not None:
            node_figures.pop(dup, None)

    if global_obs is not None:
        kept: list[str] = []
        seen_go: set[str] = set()
        for oid in global_obs:
            rid = resolve(oid)
            if rid in nodes and rid not in seen_go:
                kept.append(rid)
                seen_go.add(rid)
        global_obs[:] = kept


def consolidate_graph_entities(
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    *,
    node_block: dict[str, int] | None = None,
    node_scopes: dict[str, set[str]] | None = None,
    node_figures: dict[str, list[str]] | None = None,
    global_obs: list[str] | None = None,
    llm_config: LLMConfig | None = None,
) -> int:
    """合并同实体 observation，返回合并掉的节点数。"""
    merge_map = build_entity_merge_map(nodes, llm_config=llm_config)
    before = len(nodes)
    apply_entity_merge(
        nodes,
        edges,
        merge_map,
        node_block=node_block,
        node_scopes=node_scopes,
        node_figures=node_figures,
        global_obs=global_obs,
    )
    return before - len(nodes)
