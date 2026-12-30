#!/usr/bin/env python
"""全局过程链 Γ 对证据流 π 的覆盖匹配与过程计分。

口径：
  1. 原子步 r=(α,U,V)：对 U 做 α，得到 V。
  2. 匹配池是整卷 Γ，不按题切。
  3. 子链可仅为一条边 [h_i,h_j]；Γ 中多步可联合覆盖同一子链（不必单步 matched）。
     一步也可覆盖更长子路径 [h_i,h_j]（可跨中间节点），但必须先对象对齐：
       UseMatch(U,h_i) ∧ ProdMatch(V,h_j)  — 任一侧不足则不计；
       对象对齐后再判 EffectOk(α, h_i→h_j)。
  4. 人物绑定等旁路边不进过程分母；计分按边汇总。
  5. L1 不参与计分；π*=argmax 边均分。
  6. 覆盖判定：仅由 LLM 对照 LLM 生成的参考步骤 checklist 判定；规则匹配/关键词推断/规则兜底全部禁用。
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any


_MATCH_LAYERS = frozenset({"L2", "L3", "L4", "L5", "L6"})

# 抽象 hop（值里几乎没有可对齐终值）时的软线索
_SOFT_RESULT_CUES: dict[str, tuple[str, ...]] = {
    # 抽象 hop 才用；线索应能表明「得到了该层对象」
    "NetworkPacket": (
        ".pcap", "pcap", "抓包", "数据包", "逃逸事件", "打开文件", "原始流量",
    ),
    "SmtpSession": (
        "follow", "stream", "跟流", "追踪流", "跟随", "tcp stream",
        "打开会话", "会话内容", "smtp 会话", "会话", "smtp会话",
    ),
    "NetworkFlow": (
        "五元组", "显示过滤", "过滤结果", "命中流", "tcp 流", "网络流",
        "数据包列表", "包列表", "过滤后", "filtered", "packet_list", "smtp/tcp",
    ),
    "SMTPAuthEvent": ("auth", "login", "口令", "密码", "base64", "认证"),
    "SMTPMailFromEvent": ("mail from", "mailfrom", "发件"),
    "SMTPRcptToEvent": ("rcpt", "收件"),
    "SMTPMailDataEvent": (
        "data", "mime", "from:", "subject", "正文", "eml", "rfc822", "data 段", "data段",
    ),
    "Email": ("邮件对象", "eml", "outlook 邮件"),
    "Credential": ("口令", "密码", "password", "credential"),
    "PersonBinding": ("人物绑定", "显示名绑定"),
    "EmailAddress": ("邮箱地址", "email address"),
    "DocxArtifact": ("docx", "文档", "word", "打开文档", "打开附件", "解压"),
    "DocxArtifact/Image": ("图片", "地图", "image", "png", "嵌入", "内嵌", "word/media", "ocr"),
    "HashDigest": ("md5", "哈希", "hash", "certutil", "散列"),
    "VisualText": ("地点", "ocr", "识别", "读图", "地图", "mexico", "carmen", "文字"),
}


# RelOk：操作叙述 ↔ 对象属性 ρ（有限词典；子串命中即可）
_REL_OK: dict[str, tuple[str, ...]] = {
    "belongstoflow": ("聚合", "归属", "流", "五元组", "过滤", "display filter", "数据包"),
    "hassession": ("follow", "stream", "跟流", "追踪流", "跟随", "打开会话", "会话", "重构"),
    "hasprotocolevent": ("定位", "查找", "看到", "auth", "mail from", "rcpt", "data", "协议事件", "命令"),
    "insession": ("会话", "属于", "follow"),
    "extractedaseml": ("另存", "提取", "导出", "eml", "保存为", "extract", "rfc822", "打开邮件"),
    "decodedbybase64": ("base64", "解码", "decode", "口令", "密码"),
    "bindsperson": ("绑定", "显示名", "人物", "ann", "from"),
    "identifies": ("认定", "识别", "对应", "绑定"),
    "aggregatesevent": ("聚合", "汇总", "合并"),
    "hassourceevent": ("来源", "源自", "对应事件"),
    "belongstosession": ("会话", "归属"),
    "inferredfrom": ("推断", "结论", "归纳"),
    "haspacket": ("包", "帧", "packet", "frame"),
    "openedasdocx": ("打开", "双击", "解压", "docx", "word", "文档", "另存为"),
    "hasembeddedimage": ("内嵌", "嵌入", "图片", "image", "media", "提取图片", "另存图片"),
    "hashedas": ("md5", "哈希", "hash", "certutil", "散列", "计算"),
    "readbyvision": ("识别", "ocr", "读图", "地点", "地图", "看见", "截图"),
}

# 无词典命中时的通用弱相容（避免过严）
_REL_OK_GENERIC = (
    "过滤", "follow", "stream", "打开", "查看", "读取", "定位", "提取", "解码",
    "另存", "导出", "计算", "哈希", "md5", "观察", "分析",
)


@dataclass
class EdgeCoverage:
    """一条证据边 e=(h_src, ρ, h_dst) 的覆盖结果。"""

    edge_index: int
    src_hop: int
    dst_hop: int
    relation: str
    src_layer: str
    dst_layer: str
    src_entity_type: str
    dst_entity_type: str
    src_field: str
    dst_field: str
    src_value: str
    dst_value: str
    critical: bool
    covered: bool
    matched_step: int | None = None
    matched_action: str = ""
    match_kind: str = ""  # edge / soft_edge / hop_fallback / uncovered / llm_edge
    edge_score: float = 0.0
    reason: str = ""
    use_score: float = 0.0
    op_score: float = 0.0
    prod_score: float = 0.0
    # 证据链 → 应完成清单（学生要对谁做什么才能得到该边终点）
    required_op: str = ""
    how_student_gets_result: str = ""

    # UI 兼容：部分前端读 hop 字段
    @property
    def hop_index(self) -> int:
        return self.dst_hop

    @property
    def layer(self) -> str:
        return self.dst_layer

    @property
    def entity_type(self) -> str:
        return self.dst_entity_type

    @property
    def field(self) -> str:
        return self.dst_field or self.relation

    @property
    def value(self) -> str:
        return self.dst_value

    @property
    def hop_score(self) -> float:
        return self.edge_score


@dataclass
class HopCoverage:
    """兼容旧字段名；边对齐模式下由 EdgeCoverage 投影而来。"""

    hop_index: int
    layer: str
    entity_type: str
    field: str
    value: str
    critical: bool
    covered: bool
    matched_step: int | None = None
    matched_action: str = ""
    match_kind: str = ""
    hop_score: float = 0.0
    reason: str = ""
    relation: str = ""
    src_hop: int | None = None
    dst_hop: int | None = None


@dataclass
class FlowCoverageResult:
    flow_id: str
    strategy_id: str
    answer: str
    n_critical: int
    n_covered: int
    coverage_ratio: float
    complete: bool
    hop_details: list[HopCoverage] = field(default_factory=list)
    edge_details: list[EdgeCoverage] = field(default_factory=list)
    uncovered_actions: list[str] = field(default_factory=list)
    mode: str = "edge"  # edge | hop_fallback
    required_checklist: list[dict[str, Any]] = field(default_factory=list)
    student_steps_text: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "flow_id": self.flow_id,
            "strategy_id": self.strategy_id,
            "answer": self.answer,
            "n_critical": self.n_critical,
            "n_covered": self.n_covered,
            "coverage_ratio": round(self.coverage_ratio, 4),
            "complete": self.complete,
            "mode": self.mode,
            "uncovered_actions": self.uncovered_actions,
            "hop_details": [asdict(h) for h in self.hop_details],
            "edge_details": [asdict(e) for e in self.edge_details],
            "required_checklist": self.required_checklist,
            "student_steps_text": self.student_steps_text,
        }


@dataclass
class EvidenceFlowProcessScore:
    process_score: float
    mode: str
    selected_flow_id: str
    selected_strategy_id: str
    coverage_ratio: float
    complete: bool
    n_critical: int
    n_covered: int
    per_hop: list[dict[str, Any]]
    missing_steps: list[dict[str, Any]]
    all_flow_coverages: list[dict[str, Any]]
    per_edge: list[dict[str, Any]] = field(default_factory=list)
    required_checklist: list[dict[str, Any]] = field(default_factory=list)
    # required_set：Π 中某一 R* 内各链先各自计分，再按定义取均值
    flow_set_mode: str = ""
    merge_method: str = ""
    per_flow_scores: list[dict[str, Any]] = field(default_factory=list)
    student_steps_text: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "process_score": round(self.process_score, 3),
            "mode": self.mode,
            "flow_set_mode": self.flow_set_mode,
            "merge_method": self.merge_method,
            "per_flow_scores": self.per_flow_scores,
            "student_steps_text": self.student_steps_text,
            "selected_flow_id": self.selected_flow_id,
            "selected_strategy_id": self.selected_strategy_id,
            "coverage_ratio": round(self.coverage_ratio, 4),
            "complete": self.complete,
            "n_critical": self.n_critical,
            "n_covered": self.n_covered,
            "per_hop": self.per_hop,
            "per_edge": self.per_edge,
            "missing_steps": self.missing_steps,
            "all_flow_coverages": self.all_flow_coverages,
            "required_checklist": self.required_checklist,
            "k_i_count": self.n_critical,
            "r_i_count": self.n_covered,
            "l_i_count": max(0, self.n_critical - self.n_covered),
            "verified_count": self.n_covered,
            "half_count": 0,
            "zero_count": max(0, self.n_critical - self.n_covered),
        }


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _has_operation(step: dict[str, Any]) -> bool:
    return bool(str(step.get("action") or "").strip())


def _entity_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        props = x.get("properties") if isinstance(x.get("properties"), dict) else {}
        parts = [
            str(x.get("label") or ""),
            str(x.get("name") or ""),
            str(x.get("value") or ""),
            str(x.get("type") or ""),
            str(props.get("canonical_key") or ""),
            str(props.get("name") or ""),
            str(props.get("detail") or ""),
            str(props.get("value") or ""),
        ]
        return " ".join(p for p in parts if p)
    return str(x)


def _side_blob(step: dict[str, Any], side: str) -> str:
    """抽取使用物(U)或得到物(V)侧文本；side in {uses, produces}。"""
    ev = step.get("evidence") if isinstance(step.get("evidence"), dict) else {}
    items = list(step.get(side) or []) + list((ev or {}).get(side) or [])
    parts = [_entity_text(x) for x in items]
    if side == "produces":
        parts.append(str((ev or {}).get("field_values") or ""))
        for se in (ev or {}).get("screenshot_evidence") or []:
            if isinstance(se, dict):
                parts.append(str(se.get("shows") or se.get("figure") or ""))
            else:
                parts.append(str(se))
        # description 里常含「得到：…」
        desc = str((ev or {}).get("description") or "")
        for marker in ("得到：", "得到:", "获得：", "获得:", "产物：", "产物:"):
            if marker in desc:
                parts.append(desc.split(marker, 1)[-1])
                break
    if side == "uses":
        desc = str((ev or {}).get("description") or "")
        for marker in ("操作对象：", "操作对象:", "使用：", "使用:", "对："):
            if marker in desc:
                parts.append(desc.split(marker, 1)[-1].split("；")[0].split(";")[0])
                break
    # 若该侧为空，不把整段 action 混入（避免 U/V 混叠）
    return _norm(" ".join(p for p in parts if p))


def _action_blob(step: dict[str, Any]) -> str:
    return _norm(str(step.get("action") or ""))


def _extract_tokens_from_text(blob: str) -> dict[str, Any]:
    blob = _norm(blob)
    ips = re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", blob)
    ports = re.findall(r"(?:port\s*[=:＝]?\s*|:)(\d{2,5})\b", blob, flags=re.I)
    ports += re.findall(r"(?:端口|port)\s*[=:＝]?\s*(\d{2,5})", blob, flags=re.I)
    ports += re.findall(r"\b(587|25|110|143|993|995)\b", blob)
    emails = re.findall(r"[\w.+-]+@[\w.-]+\.\w+", blob)
    md5s = re.findall(r"\b[a-f0-9]{32}\b", blob, flags=re.I)
    md5s += re.findall(r"\b[a-f0-9]{8,31}\b", blob, flags=re.I)
    files = re.findall(r"[\w.-]+\.(?:eml|docx|png|jpg|pcap)", blob, flags=re.I)
    passwords: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9_./+-]{4,64}", blob):
        if "@" in tok or tok.replace(".", "").isdigit():
            continue
        if re.search(r"[A-Za-z]", tok) and re.search(r"\d", tok):
            passwords.append(tok.lower())
    return {
        "blob": blob,
        "ips": [x.lower() for x in ips],
        "ports": list({str(p) for p in ports}),
        "emails": [e.lower() for e in emails],
        "md5s": [m.lower() for m in md5s],
        "files": [f.lower() for f in files],
        "passwords": passwords,
    }


def _extract_step_uv(step: dict[str, Any]) -> dict[str, Any]:
    """分侧抽取 U / V / α。"""
    uses_blob = _side_blob(step, "uses")
    prod_blob = _side_blob(step, "produces")
    # 若 produces 空，允许用 action+description 弱补得到物（兼容旧链）
    if not prod_blob:
        ev = step.get("evidence") if isinstance(step.get("evidence"), dict) else {}
        prod_blob = _norm(
            " ".join(
                [
                    str(step.get("action") or ""),
                    str((ev or {}).get("description") or ""),
                ]
            )
        )
    # 若 uses 空，用 action 前半弱补（仍要求 RelOk）
    if not uses_blob:
        uses_blob = _action_blob(step)
    return {
        "has_op": _has_operation(step),
        "action": _action_blob(step),
        "uses": _extract_tokens_from_text(uses_blob),
        "produces": _extract_tokens_from_text(prod_blob),
        "step": step,
    }


def _hop_attrs(hop: dict[str, Any]) -> list[dict[str, str]]:
    attrs = hop.get("attrs")
    if isinstance(attrs, list) and attrs:
        return [a for a in attrs if isinstance(a, dict)]
    if hop.get("field") or hop.get("value"):
        return [{"field": str(hop.get("field") or ""), "value": str(hop.get("value") or "")}]
    return []


def _format_hop_attrs_brief(hop: dict[str, Any], *, limit: int = 220) -> str:
    """把 hop 上多条 attrs 展成 field=value; …，供证据链展示与追溯。"""
    parts: list[str] = []
    for a in _hop_attrs(hop):
        f = str(a.get("field") or "").strip()
        v = str(a.get("value") or "").strip()
        if not v:
            continue
        parts.append(f"{f}={v}" if f else v)
    if not parts and (hop.get("value") or hop.get("field")):
        f = str(hop.get("field") or "").strip()
        v = str(hop.get("value") or "").strip()
        if v:
            parts.append(f"{f}={v}" if f else v)
    return "; ".join(parts)[:limit]


def _hop_value_tokens(hop: dict[str, Any]) -> dict[str, Any]:
    text_parts: list[str] = [
        str(hop.get("entity_type") or ""),
        str(hop.get("layer") or ""),
        str(hop.get("entity_id") or ""),
    ]
    for a in _hop_attrs(hop):
        text_parts.append(str(a.get("value") or ""))
        text_parts.append(str(a.get("field") or ""))
    text = " ".join(text_parts)
    base = _extract_tokens_from_text(text)
    _PROTO_LIKE = {
        "smtp", "tcp", "udp", "http", "https", "imap", "pop3", "dns", "ftp",
    }
    scalars: list[str] = []
    for a in _hop_attrs(hop):
        v = str(a.get("value") or "").strip()
        f = str(a.get("field") or "").lower()
        if not v:
            continue
        vl = v.lower()
        if vl in _PROTO_LIKE or f in {"protocol", "协议"}:
            continue
        if f in {"password", "passwd", "口令", "密码"} or (
            4 <= len(v) <= 64 and " " not in v and "@" not in v and "→" not in v
        ):
            scalars.append(vl)
    concrete = bool(
        base["ips"] or base["ports"] or base["emails"] or base["md5s"] or base["files"] or scalars
    )
    return {
        **base,
        "raw": _norm(text),
        "scalars": scalars,
        "concrete": concrete,
        "entity_type": str(hop.get("entity_type") or ""),
    }


def _hop_needs_match(hop: dict[str, Any]) -> bool:
    layer = str(hop.get("layer") or "")
    if layer == "L1":
        return False
    if layer in _MATCH_LAYERS:
        return True
    et = str(hop.get("entity_type") or "")
    return et in (
        "Email",
        "Credential",
        "DocxArtifact",
        "DocxArtifact/Image",
        "HashDigest",
        "VisualText",
        "PersonBinding",
        "NetworkFlow",
        "SmtpSession",
    )


def _token_overlap(side_tok: dict[str, Any], hop_tok: dict[str, Any]) -> list[str]:
    hits: list[str] = []
    blob = side_tok.get("blob") or ""
    for ip in hop_tok.get("ips") or []:
        if ip in (side_tok.get("ips") or []) or ip in blob:
            hits.append(f"ip:{ip}")
    for p in hop_tok.get("ports") or []:
        if str(p) in (side_tok.get("ports") or []) or str(p) in blob:
            hits.append(f"port:{p}")
    for em in hop_tok.get("emails") or []:
        if em in (side_tok.get("emails") or []) or em in blob:
            hits.append(f"email:{em}")
    for m in hop_tok.get("md5s") or []:
        ml = (m or "").lower()
        if not ml:
            continue
        if ml in (side_tok.get("md5s") or []) or ml in blob:
            hits.append(f"md5:{ml[:8]}")
            continue
        # 截图常截断 MD5：前缀 ≥8 即认
        for sm in side_tok.get("md5s") or []:
            if len(sm) >= 8 and (ml.startswith(sm) or sm.startswith(ml[:32])):
                hits.append(f"md5_prefix:{sm[:8]}")
                break
        else:
            if len(ml) >= 8 and ml[:8] in blob:
                hits.append(f"md5_prefix:{ml[:8]}")
    for f in hop_tok.get("files") or []:
        if f in (side_tok.get("files") or []) or f in blob:
            hits.append(f"file:{f}")
    for s in hop_tok.get("scalars") or []:
        if s and (s in blob or s in (side_tok.get("passwords") or [])):
            hits.append(f"val:{s[:16]}")
    raw = hop_tok.get("raw") or ""
    if raw and len(raw) >= 8 and raw in blob:
        hits.append("raw_span")
    # 地点等短语：hop 中长度≥4 的词元落在 blob 即认（Playa/Carmen/Mexico）
    for tok in re.findall(r"[A-Za-z\u4e00-\u9fff]{4,}", raw):
        tl = tok.lower()
        if tl in {"visualtext", "hashdigest", "attachment", "networkflow", "smtpsession"}:
            continue
        if tl in blob:
            hits.append(f"word:{tl[:16]}")
    return hits


def _soft_entity_match(side_tok: dict[str, Any], hop: dict[str, Any]) -> bool:
    et = str(hop.get("entity_type") or "")
    cues = _SOFT_RESULT_CUES.get(et) or ()
    blob = side_tok.get("blob") or ""
    if any(c in blob for c in cues):
        return True
    if et and _norm(et)[:6] in blob:
        return True
    return False


def _use_blob(step_uv: dict[str, Any]) -> str:
    return _norm(
        " ".join(
            [
                (step_uv.get("uses") or {}).get("blob") or "",
                step_uv.get("action") or "",
            ]
        )
    )


def _is_pcap_or_packet_layer_use(blob: str) -> bool:
    """操作对象为抓包文件 / 数据包层（如 逃逸事件.pcap）。"""
    b = _norm(blob)
    if not b:
        return False
    if ".pcap" in b or "pcapng" in b:
        return True
    cues = (
        "逃逸事件", "抓包文件", "数据包文件", "打开 pcap", "打开pcap",
        "原始数据包", "全部数据包", "packet capture",
    )
    return any(c in b for c in cues)


def use_match(step_uv: dict[str, Any], hop: dict[str, Any]) -> bool:
    hop_tok = _hop_value_tokens(hop)
    if _token_overlap(step_uv["uses"], hop_tok):
        return True
    # 使用物：允许实体软线索（操作对象常是「会话/流/DATA」而非具体终值）
    if _soft_entity_match(step_uv["uses"], hop):
        return True
    if _soft_entity_match({"blob": step_uv["action"]}, hop):
        return True
    et = str(hop.get("entity_type") or "")
    layer = str(hop.get("layer") or "")
    use_blob = _use_blob(step_uv)
    # 逃逸事件.pcap / *.pcap = 数据包层：对齐 L1 Packet
    if _is_pcap_or_packet_layer_use(use_blob) and (
        layer == "L1" or et in {"NetworkPacket", "Packet", "Frame"}
    ):
        return True
    # 对抓包做过滤/Follow：操作对象写 pcap，证据起点常是 L2 流 —— 视为从数据包层选出流
    if _is_pcap_or_packet_layer_use(use_blob) and et == "NetworkFlow":
        a = step_uv.get("action") or ""
        if any(
            c in a
            for c in (
                "过滤", "filter", "display", "follow", "stream", "跟流",
                "打开", "分析", "查看", "五元组", "tcp.port",
            )
        ):
            return True
    # Follow/过滤步常不抄五元组：对 NetworkFlow 在动作含过滤/follow 时放宽 UseMatch
    if et == "NetworkFlow" and hop_tok.get("concrete"):
        a = step_uv.get("action") or ""
        if any(
            c in a
            for c in (
                "follow", "stream", "跟流", "过滤", "filter", "五元组", "tcp.port", "display",
            )
        ):
            return True
    return False


_TERMINAL_ENTITY_TYPES = frozenset(
    {
        "Email",
        "Credential",
        "HashDigest",
        "VisualText",
        "EmailAddress",
    }
)

_FILTER_ACTION_CUES = (
    "过滤", "filter", "display filter", "displayfilter", "tcp.port", "smtp",
)
_FILTERED_LIST_PROD_CUES = (
    "过滤后", "数据包列表", "包列表", "packet_list", "filtered",
    "过滤结果", "命中", "smtp/tcp", "相关数据包", "smtp协议相关",
)
_L2_FLOW_TYPES = frozenset({"NetworkFlow", "Flow", "TcpFlow"})
_L3_SESSION_TYPES = frozenset(
    {"SmtpSession", "Session", "TcpSession", "MailSession", "ProtocolSession"}
)


def _is_filter_action(step_uv: dict[str, Any]) -> bool:
    a = _norm(step_uv.get("action") or "")
    return any(c in a for c in _FILTER_ACTION_CUES)


def _is_filtered_packet_list_prod(step_uv: dict[str, Any]) -> bool:
    """得到「过滤后的数据包列表」一类结果（可推断为 L2 流 / L3 会话）。"""
    blob = _norm((step_uv.get("produces") or {}).get("blob") or "")
    if not blob:
        return False
    if any(c in blob for c in _FILTERED_LIST_PROD_CUES):
        return True
    # 过滤操作 + 得到物仍写数据包/SMTP 包，也视为列表结果
    if _is_filter_action(step_uv) and any(
        c in blob for c in ("数据包", "packet", "smtp", "tcp 包", "tcp包")
    ):
        return True
    return False


def _infer_filter_list_as_l2_l3(step_uv: dict[str, Any], hop: dict[str, Any]) -> bool:
    """过滤→数据包列表：可推测终点为 L2 NetworkFlow 或 L3 Session。"""
    if not _is_filtered_packet_list_prod(step_uv):
        return False
    # 须是过滤语境（动作或得到物已含过滤线索）
    if not (
        _is_filter_action(step_uv)
        or any(c in _norm((step_uv.get("produces") or {}).get("blob") or "") for c in ("过滤", "filter", "filtered"))
    ):
        return False
    et = str(hop.get("entity_type") or "")
    layer = str(hop.get("layer") or "")
    if et in _L2_FLOW_TYPES or layer == "L2":
        return True
    if et in _L3_SESSION_TYPES or layer == "L3":
        return True
    return False


def prod_match(step_uv: dict[str, Any], hop: dict[str, Any]) -> bool:
    """得到物 V 是否覆盖终点对象：优先记号相交；终值/人物类禁止空泛软匹配。"""
    hop_tok = _hop_value_tokens(hop)
    # 过滤得到数据包列表 → 只推断 L2/L3；禁止 word:smtp 等空泛词撞上 L4
    if _is_filtered_packet_list_prod(step_uv):
        concrete = [
            h
            for h in _token_overlap(step_uv["produces"], hop_tok)
            if not str(h).startswith("word:")
        ]
        if concrete:
            return True
        return _infer_filter_list_as_l2_l3(step_uv, hop)
    if _token_overlap(step_uv["produces"], hop_tok):
        return True
    et = str(hop.get("entity_type") or "")
    # 终值/绑定类：有具体值则必须记号相交；无具体值也禁止仅靠 action 软蹭
    if et in _TERMINAL_ENTITY_TYPES:
        if hop_tok.get("concrete"):
            return False
        # 无具体值时，仅允许 produces 侧实体软线索，不允许整句 action 抬分
        return _soft_entity_match(step_uv["produces"], hop)
    if _soft_entity_match(step_uv["produces"], hop):
        return True
    if _soft_entity_match({"blob": step_uv.get("action") or ""}, hop):
        return True
    return False


def rel_ok(action: str, relation: str) -> bool:
    """操作叙述与对象属性 ρ 语义相容。"""
    a = _norm(action)
    rho = _norm(relation).replace(" ", "")
    if not rho:
        # 无关系名：仅要求有操作
        return bool(a)
    cues = _REL_OK.get(rho) or ()
    if cues and any(c in a for c in cues):
        return True
    # 关系名本身出现在叙述中
    if rho and rho in a.replace(" ", ""):
        return True
    # 词典未覆盖的 ρ：允许通用取证操作词，避免全零
    if not cues and any(c in a for c in _REL_OK_GENERIC):
        return True
    return False


def _action_rel_blob(step: dict[str, Any], uv: dict[str, Any] | None = None) -> str:
    uv = uv or _extract_step_uv(step)
    ev = step.get("evidence") if isinstance(step.get("evidence"), dict) else {}
    return " ".join(
        [
            uv.get("action") or "",
            str((ev or {}).get("description") or ""),
            (uv.get("produces") or {}).get("blob") or "",
        ]
    )


# Follow/过滤可见的中间协议边：可被同一步跨过；另存/解码/哈希等不可被 Follow 空盖
_PASSIVE_UNDER_FOLLOW = frozenset(
    {
        "belongstoflow",
        "hassession",
        "hasprotocolevent",
        "insession",
        "belongstosession",
        "aggregatesevent",
        "hassourceevent",
    }
)
_FOLLOW_LIKE = (
    "follow", "stream", "跟流", "追踪流", "跟随", "过滤", "filter", "display filter", "五元组",
)
_OPEN_DOC_LIKE = ("打开", "双击", "docx", "word", "文档", "内嵌", "图片", "png", "image")
_SAVE_EML_LIKE = ("另存", "提取", "导出", "eml", "保存为", "extract", "rfc822", "打开邮件")
_DECODE_LIKE = ("解码", "decode", "base64解", "base 64 解")
_HASH_LIKE = ("md5", "哈希", "hash", "certutil", "散列")


def _action_family(blob: str) -> set[str]:
    a = _norm(blob)
    fam: set[str] = set()
    if any(c in a for c in _FOLLOW_LIKE):
        fam.add("follow")
    if any(c in a for c in _SAVE_EML_LIKE):
        fam.add("eml")
    if any(c in a for c in _DECODE_LIKE):
        fam.add("decode")
    if any(c in a for c in _HASH_LIKE):
        fam.add("hash")
    if any(c in a for c in _OPEN_DOC_LIKE):
        fam.add("open_doc")
    return fam


def effect_achievable(
    step: dict[str, Any],
    path_edges: list[dict[str, Any]],
    *,
    uv: dict[str, Any] | None = None,
) -> bool:
    """操作 α 能否解释由起点经 path_edges 到达终点（可跨多边）。"""
    if not path_edges:
        return False
    uv = uv or _extract_step_uv(step)
    blob = _action_rel_blob(step, uv)
    # 家族只看 action：避免 produces 里配图「Follow 窗口」把「另存 eml」误判成 Follow
    action_only = _norm(uv.get("action") or "")
    fam = _action_family(action_only)
    save_eml_primary = "eml" in fam and any(
        c in action_only
        for c in ("另存", "导出", "保存为", "保存流", "extract", "另存为")
    )

    def _edge_ok(rho_raw: str) -> bool:
        rho = _norm(rho_raw).replace(" ", "")
        # 另存 eml：只解释 DATA→Email（先于 rel_ok，避免配图 Follow 文本误放行）
        if save_eml_primary:
            return rho in {"extractedaseml"}
        if rel_ok(blob, rho):
            return True
        # Follow/过滤：流/会话/协议可见边（单边与多边同一标准）
        if "follow" in fam and rho in _PASSIVE_UNDER_FOLLOW:
            return True
        if "eml" in fam and rho in {"extractedaseml"}:
            return True
        if "decode" in fam and rho in {"decodedbybase64"}:
            return True
        if "hash" in fam and rho in {"hashedas"}:
            return True
        if "open_doc" in fam and rho in {
            "openedasdocx",
            "hasembeddedimage",
            "hasimage",
            "readbyvision",
        }:
            return True
        return False

    return all(_edge_ok(str(e.get("relation") or "")) for e in path_edges)


def edges_on_span(
    edges: list[dict[str, Any]],
    start_i: int,
    end_i: int,
) -> list[dict[str, Any]]:
    """落在子路径 [start_i, end_i] 上的证据边（hop 下标递增的线性/近线性流）。"""
    if start_i >= end_i:
        return []
    return [
        e
        for e in edges
        if int(e["src_index"]) >= start_i and int(e["dst_index"]) <= end_i
    ]


def align_edge(
    step: dict[str, Any],
    src_hop: dict[str, Any],
    relation: str,
    dst_hop: dict[str, Any],
) -> tuple[bool, str]:
    """单边对齐（兼容）：等价于跨度为 1 的子路径覆盖。"""
    if not _has_operation(step):
        return False, "no_op"
    uv = _extract_step_uv(step)
    if not use_match(uv, src_hop):
        return False, "use_miss"
    if not prod_match(uv, dst_hop):
        return False, "prod_miss"
    fake_edge = {"relation": relation}
    if not effect_achievable(step, [fake_edge], uv=uv):
        return False, "rel_miss"
    return True, "edge"


def align_span(
    step: dict[str, Any],
    hops: list[dict[str, Any]],
    start_i: int,
    end_i: int,
    path_edges: list[dict[str, Any]],
) -> tuple[bool, str]:
    """子路径覆盖：UseMatch(起点) ∧ ProdMatch(终点) ∧ EffectOk(起→终)。"""
    if not _has_operation(step):
        return False, "no_op"
    if start_i < 0 or end_i <= start_i or end_i >= len(hops):
        return False, "bad_span"
    if not path_edges:
        return False, "empty_path"
    uv = _extract_step_uv(step)
    if not use_match(uv, hops[start_i]):
        return False, "use_miss"
    if not prod_match(uv, hops[end_i]):
        return False, "prod_miss"
    if not effect_achievable(step, path_edges, uv=uv):
        return False, "effect_miss"
    return True, "span" if len(path_edges) > 1 else "edge"


def find_covering_spans(
    step: dict[str, Any],
    hops: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """为一步枚举可覆盖的子路径；优先较长跨度（同效果下盖住更多边）。"""
    if not _has_operation(step) or not hops or not edges:
        return []
    uv = _extract_step_uv(step)

    def _can_be_start(h: dict[str, Any]) -> bool:
        # L1 不进分母，但可作为子路径起点（pcap ↔ 数据包层）
        if str(h.get("layer") or "") == "L1":
            return use_match(uv, h)
        return _hop_needs_match(h) and use_match(uv, h)

    starts = [i for i, h in enumerate(hops) if _can_be_start(h)]
    ends = [j for j, h in enumerate(hops) if _hop_needs_match(h) and prod_match(uv, h)]
    found: list[dict[str, Any]] = []
    for i in starts:
        for j in ends:
            if j <= i:
                continue
            path = edges_on_span(edges, i, j)
            ok, kind = align_span(step, hops, i, j, path)
            if not ok:
                continue
            found.append(
                {
                    "start_hop": i,
                    "end_hop": j,
                    "n_edges": len(path),
                    "kind": kind,
                    "path_edges": path,
                }
            )
    # 同一步多候选：按覆盖边数降序，再按跨度
    found.sort(key=lambda x: (x["n_edges"], x["end_hop"] - x["start_hop"]), reverse=True)
    return found


def paint_edge_scores_from_spans(
    edges: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    *,
    binary: bool = False,
    prefix_fill: bool = False,
) -> list[dict[str, Any]]:
    """将子路径覆盖落到边上：匹配成功则 start→end 连续子段上每条边记为覆盖。

    binary=True：仅当 use/op/prod 全为 1 时落边，且 edge_score=1（无部分分）。
    prefix_fill=True：若更靠后的边已覆盖，则回填其前缀边（终边命中 ⇒ 路径前缀成立）。
    """
    n = len(edges)
    best: list[dict[str, Any]] = [
        {
            "use_score": 0.0,
            "op_score": 0.0,
            "prod_score": 0.0,
            "edge_score": 0.0,
            "matched_step": None,
            "reason": "",
            "start_hop": None,
            "end_hop": None,
            "span": False,
        }
        for _ in range(n)
    ]
    edge_key = {(int(e["src_index"]), int(e["dst_index"]), _norm(str(e.get("relation") or ""))): i for i, e in enumerate(edges)}

    for sp in spans:
        use_s = float(sp.get("use_score", 1.0) or 0.0)
        op_s = float(sp.get("op_score", 1.0) or 0.0)
        prod_s = float(sp.get("prod_score", 1.0) or 0.0)
        if binary:
            if use_s < 0.999 or op_s < 0.999 or prod_s < 0.999:
                continue
            use_s = op_s = prod_s = 1.0
            score = 1.0
        else:
            # 对象未对齐的 span 不落边
            if use_s < 0.5 or prod_s < 0.5:
                continue
            score = (use_s + op_s + prod_s) / 3.0
            if score <= 0:
                continue
        start_i = int(sp["start_hop"])
        end_i = int(sp["end_hop"])
        ms = sp.get("matched_step")
        reason = str(sp.get("reason") or "")
        path = sp.get("path_edges")
        if not isinstance(path, list):
            path = edges_on_span(edges, start_i, end_i)
        span_flag = len(path) > 1
        for e in path:
            key = (
                int(e["src_index"]),
                int(e["dst_index"]),
                _norm(str(e.get("relation") or "")),
            )
            ei = edge_key.get(key)
            if ei is None:
                # 回退：按下标匹配
                for k, ed in enumerate(edges):
                    if (
                        int(ed["src_index"]) == int(e["src_index"])
                        and int(ed["dst_index"]) == int(e["dst_index"])
                    ):
                        ei = k
                        break
            if ei is None:
                continue
            if score > float(best[ei]["edge_score"] or 0):
                best[ei] = {
                    "use_score": use_s,
                    "op_score": op_s,
                    "prod_score": prod_s,
                    "edge_score": round(score, 4),
                    "matched_step": ms,
                    "reason": reason,
                    "start_hop": start_i,
                    "end_hop": end_i,
                    "span": span_flag,
                }

    if prefix_fill and n:
        covered = [i for i, row in enumerate(best) if float(row.get("edge_score") or 0) >= 0.999]
        if covered:
            donor = best[max(covered)]
            for i in range(0, max(covered) + 1):
                if float(best[i].get("edge_score") or 0) >= 0.999:
                    continue
                best[i] = {
                    "use_score": 1.0,
                    "op_score": 1.0,
                    "prod_score": 1.0,
                    "edge_score": 1.0,
                    "matched_step": donor.get("matched_step"),
                    "reason": f"[prefix_fill] {donor.get('reason') or ''}".strip(),
                    "start_hop": donor.get("start_hop"),
                    "end_hop": donor.get("end_hop"),
                    "span": True,
                }
    return best


def _is_noncritical_side_edge(src: dict[str, Any], relation: str, dst: dict[str, Any]) -> bool:
    """旁路边：不参与 cov 分母（人物绑定等）。"""
    rho = _norm(relation).replace(" ", "")
    src_et = str(src.get("entity_type") or "")
    dst_et = str(dst.get("entity_type") or "")
    # 人物/邮箱绑定：非操作派生主链，不进过程分母
    if rho in {
        "fromperson",
        "usesemailaddress",
        "bindsperson",
        "identifies",
        "hasperson",
        "hassender",
        "hasrecipient",
    }:
        return True
    if rho == "identifies" and src_et == "PersonBinding":
        return True
    # readByVision：画面文字作属性，不要求 OCR/VLM 动作边
    if rho in ("readbyvision", "read_by_vision") or (
        src_et == "DocxArtifact/Image" and dst_et == "VisualText"
    ):
        return True
    return False


_COUNT_Q_RE = re.compile(r"几张|几个|多少个|数量|共计|总共|count", re.I)


def is_count_flow(flow: dict[str, Any]) -> bool:
    """True when the question only asks how many objects exist, not which ones."""
    at = str(flow.get("answer_type") or "").strip().lower()
    if at in {"count", "number", "quantity"}:
        return True
    qt = str(flow.get("question_text") or "")
    return bool(qt and _COUNT_Q_RE.search(qt))


def iter_evidence_edges(flow: dict[str, Any]) -> list[dict[str, Any]]:
    """从 hops[].nexts / relation_to_next 构建 E(π)。两端均须为可计分 hop。"""
    hops = [h for h in (flow.get("hops") or []) if isinstance(h, dict)]
    edges: list[dict[str, Any]] = []
    seen: set[tuple[int, str, int]] = set()
    count_mode = is_count_flow(flow)

    def _add(src_i: int, dst_i: int, relation: str, how: str = "") -> None:
        if src_i < 0 or dst_i < 0 or src_i >= len(hops) or dst_i >= len(hops):
            return
        src, dst = hops[src_i], hops[dst_i]
        if not _hop_needs_match(src) or not _hop_needs_match(dst):
            return
        if src_i == dst_i:
            return
        # A count question only asks how many such objects exist. The terminal
        # attribute edge (hasFileName/hasHost/...) pins one specific instance,
        # which the student is never required to name, so it is not a required edge.
        if count_mode and (
            dst.get("is_attribute") or dst.get("attribute_field")
            or src.get("is_attribute") or src.get("attribute_field")
        ):
            return
        if _is_noncritical_side_edge(src, relation, dst):
            return
        key = (src_i, _norm(relation), dst_i)
        if key in seen:
            return
        seen.add(key)
        edges.append(
            {
                "src_index": src_i,
                "dst_index": dst_i,
                "relation": str(relation or ""),
                "how": str(how or ""),
                "src": src,
                "dst": dst,
            }
        )

    for i, hop in enumerate(hops):
        nexts = hop.get("nexts")
        if isinstance(nexts, list) and nexts:
            for link in nexts:
                if not isinstance(link, dict):
                    continue
                to = link.get("to_hop")
                if not isinstance(to, int):
                    continue
                _add(i, to, str(link.get("relation") or ""), str(link.get("how") or ""))
        for a in _hop_attrs(hop):
            anexts = a.get("nexts")
            if not isinstance(anexts, list):
                continue
            for link in anexts:
                if not isinstance(link, dict):
                    continue
                to = link.get("to_hop")
                if not isinstance(to, int):
                    continue
                _add(i, to, str(link.get("relation") or ""), str(link.get("how") or ""))

    # 兼容仅有 legacy relation_to_next 的缓存 JSON：连到下一可计分 hop
    if not edges:
        for i, hop in enumerate(hops):
            rel = str(hop.get("relation_to_next") or "").strip()
            if not rel:
                continue
            for j in range(i + 1, len(hops)):
                if _hop_needs_match(hops[j]):
                    _add(i, j, rel, str(hop.get("relation_how") or ""))
                    break

    return edges


def _edge_action_label(edge: dict[str, Any]) -> str:
    src = edge["src"]
    dst = edge["dst"]
    rho = edge.get("relation") or "?"
    src_et = src.get("entity_type") or "?"
    dst_et = dst.get("entity_type") or "?"
    return f"应对齐 {src_et} —{rho}→ {dst_et}"


def _match_step_to_edge(
    steps: list[dict[str, Any]],
    edge: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    """兼容单边：若某步的子路径覆盖包含该边则命中。"""
    # 无 hops 上下文时退化为单边 align_edge
    for st in steps:
        if not isinstance(st, dict):
            continue
        ok, kind = align_edge(st, edge["src"], edge.get("relation") or "", edge["dst"])
        if ok:
            return st, kind
    return None, ""


def _rule_spans_for_flow(
    steps: list[dict[str, Any]],
    hops: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """规则侧：各步枚举可覆盖子路径，取每步最长的一条（避免重复刷分）。"""
    spans: list[dict[str, Any]] = []
    for st in steps:
        if not isinstance(st, dict):
            continue
        cands = find_covering_spans(st, hops, edges)
        if not cands:
            continue
        best = cands[0]
        sid = st.get("step")
        spans.append(
            {
                "matched_step": int(sid) if isinstance(sid, int) else sid,
                "start_hop": best["start_hop"],
                "end_hop": best["end_hop"],
                "use_score": 1.0,
                "op_score": 1.0,
                "prod_score": 1.0,
                "reason": f"rule_{best['kind']}",
                "path_edges": best["path_edges"],
            }
        )
    return spans


def _match_step_to_hop_prod_only(
    steps: list[dict[str, Any]],
    hop: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    """退化：无边时仅 ProdMatch（兼容旧 hop 覆盖）。"""
    if str(hop.get("layer") or "") == "L1":
        return None, "skipped_L1"
    best = None
    best_kind = ""
    for st in steps:
        if not isinstance(st, dict) or not _has_operation(st):
            continue
        uv = _extract_step_uv(st)
        if prod_match(uv, hop):
            return st, "hop_fallback"
    return best, best_kind


def _hop_action_label(hop: dict[str, Any]) -> str:
    et = str(hop.get("entity_type") or "Event")
    attrs = _hop_attrs(hop)
    if attrs:
        f = attrs[0].get("field") or ""
        v = str(attrs[0].get("value") or "")[:48]
        if f and v:
            return f"应对齐 {et}.{f}={v}"
        if f:
            return f"应对齐 {et}.{f}"
    return f"应对齐 {hop.get('layer')}:{et}"


def _edge_to_hop_coverage(ec: EdgeCoverage) -> HopCoverage:
    return HopCoverage(
        hop_index=ec.dst_hop,
        layer=ec.dst_layer,
        entity_type=ec.dst_entity_type,
        field=ec.dst_field or ec.relation,
        value=ec.dst_value[:80],
        critical=ec.critical,
        covered=ec.covered,
        matched_step=ec.matched_step,
        matched_action=ec.matched_action,
        match_kind=ec.match_kind,
        hop_score=ec.edge_score,
        reason=ec.reason,
        relation=ec.relation,
        src_hop=ec.src_hop,
        dst_hop=ec.dst_hop,
    )


def _edge_terminal_needles(edge: dict[str, Any]) -> list[str]:
    """从证据边下游节点抽取可在报告中检索的终值片段。"""
    dst = edge.get("dst") if isinstance(edge.get("dst"), dict) else {}
    out: list[str] = []
    seen: set[str] = set()
    for a in _hop_attrs(dst):
        f = str(a.get("field") or "")
        v = str(a.get("value") or "").strip()
        if not v:
            continue
        fl = f.lower()
        if         fl not in {
            "password",
            "hasmd5",
            "md5",
            "path",
            "visualdescription",
            "visual_text",
            "hasfilename",
            "filename",
            "attachmentfilenames",
            "mailsubject",
            "mailbodyexcerpt",
            "body_text",
            "senderaddress",
            "recipientaddress",
            "emailaddress",
        } and f not in {
            "password",
            "hasMd5",
            "visualDescription",
            "mailBodyExcerpt",
            "hasFileName",
            "mailSubject",
            "senderAddress",
            "recipientAddress",
        }:
            continue
        for piece in [v]:
            if v.startswith("[") and v.endswith("]"):
                try:
                    import json as _json

                    arr = _json.loads(v)
                    if isinstance(arr, list):
                        for x in arr:
                            s = str(x).strip()
                            if len(s) >= 4 and s.lower() not in seen:
                                seen.add(s.lower())
                                out.append(s)
                        continue
                except Exception:  # noqa: BLE001
                    pass
            s = piece.strip()
            if len(s) < 4:
                continue
            key = s.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(s)
            if "md5" in fl:
                core = "".join(c for c in s.lower() if c in "0123456789abcdef")
                if len(core) >= 8 and core[:8] not in seen:
                    seen.add(core[:8])
                    out.append(core[:8])
    return out


def normalize_span_hops(
    start_h: int,
    end_h: int,
    n_hops: int,
) -> tuple[int, int] | None:
    """兼容 LLM 常见 hop 下标写法：0/1 基、end=n_hops 越界。

    合法条件：0 <= start < end < n_hops（与 hops 列表下标一致）。
    """
    if n_hops <= 1:
        return None

    def _ok(s: int, e: int) -> bool:
        return 0 <= s < e < n_hops

    if _ok(start_h, end_h):
        return start_h, end_h
    # 1-based 闭区间写成 end==n_hops
    if _ok(start_h, end_h - 1):
        return start_h, end_h - 1
    # 整体按 1-based → 0-based
    if _ok(start_h - 1, end_h - 1):
        return start_h - 1, end_h - 1
    if _ok(start_h - 1, end_h - 2):
        return start_h - 1, end_h - 2
    return None


def explain_uncovered_report_edge(
    edge: dict[str, Any],
    *,
    report_text: str | None,
    llm_spans: list[dict[str, Any]] | None,
) -> str:
    """为报告直判未盖边生成可读原因（区分漏召回 vs 报告未见终值）。"""
    rel = str(edge.get("relation") or "")
    dst_t = str((edge.get("dst") or {}).get("entity_type") or "") if isinstance(edge.get("dst"), dict) else ""
    spans = [s for s in (llm_spans or []) if isinstance(s, dict)]
    if not spans:
        base = f"未匹配：模型未输出覆盖本流的有效 span（边 {rel}→{dst_t}）"
    else:
        ranges = []
        for s in spans:
            try:
                ranges.append(f"{int(s['start_hop'])}→{int(s['end_hop'])}")
            except (KeyError, TypeError, ValueError):
                continue
        base = (
            f"未匹配：已有 span[{', '.join(ranges) or '?'}] 未覆盖本边 "
            f"{rel}→{dst_t}"
        )
    needles = _edge_terminal_needles(edge)
    blob = str(report_text or "")
    blob_l = blob.lower()
    if needles and blob:
        hits = [n for n in needles if n.lower() in blob_l]
        # 长正文摘录：再用实词片段检索，避免 OCR 微调导致整句 miss
        if not hits:
            for n in needles:
                if len(n) < 24:
                    continue
                toks = [
                    t.strip(".:;!?'\"()[]")
                    for t in n.replace(",", " ").split()
                    if len(t.strip(".:;!?'\"()[]")) >= 5
                ]
                tok_hits = [t for t in toks if t.lower() in blob_l]
                if len(tok_hits) >= 2 or (len(tok_hits) >= 1 and any(len(t) >= 8 for t in tok_hits)):
                    hits = tok_hits[:2]
                    break
        if hits:
            shown = "、".join(f"「{h[:48]}」" for h in hits[:2])
            base += f"；报告中可检索到 {shown}（疑似漏召回，非报告缺证据）"
        else:
            shown = "、".join(f"「{n[:48]}」" for n in needles[:2])
            base += f"；报告中未直接检出终值 {shown}"
    elif not needles:
        base += "；本边无具体终值字段可核验"
    return base


def _steps_text_blob(steps: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for st in steps:
        if not isinstance(st, dict):
            continue
        parts.append(str(st.get("action") or ""))
        ev = st.get("evidence") if isinstance(st.get("evidence"), dict) else {}
        for key in ("description", "reference"):
            parts.append(str(ev.get(key) or ""))
        for prod in ev.get("produces") or []:
            if isinstance(prod, dict):
                parts.append(str(prod.get("label") or ""))
                props = prod.get("properties") if isinstance(prod.get("properties"), dict) else {}
                parts.append(str(props.get("detail") or ""))
    return "\n".join(parts)


def explain_uncovered_gamma_edge(
    edge: dict[str, Any],
    *,
    steps: list[dict[str, Any]],
    llm_spans: list[dict[str, Any]] | None,
    checklist_item: dict[str, Any] | None = None,
) -> str:
    """为 Γ 对照未盖边生成可读原因（区分 span 未延伸 vs 旁路命中终值）。"""
    rel = str(edge.get("relation") or "")
    dst = edge.get("dst") if isinstance(edge.get("dst"), dict) else {}
    dst_t = str(dst.get("entity_type") or "")
    required_op = str((checklist_item or {}).get("required_op") or "").strip()
    how = str((checklist_item or {}).get("how_student_gets_result") or "").strip()

    spans = [s for s in (llm_spans or []) if isinstance(s, dict)]
    if not spans:
        base = f"模型未输出覆盖本流的有效 span（边 {rel}→{dst_t}）"
    else:
        ranges: list[str] = []
        for s in spans:
            try:
                ranges.append(f"{int(s['start_hop'])}→{int(s['end_hop'])}")
            except (KeyError, TypeError, ValueError):
                continue
        si = int(edge.get("src_index", edge.get("src", {}).get("index", -1)))
        di = int(edge.get("dst_index", edge.get("dst", {}).get("index", -1)))
        in_span = False
        for s in spans:
            try:
                sh, eh = int(s["start_hop"]), int(s["end_hop"])
                if sh <= si and di <= eh:
                    in_span = True
                    break
            except (KeyError, TypeError, ValueError):
                continue
        if in_span:
            base = (
                f"模型 span[{', '.join(ranges) or '?'}] 与边 {rel}→{dst_t} hop 范围重叠，"
                "但未判定多步联合覆盖本边"
            )
        else:
            base = (
                f"已有 span[{', '.join(ranges) or '?'}] 未单独覆盖本边 "
                f"{rel}→{dst_t}（子链可仅为一条边，可由多步联合满足）"
            )

    needles = _edge_terminal_needles(edge)
    blob = _steps_text_blob(steps)
    blob_l = blob.lower()
    if needles and blob:
        hits = [n for n in needles if n.lower() in blob_l]
        if not hits:
            for n in needles:
                toks = [
                    t.strip(".:;!?'\"()[]，,")
                    for t in n.replace(",", " ").replace("，", " ").split()
                    if len(t.strip(".:;!?'\"()[]，,")) >= 5
                ]
                tok_hits = [t for t in toks if t.lower() in blob_l]
                if len(tok_hits) >= 2 or (len(tok_hits) >= 1 and any(len(t) >= 8 for t in tok_hits)):
                    hits = tok_hits[:2]
                    break
        if hits:
            shown = "、".join(f"「{h[:48]}」" for h in hits[:2])
            base += (
                f"；Γ 中可见终值 {shown}，但未形成满足本边语义的连续子链"
                "（可能走了旁路，如从邮件/地图读地点而非 docx 内嵌图 OCR）"
            )
        else:
            shown = "、".join(f"「{n[:48]}」" for n in needles[:2])
            base += f"；Γ 中未见从 docx/附件提取并得到终值 {shown} 的步骤"
    elif not needles:
        base += "；本边无具体终值字段可核验"

    if required_op:
        base += f"。本边要求：{required_op}"
    elif how:
        base += f"。参照：{how[:120]}"
    return base


def _hasimage_terminal_satisfied(
    steps: list[dict[str, Any]],
    edge: dict[str, Any],
) -> bool:
    """hasImage：须见嵌入图文件（path 基名）且地点文字在 Γ 出现（可部分匹配）。"""
    dst = edge.get("dst") if isinstance(edge.get("dst"), dict) else {}
    path_val = ""
    visual_val = ""
    for a in _hop_attrs(dst):
        f = str(a.get("field") or "").lower()
        v = str(a.get("value") or "").strip()
        if f == "path" and v:
            path_val = v
        elif f in {"visual_text", "visualdescription"} and v:
            visual_val = v
    blob = _steps_text_blob(steps).lower()
    if not blob:
        return False
    base = path_val.rsplit("/", 1)[-1].strip().lower() if path_val else ""
    path_ok = bool(base and base in blob)
    if not path_ok:
        return False
    if not visual_val:
        return True
    if _needle_hits_in_blob(visual_val, blob):
        return True
    toks = [
        t.strip(".:;!?'\"()[]，,")
        for t in visual_val.replace(",", " ").replace("，", " ").split()
        if len(t.strip(".:;!?'\"()[]，,")) >= 5
    ]
    return any(t.lower() in blob for t in toks)


def _terminal_needles_present_in_steps(
    steps: list[dict[str, Any]],
    edge: dict[str, Any],
    *,
    matched_step: int | None = None,
) -> bool:
    """终边属性是否出现在 Γ（优先 matched 步，否则整链）。"""
    rel = re.sub(r"[^a-z0-9]", "", str(edge.get("relation") or "").lower())
    if rel == "hasimage":
        return _hasimage_terminal_satisfied(steps, edge)
    needles = _edge_terminal_needles(edge)
    if not needles:
        return True
    scoped = steps
    if matched_step is not None:
        scoped = [
            st for st in steps
            if isinstance(st, dict) and int(st.get("step") or -1) == int(matched_step)
        ] or steps
    blob = _steps_text_blob(scoped).lower()
    if not blob:
        return False
    for n in needles:
        if _needle_hits_in_blob(str(n), blob):
            return True
    return False


def _step_blob(step: dict[str, Any]) -> str:
    if not isinstance(step, dict):
        return ""
    ev = step.get("evidence") if isinstance(step.get("evidence"), dict) else {}
    parts = [
        str(step.get("action") or ""),
        str(step.get("obtains") or step.get("produces") or ""),
        str(ev.get("description") or ""),
    ]
    return _norm(" ".join(parts))


def _first_step_matching(
    steps: list[dict[str, Any]],
    cues: tuple[str, ...],
    *,
    prefer_action: bool = True,
) -> int | None:
    for st in steps:
        if not isinstance(st, dict):
            continue
        action = _norm(str(st.get("action") or "")).lower()
        blob = _step_blob(st).lower()
        text = action if (prefer_action and action) else blob
        if any(c.lower() in text for c in cues):
            sid = st.get("step")
            if isinstance(sid, int):
                return sid
    return None


def _first_step_outlook_eml(steps: list[dict[str, Any]]) -> int | None:
    for st in steps:
        if not isinstance(st, dict):
            continue
        action = _norm(str(st.get("action") or "")).lower()
        if ("outlook" in action or "邮件客户端" in action) and (
            "eml" in action or "邮件" in action
        ):
            sid = st.get("step")
            if isinstance(sid, int):
                return sid
    return None


def _needle_hits_in_blob(needle: str, blob: str) -> bool:
    nl = str(needle or "").strip().lower()
    if not nl or not blob:
        return False
    if nl in blob:
        return True
    if "/" in nl or "\\" in nl:
        base = re.split(r"[/\\]", nl)[-1].strip()
        if base and len(base) >= 4 and base in blob:
            return True
    parts = [
        p.strip()
        for p in re.split(r"[、,，]|\band\b", nl)
        if len(p.strip()) >= 4
    ]
    if len(parts) >= 2:
        return all(p in blob for p in parts)
    toks = [
        t.strip(".:;!?'\"()[]，,")
        for t in nl.replace(",", " ").replace("，", " ").split()
        if len(t.strip(".:;!?'\"()[]，,")) >= 5
    ]
    tok_hits = [t for t in toks if t in blob]
    return len(tok_hits) >= 2 or (len(tok_hits) >= 1 and any(len(t) >= 8 for t in tok_hits))


def _first_step_explicit_base64_decode(steps: list[dict[str, Any]]) -> int | None:
    """须为明确的 Base64 解码操作，不能是 Follow 里「看到 Base64 凭据」。"""
    decode_verbs = ("解码", "decode", "base64解", "base 64 解", "进行base64")
    for st in steps:
        if not isinstance(st, dict):
            continue
        action = _norm(str(st.get("action") or "")).lower()
        if not any(v in action for v in decode_verbs):
            continue
        # 「含 AUTH LOGIN Base64 凭据」= 看见编码串，不是解码
        if "base64" in action and not any(
            v in action for v in ("解码", "decode", "base64解")
        ):
            continue
        sid = st.get("step")
        if isinstance(sid, int):
            return sid
    return None


def _password_read_via_outlook_without_decode(steps: list[dict[str, Any]]) -> bool:
    """从邮件客户端直接读口令、且无解码步 → 不能覆盖 decodedByBase64。"""
    has_outlook_pwd = False
    for st in steps:
        if not isinstance(st, dict):
            continue
        action = _norm(str(st.get("action") or "")).lower()
        if ("outlook" in action or "邮件客户端" in action or "邮件窗口" in action) and (
            "口令" in action or "密码" in action or "password" in action
        ):
            has_outlook_pwd = True
            break
    return has_outlook_pwd and _first_step_explicit_base64_decode(steps) is None


def _gamma_multi_step_covers_edge(
    steps: list[dict[str, Any]],
    edge: dict[str, Any],
    checklist_item: dict[str, Any] | None = None,
) -> tuple[bool, str, list[int]]:
    """Γ 多步联合覆盖单边：终值在整链出现 + 各步操作线索满足该边语义。"""
    if not steps:
        return False, "", []
    if not _terminal_needles_present_in_steps(steps, edge, matched_step=None):
        return False, "", []

    rel = re.sub(r"[^a-z0-9]", "", str(edge.get("relation") or "").lower())
    ref_steps: list[int] = []

    if rel == "extractedaseml":
        s_save = _first_step_matching(
            steps,
            (
                "save follow stream as",
                "另存为 .eml",
                "另存为.eml",
                "另存为 eml",
                "save follow stream",
            ),
            prefer_action=True,
        )
        s_open = _first_step_outlook_eml(steps)
        if s_save and s_open:
            ref_steps = sorted({s_save, s_open})
            return (
                True,
                f"多步覆盖（步{'、'.join(map(str, ref_steps))}）：另存/导出 eml 后于邮件客户端打开并读到终值",
                ref_steps,
            )
        return False, "", []

    if rel == "decodedbybase64":
        if _password_read_via_outlook_without_decode(steps):
            return False, "", []
        s_dec = _first_step_explicit_base64_decode(steps)
        if not s_dec:
            return False, "", []
        s_b64 = _first_step_matching(
            steps,
            ("auth login", "auth", "334", "base64 凭据", "base64凭据"),
            prefer_action=True,
        )
        ref_steps = sorted({x for x in (s_b64, s_dec) if x})
        if not ref_steps:
            ref_steps = [s_dec]
        return (
            True,
            f"多步覆盖（步{'、'.join(map(str, ref_steps))}）：对 AUTH Base64 执行解码得到口令",
            ref_steps,
        )

    if rel == "hashedas":
        s_hash = _first_step_matching(
            steps,
            ("md5", "hash", "哈希", "certutil", "get-filehash", "散列"),
        )
        if s_hash:
            return (
                True,
                f"多步覆盖（步{s_hash}）：对目标文件/图片计算哈希并得到终值",
                [s_hash],
            )
        return False, "", []

    if rel == "openedasdocx":
        s_open = _first_step_matching(steps, ("打开", "docx", "word", "文档", "解压"))
        if s_open:
            return True, f"多步覆盖（步{s_open}）：打开 docx/文档", [s_open]
        return False, "", []

    if rel == "hasimage":
        s_doc = _first_step_matching(
            steps, ("docx", "word", "文档", "word/media", "嵌图", "嵌入")
        )
        s_img = _first_step_matching(
            steps,
            ("image1.png", "word/media", ".png", "image", "嵌图", "提取图"),
            prefer_action=True,
        )
        if not s_img:
            s_img = _first_step_matching(
                steps, ("图片", "image", "ocr", "读图", "media"), prefer_action=True
            )
        if s_doc and s_img and _hasimage_terminal_satisfied(steps, edge):
            ref_steps = sorted({s_doc, s_img})
            return (
                True,
                f"多步覆盖（步{'、'.join(map(str, ref_steps))}）：docx 已落地且嵌入图 image 已提取/落盘，地点文字在 Γ 出现",
                ref_steps,
            )
        return False, "", []

    if rel == "hasembeddedimage":
        s_doc = _first_step_matching(steps, ("docx", "word", "文档", "word/media", "嵌图", "嵌入"))
        s_img = _first_step_matching(steps, ("图片", "image", "ocr", "读图", "media", ".png"))
        if s_doc and s_img:
            ref_steps = sorted({s_doc, s_img})
            return (
                True,
                f"多步覆盖（步{'、'.join(map(str, ref_steps))}）：从 docx/附件侧打开或读取嵌入图",
                ref_steps,
            )
        return False, "", []

    required = str((checklist_item or {}).get("required_op") or "").strip()
    if required:
        blob = _steps_text_blob(steps).lower()
        cues = [c.strip() for c in re.split(r"[，,；;、/]", required) if len(c.strip()) >= 2]
        if cues and all(any(c.lower() in blob for c in (cue,)) for cue in cues[:3]):
            return True, f"多步覆盖：Γ 各步合起来满足「{required[:80]}」且终值已出现", []

    return False, "", []


def _promote_multi_step_edge_coverage(
    edges: list[dict[str, Any]],
    painted: list[dict[str, Any]],
    steps: list[dict[str, Any]],
    checklist_by_ei: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    """将 Γ 多步联合满足的单边提升到 painted（子链可仅一条边）。"""
    out = [dict(r) for r in painted]
    while len(out) < len(edges):
        out.append(
            {
                "use_score": 0.0,
                "op_score": 0.0,
                "prod_score": 0.0,
                "edge_score": 0.0,
                "matched_step": None,
                "reason": "",
            }
        )
    for ei, edge in enumerate(edges):
        if float(out[ei].get("edge_score") or 0) >= 0.999:
            continue
        ok, reason, ref_steps = _gamma_multi_step_covers_edge(
            steps, edge, checklist_by_ei.get(ei) or {}
        )
        if not ok:
            continue
        src, dst = edge.get("src"), edge.get("dst")
        sh = int(edge.get("src_index") if edge.get("src_index") is not None else (src or {}).get("index", 0))
        eh = int(edge.get("dst_index") if edge.get("dst_index") is not None else (dst or {}).get("index", 0))
        out[ei] = {
            "use_score": 1.0,
            "op_score": 1.0,
            "prod_score": 1.0,
            "edge_score": 1.0,
            "matched_step": ref_steps[-1] if ref_steps else out[ei].get("matched_step"),
            "reason": reason,
            "start_hop": sh,
            "end_hop": eh,
            "span": False,
            "multi_step": True,
            "ref_steps": ref_steps,
        }
    return out


def _apply_uncovered_overrides_to_painted(
    edges: list[dict[str, Any]],
    painted: list[dict[str, Any]],
    uncovered_items: list[dict[str, Any]],
    *,
    steps: list[dict[str, Any]] | None = None,
    checklist_by_ei: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """将 LLM uncovered 列表落到 painted 行（强制 0 分 + 保留 LLM reason）。"""
    _ = steps, checklist_by_ei
    if not uncovered_items:
        return painted
    out = [dict(r) for r in painted]
    while len(out) < len(edges):
        out.append(
            {
                "use_score": 0.0,
                "op_score": 0.0,
                "prod_score": 0.0,
                "edge_score": 0.0,
                "matched_step": None,
                "reason": "",
            }
        )
    for item in uncovered_items:
        if not isinstance(item, dict):
            continue
        eid = str(item.get("edge_id") or "").strip()
        ei: int | None = None
        if eid.startswith("e") and eid[1:].isdigit():
            ei = int(eid[1:])
        elif eid.isdigit():
            ei = int(eid)
        if ei is None or ei < 0 or ei >= len(edges):
            continue
        if float(out[ei].get("edge_score") or 0) >= 0.999:
            continue
        reason = str(item.get("reason") or "").strip()
        out[ei] = {
            "use_score": 0.0,
            "op_score": 0.0,
            "prod_score": 0.0,
            "edge_score": 0.0,
            "matched_step": None,
            "reason": reason or out[ei].get("reason") or "",
            "start_hop": None,
            "end_hop": None,
            "span": False,
        }
    return out


def _finalize_painted_row(
    row: dict[str, Any],
    *,
    edge: dict[str, Any],
    steps: list[dict[str, Any]],
) -> dict[str, Any]:
    """LLM scores are authoritative; no rule-based score coercion/override."""
    _ = edge, steps
    return dict(row)


def cover_flow_by_steps(
    flow: dict[str, Any],
    steps: list[dict[str, Any]],
    *,
    edge_aligner: Any | None = None,
    report_text: str | None = None,
    question_text: str | None = None,
    **_ignored: Any,
) -> FlowCoverageResult:
    """用全局 Γ（或融合报告）对证据流做子路径覆盖；一步可跨多节点，覆盖落到边上。"""
    steps = [st for st in steps if isinstance(st, dict)]
    hops = [h for h in (flow.get("hops") or []) if isinstance(h, dict)]
    edges = iter_evidence_edges(flow)

    if edges:
        edge_details: list[EdgeCoverage] = []
        n_crit = 0
        score_sum = 0.0
        uncovered: list[str] = []
        painted: list[dict[str, Any]] | None = None
        mode = "edge_span"
        llm_spans_for_explain: list[dict[str, Any]] = []
        llm_uncovered_reasons: dict[str, str] = {}
        student_steps_text = ""

        qtext = str(
            question_text
            or flow.get("question_text")
            or _ignored.get("question_text")
            or ""
        )[:240]
        flow_meta = {
            "flow_id": str(flow.get("flow_id") or ""),
            "answer": str(flow.get("answer") or ""),
            "answer_field": str(flow.get("answer_field") or ""),
            "rationale": str(flow.get("rationale") or "")[:400],
            "question_text": qtext,
            "chain": str(flow.get("chain") or "")[:800],
            "reference_procedure": str(flow.get("reference_procedure") or "")[:600],
            "count_mode": bool(is_count_flow(flow)),
        }
        frozen_steps = flow.get("reference_steps")
        if isinstance(frozen_steps, list) and frozen_steps:
            flow_meta["reference_steps"] = frozen_steps

        checklist_by_ei: dict[int, dict[str, Any]] = {}
        try:
            from .evidence_flow_llm_align import resolve_checklist_for_judge

            judge_checklist = resolve_checklist_for_judge(
                hops,
                edges,
                flow_meta,
                llm_config=getattr(edge_aligner, "llm_config", None),
            )
            for it in judge_checklist:
                if not isinstance(it, dict):
                    continue
                eid = str(it.get("edge_id") or "")
                if eid.startswith("e") and eid[1:].isdigit():
                    checklist_by_ei[int(eid[1:])] = it
        except Exception:
            checklist_by_ei = {}

        def _finish_llm_painted(
            base: list[dict[str, Any]],
            uncovered_items: list[dict[str, Any]],
        ) -> list[dict[str, Any]]:
            """仅落 LLM 的 uncovered 列表，不做规则提升或终值复核。"""
            return _apply_uncovered_overrides_to_painted(
                edges, base, uncovered_items
            )

        # 优先：融合报告直判（跳过过程链）
        if (
            report_text
            and edge_aligner is not None
            and hasattr(edge_aligner, "judge_flow_spans_from_report")
        ):
            try:
                raw = edge_aligner.judge_flow_spans_from_report(
                    report_text, hops, edges, flow_meta=flow_meta
                )
                if isinstance(raw, dict):
                    llm_spans_for_explain = list(raw.get("spans") or [])
                    student_steps_text = str(
                        raw.get("student_steps_text")
                        or raw.get("student_steps")
                        or ""
                    ).strip()
                    for item in raw.get("uncovered") or []:
                        if not isinstance(item, dict):
                            continue
                        eid = str(item.get("edge_id") or "").strip()
                        reason = str(item.get("reason") or "").strip()
                        if eid and reason:
                            llm_uncovered_reasons[eid] = reason
                else:
                    llm_spans_for_explain = list(raw or [])
                # 匹配成功 = 子段整段覆盖；边分只取 0/1
                painted = paint_edge_scores_from_spans(
                    edges, llm_spans_for_explain, binary=True, prefix_fill=False
                )
                painted = _finish_llm_painted(
                    painted,
                    raw.get("uncovered") or [] if isinstance(raw, dict) else [],
                )
                mode = "llm_span_report"
            except ValueError:
                # JSON 解析失败等：向上报错，不静默回退
                raise
            except Exception:  # noqa: BLE001
                painted = None
                llm_spans_for_explain = []
                llm_uncovered_reasons = {}
        # 子路径覆盖仅由 LLM 判定；规则兜底已禁用
        if painted is None and edge_aligner is not None and hasattr(edge_aligner, "judge_flow_spans"):
            try:
                judgment = edge_aligner.judge_flow_spans(
                    steps, hops, edges, flow_meta=flow_meta
                )
                if isinstance(judgment, dict):
                    llm_spans_for_explain = list(judgment.get("spans") or [])
                    student_steps_text = str(
                        judgment.get("student_steps_text")
                        or judgment.get("student_steps")
                        or ""
                    ).strip()
                    for item in judgment.get("uncovered") or []:
                        if not isinstance(item, dict):
                            continue
                        eid = str(item.get("edge_id") or "").strip()
                        reason = str(item.get("reason") or "").strip()
                        if eid and reason:
                            llm_uncovered_reasons[eid] = reason
                else:
                    # 向后兼容：旧版返回 list
                    llm_spans_for_explain = list(judgment or [])
                painted = paint_edge_scores_from_spans(
                    edges, llm_spans_for_explain, binary=True, prefix_fill=False
                )
                painted = _finish_llm_painted(
                    painted,
                    judgment.get("uncovered") or []
                    if isinstance(judgment, dict)
                    else [],
                )
                mode = "llm_span"
            except ValueError:
                # JSON 解析失败等：向上报错，不静默回退
                raise
            except Exception:  # noqa: BLE001
                painted = None
        if painted is None and edge_aligner is not None and hasattr(edge_aligner, "judge_edges"):
            try:
                llm_rows = edge_aligner.judge_edges(steps, edges)
                painted = []
                for row in llm_rows or []:
                    painted.append(
                        {
                            "use_score": float((row or {}).get("use_score") or 0),
                            "op_score": float((row or {}).get("op_score") or 0),
                            "prod_score": float((row or {}).get("prod_score") or 0),
                            "edge_score": float((row or {}).get("edge_score") or 0),
                            "matched_step": (row or {}).get("matched_step"),
                            "reason": str((row or {}).get("reason") or ""),
                            "start_hop": None,
                            "end_hop": None,
                            "span": False,
                        }
                    )
                mode = "llm_edge"
            except Exception:  # noqa: BLE001
                painted = None
        if painted is None:
            raise RuntimeError(
                "edge coverage requires an LLM aligner; rule-based coverage fallback is disabled"
            )

        step_by_id: dict[int, dict[str, Any]] = {}
        for st in steps:
            sid = st.get("step")
            if isinstance(sid, int):
                step_by_id[sid] = st

        # 参考步骤清单（复用上文 LLM/frozen checklist_by_ei）
        checklist: list[dict[str, Any]] = list(checklist_by_ei.values())

        for ei, edge in enumerate(edges):
            src, dst = edge["src"], edge["dst"]
            sattrs = _hop_attrs(src)
            dattrs = _hop_attrs(dst)
            row = painted[ei] if ei < len(painted) else {}
            if mode.startswith("llm"):
                row = _finalize_painted_row(row, edge=edge, steps=steps)
                if ei < len(painted):
                    painted[ei] = row
            use_s = float(row.get("use_score") or 0.0)
            op_s = float(row.get("op_score") or 0.0)
            prod_s = float(row.get("prod_score") or 0.0)
            edge_score = float(
                row.get("edge_score")
                if row.get("edge_score") is not None
                else ((use_s + op_s + prod_s) / 3.0)
            )
            ms = row.get("matched_step")
            matched: dict[str, Any] | None = None
            if isinstance(ms, int) and ms in step_by_id:
                matched = step_by_id[ms]
            elif edge_score > 0:
                matched = {"step": ms, "action": str(row.get("reason") or "")}
            span_flag = bool(row.get("span"))
            sh, eh = row.get("start_hop"), row.get("end_hop")
            if edge_score >= 0.999:
                kind = (
                    "llm_span"
                    if mode.startswith("llm")
                    else ("span" if span_flag else "edge")
                )
            elif edge_score > 0:
                kind = "llm_partial" if mode.startswith("llm") else "span_partial"
            else:
                kind = "uncovered"
            reason = str(row.get("reason") or kind)
            if edge_score <= 0 and mode in {"llm_span_report", "llm_span"}:
                llm_miss = (
                    llm_uncovered_reasons.get(f"e{ei}")
                    or llm_uncovered_reasons.get(str(ei))
                )
                if llm_miss:
                    reason = llm_miss
                else:
                    rel = str(edge.get("relation") or "")
                    dst_t = str((edge.get("dst") or {}).get("entity_type") or "")
                    reason = (
                        f"模型未在 spans 中覆盖边 {rel}→{dst_t}，"
                        "也未在 uncovered 中给出原因"
                    )
            elif sh is not None and eh is not None and edge_score > 0:
                reason = f"[span {sh}→{eh}] {reason}"
            if edge_score > 0:
                reason = f"[U{use_s:g}/O{op_s:g}/P{prod_s:g}→{edge_score:.2f}] 已覆盖：{reason}"
            else:
                reason = f"[U{use_s:g}/O{op_s:g}/P{prod_s:g}→{edge_score:.2f}] 未覆盖：{reason}"
            n_crit += 1
            score_sum += edge_score
            covered = edge_score >= 0.999
            if edge_score <= 0:
                uncovered.append(_edge_action_label(edge))
            cl = checklist_by_ei.get(ei) or {}
            ec = EdgeCoverage(
                edge_index=ei,
                src_hop=int(edge["src_index"]),
                dst_hop=int(edge["dst_index"]),
                relation=str(edge.get("relation") or ""),
                src_layer=str(src.get("layer") or ""),
                dst_layer=str(dst.get("layer") or ""),
                src_entity_type=str(src.get("entity_type") or ""),
                dst_entity_type=str(dst.get("entity_type") or ""),
                src_field=str((sattrs[0].get("field") if sattrs else "") or ""),
                dst_field=str((dattrs[0].get("field") if dattrs else "") or ""),
                src_value=_format_hop_attrs_brief(src, limit=220),
                dst_value=_format_hop_attrs_brief(dst, limit=220),
                critical=True,
                covered=covered,
                matched_step=int(matched["step"])
                if matched and isinstance(matched.get("step"), int)
                else None,
                matched_action=str((matched or {}).get("action") or ""),
                match_kind=kind,
                edge_score=round(edge_score, 4),
                reason=reason,
                use_score=round(use_s, 4),
                op_score=round(op_s, 4),
                prod_score=round(prod_s, 4),
                required_op=str(cl.get("required_op") or ""),
                how_student_gets_result=str(cl.get("how_student_gets_result") or ""),
            )
            edge_details.append(ec)

        ratio = (score_sum / n_crit) if n_crit else 0.0
        n_cov = sum(1 for e in edge_details if e.edge_score >= 0.999)
        return FlowCoverageResult(
            flow_id=str(flow.get("flow_id") or ""),
            strategy_id=str(flow.get("strategy_id") or ""),
            answer=str(flow.get("answer") or ""),
            n_critical=n_crit,
            n_covered=n_cov,
            coverage_ratio=ratio,
            complete=bool(n_crit > 0 and n_cov == n_crit),
            hop_details=[_edge_to_hop_coverage(e) for e in edge_details],
            edge_details=edge_details,
            uncovered_actions=uncovered,
            mode=mode,
            required_checklist=checklist,
            student_steps_text=student_steps_text,
        )

    raise RuntimeError(
        "evidence flow has no scoreable edges; hop-level rule fallback is disabled"
    )


def aggregate_unique_edge_process(
    per_q: list[dict[str, Any]],
) -> dict[str, Any]:
    """整卷过程分：对 π*_i 边按 scoring_edge_key 去重后，按边分求和。

    每条唯一边取各题中的最大 edge_score（部分分保留）；
    process_rate = Σ edge_score / |唯一边|。
    """
    from .evidence_flow_llm_align import scoring_edge_key_from_coverage_row

    book: dict[str, dict[str, Any]] = {}
    for q in per_q:
        if not isinstance(q, dict):
            continue
        qi = int(q.get("index") or 0)
        breakdown = (
            q.get("formal_breakdown")
            or q.get("evidence_flow_coverage")
            or ((q.get("agent_outputs") or {}).get("scoring") or {}).get("formal_breakdown")
            or {}
        )
        rows = breakdown.get("per_edge") or []
        if not rows:
            for h in breakdown.get("per_hop") or []:
                if not isinstance(h, dict):
                    continue
                key = scoring_edge_key_from_coverage_row(
                    {
                        "src_entity_type": "",
                        "relation": str(h.get("relation") or "hop"),
                        "dst_entity_type": str(h.get("entity_type") or ""),
                        "dst_value": str(h.get("value") or ""),
                        "dst_field": str(h.get("field") or ""),
                    }
                )
                score = float(h.get("hop_score") if h.get("hop_score") is not None else (1.0 if h.get("covered") else 0.0))
                prev = book.get(key)
                if prev is None:
                    book[key] = {
                        "key": key,
                        "covered": score >= 0.999,
                        "edge_score": score,
                        "relation": h.get("relation") or "hop",
                        "dst_entity_type": h.get("entity_type"),
                        "questions": [qi],
                    }
                else:
                    if score > float(prev.get("edge_score") or 0):
                        prev["edge_score"] = score
                        prev["covered"] = score >= 0.999
                    if qi not in prev["questions"]:
                        prev["questions"].append(qi)
            continue
        for e in rows:
            if not isinstance(e, dict) or not e.get("critical", True):
                continue
            key = scoring_edge_key_from_coverage_row(e)
            score = float(
                e.get("edge_score")
                if e.get("edge_score") is not None
                else (1.0 if e.get("covered") else 0.0)
            )
            prev = book.get(key)
            if prev is None:
                book[key] = {
                    "key": key,
                    "covered": score >= 0.999,
                    "edge_score": score,
                    "use_score": e.get("use_score"),
                    "op_score": e.get("op_score"),
                    "prod_score": e.get("prod_score"),
                    "relation": e.get("relation"),
                    "src_entity_type": e.get("src_entity_type"),
                    "dst_entity_type": e.get("dst_entity_type"),
                    "dst_value": e.get("dst_value"),
                    "questions": [qi],
                    "matched_step": e.get("matched_step"),
                    "reason": e.get("reason"),
                }
            else:
                if score > float(prev.get("edge_score") or 0):
                    prev["edge_score"] = score
                    prev["covered"] = score >= 0.999
                    prev["use_score"] = e.get("use_score")
                    prev["op_score"] = e.get("op_score")
                    prev["prod_score"] = e.get("prod_score")
                    prev["matched_step"] = e.get("matched_step")
                    prev["reason"] = e.get("reason")
                if qi not in prev["questions"]:
                    prev["questions"].append(qi)

    edges = list(book.values())
    n = len(edges)
    score_sum = sum(float(e.get("edge_score") or 0) for e in edges)
    n_full = sum(1 for e in edges if float(e.get("edge_score") or 0) >= 0.999)
    n_partial = sum(1 for e in edges if 0 < float(e.get("edge_score") or 0) < 0.999)
    ratio = (score_sum / n) if n else 0.0
    return {
        "process_rate": round(ratio, 4),
        "n_unique_edges": n,
        "n_unique_covered": n_full,
        "n_unique_partial": n_partial,
        "score_sum": round(score_sum, 4),
        "edges": edges,
        "mode": "global_unique_edge_coverage_partial",
    }


def aggregate_per_question_process(
    per_q: list[dict[str, Any]],
) -> dict[str, Any]:
    """整卷过程分：各题 process_rate（该题选中流覆盖率）算术平均。

    对照口径；主评分用 unique-edge，不按题均分。
    """
    rates: list[float] = []
    rows: list[dict[str, Any]] = []
    for q in per_q:
        if not isinstance(q, dict):
            continue
        qi = int(q.get("index") or 0)
        rate = q.get("process_rate")
        if rate is None:
            rate = q.get("process_score")
        if rate is None:
            continue
        r = float(rate)
        rates.append(r)
        rows.append(
            {
                "index": qi,
                "process_rate": round(r, 4),
                "n_critical": q.get("n_critical"),
                "n_covered": q.get("n_covered"),
                "selected_flow_id": q.get("selected_flow_id"),
            }
        )
    mean = (sum(rates) / len(rates)) if rates else 0.0
    return {
        "process_rate": round(mean, 4),
        "n_questions": len(rates),
        "per_question": rows,
        "mode": "per_question_mean_coverage",
    }


def score_steps_against_evidence_flows(
    *,
    steps: list[dict[str, Any]],
    flows: list[dict[str, Any]],
    edge_aligner: Any | None = None,
    report_text: str | None = None,
    question_text: str | None = None,
    **_ignored: Any,
) -> EvidenceFlowProcessScore:
    """对照证据流计过程分。

    对每个必选集合 R∈Π_i 计 c(R)=mean_{π∈R} cov(Γ,π)，再取 R*=argmax_R c(R)。
    缺少可行可能性 Π（feasible_possibilities）时直接失败，无 flat-mode 回退。
    """
    empty = EvidenceFlowProcessScore(
        process_score=0.0,
        mode="evidence_flow_coverage_empty",
        selected_flow_id="",
        selected_strategy_id="",
        coverage_ratio=0.0,
        complete=False,
        n_critical=0,
        n_covered=0,
        per_hop=[],
        per_edge=[],
        missing_steps=[],
        all_flow_coverages=[],
    )
    if not flows:
        empty.missing_steps = [
            {
                "layer": "L4",
                "action": "未提供可行证据流，无法按证据链覆盖计分",
                "tier": "missing",
            }
        ]
        return empty

    scored = [
        cover_flow_by_steps(
            fl,
            steps,
            edge_aligner=edge_aligner,
            report_text=report_text,
            question_text=question_text,
        )
        for fl in flows
        if isinstance(fl, dict)
    ]
    if not scored:
        return empty

    by_fid = {c.flow_id: c for c in scored}
    possibilities = _resolve_feasible_possibilities(flows)
    if not possibilities:
        return EvidenceFlowProcessScore(
            process_score=0.0,
            mode="evidence_flow_pi_missing",
            selected_flow_id="",
            selected_strategy_id="",
            coverage_ratio=0.0,
            complete=False,
            n_critical=0,
            n_covered=0,
            per_hop=[],
            per_edge=[],
            missing_steps=[
                {
                    "layer": "L4",
                    "action": "缺少可行可能性 Π（feasible_possibilities / required_flow_ids）",
                    "tier": "missing",
                }
            ],
            all_flow_coverages=[c.as_dict() for c in scored],
            flow_set_mode="",
            merge_method="",
        )

    best_c = -1.0
    best_members: list[FlowCoverageResult] = []
    best_poss: dict[str, Any] | None = None
    for poss in possibilities:
        fids = list(poss.get("required_flow_ids") or [])
        members = [by_fid[f] for f in fids if f in by_fid]
        if len(members) != len(fids) or not members:
            # R 内任一条链缺失映射 → 该可能性无效，跳过
            continue
        c = sum(float(m.coverage_ratio) for m in members) / len(members)
        better = c > best_c + 1e-12
        tie_break = abs(c - best_c) <= 1e-12 and (
            sum(1 for m in members if m.complete),
            sum(int(m.n_critical) for m in members),
        ) > (
            sum(1 for m in best_members if m.complete),
            sum(int(m.n_critical) for m in best_members),
        )
        if better or (best_poss is None) or tie_break:
            best_c = c
            best_members = members
            best_poss = poss

    if not best_members or best_poss is None:
        return EvidenceFlowProcessScore(
            process_score=0.0,
            mode="evidence_flow_pi_unscorable",
            selected_flow_id="",
            selected_strategy_id="",
            coverage_ratio=0.0,
            complete=False,
            n_critical=0,
            n_covered=0,
            per_hop=[],
            per_edge=[],
            missing_steps=[
                {
                    "layer": "L4",
                    "action": "Π 中没有任何可评分的必选集合 R",
                    "tier": "missing",
                }
            ],
            all_flow_coverages=[c.as_dict() for c in scored],
            flow_set_mode="",
            merge_method="",
        )

    if len(best_members) > 1:
        agg = _mean_coverage_over_required_set(
            best_members,
            edge_aligner=edge_aligner,
        )
        rid = best_poss.get("id")
        return EvidenceFlowProcessScore(
            process_score=agg.process_score,
            mode="evidence_flow_required_set"
            + (
                "_llm"
                if any(
                    c.mode in {"llm_edge", "llm_span", "llm_span_report"} for c in best_members
                )
                or edge_aligner is not None
                else ""
            ),
            selected_flow_id=agg.selected_flow_id,
            selected_strategy_id=f"R*{rid}",
            coverage_ratio=agg.coverage_ratio,
            complete=agg.complete,
            n_critical=agg.n_critical,
            n_covered=agg.n_covered,
            per_hop=agg.per_hop,
            per_edge=agg.per_edge,
            missing_steps=agg.missing_steps,
            all_flow_coverages=[c.as_dict() for c in scored],
            required_checklist=agg.required_checklist,
            flow_set_mode="required_set",
            merge_method="mean_then_argmax_R",
            per_flow_scores=agg.per_flow_scores,
            student_steps_text=agg.student_steps_text,
        )

    best = best_members[0]
    per_hop: list[dict[str, Any]] = []
    per_edge: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []

    if best.edge_details:
        for e in best.edge_details:
            if not e.critical:
                continue
            per_edge.append(asdict(e))
            per_hop.append(asdict(_edge_to_hop_coverage(e)))
            if not e.covered:
                missing.append(
                    {
                        "layer": e.dst_layer,
                        "action": _edge_action_label(
                            {
                                "src": {
                                    "entity_type": e.src_entity_type,
                                    "layer": e.src_layer,
                                },
                                "dst": {
                                    "entity_type": e.dst_entity_type,
                                    "layer": e.dst_layer,
                                },
                                "relation": e.relation,
                            }
                        ),
                        "tier": "missing",
                        "expected_class": e.dst_entity_type,
                        "relation": e.relation,
                        "from_evidence_flow_edge": e.edge_index,
                        "src_hop": e.src_hop,
                        "dst_hop": e.dst_hop,
                    }
                )
    else:
        for h in best.hop_details:
            if not h.critical:
                continue
            per_hop.append(asdict(h))
            if not h.covered:
                missing.append(
                    {
                        "layer": h.layer,
                        "action": _hop_action_label(
                            {
                                "layer": h.layer,
                                "entity_type": h.entity_type,
                                "attrs": [{"field": h.field, "value": h.value}],
                            }
                        ),
                        "tier": "missing",
                        "expected_class": h.entity_type,
                        "from_evidence_flow_hop": h.hop_index,
                    }
                )

    mode = "evidence_flow_max_coverage"
    if best.mode in {"llm_edge", "llm_span", "llm_span_report"} or edge_aligner is not None:
        mode = (
            "evidence_flow_max_coverage_llm_report"
            if best.mode == "llm_span_report"
            else "evidence_flow_max_coverage_llm"
        )
    rid = best_poss.get("id")
    return EvidenceFlowProcessScore(
        process_score=best.coverage_ratio,
        mode=mode,
        selected_flow_id=best.flow_id,
        selected_strategy_id=best.strategy_id or f"R*{rid}",
        coverage_ratio=best.coverage_ratio,
        complete=best.complete,
        n_critical=best.n_critical,
        n_covered=best.n_covered,
        per_hop=per_hop,
        per_edge=per_edge,
        missing_steps=missing,
        all_flow_coverages=[c.as_dict() for c in scored],
        required_checklist=list(best.required_checklist or []),
        flow_set_mode="required_set",
        merge_method="argmax_R",
        student_steps_text=best.student_steps_text,
        per_flow_scores=[
            {
                "flow_id": best.flow_id,
                "answer": best.answer,
                "strategy_id": best.strategy_id,
                "coverage_ratio": round(float(best.coverage_ratio), 4),
                "complete": bool(best.complete),
                "n_critical": int(best.n_critical),
                "n_covered": int(best.n_covered),
                "selected": True,
                "possibility_id": rid,
            }
        ],
    )


def dedupe_flows_by_structure(
    flows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Collapse evidence chains that are structurally identical and yield the same value.

    ToG mining often returns dozens of chains that walk the same hop/edge shape on
    different packet instances (Q1 returns 48 chains over 5 shapes). Scoring each of
    them as a separate alternative inflates the max-coverage lottery and multiplies
    LLM calls. Keep one representative per (edge signature, qualified value) and let
    Π be rebuilt from the survivors.
    """
    out: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for fl in flows or []:
        if not isinstance(fl, dict):
            continue
        sig_parts: list[Any] = []
        for e in iter_evidence_edges(fl):
            src = e.get("src") if isinstance(e.get("src"), dict) else {}
            dst = e.get("dst") if isinstance(e.get("dst"), dict) else {}
            sig_parts.append(
                (
                    str(e.get("relation") or ""),
                    str(src.get("entity_type") or ""),
                    str(dst.get("entity_type") or ""),
                )
            )
        sig = (
            tuple(sig_parts),
            str(fl.get("qualified_value") or fl.get("answer") or "").strip().lower(),
            str(fl.get("flow_set_mode") or ""),
        )
        if sig in seen:
            continue
        seen.add(sig)
        out.append(dict(fl))
    return out, max(0, len([f for f in flows or [] if isinstance(f, dict)]) - len(out))


def ensure_scoring_pi(flows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize the scoring Π={R} carried by a flow list.

    - Reuse any existing non-empty ``feasible_possibilities`` and copy it onto
      sibling flows that lack it.
    - Otherwise synthesize Π: an ``all_required`` flow set collapses into one
      possibility requiring every flow; every other set becomes one
      alternative possibility per flow.
    """
    out = [dict(fl) for fl in (flows or []) if isinstance(fl, dict)]
    if not out:
        return []
    all_fids = {str(fl.get("flow_id") or "") for fl in out if fl.get("flow_id")}
    shared: list[dict[str, Any]] = []
    for fl in out:
        cand = fl.get("feasible_possibilities")
        if isinstance(cand, list) and cand:
            cand = [dict(p) for p in cand if isinstance(p, dict)]
            # A possibility is only usable when every chain it requires survived
            # dedupe/loading; otherwise Π would point at a dropped chain and the
            # set could never be scored.
            kept = [
                p
                for p in cand
                if set(str(x) for x in (p.get("required_flow_ids") or [])) <= all_fids
                and (p.get("required_flow_ids") or p.get("required_chain_ids"))
            ]
            if kept:
                shared = kept
                break
    if not shared:
        fids = [str(fl.get("flow_id") or "") for fl in out]
        fids = [f for f in fids if f]
        if not fids:
            return out
        modes = {str(fl.get("flow_set_mode") or "").strip().lower() for fl in out}
        if "all_required" in modes and len(fids) > 1:
            shared = [
                {
                    "id": 0,
                    "role": "all_required_objects",
                    "required_chain_ids": [
                        fl.get("draft_chain_id")
                        for fl in out
                        if fl.get("draft_chain_id") is not None
                    ],
                    "required_flow_ids": fids,
                }
            ]
        else:
            for i, fl in enumerate(out):
                fid = str(fl.get("flow_id") or "")
                if not fid:
                    continue
                item: dict[str, Any] = {
                    "id": i,
                    "role": (
                        "single"
                        if len(fids) == 1
                        else "alternative_same_value"
                    ),
                    "required_flow_ids": [fid],
                }
                if fl.get("draft_chain_id") is not None:
                    item["required_chain_ids"] = [fl.get("draft_chain_id")]
                shared.append(item)
    if not shared:
        return out
    for fl in out:
        # Always rewrite: a flow may still carry the pre-dedupe Π, which can reference
        # chains that were collapsed away.
        fl["feasible_possibilities"] = [dict(p) for p in shared]
    return out


def _resolve_feasible_possibilities(
    flows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """读取固化的 Π={R}；缺失则返回空（由计分方失败），无模式推断。"""
    raw_poss: list[Any] = []
    for fl in flows:
        if not isinstance(fl, dict):
            continue
        cand = fl.get("feasible_possibilities")
        if isinstance(cand, list) and cand:
            raw_poss = cand
            break
    if not raw_poss:
        return []

    out: list[dict[str, Any]] = []
    for i, p in enumerate(raw_poss):
        if not isinstance(p, dict):
            continue
        fids = [
            str(x)
            for x in (p.get("required_flow_ids") or [])
            if str(x).strip()
        ]
        if not fids:
            # 仅有 draft_chain_id 时按 flows 对齐（仍是结构映射，非题型规则）
            chain_ids_raw = p.get("required_chain_ids") or []
            chain_ids: set[int] = set()
            for x in chain_ids_raw:
                try:
                    chain_ids.add(int(x))
                except (TypeError, ValueError):
                    continue
            for fl in flows:
                if not isinstance(fl, dict):
                    continue
                try:
                    dc_i = int(fl.get("draft_chain_id"))
                except (TypeError, ValueError):
                    continue
                if dc_i in chain_ids:
                    fid = str(fl.get("flow_id") or "")
                    if fid and fid not in fids:
                        fids.append(fid)
        if not fids:
            continue
        out.append(
            {
                "id": p.get("id", i),
                "role": str(p.get("role") or ""),
                "required_flow_ids": fids,
                "required_chain_ids": list(p.get("required_chain_ids") or []),
            }
        )
    return out


def _mean_coverage_over_required_set(
    scored: list[FlowCoverageResult],
    *,
    edge_aligner: Any | None = None,
) -> EvidenceFlowProcessScore:
    """必选集合 R 内各链覆盖率取均值：c(R)=mean_π cov(Γ,π)。"""
    _ = edge_aligner
    per_flow_scores = [
        {
            "flow_id": c.flow_id,
            "answer": c.answer,
            "strategy_id": c.strategy_id,
            "coverage_ratio": round(float(c.coverage_ratio), 4),
            "complete": bool(c.complete),
            "n_critical": int(c.n_critical),
            "n_covered": int(c.n_covered),
            "student_steps_text": c.student_steps_text,
        }
        for c in scored
    ]
    ratios = [float(x["coverage_ratio"]) for x in per_flow_scores]
    avg = sum(ratios) / len(ratios) if ratios else 0.0
    n_critical = sum(int(c.n_critical) for c in scored)
    n_covered = sum(int(c.n_covered) for c in scored)
    complete = bool(scored) and all(bool(c.complete) for c in scored)

    per_hop: list[dict[str, Any]] = []
    per_edge: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    checklist: list[dict[str, Any]] = []
    for c in scored:
        checklist.extend(list(c.required_checklist or []))
        if c.edge_details:
            for e in c.edge_details:
                if not e.critical:
                    continue
                row = asdict(e)
                row["required_flow_id"] = c.flow_id
                per_edge.append(row)
                hop = asdict(_edge_to_hop_coverage(e))
                hop["required_flow_id"] = c.flow_id
                per_hop.append(hop)
                if not e.covered:
                    missing.append(
                        {
                            "layer": e.dst_layer,
                            "action": _edge_action_label(
                                {
                                    "src": {
                                        "entity_type": e.src_entity_type,
                                        "layer": e.src_layer,
                                    },
                                    "dst": {
                                        "entity_type": e.dst_entity_type,
                                        "layer": e.dst_layer,
                                    },
                                    "relation": e.relation,
                                }
                            ),
                            "tier": "missing",
                            "expected_class": e.dst_entity_type,
                            "relation": e.relation,
                            "from_evidence_flow_edge": e.edge_index,
                            "required_flow_id": c.flow_id,
                            "src_hop": e.src_hop,
                            "dst_hop": e.dst_hop,
                        }
                    )
        else:
            for h in c.hop_details:
                if not h.critical:
                    continue
                hop = asdict(h)
                hop["required_flow_id"] = c.flow_id
                per_hop.append(hop)
                if not h.covered:
                    missing.append(
                        {
                            "layer": h.layer,
                            "action": _hop_action_label(
                                {
                                    "layer": h.layer,
                                    "entity_type": h.entity_type,
                                    "attrs": [{"field": h.field, "value": h.value}],
                                }
                            ),
                            "tier": "missing",
                            "expected_class": h.entity_type,
                            "from_evidence_flow_hop": h.hop_index,
                            "required_flow_id": c.flow_id,
                        }
                    )

    return EvidenceFlowProcessScore(
        process_score=avg,
        mode="evidence_flow_required_set",
        selected_flow_id="+".join(c.flow_id for c in scored),
        selected_strategy_id="required_set",
        coverage_ratio=avg,
        complete=complete,
        n_critical=n_critical,
        n_covered=n_covered,
        per_hop=per_hop,
        per_edge=per_edge,
        missing_steps=missing,
        all_flow_coverages=[c.as_dict() for c in scored],
        required_checklist=checklist,
        flow_set_mode="required_set",
        merge_method="mean",
        per_flow_scores=per_flow_scores,
        student_steps_text="\n".join(
            dict.fromkeys(c.student_steps_text.strip() for c in scored if c.student_steps_text.strip())
        ),
    )


def flows_from_qaefm_question(q_result: dict[str, Any]) -> list[dict[str, Any]]:
    return [f for f in (q_result.get("flows") or []) if isinstance(f, dict)]


def global_steps_from_chain(process_chain: dict[str, Any] | None) -> list[dict[str, Any]]:
    """取出全局 Γ 步骤列表（不按题过滤）。"""
    if not process_chain or not isinstance(process_chain, dict):
        return []
    steps = process_chain.get("steps")
    if not isinstance(steps, list):
        return []
    return [st for st in steps if isinstance(st, dict)]
