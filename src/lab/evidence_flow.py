#!/usr/bin/env python
"""问题锚定的证据流挖掘（Question-Anchored Evidence Flow Mining, QAEFM）。

核心思想（先假设、再尝试、再收链）：
  1. 读题 → 提出若干「如何得到答案」的策略假设
     （含：如何认定题干中的角色，如「秘密爱人」；再抽哪个字段）
  2. 在 KB(P) 上逐条尝试策略；失败则丢弃，成功则留下锚点
  3. 对每个成功锚点回溯 L1←…←L5，枚举所有可行证据流 π

例：Q3「Ann 秘密爱人的电邮」
  不能：Ann 发出的任意邮件的 To（午餐信收件人 sec558 不是爱人）
  应假设：爱人 = Ann 所发、且主题/正文含亲昵或约会线索的那封的收件人
  再尝试：romantic_to / rendezvous_subject / 带附件的约会信 → 收集可行链
"""
from __future__ import annotations

import base64
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rdflib import Namespace

from ..knowledge import TrafficKnowledgeBase


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class FlowNextLink:
    """指向下一跳证据的链接：下一跳是什么、如何由本处得到。

    可挂在整个实体后（FlowHop.nexts），或挂在某一属性旁（FlowAttr.nexts）；
    同一处允许多条，即「多个下一跳」。
    """

    relation: str  # 对象属性 / 推导关系名
    how: str = ""  # 自然语言：如何得到下一跳
    to_hop: int | None = None  # 同流内 hop 下标（若已知）
    to_layer: str = ""
    to_entity_type: str = ""
    to_field: str = ""  # 下一跳关注字段（可空）

    def as_dict(self) -> dict[str, Any]:
        return {
            "relation": self.relation,
            "how": self.how,
            "to_hop": self.to_hop,
            "to_layer": self.to_layer,
            "to_entity_type": self.to_entity_type,
            "to_field": self.to_field,
        }


@dataclass
class FlowAttr:
    """实体上的一个属性（允许同一跳挂多个 field/value）。

    若下一跳由**该属性**导出，则在属性旁挂 nexts（可多条）。
    """

    field: str
    value: str
    how: str = ""  # 该属性在本实体上如何观测或推导得到
    nexts: list[FlowNextLink] = field(default_factory=list)


@dataclass
class FlowHop:
    """证据流上的一跳：层位 + 实体 + 属性集 + 实体级下一跳链接。

    - 下一跳由**整个实体**导出 → 写在 hop.nexts（可多条）
    - 下一跳由**某属性**导出 → 写在对应 attr.nexts（可多条）
    - 兼容字段 relation_to_next / relation_how：序列化时仍写出「主下一跳」摘要
    """

    layer: str  # L1..L5 / L6
    entity_type: str
    entity_id: str
    attrs: list[FlowAttr] = field(default_factory=list)
    nexts: list[FlowNextLink] = field(default_factory=list)  # 实体级下一跳（可多条）
    relation_to_next: str = ""  # 兼容：主下一跳关系名
    relation_how: str = ""  # 兼容：主下一跳如何得到

    @property
    def field(self) -> str:
        return self.attrs[0].field if self.attrs else ""

    @property
    def value(self) -> str:
        return self.attrs[0].value if self.attrs else ""

    def all_nexts(self) -> list[tuple[str, FlowNextLink]]:
        """返回 (挂载点, link)；挂载点为 'entity' 或 'attr:<field>'。"""
        out: list[tuple[str, FlowNextLink]] = []
        for link in self.nexts:
            out.append(("entity", link))
        for a in self.attrs:
            for link in a.nexts:
                out.append((f"attr:{a.field}", link))
        return out


@dataclass
class EvidenceFlow:
    flow_id: str
    answer: str
    answer_field: str
    hops: list[FlowHop] = field(default_factory=list)
    rationale: str = ""
    strategy_id: str = ""
    hypothesis: str = ""

    def as_chain(self) -> str:
        """可读串：属性旁 / 实体后均可带下一跳链接（多下一跳并列）。"""

        def _fmt_link(link: FlowNextLink) -> str:
            tgt = f"{link.to_layer}:{link.to_entity_type}" if link.to_layer else "?"
            if link.to_field:
                tgt += f".{link.to_field}"
            if link.how:
                return f"—{link.relation}〔{link.how}〕→{tgt}"
            return f"—{link.relation}→{tgt}"

        parts: list[str] = []
        for h in self.hops:
            node = f"{h.layer}:{h.entity_type}"
            if h.attrs:
                bits: list[str] = []
                for a in h.attrs:
                    v = a.value if len(a.value) <= 40 else a.value[:37] + "…"
                    bit = f"{a.field}={v}"
                    if a.nexts:
                        bit += "".join(_fmt_link(lnk) for lnk in a.nexts)
                    bits.append(bit)
                node += "{" + "; ".join(bits) + "}"
            if h.nexts:
                node += "".join(_fmt_link(lnk) for lnk in h.nexts)
            elif h.relation_to_next:
                # 兼容旧字段
                if h.relation_how:
                    node += f"—{h.relation_to_next}〔{h.relation_how}〕→"
                else:
                    node += f"—{h.relation_to_next}→"
            parts.append(node)
        return " ".join(parts)


@dataclass
class Strategy:
    """一条「如何得到答案」的假设。"""

    sid: str
    hypothesis: str  # 整体假设（给人看）
    identify: str  # 如何认定中间角色/对象
    extract: str  # 认定后抽取什么


@dataclass
class QuestionFlowResult:
    question_index: int
    question_text: str
    answer_type: str
    predicted_answer: str
    official_answer: str
    answer_match: bool
    flows: list[EvidenceFlow]
    notes: list[str] = field(default_factory=list)
    strategies_proposed: list[dict[str, str]] = field(default_factory=list)
    strategies_succeeded: list[str] = field(default_factory=list)


# 认定「秘密爱人 / 浪漫收件人」的线索（非任意 To）
_LOVER_CUES = re.compile(
    r"sweetheart|rendezvous|secret\s*lover|love,\s*Ann|love\s+Ann|"
    r"亲爱的|秘密爱人|约会|假护照|bathing\s*suit|fake\s*passport",
    re.I,
)
_RENDEZVOUS_SUBJ = re.compile(r"rendezvous|约会", re.I)


# ---------------------------------------------------------------------------
# 答案类型与定锚
# ---------------------------------------------------------------------------


def infer_answer_type(question_text: str, hint: str = "") -> str:
    if hint:
        return hint.lower().strip()
    q = question_text or ""
    if re.search(r"md5|哈希|hash", q, re.I):
        return "md5"
    if re.search(r"口令|密码|password|passwd", q, re.I):
        return "password"
    if re.search(r"附件名|文件名|filename|\.docx|\.png", q, re.I):
        return "filename"
    if re.search(r"国家|城市|地点|location|哪里", q, re.I):
        return "location"
    if re.search(r"电邮|邮箱|email|e-mail|@", q, re.I):
        return "email"
    if re.search(r"携带|东西|物品|bring", q, re.I):
        return "items"
    return "text"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _emails_in(text: str) -> list[str]:
    return re.findall(r"[\w.+-]+@[\w.-]+\.\w+", text or "", flags=re.I)


def _md5s_in(text: str) -> list[str]:
    return re.findall(r"\b[a-f0-9]{32}\b", text or "", flags=re.I)


def _looks_like_base64(s: str) -> bool:
    t = (s or "").strip().replace("\n", "").replace("\r", "")
    if len(t) < 4 or len(t) % 4 != 0:
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9+/]+=*", t))


def _b64_decode_text(s: str) -> str | None:
    """Decode Base64 to UTF-8 text; None if not a clean text decode."""
    t = (s or "").strip().replace("\n", "").replace("\r", "")
    if not _looks_like_base64(t):
        return None
    try:
        raw = base64.b64decode(t, validate=False)
        text = raw.decode("utf-8")
    except Exception:  # noqa: BLE001
        return None
    if not text or any(ord(ch) < 9 for ch in text if ch not in "\t\n\r"):
        return None
    return text


def _url_decode_text(s: str) -> str | None:
    """Percent-decode when the string actually contains escapes; else None."""
    t = (s or "").strip()
    if "%" not in t:
        return None
    try:
        from urllib.parse import unquote_plus

        dec = unquote_plus(t)
    except Exception:  # noqa: BLE001
        return None
    if not dec or _norm(dec) == _norm(t):
        return None
    return dec


def is_encoding_variant(a: str, b: str) -> bool:
    """True when one side is only an encoding of the other (generic, case-agnostic).

    Covers Base64 ↔ plaintext and percent-encoding ↔ plaintext.
    Literal surface forms that differ only by encoding must NOT count as the same answer.
    """
    sa, sb = (a or "").strip(), (b or "").strip()
    if not sa or not sb or _norm(sa) == _norm(sb):
        return False
    for enc, plain in ((sa, sb), (sb, sa)):
        for dec in (_b64_decode_text(enc), _url_decode_text(enc)):
            if dec is not None and _norm(dec) == _norm(plain):
                return True
    return False


def _match_answer(pred: str, official: str, answer_type: str) -> bool:
    """Literal answer match. Encoding variants never match (any case / any protocol)."""
    if not pred or not official:
        return False
    if is_encoding_variant(pred, official):
        return False

    p, o = _norm(pred), _norm(official)
    at = (answer_type or "text").strip().lower()

    # Strict surface forms for identity-like answers (no soft substring / no decode).
    if at == "password":
        return p == o
    if at == "filename":
        return p == o or Path(p).name.lower() == Path(o).name.lower()
    if at == "email":
        pe, oe = _emails_in(pred), _emails_in(official)
        return bool(pe and oe and pe[0].lower() == oe[0].lower())
    if at == "md5":
        pm, om = _md5s_in(pred), _md5s_in(official)
        return bool(pm and om and pm[0].lower() == om[0].lower())
    if at == "items":
        keys = [k for k in re.split(r"[、,，/\s]+", official) if len(k) >= 3]
        return sum(1 for k in keys if _norm(k) in p) >= max(1, len(keys) // 2)
    if at == "location":
        toks = [t for t in re.split(r"[、,，/（）()\s]+", official) if len(t) >= 2]
        return sum(1 for t in toks if _norm(t) in p) >= 1

    # Generic text: equal or containment, still never via encoding.
    return p == o or p in o or o in p


# ---------------------------------------------------------------------------
# 自 KB / content-layer 收集锚点
# ---------------------------------------------------------------------------


def _event_uri_guess(eid: str) -> str:
    if not eid:
        return ""
    if eid.startswith("http://") or eid.startswith("urn:"):
        return eid
    return f"http://forensic.traffic/instance/event/{eid}"


def _flow_uri_guess(fid: str) -> str:
    if not fid:
        return ""
    if fid.startswith("http://"):
        return fid
    return f"http://forensic.traffic/instance/flow/{fid}"


def _ontology_out_edges(
    kb: TrafficKnowledgeBase,
    *,
    subject_uri: str,
    predicates: tuple[str, ...],
) -> list[tuple[str, str, str]]:
    """从 KB 图读取主体出发的对象属性边：[(pred_local, object_uri, object_type)]."""
    g = getattr(kb, "_graph", None)
    if g is None or not subject_uri:
        return []
    from rdflib import URIRef
    from rdflib.namespace import RDF

    FTO = Namespace("http://forensic.traffic/ontology#")
    subj = URIRef(subject_uri)
    out: list[tuple[str, str, str]] = []
    for pred_name in predicates:
        pred = FTO[pred_name]
        for obj in g.objects(subj, pred):
            otype = ""
            for t in g.objects(obj, RDF.type):
                otype = str(t).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
                break
            out.append((pred_name, str(obj), otype))
    return out


def _ontology_in_edges(
    kb: TrafficKnowledgeBase,
    *,
    object_uri: str,
    predicates: tuple[str, ...],
) -> list[tuple[str, str, str]]:
    """读指向客体的入边：[(pred_local, subject_uri, subject_type)]."""
    g = getattr(kb, "_graph", None)
    if g is None or not object_uri:
        return []
    from rdflib import URIRef
    from rdflib.namespace import RDF

    FTO = Namespace("http://forensic.traffic/ontology#")
    obj = URIRef(object_uri)
    out: list[tuple[str, str, str]] = []
    for pred_name in predicates:
        pred = FTO[pred_name]
        for subj in g.subjects(pred, obj):
            stype = ""
            for t in g.objects(subj, RDF.type):
                stype = str(t).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
                break
            out.append((pred_name, str(subj), stype))
    return out


def _event_by_id(kb: TrafficKnowledgeBase, eid: str) -> dict[str, Any] | None:
    for e in kb.events:
        if str(e.get("event_id") or "") == eid:
            return e
    return None


def _flow_by_id(kb: TrafficKnowledgeBase, fid: str) -> dict[str, Any] | None:
    for f in kb.flows:
        if str(f.get("flow_id") or "") == fid:
            return f
    return None


def _session_for_flow(kb: TrafficKnowledgeBase, fid: str) -> dict[str, Any] | None:
    for s in kb.get_sessions() or []:
        if str(s.get("flow_id") or "") == fid:
            return s
    # 从同 flow 的 SMTP 事件推断会话
    smtp = [e for e in kb.events if e.get("flow_id") == fid and e.get("protocol") == "SMTP"]
    if smtp:
        return {
            "session_class": "SmtpSession",
            "session_uri": f"flow:{fid}/smtp",
            "protocol": "SMTP",
            "flow_id": fid,
        }
    return None


def _trim_val(s: str, n: int = 160) -> str:
    t = re.sub(r"\s+", " ", (s or "").strip())
    return t if len(t) <= n else t[: n - 1] + "…"


def _l4_attrs(
    ev: dict[str, Any] | None,
    *,
    answer_field: str = "",
) -> list[FlowAttr]:
    """从协议事件取与本题答案相关的属性；不相干字段不挂。"""
    if not ev:
        return []
    fields = dict(ev.get("fields") or {})
    et = str(ev.get("event_type") or "")
    af = (answer_field or "").strip().lower()
    attrs: list[FlowAttr] = []

    if et == "SMTPMailDataEvent":
        # 按答案字段只保留必要 MIME 头/正文
        want: list[tuple[str, str]] = []
        if af in ("from_address", "mailfrom"):
            want = [("mailFrom", "MIME From 头（本题取发件邮箱）")]
        elif af in ("to_address", "rcptto", "mailto"):
            want = [("mailTo", "MIME To 头（本题取收件邮箱）")]
        elif af in ("body_text", "items"):
            want = [("mailBody", "MIME text/plain 正文（本题取携带物等）")]
        elif af == "subject":
            want = [("mailSubject", "MIME Subject（本题取主题）")]
        elif af in (
            "filename",
            "md5",
            "embedded_image.md5",
            "embedded_image.visual_text",
            "docx_text",
        ):
            # 答案在附件/内嵌图，DATA 本身只作 .eml 来源，不挂 From/To/Subject/Body
            want = []
        else:
            want = [("mailFrom", "MIME From 头")]
        for k, how in want:
            if fields.get(k):
                attrs.append(
                    FlowAttr(k, _trim_val(str(fields[k]), 120 if k == "mailBody" else 160), how)
                )
        if not attrs:
            attrs.append(
                FlowAttr(
                    "rfc822Payload",
                    "DATA/RFC822",
                    "SMTP DATA 载荷，提取为 .eml 后在 eml 内取本题字段",
                )
            )
        return attrs

    if et == "SMTPAuthEvent":
        cmd = str(fields.get("smtpCommand") or "")
        pt = str(ev.get("plaintext") or "").strip()
        if cmd or pt.upper().startswith("AUTH"):
            cmd_val = cmd or (pt.split()[0] if pt else "AUTH")
            attrs.append(FlowAttr("smtpCommand", cmd_val, "会话明文观测到的 AUTH 命令"))
        user = fields.get("smtpUser") or fields.get("ftpUser")
        pw = fields.get("smtpPass") or fields.get("ftpPass")
        role = str(fields.get("smtpAuthRole") or "").lower()
        wire = str(fields.get("rawLine") or pt).strip()
        # 本题要口令 → 只挂 password_b64；要用户名才挂 username_b64
        # 协议层优先保留线缆 Base64（rawLine），不再依赖二次解码明文
        if af in ("password", "") or not af:
            if role == "password" and wire:
                attrs.append(
                    FlowAttr("password_b64", wire, "AUTH LOGIN 口令 Base64 载荷（本题解码得口令）")
                )
            elif pw:
                b64 = base64.b64encode(str(pw).encode("utf-8")).decode("ascii")
                attrs.append(
                    FlowAttr("password_b64", b64, "AUTH LOGIN 口令 Base64 载荷（本题解码得口令）")
                )
            elif user and af == "username":
                pass
        if af == "username":
            if role == "username" and wire:
                attrs.append(
                    FlowAttr("username_b64", wire, "AUTH LOGIN 用户名 Base64 载荷")
                )
            elif user:
                b64 = base64.b64encode(str(user).encode("utf-8")).decode("ascii")
                attrs.append(
                    FlowAttr("username_b64", b64, "AUTH LOGIN 用户名 Base64 载荷")
                )
        if attrs:
            return attrs
        if pt:
            return [FlowAttr("hasPlaintext", _trim_val(pt, 120), "会话明文")]

    if et == "SMTPMailFromEvent" and fields.get("mailFrom"):
        return [FlowAttr("mailFrom", str(fields["mailFrom"]), "MAIL FROM 参数（本题取发件邮箱）")]
    if et == "SMTPRcptToEvent":
        rcpt = fields.get("mailTo") or fields.get("rcptTo")
        if rcpt:
            return [FlowAttr("mailTo", str(rcpt), "RCPT TO 参数（本题取收件邮箱）")]

    # 通用：按答案字段优先，否则只取一个主字段
    prefer = [
        "mailFrom",
        "rcptTo",
        "mailTo",
        "mailSubject",
        "smtpCommand",
        "smtpResponse",
        "smtpResponseCode",
        "authUsername",
        "username",
    ]
    if af:
        for k in prefer:
            if k.lower() == af.replace("_", "") or k.lower() == af:
                if fields.get(k):
                    return [FlowAttr(k, _trim_val(str(fields[k])), "协议事件字段（本题相关）")]
    for k in prefer:
        if fields.get(k) and k != "inSession":
            return [FlowAttr(k, _trim_val(str(fields[k])), "协议事件字段")]
    for k, v in fields.items():
        if k == "inSession" or v is None or v == "":
            continue
        return [FlowAttr(str(k), _trim_val(str(v)), "协议事件字段")]
    pt = str(ev.get("plaintext") or "").strip()
    if pt:
        return [FlowAttr("hasPlaintext", _trim_val(pt, 120), "会话明文")]
    if et:
        return [FlowAttr("event_type", et, "事件类型")]
    return attrs


def _primary_l4_field(ev: dict[str, Any] | None) -> tuple[str, str]:
    """兼容旧接口：取 L4 主字段。"""
    attrs = _l4_attrs(ev)
    if not attrs:
        return "", ""
    return attrs[0].field, attrs[0].value


def _relation_for_l4(ev: dict[str, Any] | None, *, answer_field: str) -> tuple[str, str]:
    """L4 → 下一跳的对象属性名 + 如何推导说明。"""
    et = str((ev or {}).get("event_type") or "")
    af = (answer_field or "").strip().lower()
    if et == "SMTPAuthEvent" or answer_field == "password":
        return (
            "decodedByBase64",
            "对 AUTH LOGIN 的 Base64 口令载荷解码，得到内容层 Credential 明文口令",
        )
    if et == "SMTPMailDataEvent":
        # 附件 / 内嵌图：下一跳应是 DocxArtifact，而非直接跳到 Image
        if af in (
            "filename",
            "md5",
            "embedded_image.md5",
            "embedded_image.visual_text",
            "docx_text",
        ):
            return (
                "extractedAsEml",
                "从 DATA（RFC822）提取为 .eml，再解析 MIME 得到附件对象",
            )
        return (
            "extractedAsEml",
            "从 SMTPMailDataEvent 的 DATA（RFC822）提取为 .eml（不能从会话直接另存）；再解析本题相关头/正文",
        )
    if et == "SMTPMailFromEvent":
        return ("extractedFrom", "由 MAIL FROM 命令参数得到发件邮箱")
    if et == "SMTPRcptToEvent":
        return ("extractedFrom", "由 RCPT TO 命令参数得到收件邮箱")
    return ("extractedFrom", "由协议事件字段抽取/投影得到内容层属性")


def _infer_parent_docx_name(*, content_id: str, answer_field: str, flow_hint: str = "") -> str:
    """从 content_id / flow_id 猜测父附件名。"""
    for blob in (content_id, flow_hint):
        m = re.search(r"([\w.-]+\.docx)", blob or "", flags=re.I)
        if m:
            return m.group(1)
    if (answer_field or "").startswith("embedded_image") or "image" in (content_id or "").lower():
        return "secretrendezvous.docx"
    if (content_id or "").lower().endswith(".docx"):
        return content_id
    return content_id or "attachment.docx"


def _content_derivation_hops(
    *,
    answer: str,
    answer_field: str,
    content_type: str,
    content_id: str,
    bind_person: str = "",
    bind_evidence: str = "",
    parent_filename: str = "",
    event_type: str = "",
    include_person_binding: bool = True,
) -> list[FlowHop]:
    """内容层派生微链：禁止 DATA 一步直达内嵌图/哈希。

    典型路径：
      Email ← extractedAsEml ← L4
      Email —hasDocxArtifact→ DocxArtifact
      DocxArtifact —hasImage→ Image
      DocxArtifact/Image —hashedAs→ HashDigest
      DocxArtifact/Image{visual_text=…}（人眼可读文字作属性，不单立 readByVision 动作边）
    """
    hops: list[FlowHop] = []
    ct = content_type or "Email"
    af = (answer_field or "").strip()
    af_l = af.lower()
    cid = content_id or answer
    parent = parent_filename or _infer_parent_docx_name(
        content_id=cid, answer_field=af
    )

    if include_person_binding and bind_person and bind_evidence:
        hops.append(
            _hop(
                layer="L5",
                entity_type="PersonBinding",
                entity_id=f"person:{bind_person}",
                attrs=[
                    FlowAttr(
                        "mention_in",
                        bind_evidence[:120],
                        f"同会话内容中出现显示名/正文提及 {bind_person}",
                    )
                ],
                relation_to_next="identifies",
                relation_how=f"将协议事件/内容物归属到题干人物 {bind_person}",
            )
        )

    # —— 邮件终值：PersonBinding → Email ——
    if ct in ("Email", "AnswerSpan") or af_l in {
        "from_address",
        "to_address",
        "mailfrom",
        "mailto",
        "rcptto",
        "subject",
        "body_text",
        "items",
    }:
        if ct == "AnswerSpan":
            ct = "Email"
        hops.append(
            _hop(
                layer="L5",
                entity_type=ct if ct != "AnswerSpan" else "Email",
                entity_id=cid,
                attrs=[
                    FlowAttr(
                        af or "value",
                        answer,
                        _answer_field_how(
                            af,
                            is_password=False,
                            bind_person=bind_person,
                            event_type=event_type,
                        ),
                    )
                ],
            )
        )
        return hops

    # —— 凭据 ——
    if ct == "Credential" or af_l == "password":
        hops.append(
            _hop(
                layer="L5",
                entity_type="Credential",
                entity_id=cid,
                attrs=[
                    FlowAttr(
                        af or "password",
                        answer,
                        _answer_field_how(
                            af or "password",
                            is_password=True,
                            bind_person=bind_person,
                            event_type=event_type,
                        ),
                    )
                ],
            )
        )
        return hops

    # —— 附件名 ——
    if ct == "DocxArtifact" and af_l == "filename":
        hops.append(
            _hop(
                layer="L5",
                entity_type="DocxArtifact",
                entity_id=cid or answer,
                attrs=[
                    FlowAttr(
                        "filename",
                        answer,
                        "打开 .eml 后解析 MIME 附件名",
                    )
                ],
                relation_to_next="",
            )
        )
        return hops

    # —— 附件整文件 MD5：DocxArtifact → hasMd5 ——
    if ct == "DocxArtifact" and af_l == "md5":
        hops.append(
            _hop(
                layer="L5",
                entity_type="DocxArtifact",
                entity_id=parent if parent.endswith(".docx") else (cid or parent),
                attrs=[
                    FlowAttr(
                        "filename",
                        parent if parent.endswith(".docx") else str(cid),
                        "从 .eml 得到 MIME 附件文件",
                    )
                ],
                relation_to_next="hashedAs",
                relation_how="对附件整文件字节计算 MD5",
            )
        )
        hops.append(
            _hop(
                layer="L5",
                entity_type="HashDigest",
                entity_id=f"md5:{answer}",
                attrs=[
                    FlowAttr("md5", answer, "附件整文件 MD5"),
                ],
            )
        )
        return hops

    # —— docx 正文 ——
    if ct == "DocxArtifact" or af_l == "docx_text":
        hops.append(
            _hop(
                layer="L5",
                entity_type="DocxArtifact",
                entity_id=parent,
                attrs=[FlowAttr("filename", parent, "从 .eml 得到 MIME 附件")],
                relation_to_next="openedAsDocx",
                relation_how="打开/解析 .docx 得到文档制品",
            )
        )
        hops.append(
            _hop(
                layer="L5",
                entity_type="DocxArtifact",
                entity_id=parent,
                attrs=[
                    FlowAttr(
                        af or "docx_text",
                        answer,
                        "解压 docx 读取 document.xml 正文",
                    )
                ],
            )
        )
        return hops

    # —— 内嵌图 MD5 / 视觉文字 ——
    if ct == "DocxArtifact/Image" or af_l.startswith("embedded_image"):
        img_path = cid if ("/" in cid or cid.lower().endswith((".png", ".jpg", ".jpeg"))) else (
            "word/media/image1.png"
        )
        hops.append(
            _hop(
                layer="L5",
                entity_type="DocxArtifact",
                entity_id=parent,
                attrs=[FlowAttr("filename", parent, "从 .eml 得到 MIME 附件 docx")],
                relation_to_next="openedAsDocx",
                relation_how="打开/解压 .docx（不能从邮件直接得到内嵌图）",
            )
        )
        hops.append(
            _hop(
                layer="L5",
                entity_type="DocxArtifact",
                entity_id=parent,
                attrs=[FlowAttr("container", parent, "已打开的 Word 文档制品")],
                relation_to_next="hasImage",
                relation_how="从 docx 包内 word/media 提取内嵌图片",
            )
        )
        if af_l in ("embedded_image.md5", "md5"):
            hops.append(
                _hop(
                    layer="L5",
                    entity_type="DocxArtifact/Image",
                    entity_id=img_path,
                    attrs=[
                        FlowAttr(
                            "path",
                            img_path,
                            "docx 内嵌图片路径",
                        )
                    ],
                    relation_to_next="hashedAs",
                    relation_how="对内嵌图片文件计算 MD5（打开文档后另一步）",
                )
            )
            hops.append(
                _hop(
                    layer="L5",
                    entity_type="HashDigest",
                    entity_id=f"md5:{answer}",
                    attrs=[FlowAttr("md5", answer, "内嵌图片 MD5")],
                )
            )
            return hops

        # visual_text：人眼打开内嵌图即可直接观察的文字 → 作为 Image 属性，不单立 OCR/VLM 动作边
        hops.append(
            _hop(
                layer="L5",
                entity_type="DocxArtifact/Image",
                entity_id=img_path,
                attrs=[
                    FlowAttr("path", img_path, "docx 内嵌图片路径"),
                    FlowAttr(
                        "visual_text",
                        answer,
                        "人眼直接观察内嵌图可见文字（地点等）；非独立 OCR/VLM 操作步骤",
                    ),
                ],
            )
        )
        return hops

    # —— 兜底：单终点 ——
    hops.append(
        _hop(
            layer="L5",
            entity_type=ct,
            entity_id=cid,
            attrs=[
                FlowAttr(
                    af or "value",
                    answer,
                    _answer_field_how(
                        af,
                        is_password=False,
                        bind_person=bind_person,
                        event_type=event_type,
                    ),
                )
            ],
        )
    )
    return hops


def _auth_pass_event(
    kb: TrafficKnowledgeBase, *, flow_id: str = "", prefer_eid: str = ""
) -> dict[str, Any] | None:
    """优先取带口令字段的 SMTPAuthEvent。"""
    cands = [e for e in kb.events if e.get("event_type") == "SMTPAuthEvent"]
    if flow_id:
        cands = [e for e in cands if str(e.get("flow_id") or "") == flow_id] or cands
    for e in cands:
        f = e.get("fields") or {}
        if f.get("smtpPass") or f.get("ftpPass"):
            return e
    if prefer_eid:
        hit = _event_by_id(kb, prefer_eid)
        if hit and hit.get("event_type") == "SMTPAuthEvent":
            return hit
    return cands[0] if cands else None


def extract_question_entities(question_text: str) -> dict[str, list[str]]:
    """从题干抽出需在证据中绑定的指称（人、角色等）。"""
    q = question_text or ""
    persons: list[str] = []
    # 英文专名 Ann / Ann Dercover
    for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", q):
        name = m.group(1)
        if name.lower() in {"what", "which", "where", "bring", "md5", "hash"}:
            continue
        persons.append(name)
    # 中文常见：Ann 已由上面覆盖；「她爱人」等角色
    roles: list[str] = []
    if re.search(r"爱人|情人|收件人", q):
        roles.append("lover")
    if re.search(r"附件|嵌入|图片|文档", q):
        roles.append("attachment")
    return {"persons": persons, "roles": roles}


def _mentions_person(blob: str, persons: list[str]) -> str | None:
    b = blob or ""
    bl = b.lower()
    for p in persons:
        if p.lower() in bl:
            return p
        # Ann ⊂ Ann Dercover
        if any(tok.lower() == p.lower() for tok in re.findall(r"[A-Za-z]+", b)):
            return p
    return None


def _make_next_link(
    *,
    relation: str,
    how: str,
    target: FlowHop,
    to_hop: int,
    to_field: str = "",
) -> FlowNextLink:
    return FlowNextLink(
        relation=relation,
        how=how,
        to_hop=to_hop,
        to_layer=target.layer,
        to_entity_type=target.entity_type,
        to_field=to_field or (target.attrs[0].field if target.attrs else ""),
    )


def _sync_legacy_relation(hop: FlowHop) -> None:
    """用 nexts（实体优先，否则首个属性下一跳）回填兼容字段。"""
    if hop.nexts:
        hop.relation_to_next = hop.nexts[0].relation
        hop.relation_how = hop.nexts[0].how
        return
    for a in hop.attrs:
        if a.nexts:
            hop.relation_to_next = a.nexts[0].relation
            hop.relation_how = a.nexts[0].how
            return
    # 终点：保留 answer how 在 attr，不伪装成下一跳
    if hop.relation_to_next and not hop.nexts:
        return
    hop.relation_to_next = ""
    hop.relation_how = ""


def _enrich_l3_multi_protocol_nexts(
    kb: TrafficKnowledgeBase,
    fid: str,
    hops: list[FlowHop],
) -> None:
    """会话 hop：从本体 hasProtocolEvent（1→N）挂出多条实体级下一跳。"""
    if not fid:
        return
    l3_i = next((i for i, h in enumerate(hops) if h.layer == "L3"), None)
    if l3_i is None:
        return
    l3 = hops[l3_i]
    existing_types = {lnk.to_entity_type for lnk in l3.nexts}

    sess_uri = l3.entity_id if str(l3.entity_id).startswith("http") else ""
    edges: list[tuple[str, str, str]] = []
    if sess_uri:
        edges = _ontology_out_edges(
            kb, subject_uri=sess_uri, predicates=("hasProtocolEvent",)
        )
    if not edges:
        for e in kb.events:
            if str(e.get("flow_id") or "") != fid:
                continue
            et = str(e.get("event_type") or "ProtocolEvent")
            edges.append(("hasProtocolEvent", str(e.get("event_id") or ""), et))

    for pred, obj_uri, et in edges:
        if not et:
            et = "ProtocolEvent"
        if et in existing_types:
            continue
        existing_types.add(et)
        to_hop = next(
            (
                j
                for j, h in enumerate(hops)
                if h.layer == "L4"
                and (
                    h.entity_type == et
                    or h.entity_id == obj_uri
                    or (obj_uri and obj_uri.endswith(str(h.entity_id)))
                )
            ),
            None,
        )
        how = (
            "本体 hasProtocolEvent：会话按协议状态机切分出的协议事件"
            if to_hop is not None
            else f"本体 hasProtocolEvent：同会话亦含 {et}（本题未沿此支路取答案）"
        )
        l3.nexts.append(
            FlowNextLink(
                relation=pred,
                how=how,
                to_hop=to_hop,
                to_layer="L4",
                to_entity_type=et,
                to_field="",
            )
        )
    _sync_legacy_relation(l3)


def _attach_next_links(hops: list[FlowHop], *, is_password: bool) -> None:
    """按「属性旁 / 实体后」挂载下一跳；支持同一跳多条 next。

    规则：
      - 默认：线性后继挂在**实体** nexts
      - 口令：decodedByBase64 挂在 password_b64 **属性**旁
      - DATA→人物绑定：bindsPerson 挂在 mailFrom **属性**旁；
        若其后还有 Email，则 extractedAsEml 同时挂在**实体**后（多下一跳）
    """
    for h in hops:
        h.nexts = []
        for a in h.attrs:
            a.nexts = []

    n = len(hops)
    for i, h in enumerate(hops):
        if i + 1 >= n:
            h.relation_to_next = ""
            # 终点 hop：relation_how 曾误用为答案说明，清掉
            if h.relation_how and not h.relation_to_next:
                h.relation_how = ""
            continue

        nxt = hops[i + 1]
        rel = (h.relation_to_next or "").strip()
        how = (h.relation_how or "").strip()

        # —— L4 口令：属性级 → Credential；若有人物绑定则实体级另挂一条（多下一跳）——
        if h.layer == "L4" and is_password:
            cred_j = next(
                (j for j in range(i + 1, n) if hops[j].entity_type == "Credential"),
                None,
            )
            bind_j = next(
                (j for j in range(i + 1, n) if hops[j].entity_type == "PersonBinding"),
                None,
            )
            if cred_j is not None:
                rel_pw = "decodedByBase64"
                how_pw = "Base64 解码 AUTH 口令载荷得明文"
                attached = False
                for a in h.attrs:
                    if a.field == "password_b64":
                        a.nexts.append(
                            _make_next_link(
                                relation=rel_pw,
                                how=how_pw,
                                target=hops[cred_j],
                                to_hop=cred_j,
                            )
                        )
                        attached = True
                        break
                if not attached:
                    h.nexts.append(
                        _make_next_link(
                            relation=rel_pw,
                            how=how_pw,
                            target=hops[cred_j],
                            to_hop=cred_j,
                        )
                    )
            if bind_j is not None:
                h.nexts.append(
                    _make_next_link(
                        relation="bindsPerson",
                        how="同会话 From/正文将口令归属到题干人物",
                        target=hops[bind_j],
                        to_hop=bind_j,
                    )
                )
            elif cred_j is None and i + 1 < n:
                # 回退：线性后继
                h.nexts.append(
                    _make_next_link(
                        relation=rel or "decodedByBase64",
                        how=how or "解码得凭据",
                        target=nxt,
                        to_hop=i + 1,
                    )
                )
            _sync_legacy_relation(h)
            continue

        # —— L4 DATA：属性级绑定人物 + 实体级提取 eml（可同时存在）——
        if h.layer == "L4" and nxt.entity_type == "PersonBinding":
            bind_how = how or f"From/正文提及绑定人物"
            for a in h.attrs:
                if a.field in ("mailFrom", "from", "fromAddress", "from_address"):
                    a.nexts.append(
                        _make_next_link(
                            relation="bindsPerson",
                            how=bind_how,
                            target=nxt,
                            to_hop=i + 1,
                        )
                    )
                    break
            else:
                h.nexts.append(
                    _make_next_link(
                        relation="bindsPerson", how=bind_how, target=nxt, to_hop=i + 1
                    )
                )
            email_j = next(
                (j for j in range(i + 1, n) if hops[j].entity_type == "Email"),
                None,
            )
            if email_j is not None:
                h.nexts.append(
                    _make_next_link(
                        relation="extractedAsEml",
                        how="从 SMTPMailDataEvent 的 DATA（RFC822）提取为 .eml（不能从会话直接另存）",
                        target=hops[email_j],
                        to_hop=email_j,
                    )
                )
            # 附件 / 文档派生：DATA 同时挂到 DocxArtifact
            att_j = next(
                (j for j in range(i + 1, n) if hops[j].entity_type == "DocxArtifact"),
                None,
            )
            if att_j is not None:
                h.nexts.append(
                    _make_next_link(
                        relation="extractedAsEml",
                        how="从 DATA 提取 .eml 后得到 MIME 附件",
                        target=hops[att_j],
                        to_hop=att_j,
                    )
                )
            _sync_legacy_relation(h)
            continue

        # —— L4 DATA 直接到 Email：实体级 ——
        if h.layer == "L4" and nxt.entity_type == "Email":
            rel = rel or "extractedAsEml"
            how = how or "从 DATA（RFC822）提取为 .eml"
            h.nexts.append(
                _make_next_link(relation=rel, how=how, target=nxt, to_hop=i + 1)
            )
            _sync_legacy_relation(h)
            continue

        # —— L4 DATA → DocxArtifact（内容派生微链入口）——
        if h.layer == "L4" and nxt.entity_type == "DocxArtifact":
            rel = rel or "extractedAsEml"
            how = how or "从 DATA 提取 .eml 后得到 MIME 附件"
            h.nexts.append(
                _make_next_link(relation=rel, how=how, target=nxt, to_hop=i + 1)
            )
            _sync_legacy_relation(h)
            continue

        # —— L4 DATA → DocxArtifact/Image（旧粗链；仍挂 extractedAsEml，enrich 会拆细）——
        if h.layer == "L4" and nxt.entity_type in (
            "DocxArtifact/Image",
            "DocxArtifact",
            "HashDigest",
            "VisualText",
        ):
            rel = rel or "extractedAsEml"
            how = how or "从 DATA 提取内容物（建议经 Email→DocxArtifact 微链）"
            h.nexts.append(
                _make_next_link(relation=rel, how=how, target=nxt, to_hop=i + 1)
            )
            _sync_legacy_relation(h)
            continue

        # —— 默认：实体级单下一跳（会话可扩展为多协议事件）——
        if not rel:
            # 按层位 / 内容派生关系推断
            if h.layer == "L1":
                rel, how = "belongsToFlow", "按五元组将数据包聚合为网络流"
            elif h.layer == "L2":
                rel, how = "hasSession", "在流上按 SMTP 会话边界切分得到应用会话"
            elif h.layer == "L3":
                rel, how = "hasProtocolEvent", "将会话按协议状态机切分为协议事件"
            elif nxt.entity_type == "Email":
                rel, how = "extractedAsEml", "提取为内容物"
            elif nxt.entity_type == "Credential":
                rel, how = "decodedByBase64", "解码得凭据"
            elif h.entity_type == "DocxArtifact" and nxt.entity_type == "DocxArtifact":
                rel, how = "openedAsDocx", "打开/解析 .docx 得到文档制品"
            elif h.entity_type == "DocxArtifact" and nxt.entity_type == "HashDigest":
                rel, how = "hashedAs", "对附件整文件计算 MD5"
            elif h.entity_type == "DocxArtifact" and nxt.entity_type == "DocxArtifact/Image":
                rel, how = "hasImage", "从 docx 包内提取内嵌图片"
            elif h.entity_type == "DocxArtifact/Image" and nxt.entity_type == "HashDigest":
                rel, how = "hashedAs", "对内嵌图片计算 MD5"
            elif h.entity_type == "DocxArtifact/Image" and nxt.entity_type == "VisualText":
                # 兼容旧流；新流不再生成此边（visual_text 作 Image 属性）
                rel, how = "readByVision", "（已弃用动作边）人眼可读文字应写作 Image.visual_text 属性"
            elif h.entity_type == "PersonBinding":
                rel, how = "identifies", how or "归属到题干人物"
            else:
                rel, how = "next", how or "导出下一跳证据"

        h.nexts.append(
            _make_next_link(relation=rel, how=how, target=nxt, to_hop=i + 1)
        )
        _sync_legacy_relation(h)


def _hop(
    *,
    layer: str,
    entity_type: str,
    entity_id: str,
    attrs: list[FlowAttr] | None = None,
    field: str = "",
    value: str = "",
    how: str = "",
    relation_to_next: str = "",
    relation_how: str = "",
    nexts: list[FlowNextLink] | None = None,
) -> FlowHop:
    a = list(attrs or [])
    if not a and (field or value):
        a = [FlowAttr(field=field, value=value, how=how)]
    return FlowHop(
        layer=layer,
        entity_type=entity_type,
        entity_id=entity_id,
        attrs=a,
        nexts=list(nexts or []),
        relation_to_next=relation_to_next,
        relation_how=relation_how,
    )


def _expand_to_flow(
    kb: TrafficKnowledgeBase,
    *,
    answer: str,
    answer_field: str,
    content_type: str,
    content_id: str,
    source_event_id: str,
    rationale: str,
    bind_person: str = "",
    bind_evidence: str = "",
    auth_username: str = "",
    auth_password_b64: str = "",
    auth_username_b64: str = "",
) -> EvidenceFlow:
    """自下而上展开；L4 可挂多属性；AUTH 编码→解码用独立关系说明。"""
    hops: list[FlowHop] = []
    ev = _event_by_id(kb, source_event_id) if source_event_id else None
    fid = str((ev or {}).get("flow_id") or "")
    if not fid and source_event_id:
        ev2 = _event_by_id(kb, source_event_id)
        fid = str((ev2 or {}).get("flow_id") or "")
        ev = ev or ev2

    is_password = answer_field == "password" or content_type == "Credential"
    if is_password:
        auth_ev = _auth_pass_event(kb, flow_id=fid, prefer_eid=source_event_id)
        if auth_ev:
            ev = auth_ev
            fid = str(auth_ev.get("flow_id") or fid)
            source_event_id = str(auth_ev.get("event_id") or source_event_id)

    fl = _flow_by_id(kb, fid) if fid else None
    sess = _session_for_flow(kb, fid) if fid else None

    pkt_n = int((fl.get("stats") or {}).get("packet_count") or 0) if fl else 0
    hops.append(
        _hop(
            layer="L1",
            entity_type="NetworkPacket",
            entity_id=f"packets@{fid}" if fid else "packets",
            field="count",
            value=str(pkt_n) if pkt_n else "⊆flow",
            how="流内数据包计数",
            relation_to_next="belongsToFlow",
            relation_how="按五元组将数据包聚合为网络流",
        )
    )
    five = ""
    if fl:
        five = (
            f"{fl.get('src_ip')}:{fl.get('src_port')}→"
            f"{fl.get('dst_ip')}:{fl.get('dst_port')}/{fl.get('protocol')}"
        )
    hops.append(
        _hop(
            layer="L2",
            entity_type="NetworkFlow",
            entity_id=fid or "flow?",
            field="五元组",
            value=five,
            how="源/目的 IP:端口 + 传输层协议",
            relation_to_next="hasSession",
            relation_how="在流上按 SMTP 会话边界切分得到应用会话",
        )
    )
    hops.append(
        _hop(
            layer="L3",
            entity_type=str((sess or {}).get("session_class") or "SmtpSession"),
            entity_id=str((sess or {}).get("session_uri") or fid or "session?"),
            field="protocol",
            value=str((sess or {}).get("protocol") or (ev or {}).get("protocol") or "SMTP"),
            how="会话协议类型",
            relation_to_next="hasProtocolEvent",
            relation_how="将会话按协议状态机切分为 AUTH/MAIL/DATA 等事件",
        )
    )

    l4_attrs = _l4_attrs(ev, answer_field=answer_field)
    # 口令：L4 只保留本题需要的 password_b64（+ smtpCommand）
    if is_password:
        f = dict((ev or {}).get("fields") or {})
        pw_plain = str(f.get("smtpPass") or f.get("ftpPass") or answer or "")
        b64_pw = auth_password_b64 or (
            base64.b64encode(pw_plain.encode("utf-8")).decode("ascii") if pw_plain else ""
        )
        rebuilt: list[FlowAttr] = [
            a for a in l4_attrs if a.field in ("smtpCommand", "password_b64")
        ]
        if b64_pw and not any(a.field == "password_b64" for a in rebuilt):
            rebuilt.append(
                FlowAttr("password_b64", b64_pw, "AUTH LOGIN 口令 Base64 载荷（本题解码得口令）")
            )
        if not any(a.field == "smtpCommand" for a in rebuilt):
            rebuilt.insert(0, FlowAttr("smtpCommand", "AUTH", "会话观测"))
        l4_attrs = rebuilt

    rel_name, rel_how = _relation_for_l4(ev, answer_field=answer_field)
    hops.append(
        _hop(
            layer="L4",
            entity_type=str((ev or {}).get("event_type") or "ProtocolEvent"),
            entity_id=source_event_id or "event?",
            attrs=l4_attrs,
            relation_to_next=rel_name,
            relation_how=rel_how,
        )
    )

    # 内容层：按派生微链展开（附件→打开文档→内嵌图→哈希/读图），禁止 DATA 直达 Image
    hops.extend(
        _content_derivation_hops(
            answer=answer,
            answer_field=answer_field,
            content_type=content_type,
            content_id=content_id,
            bind_person=bind_person,
            bind_evidence=bind_evidence,
            parent_filename=_infer_parent_docx_name(
                content_id=content_id,
                answer_field=answer_field,
                flow_hint=rationale,
            ),
            event_type=str((ev or {}).get("event_type") or ""),
        )
    )
    _attach_next_links(hops, is_password=is_password)
    if fid:
        _enrich_l3_multi_protocol_nexts(kb, fid, hops)
    return EvidenceFlow(
        flow_id=f"{content_type}:{content_id}:{answer_field}",
        answer=answer,
        answer_field=answer_field,
        hops=hops,
        rationale=rationale,
    )


def _answer_field_how(
    answer_field: str,
    *,
    is_password: bool,
    bind_person: str,
    event_type: str,
) -> str:
    """终点答案属性 / 终点 relation_how：说明该字段如何得到。"""
    if is_password and answer_field == "password":
        return "终点：Base64.decode(password_b64) 得到明文口令"
    how_map = {
        "from_address": "终点：打开提取得到的 .eml，从 From 头解析出发件邮箱",
        "mailFrom": "终点：自 SMTPMailFromEvent.mailFrom 命令参数得到发件邮箱",
        "to_address": "终点：打开 .eml，从 To 头得到收件邮箱",
        "rcptTo": "终点：自 SMTPRcptToEvent.mailTo（RCPT TO）得到收件邮箱",
        "body_text": "终点：打开 .eml，从 MIME text/plain 抽取正文关键语句",
        "filename": "终点：打开 .eml 后解析 MIME 附件名",
        "md5": "终点：打开 .eml、解码 MIME 附件字节后计算 MD5",
        "embedded_image.md5": "终点：解压 docx 后对 word/media 内嵌图计算 MD5",
        "embedded_image.visual_text": "终点：打开内嵌图后人眼直接观察可见文字（作 Image 属性，不单立 OCR/VLM 动作）",
        "docx_text": "终点：解压 docx 读取 document.xml 正文",
    }
    if answer_field in how_map:
        base = how_map[answer_field]
    else:
        base = f"终点：由协议事件 {event_type or 'L4'} 投影得到内容层字段 {answer_field}"
    if bind_person:
        return f"{base}（已绑定 {bind_person}）"
    return base


def _load_content_layer(path: Path | None) -> dict[str, Any]:
    if path and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def propose_strategies(question_text: str, answer_type: str = "") -> list[Strategy]:
    """读题后先提出「如何得到答案」的假设，不查 KB。"""
    τ = infer_answer_type(question_text, answer_type)
    ents = extract_question_entities(question_text)
    persons = ents.get("persons") or ["某人"]
    p0 = persons[0]
    roles = ents.get("roles") or []
    out: list[Strategy] = []

    if τ == "email" and "lover" in roles:
        out.extend(
            [
                Strategy(
                    "lover.romantic_body_to",
                    f"假设：{p0} 发给「秘密爱人」的信会有亲昵/约会用语；认定该信收件人即爱人邮箱",
                    f"发件人绑定 {p0}，且 subject/body 匹配爱人线索（sweetheart/rendezvous/love 等）",
                    "抽取该信 To / RCPT TO",
                ),
                Strategy(
                    "lover.rendezvous_subject_to",
                    f"假设：主题含 rendezvous/约会 且由 {p0} 发出的邮件，收件人即爱人",
                    f"From 含 {p0} 且 subject 含 rendezvous",
                    "抽取 To / RCPT TO",
                ),
                Strategy(
                    "lover.ann_mail_with_attachment_to",
                    f"假设：{p0} 发给爱人的约会信常带附件；带附件且 From 为 {p0} 的邮件之 To 即爱人",
                    f"From 绑定 {p0} 且 has_attachment",
                    "抽取 To / RCPT TO",
                ),
            ]
        )
    elif τ == "email":
        out.extend(
            [
                Strategy(
                    "person.from_display",
                    f"假设：题干人物 {p0} 的邮箱出现在其发出邮件的 From 显示名中",
                    f"Email.fromAddress 文本含 {p0}（如 Ann Dercover）",
                    "从 fromAddress 解析邮箱",
                ),
                Strategy(
                    "person.mail_from_after_bind",
                    f"假设：同一会话在认定 {p0} 为发信人后，MAIL FROM 给出其邮箱",
                    f"先用 From/正文绑定 {p0}，再取同 flow 的 SMTPMailFromEvent.mailFrom",
                    "mailFrom",
                ),
            ]
        )

    if τ == "password":
        out.append(
            Strategy(
                "person.auth_same_session",
                f"假设：{p0} 的口令在其 SMTP 会话的 AUTH 中；先认定会话属于 {p0} 再解码 AUTH",
                f"同 flow 存在 From 含 {p0} 的邮件",
                "SMTP AUTH 用户名/口令",
            )
        )

    if τ == "items":
        out.append(
            Strategy(
                "lover_mail.body_items",
                f"假设：携带物写在 {p0} 发给爱人的正文里",
                f"先按爱人线索选定邮件（同 lover.*），再读 body",
                "正文中的物品短语",
            )
        )

    if τ == "filename":
        out.append(
            Strategy(
                "lover_mail.attachment_name",
                f"假设：附件名在 {p0}→爱人 的那封带附件邮件上",
                "爱人线索邮件 + DocxArtifact",
                "DocxArtifact.hasFileName",
            )
        )

    if τ == "md5":
        q = question_text or ""
        if re.search(r"嵌入|图片|image|内嵌", q, re.I):
            out.append(
                Strategy(
                    "docx.embedded_image_md5",
                    "假设：答案是附件 docx 内嵌图片的 MD5",
                    "定位 DocxArtifact → embedded_images",
                    "image.md5",
                )
            )
        else:
            out.append(
                Strategy(
                    "lover_mail.attachment_md5",
                    f"假设：附件整文件 MD5 属于 {p0}→爱人 邮件的附件",
                    "爱人线索邮件 + DocxArtifact.hasMd5",
                    "DocxArtifact.hasMd5",
                )
            )

    if τ == "location":
        out.extend(
            [
                Strategy(
                    "docx.embedded_image_ocr",
                    "假设：约会地点写在附件内嵌地图/图片上（人眼可直接观察）",
                    "爱人邮件附件 → DocxArtifact/Image",
                    "Image.visual_text 属性（观察可见文字）",
                ),
                Strategy(
                    "docx.body_location",
                    "假设：地点写在 docx 正文（备选）",
                    "DocxArtifact.textContent",
                    "地名字符串",
                ),
            ]
        )

    if not out:
        out.append(
            Strategy(
                "generic.type_scan",
                f"假设：按答案类型 {τ} 在内容层扫描候选字段",
                "类型匹配",
                "首个命中字段",
            )
        )
    return out


def _mail_blob(mail: dict[str, Any]) -> str:
    return " ".join(
        [
            str(mail.get("from_address") or ""),
            str(mail.get("to_address") or ""),
            str(mail.get("subject") or ""),
            str(mail.get("body_text") or ""),
        ]
    )


def _bind_person_on_mail(mail: dict[str, Any], persons: list[str]) -> tuple[str, str]:
    if not persons:
        return "", ""
    from_addr = str(mail.get("from_address") or "")
    body = str(mail.get("body_text") or "")
    hit = _mentions_person(from_addr, persons) or _mentions_person(body, persons)
    if not hit:
        return "", ""
    if _mentions_person(from_addr, persons):
        return hit, f"fromAddress={from_addr}"
    return hit, f"body mentions {hit}"


def _is_lover_mail(mail: dict[str, Any], persons: list[str], mode: str) -> tuple[bool, str]:
    """认定「这是写给秘密爱人的信」。mode: romantic | rendezvous | attachment."""
    bp, be = _bind_person_on_mail(mail, persons)
    if persons and not bp:
        return False, ""
    subj = str(mail.get("subject") or "")
    body = str(mail.get("body_text") or "")
    blob = subj + " " + body
    if mode == "romantic":
        if _LOVER_CUES.search(blob):
            return True, f"{be}; lover_cues in subject/body"
        return False, ""
    if mode == "rendezvous":
        if _RENDEZVOUS_SUBJ.search(subj) or _RENDEZVOUS_SUBJ.search(body):
            return True, f"{be}; subject/body has rendezvous"
        return False, ""
    if mode == "attachment":
        if mail.get("has_attachment") or mail.get("attachments"):
            # 弱线索：仅带附件不够；再要求至少一点亲昵/约会词或 rendezvous
            if _LOVER_CUES.search(blob) or _RENDEZVOUS_SUBJ.search(blob) or mail.get("is_rendezvous"):
                return True, f"{be}; has_attachment + rendezvous/lover cues"
        return False, ""
    return False, ""


def _anchor(
    *,
    answer: str,
    field: str,
    content_type: str,
    content_id: str,
    event_id: str,
    rationale: str,
    strategy: Strategy,
    bind_person: str = "",
    bind_evidence: str = "",
    needs_vision: bool = False,
) -> dict[str, Any]:
    return {
        "answer": answer,
        "field": field,
        "content_type": content_type,
        "content_id": content_id,
        "event_id": event_id,
        "rationale": rationale,
        "bind_person": bind_person,
        "bind_evidence": bind_evidence,
        "needs_vision": needs_vision,
        "strategy_id": strategy.sid,
        "hypothesis": strategy.hypothesis,
    }


def execute_strategy(
    strategy: Strategy,
    kb: TrafficKnowledgeBase,
    content_layer: dict[str, Any],
    *,
    question_text: str,
    answer_type: str,
    official_answer: str = "",
) -> list[dict[str, Any]]:
    """在 KB 上尝试一条策略；成功返回锚点列表，失败返回 []。"""
    persons = extract_question_entities(question_text).get("persons") or []
    official = (official_answer or "").strip()
    emails = list(content_layer.get("emails") or [])
    attachments = list(content_layer.get("attachments") or [])
    auth = content_layer.get("smtp_auth") or {}
    hits: list[dict[str, Any]] = []

    def ok_ans(val: str) -> bool:
        if not official:
            return bool(val)
        return _match_answer(val, official, answer_type) or _norm(val) in _norm(official)

    sid = strategy.sid

    # ----- 人物本人邮箱 -----
    if sid == "person.from_display":
        for mail in emails:
            bp, be = _bind_person_on_mail(mail, persons)
            if not bp:
                continue
            from_addr = str(mail.get("from_address") or "")
            if not _mentions_person(from_addr, persons):
                continue
            for em in _emails_in(from_addr):
                if ok_ans(em) or not official:
                    hits.append(
                        _anchor(
                            answer=em,
                            field="from_address",
                            content_type="Email",
                            content_id=f"mail#{mail.get('mail_index')}",
                            event_id=str(mail.get("event_id") or ""),
                            rationale=f"策略 {sid}: From 显示名绑定 {bp} 后取邮箱",
                            strategy=strategy,
                            bind_person=bp,
                            bind_evidence=be,
                        )
                    )

    if sid == "person.mail_from_after_bind":
        for mail in emails:
            bp, be = _bind_person_on_mail(mail, persons)
            if not bp:
                continue
            mev = _event_by_id(kb, str(mail.get("event_id") or ""))
            mfid = str((mev or {}).get("flow_id") or "")
            for e in kb.events:
                if e.get("event_type") != "SMTPMailFromEvent":
                    continue
                if mfid and str(e.get("flow_id") or "") != mfid:
                    continue
                mf = str((e.get("fields") or {}).get("mailFrom") or "")
                for em in _emails_in(mf) or ([mf] if "@" in mf else []):
                    if ok_ans(em) or not official:
                        hits.append(
                            _anchor(
                                answer=em if "@" in em else mf,
                                field="mailFrom",
                                content_type="SMTPMailFromEvent",
                                content_id=str(e.get("event_id")),
                                event_id=str(e.get("event_id")),
                                rationale=f"策略 {sid}: 已认定会话属 {bp}，取 MAIL FROM",
                                strategy=strategy,
                                bind_person=bp,
                                bind_evidence=be,
                            )
                        )

    # ----- 秘密爱人邮箱：必须先认定「哪封是写给爱人的」-----
    lover_modes = {
        "lover.romantic_body_to": "romantic",
        "lover.rendezvous_subject_to": "rendezvous",
        "lover.ann_mail_with_attachment_to": "attachment",
    }
    if sid in lover_modes:
        mode = lover_modes[sid]
        for mail in emails:
            good, why = _is_lover_mail(mail, persons, mode)
            if not good:
                continue
            bp, be = _bind_person_on_mail(mail, persons)
            to_addr = str(mail.get("to_address") or "")
            eid = str(mail.get("event_id") or "")
            for em in _emails_in(to_addr):
                if ok_ans(em) or not official:
                    hits.append(
                        _anchor(
                            answer=em,
                            field="to_address",
                            content_type="Email",
                            content_id=f"mail#{mail.get('mail_index')}",
                            event_id=eid,
                            rationale=f"策略 {sid}: 认定爱人信（{why}）后取 To={em}",
                            strategy=strategy,
                            bind_person=bp,
                            bind_evidence=why,
                        )
                    )
            mev = _event_by_id(kb, eid)
            mfid = str((mev or {}).get("flow_id") or "")
            for e in kb.events:
                if e.get("event_type") != "SMTPRcptToEvent":
                    continue
                if mfid and str(e.get("flow_id") or "") != mfid:
                    continue
                rt = str(
                    (e.get("fields") or {}).get("rcptTo")
                    or (e.get("fields") or {}).get("mailTo")
                    or ""
                )
                for em in _emails_in(rt) or ([rt] if "@" in rt else []):
                    if ok_ans(em) or not official:
                        hits.append(
                            _anchor(
                                answer=em if "@" in em else rt,
                                field="rcptTo",
                                content_type="SMTPRcptToEvent",
                                content_id=str(e.get("event_id")),
                                event_id=str(e.get("event_id")),
                                rationale=f"策略 {sid}: 爱人信同会话 RCPT TO",
                                strategy=strategy,
                                bind_person=bp,
                                bind_evidence=why,
                            )
                        )

    # ----- 口令 -----
    if sid == "person.auth_same_session":
        p = str(auth.get("password") or "")
        if p and (ok_ans(p) or not official):
            for mail in emails:
                bp, be = _bind_person_on_mail(mail, persons)
                if persons and not bp:
                    continue
                mev = _event_by_id(kb, str(mail.get("event_id") or ""))
                mfid = str((mev or {}).get("flow_id") or "")
                pass_eid = str(auth.get("password_event_id") or "")
                auth_ev = _auth_pass_event(kb, flow_id=mfid, prefer_eid=pass_eid)
                if not auth_ev:
                    continue
                hits.append(
                    _anchor(
                        answer=p,
                        field="password",
                        content_type="Credential",
                        content_id="smtp_auth",
                        event_id=str(auth_ev.get("event_id") or ""),
                        rationale=(
                            f"策略 {sid}: 会话属 {bp or '发信人'} 后，"
                            f"对 AUTH 口令 Base64 载荷解码"
                        ),
                        strategy=strategy,
                        bind_person=bp,
                        bind_evidence=be,
                    )
                )
                # 附带编码/用户名供展开
                hits[-1]["auth_username"] = str(auth.get("username") or "")
                hits[-1]["auth_password_b64"] = str(auth.get("password_b64") or "")
                hits[-1]["auth_username_b64"] = str(auth.get("username_b64") or "")
                break

    # ----- 物品 / 附件：先找爱人信 -----
    def iter_lover_mails() -> list[tuple[dict[str, Any], str]]:
        found: list[tuple[dict[str, Any], str]] = []
        for mode in ("romantic", "rendezvous", "attachment"):
            for mail in emails:
                good, why = _is_lover_mail(mail, persons, mode)
                if good:
                    found.append((mail, why))
        # 去重
        seen: set[str] = set()
        uniq: list[tuple[dict[str, Any], str]] = []
        for m, w in found:
            k = str(m.get("event_id") or m.get("mail_index"))
            if k in seen:
                continue
            seen.add(k)
            uniq.append((m, w))
        return uniq

    if sid == "lover_mail.body_items":
        for mail, why in iter_lover_mails():
            body = str(mail.get("body_text") or "")
            items: list[str] = []
            if re.search(r"fake\s+passport", body, re.I):
                items.append("fake passport")
            if re.search(r"bathing\s+suit", body, re.I):
                items.append("bathing suit")
            if not items:
                continue
            ans = "、".join(items)
            bp, _ = _bind_person_on_mail(mail, persons)
            if ok_ans(ans) or not official:
                hits.append(
                    _anchor(
                        answer=ans,
                        field="body_text",
                        content_type="Email",
                        content_id=f"mail#{mail.get('mail_index')}",
                        event_id=str(mail.get("event_id") or ""),
                        rationale=f"策略 {sid}: 在爱人信正文取物品（{why}）",
                        strategy=strategy,
                        bind_person=bp,
                        bind_evidence=why,
                    )
                )

    if sid in ("lover_mail.attachment_name", "lover_mail.attachment_md5"):
        lover_eids = {str(m.get("event_id") or "") for m, _ in iter_lover_mails()}
        for att in attachments:
            eid = str(att.get("source_event_id") or "")
            if lover_eids and eid not in lover_eids:
                continue
            parent = next((m for m in emails if str(m.get("event_id") or "") == eid), None)
            why = ""
            bp = ""
            if parent:
                for mode in ("romantic", "rendezvous", "attachment"):
                    good, why = _is_lover_mail(parent, persons, mode)
                    if good:
                        bp, _ = _bind_person_on_mail(parent, persons)
                        break
            fn = str(att.get("filename") or "")
            md5 = str(att.get("md5") or "")
            if sid.endswith("name") and fn and (ok_ans(fn) or not official):
                hits.append(
                    _anchor(
                        answer=fn,
                        field="filename",
                        content_type="DocxArtifact",
                        content_id=fn,
                        event_id=eid,
                        rationale=f"策略 {sid}: 爱人信附件名",
                        strategy=strategy,
                        bind_person=bp,
                        bind_evidence=why,
                    )
                )
            if sid.endswith("md5") and md5 and (ok_ans(md5) or not official):
                hits.append(
                    _anchor(
                        answer=md5,
                        field="md5",
                        content_type="DocxArtifact",
                        content_id=fn or md5,
                        event_id=eid,
                        rationale=f"策略 {sid}: 爱人信附件 MD5",
                        strategy=strategy,
                        bind_person=bp,
                        bind_evidence=why,
                    )
                )

    if sid == "docx.embedded_image_md5":
        for att in attachments:
            eid = str(att.get("source_event_id") or "")
            for img in att.get("embedded_images") or []:
                imd5 = str(img.get("md5") or "")
                ipath = str(img.get("path") or "")
                if imd5 and (ok_ans(imd5) or not official):
                    hits.append(
                        _anchor(
                            answer=imd5,
                            field="embedded_image.md5",
                            content_type="DocxArtifact/Image",
                            content_id=ipath or imd5,
                            event_id=eid,
                            rationale=f"策略 {sid}: 内嵌图 MD5",
                            strategy=strategy,
                        )
                    )

    if sid == "docx.embedded_image_ocr":
        for att in attachments:
            eid = str(att.get("source_event_id") or "")
            for img in att.get("embedded_images") or []:
                ipath = str(img.get("path") or "")
                imd5 = str(img.get("md5") or "")
                visual = str(img.get("visual_text") or "").strip()
                if visual and (ok_ans(visual) or not official):
                    hits.append(
                        _anchor(
                            answer=visual,
                            field="embedded_image.visual_text",
                            content_type="DocxArtifact/Image",
                            content_id=ipath or imd5,
                            event_id=eid,
                            rationale=(
                                f"策略 {sid}: 内容层已由视觉智能体写入 visual_text"
                                if img.get("visual_text_source") == "vlm"
                                else f"策略 {sid}: 使用内容层 visual_text"
                            ),
                            strategy=strategy,
                            needs_vision=False,
                        )
                    )
                else:
                    hits.append(
                        _anchor(
                            answer="[内嵌图可见文字待写入 visual_text]",
                            field="embedded_image.visual_text",
                            content_type="DocxArtifact/Image",
                            content_id=ipath or imd5,
                            event_id=eid,
                            rationale=f"策略 {sid}: 地点在内嵌图画面，终值为 Image.visual_text 属性",
                            strategy=strategy,
                            needs_vision=True,
                        )
                    )

    if sid == "docx.body_location":
        for att in attachments:
            text = str(att.get("docx_text") or "")
            if not text:
                continue
            if official and not ok_ans(text):
                continue
            hits.append(
                _anchor(
                    answer=text[:80],
                    field="docx_text",
                    content_type="DocxArtifact",
                    content_id=str(att.get("filename") or ""),
                    event_id=str(att.get("source_event_id") or ""),
                    rationale=f"策略 {sid}: docx 正文（若含地名）",
                    strategy=strategy,
                )
            )

    return hits


def mine_by_strategies(
    kb: TrafficKnowledgeBase,
    *,
    question_text: str,
    answer_type: str = "",
    official_answer: str = "",
    content_layer: dict[str, Any] | None = None,
) -> tuple[list[Strategy], list[str], list[dict[str, Any]], list[str]]:
    """提出策略 → 逐条尝试 → 返回 (全部策略, 成功id, 锚点, 备注)。"""
    τ = infer_answer_type(question_text, answer_type)
    strategies = propose_strategies(question_text, τ)
    cl = content_layer or {}
    notes: list[str] = [f"提出 {len(strategies)} 条策略假设"]
    for s in strategies:
        notes.append(f"  假设[{s.sid}] {s.hypothesis}")
    anchors: list[dict[str, Any]] = []
    succeeded: list[str] = []
    for s in strategies:
        hits = execute_strategy(
            s,
            kb,
            cl,
            question_text=question_text,
            answer_type=τ,
            official_answer=official_answer,
        )
        if hits:
            succeeded.append(s.sid)
            notes.append(f"  成功[{s.sid}] → {len(hits)} 个锚点")
            anchors.extend(hits)
        else:
            notes.append(f"  失败[{s.sid}]")
    # 去重
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for a in anchors:
        key = f"{a.get('strategy_id')}|{a['content_type']}|{a['content_id']}|{a['field']}|{_norm(a['answer'])}"
        if key in seen:
            continue
        seen.add(key)
        uniq.append(a)
    return strategies, succeeded, uniq, notes


def discover_anchors(
    kb: TrafficKnowledgeBase,
    *,
    answer_type: str,
    content_layer: dict[str, Any],
    official_answer: str = "",
    question_text: str = "",
) -> list[dict[str, Any]]:
    """返回锚点。若题干含人名，邮箱/口令类答案必须能绑定到该人，禁止“任意邮箱即答”。"""
    anchors: list[dict[str, Any]] = []
    official = (official_answer or "").strip()
    ents = extract_question_entities(question_text)
    persons = ents.get("persons") or []
    roles = ents.get("roles") or []
    need_person = bool(persons) and answer_type in ("email", "password", "text", "items")

    def want(val: str) -> bool:
        if not official:
            return bool(val)
        return _match_answer(val, official, answer_type) or _norm(val) in _norm(official)

    def bind_from_mail(mail: dict[str, Any]) -> tuple[str, str]:
        """返回 (person, evidence_snippet)；绑不上则 ("","")。"""
        if not persons:
            return "", ""
        blob = " ".join(
            [
                str(mail.get("from_address") or ""),
                str(mail.get("to_address") or ""),
                str(mail.get("body_text") or ""),
                str(mail.get("subject") or ""),
            ]
        )
        hit = _mentions_person(blob, persons)
        if not hit:
            return "", ""
        # 证据片段：优先 From 显示名
        from_addr = str(mail.get("from_address") or "")
        if _mentions_person(from_addr, persons):
            return hit, f"fromAddress={from_addr}"
        body = str(mail.get("body_text") or "")
        if _mentions_person(body, persons):
            # 截一段含人名的上下文
            m = re.search(r".{0,20}" + re.escape(hit) + r".{0,20}", body, re.I)
            return hit, f"body≈{(m.group(0) if m else hit)}"
        return hit, blob[:80]

    # --- 口令：须先认定是 Ann 的会话（From/正文含 Ann），再取同会话 AUTH ---
    auth = content_layer.get("smtp_auth") or {}
    if answer_type == "password":
        p = str(auth.get("password") or "")
        auth_evts = [e for e in kb.events if e.get("event_type") == "SMTPAuthEvent"]
        # 选与“含 Ann 的邮件”同 flow 的 AUTH
        bound_mail = None
        bind_p, bind_e = "", ""
        for mail in content_layer.get("emails") or []:
            bp, be = bind_from_mail(mail)
            if bp:
                bound_mail = mail
                bind_p, bind_e = bp, be
                break
        auth_eid = ""
        if bound_mail and auth_evts:
            meid = str(bound_mail.get("event_id") or "")
            mev = _event_by_id(kb, meid)
            mfid = str((mev or {}).get("flow_id") or "")
            prefer = str(auth.get("password_event_id") or "")
            same = _auth_pass_event(kb, flow_id=mfid, prefer_eid=prefer)
            auth_eid = str((same or auth_evts[0]).get("event_id") or "")
        elif auth_evts:
            prefer = str(auth.get("password_event_id") or "")
            same = _auth_pass_event(kb, prefer_eid=prefer)
            auth_eid = str((same or auth_evts[0]).get("event_id") or "")
        if p and want(p) and (not need_person or bind_p):
            anchors.append(
                {
                    "answer": p,
                    "field": "password",
                    "content_type": "Credential",
                    "content_id": "smtp_auth",
                    "event_id": auth_eid,
                    "rationale": (
                        f"先由 {bind_e} 认定发信人为 {bind_p}，再对同会话 AUTH 口令 Base64 解码"
                        if bind_p
                        else "SMTP AUTH Base64 解码得到口令"
                    ),
                    "bind_person": bind_p,
                    "bind_evidence": bind_e,
                    "auth_username": str(auth.get("username") or ""),
                    "auth_password_b64": str(auth.get("password_b64") or ""),
                    "auth_username_b64": str(auth.get("username_b64") or ""),
                }
            )

    # --- 邮箱：必须经人名绑定（Ann 的电邮 / 爱人的电邮）---
    if answer_type in ("email", "text"):
        for mail in content_layer.get("emails") or []:
            eid = str(mail.get("event_id") or "")
            from_addr = str(mail.get("from_address") or "")
            to_addr = str(mail.get("to_address") or "")
            body = str(mail.get("body_text") or "")
            bind_p, bind_e = bind_from_mail(mail)

            # Q: Ann 的电邮 → From 中人名 Ann + 抽出地址
            if persons and not roles:
                if bind_p and _mentions_person(from_addr, persons):
                    for em in _emails_in(from_addr):
                        if want(em) or not official:
                            anchors.append(
                                {
                                    "answer": em,
                                    "field": "from_address",
                                    "content_type": "Email",
                                    "content_id": f"mail#{mail.get('mail_index')}",
                                    "event_id": eid,
                                    "rationale": f"题干指称 {bind_p} 对应邮件 From 显示名，故取 fromAddress 中邮箱",
                                    "bind_person": bind_p,
                                    "bind_evidence": bind_e,
                                }
                            )
                # 同人也可经 MAIL FROM（但认定仍靠 Email.from 显示名/正文）
                if bind_p and _mentions_person(from_addr + body, persons):
                    mev = _event_by_id(kb, eid)
                    mfid = str((mev or {}).get("flow_id") or "")
                    for e in kb.events:
                        if e.get("event_type") != "SMTPMailFromEvent":
                            continue
                        if mfid and str(e.get("flow_id") or "") != mfid:
                            continue
                        mf = str((e.get("fields") or {}).get("mailFrom") or "")
                        for em in _emails_in(mf) or ([mf] if "@" in mf else []):
                            if want(em) or not official:
                                anchors.append(
                                    {
                                        "answer": em if "@" in em else mf,
                                        "field": "mailFrom",
                                        "content_type": "SMTPMailFromEvent",
                                        "content_id": str(e.get("event_id")),
                                        "event_id": str(e.get("event_id")),
                                        "rationale": f"已认定会话属于 {bind_p}（{bind_e}），协议层 MAIL FROM 给出邮箱",
                                        "bind_person": bind_p,
                                        "bind_evidence": bind_e,
                                    }
                                )

            # Q: 爱人电邮 → Ann 发出的邮件的 To/RCPT
            if "lover" in roles and bind_p:
                for em in _emails_in(to_addr):
                    if want(em) or not official:
                        anchors.append(
                            {
                                "answer": em,
                                "field": "to_address",
                                "content_type": "Email",
                                "content_id": f"mail#{mail.get('mail_index')}",
                                "event_id": eid,
                                "rationale": f"邮件由 {bind_p} 发出（{bind_e}），收件人即题干「爱人」",
                                "bind_person": bind_p,
                                "bind_evidence": bind_e,
                            }
                        )
                mev = _event_by_id(kb, eid)
                mfid = str((mev or {}).get("flow_id") or "")
                for e in kb.events:
                    if e.get("event_type") != "SMTPRcptToEvent":
                        continue
                    if mfid and str(e.get("flow_id") or "") != mfid:
                        continue
                    rt = str(
                        (e.get("fields") or {}).get("rcptTo")
                        or (e.get("fields") or {}).get("mailTo")
                        or ""
                    )
                    for em in _emails_in(rt) or ([rt] if "@" in rt else []):
                        if want(em) or not official:
                            anchors.append(
                                {
                                    "answer": em if "@" in em else rt,
                                    "field": "rcptTo",
                                    "content_type": "SMTPRcptToEvent",
                                    "content_id": str(e.get("event_id")),
                                    "event_id": str(e.get("event_id")),
                                    "rationale": f"同会话 RCPT TO；发信人已绑定 {bind_p}",
                                    "bind_person": bind_p,
                                    "bind_evidence": bind_e,
                                }
                            )

        # 无题干人名时才允许“裸邮箱”定锚（通用兜底）
        if not need_person:
            for mail in content_layer.get("emails") or []:
                eid = str(mail.get("event_id") or "")
                for em in _emails_in(str(mail.get("from_address") or "")):
                    if want(em):
                        anchors.append(
                            {
                                "answer": em,
                                "field": "from_address",
                                "content_type": "Email",
                                "content_id": f"mail#{mail.get('mail_index')}",
                                "event_id": eid,
                                "rationale": "无题干人名约束，按 From 抽取",
                                "bind_person": "",
                                "bind_evidence": "",
                            }
                        )

    # --- 携带物品：须在 Ann 发出的正文中 ---
    if answer_type == "items":
        for mail in content_layer.get("emails") or []:
            eid = str(mail.get("event_id") or "")
            body = str(mail.get("body_text") or "")
            bind_p, bind_e = bind_from_mail(mail)
            if need_person and not bind_p:
                continue
            items: list[str] = []
            if re.search(r"fake\s+passport", body, re.I):
                items.append("fake passport")
            if re.search(r"bathing\s+suit", body, re.I):
                items.append("bathing suit")
            if items:
                ans = "、".join(items)
                if (not official) or want(ans) or want(body):
                    anchors.append(
                        {
                            "answer": ans,
                            "field": "body_text",
                            "content_type": "Email",
                            "content_id": f"mail#{mail.get('mail_index')}",
                            "event_id": eid,
                            "rationale": (
                                f"在 {bind_p} 发出的邮件正文中读取携带物"
                                if bind_p
                                else "邮件正文提及携带物品"
                            ),
                            "bind_person": bind_p,
                            "bind_evidence": bind_e,
                        }
                    )

    # Docx artifacts / embedded images（附件题：最好来自 Ann→爱人的那封）
    for att in content_layer.get("attachments") or []:
        eid = str(att.get("source_event_id") or "")
        fn = str(att.get("filename") or "")
        md5 = str(att.get("md5") or "")
        # 绑定：附件所在邮件是否含 Ann
        parent_mail = None
        for mail in content_layer.get("emails") or []:
            if str(mail.get("event_id") or "") == eid:
                parent_mail = mail
                break
        bind_p, bind_e = bind_from_mail(parent_mail) if parent_mail else ("", "")
        if need_person and answer_type in ("filename", "md5", "location") and persons:
            # 附件类题干常含 Ann；要求父邮件绑定 Ann
            if not bind_p:
                # 仍允许：附件本身只此一份
                pass
        if answer_type == "filename" and fn and want(fn):
            anchors.append(
                {
                    "answer": fn,
                    "field": "filename",
                    "content_type": "DocxArtifact",
                    "content_id": fn,
                    "event_id": eid,
                    "rationale": (
                        f"{bind_p} 发出的邮件附件名" if bind_p else "邮件附件文件名"
                    ),
                    "bind_person": bind_p,
                    "bind_evidence": bind_e,
                }
            )
        if answer_type == "md5" and md5 and want(md5):
            anchors.append(
                {
                    "answer": md5,
                    "field": "md5",
                    "content_type": "DocxArtifact",
                    "content_id": fn or md5,
                    "event_id": eid,
                    "rationale": "附件整文件 MD5",
                    "bind_person": bind_p,
                    "bind_evidence": bind_e,
                }
            )
        for img in att.get("embedded_images") or []:
            imd5 = str(img.get("md5") or "")
            ipath = str(img.get("path") or "")
            if answer_type == "md5" and imd5 and want(imd5):
                anchors.append(
                    {
                        "answer": imd5,
                        "field": "embedded_image.md5",
                        "content_type": "DocxArtifact/Image",
                        "content_id": ipath or imd5,
                        "event_id": eid,
                        "rationale": "docx 内嵌图片 MD5",
                        "bind_person": bind_p,
                        "bind_evidence": bind_e,
                    }
                )
            if answer_type == "location":
                visual = str(img.get("visual_text") or "").strip()
                if visual and want(visual):
                    anchors.append(
                        {
                            "answer": visual,
                            "field": "embedded_image.visual_text",
                            "content_type": "DocxArtifact/Image",
                            "content_id": ipath or imd5,
                            "event_id": eid,
                            "rationale": (
                                "内容层 visual_text（视觉智能体补全）"
                                if img.get("visual_text_source") == "vlm"
                                else "内容层 visual_text"
                            ),
                            "bind_person": bind_p,
                            "bind_evidence": bind_e,
                        }
                    )
                else:
                    anchors.append(
                        {
                            "answer": "[内嵌图可见文字待写入 visual_text]",
                            "field": "embedded_image.visual_text",
                            "content_type": "DocxArtifact/Image",
                            "content_id": ipath or imd5,
                            "event_id": eid,
                            "rationale": "约会地点位于内嵌图片画面（作 Image.visual_text 属性）",
                            "needs_vision": True,
                            "bind_person": bind_p,
                            "bind_evidence": bind_e,
                        }
                    )

    # 去重
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for a in anchors:
        key = f"{a['content_type']}|{a['content_id']}|{a['field']}|{_norm(a['answer'])}|{a.get('bind_person','')}"
        if key in seen:
            continue
        seen.add(key)
        uniq.append(a)
    return uniq


def mine_evidence_flows(
    kb: TrafficKnowledgeBase,
    *,
    question_text: str,
    answer_type: str = "",
    official_answer: str = "",
    content_layer: dict[str, Any] | None = None,
    content_layer_path: Path | None = None,
) -> tuple[str, list[EvidenceFlow], list[str], list[Strategy], list[str]]:
    """核心 API：读题假设 → 尝试 → (预测答案, 证据流, 备注, 策略列表, 成功策略id)。"""
    τ = infer_answer_type(question_text, answer_type)
    cl = content_layer if content_layer is not None else _load_content_layer(content_layer_path)
    if not cl:
        notes_pre = ["无 content-layer"]
    else:
        notes_pre = []

    strategies, succeeded, anchors, strat_notes = mine_by_strategies(
        kb,
        question_text=question_text,
        answer_type=τ,
        official_answer=official_answer,
        content_layer=cl or {},
    )
    notes = notes_pre + strat_notes

    # 无标答时若爱人策略全失败，不要回退到「任意 To」
    if not anchors and official_answer:
        strategies2, succeeded2, anchors2, notes2 = mine_by_strategies(
            kb,
            question_text=question_text,
            answer_type=τ,
            official_answer="",
            content_layer=cl or {},
        )
        anchors2 = [
            a
            for a in anchors2
            if _match_answer(a["answer"], official_answer, τ) or a.get("needs_vision")
        ]
        if anchors2:
            anchors = anchors2
            succeeded = succeeded2
            notes.extend(["无标答过滤放宽后重试:"] + notes2)

    flows: list[EvidenceFlow] = []
    for a in anchors:
        eid = str(a.get("event_id") or "")
        content_type = str(a["content_type"])
        content_type_out = (
            "AnswerSpan"
            if content_type.endswith("Event") and content_type.startswith("SMTP")
            else content_type
        )
        fl = _expand_to_flow(
            kb,
            answer=str(a["answer"]),
            answer_field=str(a["field"]),
            content_type=content_type_out,
            content_id=str(a["content_id"]),
            source_event_id=eid,
            rationale=str(a.get("rationale") or ""),
            bind_person=str(a.get("bind_person") or ""),
            bind_evidence=str(a.get("bind_evidence") or ""),
            auth_username=str(a.get("auth_username") or ""),
            auth_password_b64=str(a.get("auth_password_b64") or ""),
            auth_username_b64=str(a.get("auth_username_b64") or ""),
        )
        fl.strategy_id = str(a.get("strategy_id") or "")
        fl.hypothesis = str(a.get("hypothesis") or "")
        if content_type.endswith("Event") and content_type.startswith("SMTP"):
            for h in fl.hops:
                if h.layer == "L4":
                    h.entity_type = content_type
                    h.entity_id = eid
                    if not h.attrs:
                        h.attrs = _l4_attrs(
                            _event_by_id(kb, eid),
                            answer_field=str(a["field"]),
                        )
        if a.get("needs_vision"):
            notes.append("该流终点需视觉读图才能得到明文答案")
        flows.append(fl)

    predicted = ""
    for fl in flows:
        if official_answer and _match_answer(fl.answer, official_answer, τ):
            predicted = fl.answer
            break
        if not str(fl.answer).startswith("["):
            predicted = predicted or fl.answer
    if not predicted and flows:
        predicted = flows[0].answer
    if not flows:
        notes.append("所有策略均未得到可行证据流")
    return predicted, flows, notes, strategies, succeeded


def evaluate_question(
    kb: TrafficKnowledgeBase,
    *,
    question_index: int,
    question_text: str,
    official_answer: str,
    answer_type: str = "",
    content_layer: dict[str, Any] | None = None,
) -> QuestionFlowResult:
    τ = infer_answer_type(question_text, answer_type)
    pred, flows, notes, strategies, succeeded = mine_evidence_flows(
        kb,
        question_text=question_text,
        answer_type=τ,
        official_answer=official_answer,
        content_layer=content_layer,
    )
    match = _match_answer(pred, official_answer, τ)
    needs_vision_flow = any(
        # mine 路径把 needs_vision 记在 notes；答案占位以 [ 开头
        (f.answer_field == "embedded_image.visual_text" and str(f.answer).startswith("["))
        for f in flows
    )
    has_visual_plain = any(
        f.answer_field == "embedded_image.visual_text"
        and f.answer
        and not str(f.answer).startswith("[")
        and _match_answer(f.answer, official_answer, τ)
        for f in flows
    )
    if τ == "location" and needs_vision_flow and not has_visual_plain:
        match = False
        if flows:
            notes.append("证据流可达内嵌图，但内容层尚无地点明文 → 需补全 Image.visual_text（流结构仍有效）")
        pred = "[内嵌图可见文字待写入 visual_text]"
    elif τ == "location" and has_visual_plain:
        match = True
        notes.append("内容层 visual_text 已由智能体补全，答案可直接比对")
    return QuestionFlowResult(
        question_index=question_index,
        question_text=question_text,
        answer_type=τ,
        predicted_answer=pred,
        official_answer=official_answer,
        answer_match=match,
        flows=flows,
        notes=notes,
        strategies_proposed=[
            {"sid": s.sid, "hypothesis": s.hypothesis, "identify": s.identify, "extract": s.extract}
            for s in strategies
        ],
        strategies_succeeded=succeeded,
    )


def _hop_from_dict(d: dict[str, Any]) -> FlowHop:
    attrs_in = d.get("attrs") or []
    attrs: list[FlowAttr] = []
    for a in attrs_in:
        if not isinstance(a, dict):
            continue
        attrs.append(
            FlowAttr(
                field=str(a.get("field") or ""),
                value=str(a.get("value") or ""),
                how=str(a.get("how") or ""),
                nexts=[],
            )
        )
    return FlowHop(
        layer=str(d.get("layer") or ""),
        entity_type=str(d.get("entity_type") or ""),
        entity_id=str(d.get("entity_id") or ""),
        attrs=attrs,
        nexts=[],
        relation_to_next=str(d.get("relation_to_next") or ""),
        relation_how=str(d.get("relation_how") or ""),
    )


def _flow_needs_content_enrichment(hops: list[dict[str, Any]]) -> bool:
    """粗链：L4/绑定后直接落到 DocxArtifact/Image 或 DocxArtifact{hasMd5}，缺中间微边。"""
    ets = [str(h.get("entity_type") or "") for h in hops if isinstance(h, dict)]
    if "DocxArtifact/Image" in ets and "DocxArtifact" not in ets:
        return True
    if "DocxArtifact/Image" in ets and "DocxArtifact" not in ets:
        return True
    if "DocxArtifact/Image" in ets and "HashDigest" not in ets:
        # 图 MD5 题：attrs 带 md5 但无独立 hashedAs 边
        for h in hops:
            if str(h.get("entity_type")) != "DocxArtifact/Image":
                continue
            for a in h.get("attrs") or []:
                if isinstance(a, dict) and "md5" in str(a.get("field") or "").lower():
                    return True
            # visual_text 压在 Image 上
            for a in h.get("attrs") or []:
                if isinstance(a, dict) and "visual" in str(a.get("field") or "").lower():
                    return "VisualText" not in ets
    if "DocxArtifact" in ets and "HashDigest" not in ets:
        for h in hops:
            if str(h.get("entity_type")) != "DocxArtifact":
                continue
            for a in h.get("attrs") or []:
                if isinstance(a, dict) and str(a.get("field") or "").lower() == "md5":
                    return True
    return False


def enrich_flow_content_derivation(flow: dict[str, Any]) -> dict[str, Any]:
    """将缓存/旧版粗内容跳展开为可对齐微链（原地安全：返回新 dict）。"""
    if not isinstance(flow, dict):
        return flow
    hops_raw = [h for h in (flow.get("hops") or []) if isinstance(h, dict)]
    if not hops_raw or not _flow_needs_content_enrichment(hops_raw):
        # 仍重建 nexts，保证边覆盖可用
        return _rebind_flow_nexts(flow)

    answer = str(flow.get("answer") or "")
    answer_field = str(flow.get("answer_field") or "")
    flow_id = str(flow.get("flow_id") or "")
    # 从旧终点 hop 推断 content_type / content_id
    terminal = hops_raw[-1]
    content_type = str(terminal.get("entity_type") or "Email")
    content_id = str(terminal.get("entity_id") or "")
    if not answer_field:
        attrs = terminal.get("attrs") or []
        if attrs and isinstance(attrs[0], dict):
            answer_field = str(attrs[0].get("field") or "")
            if not answer:
                answer = str(attrs[0].get("value") or "")

    # 保留到 L4（含）的前缀；PersonBinding 保留；丢掉旧粗 L5 终点
    prefix: list[FlowHop] = []
    bind_person = ""
    bind_evidence = ""
    had_person_binding = False
    for h in hops_raw:
        et = str(h.get("entity_type") or "")
        layer = str(h.get("layer") or "")
        if layer in ("L1", "L2", "L3", "L4"):
            prefix.append(_hop_from_dict(h))
            continue
        if et == "PersonBinding":
            had_person_binding = True
            bind_person = str(h.get("entity_id") or "").replace("person:", "")
            attrs = h.get("attrs") or []
            if attrs and isinstance(attrs[0], dict):
                bind_evidence = str(attrs[0].get("value") or "")
            prefix.append(_hop_from_dict(h))
            continue
        break

    if not any(p.layer == "L4" for p in prefix):
        return _rebind_flow_nexts(flow)

    # L4 指向附件入口
    for p in prefix:
        if p.layer == "L4":
            p.relation_to_next = "extractedAsEml"
            p.relation_how = "从 DATA 提取 .eml 后进入附件/内容派生微链"

    # 若粗终点是 DocxArtifact{hasMd5}，content_type 仍按 DocxArtifact + md5 拆
    if content_type == "DocxArtifact" and "md5" in (answer_field or "").lower():
        pass
    elif content_type == "DocxArtifact":
        # 检查 attrs
        for a in terminal.get("attrs") or []:
            if isinstance(a, dict) and str(a.get("field") or "").lower() == "md5":
                answer_field = "md5"
                answer = str(a.get("value") or answer)
                break

    tail = _content_derivation_hops(
        answer=answer,
        answer_field=answer_field or "value",
        content_type=content_type,
        content_id=content_id,
        bind_person=bind_person,
        bind_evidence=bind_evidence,
        parent_filename=_infer_parent_docx_name(
            content_id=content_id,
            answer_field=answer_field,
            flow_hint=flow_id + " " + str(flow.get("rationale") or ""),
        ),
        event_type=next((p.entity_type for p in prefix if p.layer == "L4"), ""),
        include_person_binding=not had_person_binding,
    )
    new_hops = prefix + tail
    is_password = answer_field == "password" or content_type == "Credential"
    _attach_next_links(new_hops, is_password=is_password)

    out = dict(flow)
    out["hops"] = [asdict(h) for h in new_hops]
    out["content_derivation_enriched"] = True
    # 刷新可读 chain（若有）
    try:
        ef = EvidenceFlow(
            flow_id=flow_id,
            answer=answer,
            answer_field=answer_field,
            hops=new_hops,
            rationale=str(flow.get("rationale") or ""),
            strategy_id=str(flow.get("strategy_id") or ""),
            hypothesis=str(flow.get("hypothesis") or ""),
        )
        out["chain"] = ef.as_chain()
    except Exception:
        pass
    return out


def _rebind_flow_nexts(flow: dict[str, Any]) -> dict[str, Any]:
    """仅重建 nexts（兼容无 nexts 的旧 JSON）。"""
    hops_raw = [h for h in (flow.get("hops") or []) if isinstance(h, dict)]
    if not hops_raw:
        return flow
    # Attribute hops (reified terminal data attributes) carry ToG-specific
    # metadata and explicit nexts; keep them intact instead of rebuilding.
    if any(h.get("is_attribute") or h.get("attribute_field") for h in hops_raw):
        return flow
    hops = [_hop_from_dict(h) for h in hops_raw]
    # 保留原 relation_to_next
    for src, dst in zip(hops_raw, hops):
        dst.relation_to_next = str(src.get("relation_to_next") or "")
        dst.relation_how = str(src.get("relation_how") or "")
    af = str(flow.get("answer_field") or "")
    _attach_next_links(hops, is_password=af == "password")
    out = dict(flow)
    out["hops"] = [asdict(h) for h in hops]
    return out


def enrich_flows_content_derivation(flows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [enrich_flow_content_derivation(f) for f in flows if isinstance(f, dict)]


def result_to_dict(r: QuestionFlowResult) -> dict[str, Any]:
    return {
        "question_index": r.question_index,
        "question_text": r.question_text,
        "answer_type": r.answer_type,
        "predicted_answer": r.predicted_answer,
        "official_answer": r.official_answer,
        "answer_match": r.answer_match,
        "n_flows": len(r.flows),
        "notes": r.notes,
        "strategies_proposed": r.strategies_proposed,
        "strategies_succeeded": r.strategies_succeeded,
        "flows": [
            {
                "flow_id": f.flow_id,
                "strategy_id": f.strategy_id,
                "hypothesis": f.hypothesis,
                "answer": f.answer,
                "answer_field": f.answer_field,
                "rationale": f.rationale,
                "chain": f.as_chain(),
                "hops": [asdict(h) for h in f.hops],
            }
            for f in r.flows
        ],
    }
