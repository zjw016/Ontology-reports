"""内容层 RDF 物化：Email / Person / DocxArtifact / Image / Credential（无 Client / EmailAddress / Attachment）。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

FTO = Namespace("http://forensic.traffic/ontology#")
BASE = Namespace("http://forensic.traffic/instance/")


def _uri(entity_type: str, entity_id: str) -> URIRef:
    safe = quote(str(entity_id), safe="")
    return BASE[f"{entity_type}/{safe}"]


def _event_uri(event_id: str) -> URIRef:
    return _uri("event", event_id)


def _slug(text: str, *, max_len: int = 48) -> str:
    s = re.sub(r"[^\w.\-@]+", "_", (text or "").strip())[:max_len]
    return s or "unknown"


def _extract_email_addr(raw: str) -> str:
    s = (raw or "").strip()
    if "<" in s and ">" in s:
        return s[s.find("<") + 1 : s.find(">")].strip()
    return s


def _split_mailbox(raw: str) -> tuple[str, str]:
    s = (raw or "").strip()
    if not s:
        return "", ""
    addr = _extract_email_addr(s)
    name = ""
    if "<" in s:
        name = s[: s.find("<")].strip().strip('"').strip("'").strip()
    if name.lower() == addr.lower():
        name = ""
    return name, addr


def content_layer_present(g: Graph) -> bool:
    """是否已有内容层实体（不再依赖 ContentLayer 聚合根）。"""
    for cls in (
        FTO.Email,
        FTO.Person,
        FTO.Credential,
        FTO.DocxArtifact,
        FTO.HttpArtifact,
        FTO.HtmlArtifact,
    ):
        if any(g.triples((None, RDF.type, cls))):
            return True
    return False


def _add_image(g: Graph, doc_uri: URIRef, fn: str, i: int, img: dict[str, Any]) -> None:
    """DocxArtifact —hasImage→ Image（内嵌图片实体）。"""
    path = str(img.get("path") or f"image_{i}")
    img_uri = _uri("content", f"image/{_slug(fn)}_{_slug(path)}")
    g.add((doc_uri, FTO.hasImage, img_uri))
    g.add((img_uri, RDF.type, FTO.Image))
    g.add((img_uri, FTO.hasImagePath, Literal(path)))
    if img.get("md5"):
        g.add((img_uri, FTO.hasMd5, Literal(str(img["md5"]))))
    if img.get("size_bytes") is not None:
        g.add(
            (
                img_uri,
                FTO.sizeBytes,
                Literal(int(img["size_bytes"]), datatype=XSD.nonNegativeInteger),
            )
        )
    desc = str(
        img.get("visual_description")
        or img.get("visualDescription")
        or img.get("visual_text")
        or ""
    )
    if desc:
        g.add((img_uri, FTO.visualDescription, Literal(desc)))
        g.add((img_uri, FTO.visualText, Literal(desc)))


def materialize_content_layer_graph(g: Graph, layer: dict[str, Any]) -> URIRef | None:
    """将内容层实体直接写入图（无 layer/main 聚合根）。返回任一 Email URI 或 None。

    - 邮箱地址不再建实体：senderAddress / recipientAddress 为 Email 的数据属性。
    - 附件不再建通用 Attachment 实体：Email 直接关联具体文件类型实体
      Email —hasDocxArtifact→ DocxArtifact —hasImage→ Image。
    """
    first_email: URIRef | None = None

    auth = layer.get("smtp_auth") or {}
    if auth.get("username") or auth.get("password"):
        cred_uri = _uri("content", "credential/smtp_auth")
        g.add((cred_uri, RDF.type, FTO.Credential))
        if auth.get("username"):
            g.add((cred_uri, FTO.username, Literal(str(auth["username"]))))
        if auth.get("password"):
            g.add((cred_uri, FTO.password, Literal(str(auth["password"]))))
        if auth.get("username_b64"):
            g.add((cred_uri, FTO.usernameB64, Literal(str(auth["username_b64"]))))
        if auth.get("password_b64"):
            g.add((cred_uri, FTO.passwordB64, Literal(str(auth["password_b64"]))))
        for eid_key in ("username_event_id", "password_event_id"):
            eid = str(auth.get(eid_key) or "")
            if eid:
                evt = _event_uri(eid)
                g.add((cred_uri, FTO.decodedByBase64, evt))

    for person in layer.get("persons") or []:
        name = str(person.get("name") or person.get("label") or "").strip()
        if not name or "@" in name:
            continue
        p_uri = _uri("content", f"person/{_slug(name)}")
        g.add((p_uri, RDF.type, FTO.Person))
        g.add((p_uri, FTO.personName, Literal(name)))

    for em in layer.get("emails") or []:
        idx = int(em.get("mail_index") or 0)
        em_uri = _uri("content", f"email/{idx}")
        if first_email is None:
            first_email = em_uri
        g.add((em_uri, RDF.type, FTO.Email))
        g.add((em_uri, FTO.mailIndex, Literal(idx, datatype=XSD.nonNegativeInteger)))
        if em.get("subject"):
            g.add((em_uri, FTO.mailSubject, Literal(str(em["subject"]))))
        if em.get("body_text"):
            g.add((em_uri, FTO.mailBodyExcerpt, Literal(str(em["body_text"]))))

        sender = _extract_email_addr(str(em.get("from_address") or em.get("mime_from") or ""))
        recipient = _extract_email_addr(str(em.get("to_address") or em.get("mime_to") or ""))
        # 地址串直接作为 Email 的数据属性（不再建 EmailAddress 实体）
        if sender:
            g.add((em_uri, FTO.senderAddress, Literal(sender)))
        if recipient:
            g.add((em_uri, FTO.recipientAddress, Literal(recipient)))
        att_names = [
            str(a.get("filename") or "")
            for a in (em.get("attachments") or [])
            if a.get("filename")
        ]
        if not att_names and em.get("attachment_filenames"):
            att_names = [str(x) for x in em["attachment_filenames"] if x]
        if att_names:
            g.add((em_uri, FTO.attachmentFileNames, Literal(json.dumps(att_names, ensure_ascii=False))))

        person_name = str(em.get("from_person_name") or "").strip()
        if not person_name:
            person_name, _ = _split_mailbox(str(em.get("from_display") or ""))
        if person_name and "@" not in person_name:
            g.add((em_uri, FTO.fromPerson, _uri("content", f"person/{_slug(person_name)}")))

        eid = str(em.get("event_id") or "")
        if eid:
            evt = _event_uri(eid)
            g.add((em_uri, FTO.extractedAsEml, evt))

    # 具体文件类型实体：Email 直接关联 DocxArtifact（不再经通用 Attachment 中转）
    docx_nodes: dict[str, URIRef] = {}
    for att in layer.get("attachments") or []:
        if not isinstance(att, dict):
            continue
        fn = str(att.get("filename") or "attachment")
        is_docx = (
            fn.lower().endswith(".docx")
            or bool(att.get("docx_text"))
            or bool(att.get("embedded_images") or att.get("images"))
        )
        if not is_docx:
            continue
        doc_uri = _uri("content", f"docx/{_slug(fn)}")
        docx_nodes[fn] = doc_uri
        g.add((doc_uri, RDF.type, FTO.DocxArtifact))
        g.add((doc_uri, FTO.hasFileName, Literal(fn)))
        if att.get("md5"):
            g.add((doc_uri, FTO.hasMd5, Literal(str(att["md5"]))))
        if att.get("size_bytes") is not None:
            g.add(
                (
                    doc_uri,
                    FTO.sizeBytes,
                    Literal(int(att["size_bytes"]), datatype=XSD.nonNegativeInteger),
                )
            )
        text = att.get("text_content") or att.get("docx_text")
        if text:
            g.add((doc_uri, FTO.textContent, Literal(str(text)[:4000])))
            g.add((doc_uri, FTO.docxText, Literal(str(text)[:4000])))  # compat alias
        # Email —hasDocxArtifact→ DocxArtifact（直接关联具体文件类型实体）；
        # 溯源仍仅经 Email —extractedAsEml→ DATA（无 hasSourceEvent / aggregatesEvent）。
        em_for_att = att.get("mail_index")
        if em_for_att is not None:
            em_ref = _uri("content", f"email/{int(em_for_att)}")
            g.add((em_ref, FTO.hasDocxArtifact, doc_uri))
        for i, img in enumerate(att.get("images") or att.get("embedded_images") or []):
            if isinstance(img, dict):
                _add_image(g, doc_uri, fn, i, img)

    docx = layer.get("docx") or {}
    if isinstance(docx, dict) and docx:
        fn = str(docx.get("filename") or "docx")
        doc_uri = docx_nodes.get(fn) or _uri("content", f"docx/{_slug(fn)}")
        g.add((doc_uri, RDF.type, FTO.DocxArtifact))
        g.add((doc_uri, FTO.hasFileName, Literal(fn)))
        md5 = docx.get("md5")
        if not md5:
            for att in layer.get("attachments") or []:
                if str(att.get("filename") or "") == fn and att.get("md5"):
                    md5 = att["md5"]
                    break
        if md5:
            g.add((doc_uri, FTO.hasMd5, Literal(str(md5))))
        if docx.get("text_excerpt"):
            g.add((doc_uri, FTO.hasTextExcerpt, Literal(str(docx["text_excerpt"])[:4000])))
        mail_idx = docx.get("mail_index")
        if mail_idx is not None:
            em_ref = _uri("content", f"email/{int(mail_idx)}")
            g.add((em_ref, FTO.hasDocxArtifact, doc_uri))
        for i, img in enumerate(docx.get("embedded_images") or []):
            if isinstance(img, dict):
                _add_image(g, doc_uri, fn, i, img)

    # HTTP 可导出对象（html / css / js / png / ico …）
    for i, obj in enumerate(layer.get("http_objects") or []):
        if not isinstance(obj, dict):
            continue
        kind = str(obj.get("kind") or "bin").lower()
        fn = str(obj.get("filename") or f"object.{kind}")
        md5 = str(obj.get("md5") or "")
        slug = _slug(f"{kind}_{fn}_{md5 or i}")
        art_uri = _uri("content", f"http_artifact/{slug}")
        g.add((art_uri, RDF.type, FTO.HttpArtifact))
        if kind == "html":
            g.add((art_uri, RDF.type, FTO.HtmlArtifact))
        g.add((art_uri, FTO.artifactKind, Literal(kind)))
        g.add((art_uri, FTO.hasFileName, Literal(fn)))
        if obj.get("content_type"):
            g.add((art_uri, FTO.hasContentType, Literal(str(obj["content_type"]))))
        if md5:
            g.add((art_uri, FTO.hasMd5, Literal(md5)))
            g.add((art_uri, FTO.hashedAs, Literal(md5)))
        if obj.get("size_bytes") is not None:
            g.add(
                (
                    art_uri,
                    FTO.sizeBytes,
                    Literal(int(obj["size_bytes"]), datatype=XSD.nonNegativeInteger),
                )
            )
        if obj.get("url"):
            g.add((art_uri, FTO.hasURL, Literal(str(obj["url"]))))
        if obj.get("host"):
            g.add((art_uri, FTO.hasHost, Literal(str(obj["host"]))))
        if obj.get("text_excerpt"):
            g.add((art_uri, FTO.textContent, Literal(str(obj["text_excerpt"])[:65536])))
        if obj.get("title"):
            g.add((art_uri, FTO.hasTextExcerpt, Literal(str(obj["title"])[:400])))
        if obj.get("focus_excerpt"):
            g.add((art_uri, FTO.hasFocusExcerpt, Literal(str(obj["focus_excerpt"])[:2000])))
        resp_eid = str(obj.get("response_event_id") or "")
        if resp_eid:
            evt = _event_uri(resp_eid)
            # 每对实体只保留一条派生边：html 用 extractedAsHtml，其余用 extractedAsHttpObject
            if kind == "html":
                g.add((art_uri, FTO.extractedAsHtml, evt))
            else:
                g.add((art_uri, FTO.extractedAsHttpObject, evt))

    return first_email


# =============================================================================
# L3 session layer materialization
# =============================================================================
# 按协议状态机将一条 NetworkFlow 切成若干会话节点；会话是 L2 流的"按起止分割"
# 的子段（用户提的"上层流程按开始结束分割"），与 L4 协议事件通过
# fto:containsEvent / fto:partOfSession 双向引用；L5 内容实体通过
# fto:belongsToSession 反查到所属会话。

_SESSION_CLASS_BY_PROTOCOL = {
    "SMTP": FTO.SmtpSession,
    "HTTP": FTO.HttpSession,
    "FTP": FTO.FtpSession,
    "DNS": FTO.DnsQuerySession,
    "TLS": FTO.TlsHandshakeSession,
}

_SESSION_START_BY_PROTOCOL = {
    "SMTP": "SMTPHeloEvent",
    "HTTP": "TCP",
    "FTP": "FTPCommandEvent",
    "DNS": "DNSQueryEvent",
    "TLS": "TLSConnectionEvent",
}

_SESSION_END_BY_PROTOCOL = {
    "SMTP": "SMTPQuitEvent",
    "HTTP": "TCP",
    "FTP": "FTPResponseEvent",
    "DNS": "DNSAnswerEvent",
    "TLS": "TLSConnectionEvent",
}


def _session_uri(flow_id: str, protocol: str, idx: int) -> URIRef:
    return _uri("session", f"{flow_id}_{protocol.lower()}_{idx}")


def materialize_sessions(
    g: Graph,
    flow_id: str,
    protocol: str,
    events_in_flow: list[dict[str, Any]],
) -> list[URIRef]:
    """将一条流按协议状态机切分会话并落 ttl。

    Parameters
    ----------
    g : Graph
        目标 RDF 图。
    flow_id : str
        五元组流 ID（与 fto:NetworkFlow 实例 URI 后缀对齐）。
    protocol : str
        流层协议标签（SMTP / HTTP / FTP / DNS / TLS）。
    events_in_flow : list[dict]
        该流已按时间排序的事件列表，每条含 event_id / event_type / timestamp。
        event_type 必须与 ontology 子类名一致。

    Returns
    -------
    list[URIRef]
        新物化的会话节点 URI 列表（按顺序）。
    """
    proto = (protocol or "").upper()
    sess_class = _SESSION_CLASS_BY_PROTOCOL.get(proto)
    if not sess_class or not events_in_flow:
        return []

    start_type = _SESSION_START_BY_PROTOCOL[proto]
    end_type = _SESSION_END_BY_PROTOCOL[proto]

    flow_uri = _uri("flow", flow_id)
    sessions: list[URIRef] = []
    bucket: list[dict[str, Any]] = []
    # 收集 flush 之后仍出现的"流末尾载荷"事件（如 SMTPMailDataEvent），
    # 在 flush 时一并归入最后一段 session。
    trailing: list[dict[str, Any]] = []
    last_sess_uri: URIRef | None = None
    sess_idx = 0

    def _flush(end_evt: dict[str, Any] | None) -> URIRef | None:
        nonlocal bucket, trailing, sess_idx, last_sess_uri
        if not bucket and not trailing:
            return None
        sess_uri = _session_uri(flow_id, proto, sess_idx)
        sess_idx += 1
        g.add((sess_uri, RDF.type, sess_class))
        g.add((flow_uri, FTO.hasSession, sess_uri))
        if bucket:
            g.add((sess_uri, FTO.sessionStartEvent, _event_uri(bucket[0]["event_id"])))
        # end_evt：通常指 SMTPQuitEvent 自身
        end_ev = end_evt if end_evt is not None else (bucket[-1] if bucket else None)
        if end_ev is not None:
            g.add((sess_uri, FTO.sessionEndEvent, _event_uri(end_ev["event_id"])))
        for ev in bucket + trailing:
            ev_uri = _event_uri(ev["event_id"])
            g.add((sess_uri, FTO.hasProtocolEvent, ev_uri))
            g.add((ev_uri, FTO.inSession, sess_uri))
        sessions.append(sess_uri)
        last_sess_uri = sess_uri
        bucket = []
        trailing = []
        return sess_uri

    for ev in events_in_flow:
        ev_type = ev.get("event_type", "")
        # SMTPMailDataEvent 是 L5 内容载荷事件，协议状态机不处理
        # （它的 plaintext 是 base64-encoded MIME body，会话内/外都可能出
        # 现），但语义上属于该流最近一段 session。
        is_data_payload = proto == "SMTP" and ev_type == "SMTPMailDataEvent"
        if proto == "SMTP":
            # SMTP 状态机：banner（仅 SMTPResponseEvent 且 code=220）→ EHLO →
            # AUTH/MAIL/RCPT/DATA/QUIT；QUIT 是会话终点。
            if ev_type == start_type:  # SMTPHeloEvent
                if bucket:
                    _flush(ev)
                bucket.append(ev)
            elif ev_type == end_type:  # SMTPQuitEvent
                bucket.append(ev)
                _flush(ev)
            elif is_data_payload:
                # 流末尾载荷事件：归入最近一段已 flush 的 session（trailing）。
                trailing.append(ev)
            else:
                # SMTPResponseEvent 等：仅当 bucket 非空（说明已有 HELO）才归入
                # 会话，否则视作流前 banner 丢弃（不落会话）。
                if bucket:
                    bucket.append(ev)
        elif proto == "FTP":
            if ev_type == start_type:  # FTPCommandEvent
                if bucket:
                    _flush(ev)
                bucket.append(ev)
            elif ev_type == end_type:  # FTPResponseEvent 仅作为收尾标记
                if bucket:
                    bucket.append(ev)
                    _flush(ev)
            else:
                bucket.append(ev)
        elif proto == "DNS":
            if ev_type == start_type:  # DNSQueryEvent
                if bucket:
                    _flush(ev)
                bucket.append(ev)
            elif ev_type == end_type:  # DNSAnswerEvent
                bucket.append(ev)
                _flush(ev)
            else:
                bucket.append(ev)
        else:
            # HTTP / TLS：TCP SYN/FIN 不在本数据集中；当前事件只有 protocol 字段
            # 缺 SYN/FIN，兜底：把所有事件按流打包成单个会话。
            bucket.append(ev)

    if bucket:
        _flush(None)
    # 收尾：若循环结束后仍有未挂入任何 session 的"流末尾载荷事件"
    # （如 SMTP 的 SMTPMailDataEvent 在 QUIT 之后才被记录），
    # 把它们挂到最后一段 session 的 hasProtocolEvent/inSession。
    if trailing and last_sess_uri is not None:
        for ev in trailing:
            ev_uri = _event_uri(ev["event_id"])
            g.add((last_sess_uri, FTO.hasProtocolEvent, ev_uri))
            g.add((ev_uri, FTO.inSession, last_sess_uri))

    return sessions


def attach_l5_to_sessions(
    g: Graph,
    content_layer: dict[str, Any],
) -> None:
    """No-op: do not create L5→L3 skip edges (belongsToSession).

    Email reaches the session only via adjacent hops:
    Email —extractedAsEml→ L4 event —inSession→ L3 session.
    Kept as a named hook so callers of ``append_l4_from_pipeline`` stay stable.
    """
    _ = (g, content_layer)
    return


def _lit(g: Graph, subj: URIRef, prop) -> str:
    v = g.value(subj, prop)
    return str(v) if v is not None else ""


def _lit_json(g: Graph, subj: URIRef, prop) -> Any:
    raw = _lit(g, subj, prop)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _images_for_docx(g: Graph, doc_ref: URIRef) -> list[dict[str, Any]]:
    """读取 DocxArtifact —hasImage→ Image 的内嵌图片列表（按 path 去重）。"""
    images: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for pred in (FTO.hasImage, FTO.hasEmbeddedImage):
        for _, _, img_ref in g.triples((doc_ref, pred, None)):
            path = _lit(g, img_ref, FTO.hasImagePath)
            if path in seen_paths:
                continue
            seen_paths.add(path)
            images.append(
                {
                    "path": path,
                    "md5": _lit(g, img_ref, FTO.hasMd5),
                    "size_bytes": int(_lit(g, img_ref, FTO.sizeBytes) or 0),
                    "visual_description": _lit(g, img_ref, FTO.visualDescription)
                    or _lit(g, img_ref, FTO.visualText),
                }
            )
    return images


def load_content_layer_from_graph(
    g: Graph,
    *,
    graph_path: str = "",
    pcap_name: str = "",
) -> dict[str, Any] | None:
    """从 TTL 读取内容层实体；无 Email 等则返回 None（不再依赖 ContentLayer 根）。

    图中无 EmailAddress / Attachment 实体：
    - 邮箱地址读 Email.senderAddress / recipientAddress；
    - 附件即具体文件类型实体 DocxArtifact，经 Email —hasDocxArtifact→ DocxArtifact 关联。
    """
    if not content_layer_present(g):
        return None

    smtp_auth: dict[str, Any] = {"username": "", "password": ""}
    for cred, _, _ in g.triples((None, RDF.type, FTO.Credential)):
        smtp_auth = {
            "username": _lit(g, cred, FTO.username) or _lit(g, cred, FTO.smtpAuthUsername),
            "password": _lit(g, cred, FTO.password) or _lit(g, cred, FTO.smtpAuthPassword),
        }
        break

    emails: list[dict[str, Any]] = []
    email_by_idx: dict[int, dict[str, Any]] = {}
    for em_ref, _, _ in g.triples((None, RDF.type, FTO.Email)):
        eid = ""
        for _, _, evt in g.triples((em_ref, FTO.extractedAsEml, None)):
            eid = str(evt).rsplit("/", 1)[-1]
            break
        idx = int(_lit(g, em_ref, FTO.mailIndex) or 0)
        rec = {
            "mail_index": idx,
            "event_id": eid,
            "from_address": _lit(g, em_ref, FTO.senderAddress) or _lit(g, em_ref, FTO.fromAddress),
            "to_address": _lit(g, em_ref, FTO.recipientAddress) or _lit(g, em_ref, FTO.toAddress),
            "subject": _lit(g, em_ref, FTO.mailSubject),
            "body_text": _lit(g, em_ref, FTO.mailBodyExcerpt),
            "has_attachment": any(g.triples((em_ref, FTO.hasDocxArtifact, None))),
            "attachments": [],
        }
        emails.append(rec)
        email_by_idx[idx] = rec
    emails.sort(key=lambda e: e.get("mail_index") or 0)

    attachments: list[dict[str, Any]] = []
    for doc_ref, _, _ in g.triples((None, RDF.type, FTO.DocxArtifact)):
        eid = ""
        mail_idx: int | None = None
        parent_emails = list(g.subjects(FTO.hasDocxArtifact, doc_ref))
        for em_ref in parent_emails:
            idx = int(_lit(g, em_ref, FTO.mailIndex) or 0)
            if mail_idx is None:
                mail_idx = idx
            for _, _, evt in g.triples((em_ref, FTO.extractedAsEml, None)):
                eid = str(evt).rsplit("/", 1)[-1]
                break
            if eid:
                break
        rec: dict[str, Any] = {
            "filename": _lit(g, doc_ref, FTO.hasFileName),
            "md5": _lit(g, doc_ref, FTO.hasMd5),
            "size_bytes": int(_lit(g, doc_ref, FTO.sizeBytes) or 0),
            "source_event_id": eid,
            "mail_index": mail_idx,
        }
        text = (
            _lit(g, doc_ref, FTO.textContent)
            or _lit(g, doc_ref, FTO.docxText)
            or _lit(g, doc_ref, FTO.hasTextExcerpt)
        )
        if text:
            rec["text_content"] = text
            rec["docx_text"] = text  # compat
        images = _images_for_docx(g, doc_ref)
        if not images:
            images = _lit_json(g, doc_ref, FTO.embeddedImagesJson) or []
        if images:
            rec["images"] = images
            rec["embedded_images"] = images  # compat
        attachments.append(rec)
        for em_ref in parent_emails:
            idx = int(_lit(g, em_ref, FTO.mailIndex) or 0)
            em = email_by_idx.get(idx)
            if em is not None and rec not in em["attachments"]:
                em["attachments"].append(rec)

    persons: list[dict[str, Any]] = []
    for p_ref, _, _ in g.triples((None, RDF.type, FTO.Person)):
        name = _lit(g, p_ref, FTO.personName) or _lit(g, p_ref, FTO.personLabel)
        addresses: list[str] = []
        for em_ref in g.subjects(FTO.fromPerson, p_ref):
            addr = _lit(g, em_ref, FTO.senderAddress)
            if addr and addr not in addresses:
                addresses.append(addr)
        persons.append({"name": name, "label": name, "addresses": addresses})

    docx: dict[str, Any] = {}
    if attachments:
        a0 = attachments[0]
        docx = {
            "filename": a0.get("filename", ""),
            "text_excerpt": a0.get("text_content", ""),
            "md5": a0.get("md5", ""),
            "embedded_images": a0.get("images") or [],
            "mail_index": a0.get("mail_index"),
            "source_event_id": a0.get("source_event_id", ""),
        }

    return {
        "schema": "lab-content-layer/5",
        "source": "ttl-l5-entities",
        "generated_at": "",
        "pcap_file": pcap_name,
        "traffic_ttl": graph_path,
        "client_ip": "",
        "smtp_server_ip": "",
        "summary": {"mail_count": len(emails), "subjects": [e.get("subject", "") for e in emails]},
        "smtp_auth": smtp_auth,
        "emails": emails,
        "attachments": attachments,
        "persons": persons,
        "docx": docx,
        "rendezvous_body_excerpt": "",
        "protocols": {},
        "evidence_anchors": {},
    }


def append_l4_from_pipeline(
    g: Graph,
    *,
    events: list[Any],
    flows: dict[str, Any] | list[Any],
    pcap_name: str,
    materialize_content_layer: bool = True,
    content_layer: dict[str, Any] | None = None,
) -> None:
    """写入协议会话（L3），并物化内容层（L5）。

    若传入 ``content_layer``（可含 VLM 图片描述），则直接使用，不再重算。
    """
    layer: dict[str, Any] | None = None
    if materialize_content_layer:
        if content_layer is not None:
            layer = content_layer
        else:
            from .knowledge import TrafficKnowledgeBase
            from .lab.content_layer import build_content_layer_from_l3

            kb = TrafficKnowledgeBase.from_pipeline(events=events, flows=flows, pcap_name=pcap_name)
            layer = build_content_layer_from_l3(kb)
            layer["source"] = "ttl-l5-materialized"
            layer["pcap_file"] = pcap_name
        materialize_content_layer_graph(g, layer)

    # ---- L3 会话物化（按协议状态机将 L2 流切分会话节点） ----
    # 直接使用原始 events 参数（保留 pipeline 提取时的真实协议流顺序），
    # 不通过 kb.events（kb 出于查询效率按 event_type 分组，会破坏时序）。
    flow_events_map: dict[str, list[dict[str, Any]]] = {}
    flow_proto_map: dict[str, str] = {}
    for ev in events:
        ev_type = getattr(ev, "event_type", "") or ""
        if not ev_type:
            continue
        fid = getattr(ev, "flow_id", "") or ""
        if not fid:
            continue
        flow_events_map.setdefault(fid, []).append({
            "event_id": ev.event_id,
            "event_type": ev_type,
            "timestamp": getattr(ev, "timestamp", ""),
        })
        if fid not in flow_proto_map:
            flow_proto_map[fid] = getattr(ev, "protocol", "") or ""
    for fid, evs in flow_events_map.items():
        # pipeline 事件顺序已按包到达/解析顺序输出（真实协议流状态机顺序），
        # 不要再做 sort（event_id 字典序无法表达时间，如 smtp_1 < smtp_12 < smtp_resp_11）。
        materialize_sessions(g, fid, flow_proto_map.get(fid, ""), evs)

    if layer is not None:
        attach_l5_to_sessions(g, layer)
