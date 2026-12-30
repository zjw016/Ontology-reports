"""PCAP 内容层（L5）：由协议事件字段派生 Email/Person/DocxArtifact/Image/Credential 等实体。

邮箱地址是 Email 的数据属性（senderAddress / recipientAddress），附件是具体文件类型
实体（如 DocxArtifact，经 hasDocxArtifact 与 Email 直接关联），二者都不是独立实体。
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..knowledge import TrafficKnowledgeBase
from .lab_facts import GLOBAL_FLOW_ANCHORS, SMTP_MAIL_FLOWS
from .models import LabExperimentSpec
from .parse_guide import parse_lab_guide
from .step_plans import (
    _decode_mime_attachments,
    _mail_mime_text,
    _rendezvous_docx_images,
    _rendezvous_mail,
    extract_smtp_auth_detail,
    spec_client_ip,
)


def _plain_body_from_mail(mail: dict) -> str:
    body = str(mail.get("body") or "")
    if body.strip() and "MIME format" not in body[:80]:
        return body.strip()[:2000]
    raw = str(mail.get("plaintext") or "")
    if not raw:
        return body.strip()[:2000]
    for pat in (
        r"Content-Type:\s*text/plain[^\r\n]*\r?\n(?:[^\r\n]+\r?\n)*\r?\n([\s\S]*?)(?:\r?\n--|\Z)",
        r"bring your fake passport[\s\S]{0,400}",
        r"sweetheart[\s\S]{0,600}",
    ):
        m = re.search(pat, raw, re.I)
        if m:
            text = re.sub(r"\s+", " ", m.group(1) if m.lastindex else m.group(0)).strip()
            if len(text) > 20:
                return text[:2000]
    m = re.search(r"\r?\n\r?\n([\s\S]+)", raw)
    if m:
        text = re.sub(r"--[^\r\n]+--\s*$", "", m.group(1), flags=re.S).strip()
        return text[:2000]
    return raw[:2000]


def _docx_text(zf: zipfile.ZipFile) -> str:
    try:
        xml = zf.read("word/document.xml").decode("utf-8", errors="replace")
    except KeyError:
        return ""
    text = re.sub(r"<[^>]+>", " ", xml)
    return re.sub(r"\s+", " ", text).strip()


def _enrich_docx_from_attachments(layer: dict[str, Any]) -> None:
    """将附件提取记录上的文件 MD5 同步到 docx 摘要。"""
    docx = layer.get("docx") or {}
    if not isinstance(docx, dict) or not docx:
        return
    if docx.get("md5"):
        return
    fn = str(docx.get("filename") or "").lower()
    for att in layer.get("attachments") or []:
        att_fn = str(att.get("filename") or "").lower()
        if not att_fn:
            continue
        if att_fn == fn or (fn and fn in att_fn):
            if att.get("md5"):
                docx["md5"] = att["md5"]
            if att.get("size_bytes") is not None and not docx.get("size_bytes"):
                docx["size_bytes"] = att["size_bytes"]
            layer["docx"] = docx
            return


def _event_fields(ev: dict[str, Any]) -> dict[str, Any]:
    f = ev.get("fields")
    return f if isinstance(f, dict) else {}


def _attachments_from_mail_event(
    event: dict[str, Any],
    *,
    mail_index: int,
) -> list[dict[str, Any]]:
    """SMTPMailDataEvent → 附件：解码 MIME、算 MD5；docx 再抽正文与内嵌图。"""
    eid = str(event.get("event_id") or "")
    out: list[dict[str, Any]] = []
    for filename, data in _decode_mime_attachments(_mail_mime_text(event)):
        rec: dict[str, Any] = {
            "filename": filename,
            "mail_index": mail_index,
            "size_bytes": len(data),
            "md5": hashlib.md5(data).hexdigest(),
            "content_type": (
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                if filename.lower().endswith(".docx")
                else "application/octet-stream"
            ),
            "source_event_id": eid,
            "provenance": {
                "filename": {
                    "source_event_id": eid,
                    "source_event_type": "SMTPMailDataEvent",
                    "how": "自 SMTP DATA MIME multipart 附件 Content-Disposition 文件名解析",
                },
                "md5": {
                    "source_event_id": eid,
                    "how": "对 MIME Base64/二进制解码后的附件字节计算 MD5",
                },
            },
        }
        if filename.lower().endswith(".docx") or data[:2] == b"PK":
            try:
                zf = zipfile.ZipFile(io.BytesIO(data))
                rec["docx_text"] = _docx_text(zf)
                images: list[dict[str, Any]] = []
                for name in sorted(n for n in zf.namelist() if n.startswith("word/media/")):
                    blob = zf.read(name)
                    images.append(
                        {
                            "path": name,
                            "md5": hashlib.md5(blob).hexdigest(),
                            "size_bytes": len(blob),
                            "provenance": {
                                "how": "解压 docx 枚举 word/media/* 并计算各图 MD5；图上文字可由 VLM enrich",
                            },
                        }
                    )
                rec["embedded_images"] = images
                rec["provenance"]["docx_text"] = {
                    "how": "解压 docx 读取 word/document.xml 去标签得正文",
                }
                rec["provenance"]["embedded_images"] = {
                    "how": "解压 docx 枚举 word/media/* 并计算各图 MD5",
                }
            except zipfile.BadZipFile:
                rec["docx_text"] = ""
                rec["embedded_images"] = []
        out.append(rec)
    return out


def _attachment_records(kb: TrafficKnowledgeBase) -> list[dict[str, Any]]:
    """兼容旧调用：汇总全部 SMTPMailDataEvent 的附件（含 mail_index）。"""
    client_ip = spec_client_ip(kb) or None
    out: list[dict[str, Any]] = []
    for i, mail in enumerate(kb.get_mails(src_ip=client_ip), 1):
        # get_mails 返回投影 dict；用 event_id 找回原始事件以取 plaintext
        ev = next(
            (e for e in kb.events if e.get("event_id") == mail.get("event_id")),
            {
                "event_id": mail.get("event_id", ""),
                "plaintext": mail.get("plaintext", ""),
                "fields": {
                    "mailBody": mail.get("body", ""),
                    "mailSubject": mail.get("subject", ""),
                },
            },
        )
        out.extend(_attachments_from_mail_event(ev, mail_index=i))
    return out


def _email_records(kb: TrafficKnowledgeBase) -> list[dict[str, Any]]:
    """SMTPMailDataEvent → Email；收发地址取自该 DATA 段 RFC822 头，附件取自 MIME 体。"""
    client_ip = spec_client_ip(kb)
    records: list[dict[str, Any]] = []
    mails = kb.get_mails(src_ip=client_ip or None)
    if not mails and client_ip:
        mails = kb.get_mails()

    for i, mail in enumerate(mails, 1):
        eid = str(mail.get("event_id") or "")
        flow_id = str(mail.get("flow_id") or "")
        subject = str(mail.get("subject") or "")
        body = _plain_body_from_mail(mail)
        # 收发地址只取自本封邮件自己的 DATA 段 RFC822 头（From: / To:）。
        # 不借用同 flow 上的 SMTPMailFromEvent / SMTPRcptToEvent：一个 SMTP
        # 连接可承载多封信，按 flow 取首个信封会把 L5 Email 挂到别的 L4 事件
        # 的取值上，破坏 extractedAsEml 的单事件派生溯源。
        mime_from = _extract_email_addr(str(mail.get("mail_from") or ""))
        mime_to = _extract_email_addr(str(mail.get("mail_to") or ""))
        from_addr = mime_from
        to_addr = mime_to

        ev = next((e for e in kb.events if e.get("event_id") == eid), {})
        if not ev:
            ev = {
                "event_id": eid,
                "plaintext": mail.get("plaintext", ""),
                "fields": {"mailBody": mail.get("body", "")},
            }
        attachments = _attachments_from_mail_event(ev, mail_index=i)
        pt = str(mail.get("plaintext") or ev.get("plaintext") or "")

        from_display = str(mail.get("from_display") or mail.get("mail_from") or "")
        name_guess, _ = _split_mailbox(from_display or str(mail.get("mail_from") or ""))
        records.append(
            {
                "mail_index": i,
                "event_id": eid,
                "flow_id": flow_id,
                "timestamp": mail.get("timestamp", ""),
                "client_ip": mail.get("src_ip") or client_ip,
                "server_ip": mail.get("dst_ip", ""),
                "from_display": from_display,
                "from_person_name": name_guess,
                "from_address": from_addr,
                "to_address": to_addr,
                "mime_from": mime_from,
                "mime_to": mime_to,
                "subject": subject,
                "body_text": body,
                "has_attachment": bool(attachments)
                or "attachment" in pt.lower()
                or "multipart/mixed" in pt.lower(),
                "is_rendezvous": "rendezvous" in subject.lower(),
                "attachment_filenames": [str(a.get("filename") or "") for a in attachments if a.get("filename")],
                "attachments": attachments,
            }
        )
    return records


def _collect_protocol_addresses(kb: TrafficKnowledgeBase) -> list[dict[str, str]]:
    """从 MailFrom / RcptTo / MailData 协议事件收集邮箱地址（供 Person / anchors）。"""
    rows: list[dict[str, str]] = []
    for ev in kb.events:
        et = str(ev.get("event_type") or "")
        f = _event_fields(ev)
        eid = str(ev.get("event_id") or "")
        if et == "SMTPMailFromEvent" and f.get("mailFrom"):
            rows.append(
                {
                    "address": _extract_email_addr(str(f["mailFrom"])),
                    "role": "信封发件人",
                    "event_id": eid,
                    "event_type": et,
                }
            )
        elif et == "SMTPRcptToEvent" and f.get("mailTo"):
            rows.append(
                {
                    "address": _extract_email_addr(str(f["mailTo"])),
                    "role": "信封收件人",
                    "event_id": eid,
                    "event_type": et,
                }
            )
        elif et == "SMTPMailDataEvent":
            if f.get("mailFrom"):
                rows.append(
                    {
                        "address": _extract_email_addr(str(f["mailFrom"])),
                        "role": "MIME 发件人",
                        "event_id": eid,
                        "event_type": et,
                    }
                )
            if f.get("mailTo"):
                rows.append(
                    {
                        "address": _extract_email_addr(str(f["mailTo"])),
                        "role": "MIME 收件人",
                        "event_id": eid,
                        "event_type": et,
                    }
                )
    return rows


def _primary_private_ip(kb: TrafficKnowledgeBase) -> str:
    """非 SMTP 实验：取内网 IP 中事件数最多的作为「涉案客户端」候选。"""
    from collections import Counter

    counts: Counter[str] = Counter()
    for ip in kb.summary.get("unique_ips", []):
        if ip.startswith("192.168."):
            counts[ip] += len(kb.events_involving(ip))
    if counts:
        return counts.most_common(1)[0][0]
    return ""


def _flow_summary_from_kb(
    kb: TrafficKnowledgeBase,
    *,
    emails: list[dict[str, Any]],
    smtp_flows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """从实际 PCAP 构建 flow_anchors / flow_details；无 SMTP 时不注入 Ann 实验常量。"""
    if emails or smtp_flows:
        client = spec_client_ip(kb) or (emails[0].get("client_ip") if emails else "")
        server = emails[0].get("server_ip", "") if emails else GLOBAL_FLOW_ANCHORS.get("server_ip", "")
        return (
            {
                "smtp_flow_count": len(smtp_flows),
                "protocol": "SMTP/587" if smtp_flows else "",
                "client_ip": client,
                "server_ip": server,
                "flow_summaries": [
                    f"{e.get('client_ip', client)} → {e.get('server_ip', server)}"
                    for e in emails[:3]
                ]
                or GLOBAL_FLOW_ANCHORS.get("flow_summaries", []),
                "mail_count": len(emails),
                "subjects": [e.get("subject", "") for e in emails],
            },
            SMTP_MAIL_FLOWS if smtp_flows else [],
        )

    protos = _protocols_summary(kb)
    top = (protos.get("top_flows") or [])[:5]
    client_ip = _primary_private_ip(kb)
    flow_anchors = {
        "smtp_flow_count": 0,
        "protocol": ", ".join(list((protos.get("protocol_counts") or {}).keys())[:4]) or "mixed",
        "client_ip": client_ip,
        "server_ip": "",
        "flow_summaries": [
            f"{f.get('protocol', '?')} → {f.get('dst_ip', '?')}:{f.get('dst_port', '?')}"
            for f in top[:3]
        ],
        "mail_count": 0,
        "subjects": [],
    }
    flow_details = [
        {
            "label": f"{f.get('protocol', '?')} → {f.get('dst_ip', '?')}:{f.get('dst_port', '?')}（约 {f.get('event_count', 0)} 事件）",
            "patterns": [
                re.escape(str(f.get("dst_ip") or "")),
                re.escape(str(f.get("protocol") or "")),
            ],
        }
        for f in top
        if f.get("dst_ip")
    ]
    return flow_anchors, flow_details


def _extract_email_addr(raw: str) -> str:
    s = (raw or "").strip()
    if "<" in s and ">" in s:
        return s[s.find("<") + 1 : s.find(">")].strip()
    return s


def _split_mailbox(raw: str) -> tuple[str, str]:
    """解析 ``"Ann Dercover" <a@b.com>`` → (人名, 邮箱)。"""
    s = (raw or "").strip()
    if not s:
        return "", ""
    addr = _extract_email_addr(s)
    name = ""
    if "<" in s:
        name = s[: s.find("<")].strip().strip('"').strip("'").strip()
    if not name and addr and "@" not in s:
        name = s
    if name.lower() == addr.lower():
        name = ""
    return name, addr


def _person_records(
    kb: TrafficKnowledgeBase,
    emails: list[dict[str, Any]],
    creds: dict[str, str],
) -> list[dict[str, Any]]:
    """Person = 人名（显示名），不是邮箱字符串。"""
    persons: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(name: str, *, address: str = "", **extra: Any) -> None:
        name = (name or "").strip()
        if not name or "@" in name:
            return
        key = name.lower()
        if key in seen:
            # 补邮箱关联
            if address:
                for p in persons:
                    if p["name"].lower() == key and address not in p.get("addresses", []):
                        p.setdefault("addresses", []).append(address)
            return
        seen.add(key)
        persons.append(
            {
                "name": name,
                "addresses": [address] if address else [],
                **extra,
            }
        )

    for e in emails:
        for field in ("from_display", "mail_from", "from_address"):
            raw = str(e.get(field) or "")
            if not raw:
                continue
            name, addr = _split_mailbox(raw)
            if not name and field == "from_display":
                name, addr = _split_mailbox(str(e.get("from_address") or ""))
            if name:
                add(name, address=addr or str(e.get("from_address") or ""))
    # MIME From 常含显示名
    for ev in kb.events:
        if ev.get("event_type") != "SMTPMailDataEvent":
            continue
        f = _event_fields(ev)
        name, addr = _split_mailbox(str(f.get("mailFrom") or ""))
        if name:
            add(name, address=addr)
    return persons


def _email_address_records(emails: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """邮箱地址实体：属性只有地址本身。"""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for e in emails:
        for key, role in (
            ("from_address", "sender"),
            ("to_address", "recipient"),
            ("mime_from", "sender"),
            ("mime_to", "recipient"),
        ):
            addr = _extract_email_addr(str(e.get(key) or ""))
            if not addr or addr.lower() in seen:
                continue
            seen.add(addr.lower())
            out.append({"address": addr})
    return out


def _docx_summary_from_attachments(attachments: list[dict[str, Any]]) -> dict[str, Any]:
    """任选第一个 docx 附件生成 DocxArtifact 摘要。"""
    for att in attachments:
        fn = str(att.get("filename") or "")
        if not (fn.lower().endswith(".docx") or att.get("docx_text") or att.get("embedded_images")):
            continue
        return {
            "filename": fn,
            "md5": att.get("md5", ""),
            "size_bytes": att.get("size_bytes"),
            "text_excerpt": str(att.get("docx_text") or "")[:2000],
            "embedded_images": att.get("embedded_images") or [],
            "mail_index": att.get("mail_index"),
            "source_event_id": att.get("source_event_id", ""),
        }
    return {}


def _evidence_anchors(kb: TrafficKnowledgeBase) -> dict[str, list[str]]:
    """从协议事件抽取 IP、域名、邮箱锚点。"""
    ips: set[str] = set()
    domains: set[str] = set()
    emails: set[str] = set()
    for ev in getattr(kb, "events", []) or []:
        f = _event_fields(ev)
        parts = [
            str(ev.get("plaintext") or ""),
            str(ev.get("http_url") or ""),
            str(f.get("mailFrom") or ""),
            str(f.get("mailTo") or ""),
            str(ev.get("mail_from") or ""),
            str(ev.get("mail_to") or ""),
            str(ev.get("ymsg_user") or ""),
            str(ev.get("src_ip") or ""),
            str(ev.get("dst_ip") or ""),
        ]
        blob = " ".join(parts)
        for ip in re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", blob):
            if ip not in ("0.0.0.0", "127.0.0.1", "255.255.255.255"):
                ips.add(ip)
        for em in re.findall(r"[\w.+-]+@[\w.-]+\.\w+", blob):
            emails.add(em)
        for dom in re.findall(r"[\w.-]+\.(?:com|net|org|edu|yahoo)", blob, re.I):
            if len(dom) > 4:
                domains.add(dom.lower())
    for row in _collect_protocol_addresses(kb):
        if row.get("address"):
            emails.add(row["address"])
    return {
        "ips": sorted(ips),
        "domains": sorted(domains),
        "emails": sorted(emails),
    }


def _http_object_records(kb: TrafficKnowledgeBase) -> list[dict[str, Any]]:
    """从 HTTP 响应事件投影可导出对象（html/css/js/png/ico…）。"""
    by_id = {str(e.get("event_id") or ""): e for e in (kb.events or [])}
    objects: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ev in kb.events or []:
        if ev.get("event_type") != "HTTPResponseEvent":
            continue
        fields = ev.get("fields") or {}
        kind = str(fields.get("artifactKind") or "").strip().lower()
        extractable = bool(fields.get("extractable"))
        md5 = str(fields.get("hasBodyMd5") or fields.get("hasMd5") or "").strip()
        if not extractable or not kind:
            continue
        filename = str(fields.get("hasFileName") or f"object.{kind}")
        url = str(fields.get("hasURL") or "")
        host = str(fields.get("hasHost") or "")
        key = md5 or f"{host}|{url}|{filename}|{kind}"
        if key in seen:
            continue
        seen.add(key)
        req_id = str(fields.get("respondsTo") or "")
        req = by_id.get(req_id) or {}
        req_fields = (req.get("fields") or {}) if req else {}
        obj: dict[str, Any] = {
            "kind": kind,
            "filename": filename,
            "content_type": str(fields.get("hasContentType") or ""),
            "md5": md5,
            "size_bytes": int(fields.get("sizeBytes") or 0) or None,
            "url": url or str(req_fields.get("hasURL") or ""),
            "host": host or str(req_fields.get("hasHost") or ""),
            "status_code": fields.get("hasStatusCode"),
            "response_event_id": str(ev.get("event_id") or ""),
            "request_event_id": req_id,
            "flow_id": str(ev.get("flow_id") or ""),
        }
        body = fields.get("hasBody")
        if isinstance(body, str) and body.strip() and kind in {
            "html", "css", "js", "json", "txt", "svg",
        }:
            obj["text_excerpt"] = body[:65536]
            if kind == "html":
                m = re.search(r"<title[^>]*>(.*?)</title>", body, re.I | re.S)
                if m:
                    obj["title"] = re.sub(r"\s+", " ", m.group(1)).strip()[:200]
                obj["script_srcs"] = re.findall(
                    r"""<script[^>]+src=["']([^"']+)["']""", body, re.I
                )
                # 可见焦点文案（账户受限等），避免仅靠截断头 4KB
                focus = str(fields.get("hasFocusExcerpt") or "").strip()
                if not focus:
                    from ..protocols.http import _html_focus_excerpt

                    focus = _html_focus_excerpt(body)
                if focus:
                    obj["focus_excerpt"] = focus
        objects.append(obj)
    return objects


def build_content_layer_from_l3(kb: TrafficKnowledgeBase) -> dict[str, Any]:
    """由协议层事件字段派生内容层（邮箱实体、人名、邮件—附件关系等）。"""
    client_ip = spec_client_ip(kb)
    auth_detail = extract_smtp_auth_detail(kb)
    creds = {
        "username": str(auth_detail.get("username") or ""),
        "password": str(auth_detail.get("password") or ""),
    }
    emails = _email_records(kb)
    for em in emails:
        # 显示名供 Person；from_display 优先
        if not em.get("from_display"):
            em["from_display"] = str(em.get("mime_from") or em.get("from_address") or "")
        name, _ = _split_mailbox(str(em.get("from_display") or ""))
        if name:
            em["from_person_name"] = name

    attachments: list[dict[str, Any]] = []
    for em in emails:
        for att in list(em.get("attachments") or []):
            att.pop("provenance", None)
            for img in att.get("embedded_images") or []:
                if isinstance(img, dict):
                    img.pop("provenance", None)
            attachments.append(att)
    if not attachments:
        attachments = _attachment_records(kb)

    smtp_flows = [
        f
        for f in kb.get_flows(port=587)
        if f.get("src_ip") == client_ip or f.get("dst_ip") == client_ip
    ]
    if not smtp_flows:
        smtp_flows = [f for f in kb.get_flows(port=587)]

    persons = _person_records(kb, emails, creds)
    # 邮箱地址不再作为独立实体：直接作为 Email.senderAddress / recipientAddress 数据属性
    docx_summary = _docx_summary_from_attachments(attachments)
    http_objects = _http_object_records(kb)

    rendezvous = next((e for e in emails if e.get("is_rendezvous")), None)
    rendezvous_body = str((rendezvous or {}).get("body_text") or "")[:500]
    if not rendezvous_body:
        legacy = _rendezvous_mail(kb)
        rendezvous_body = (_plain_body_from_mail(legacy) if legacy else "")[:500]

    flow_anchors, flow_details = _flow_summary_from_kb(kb, emails=emails, smtp_flows=smtp_flows)
    if not client_ip:
        client_ip = flow_anchors.get("client_ip") or _primary_private_ip(kb)

    smtp_auth: dict[str, Any] = {
        "username": creds.get("username", ""),
        "password": creds.get("password", ""),
        "username_b64": str(auth_detail.get("username_b64") or ""),
        "password_b64": str(auth_detail.get("password_b64") or ""),
        "username_event_id": str(auth_detail.get("username_event_id") or ""),
        "password_event_id": str(auth_detail.get("password_event_id") or ""),
    }

    return {
        "schema": "lab-content-layer/5",
        "source": "protocol-event-projection",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pcap_file": kb.pcap_name,
        "traffic_ttl": kb.graph_path,
        "client_ip": client_ip,
        "smtp_server_ip": flow_anchors.get("server_ip", ""),
        "summary": {
            "mail_count": len(emails),
            "smtp_flow_count": len(smtp_flows),
            "attachment_count": len(attachments),
            "http_object_count": len(http_objects),
            "http_object_kinds": sorted({o.get("kind") for o in http_objects if o.get("kind")}),
            "subjects": [e["subject"] for e in emails],
            "flow_anchors": flow_anchors,
            "flow_details": flow_details,
        },
        "smtp_auth": smtp_auth,
        "emails": emails,
        "attachments": attachments,
        "http_objects": http_objects,
        "persons": persons,
        "docx": docx_summary,
        "rendezvous_body_excerpt": rendezvous_body,
        "protocols": _protocols_summary(kb),
        "evidence_anchors": _evidence_anchors(kb),
        "derivation_notes": {
            "entity_attrs_vs_relations": (
                "实体属性=该对象本身是什么（Email.subject/body/senderAddress/recipientAddress…；"
                "Person.personName；Credential.username/password；"
                "DocxArtifact.filename/md5/textContent；Image.visualDescription；"
                "HttpArtifact.kind/filename/md5）；"
                "关系=由什么得到/可以得到什么（hasDocxArtifact、hasImage、fromPerson、extractedAsEml、"
                "extractedAsHttpObject、hasHttpResponse、respondsTo、decodedByBase64）。"
            ),
        },
    }


def enrich_content_layer_with_agent(
    layer: dict[str, Any],
    kb: TrafficKnowledgeBase,
    llm_config: Any | None,
) -> dict[str, Any]:
    """用视觉大模型补全 Image.visual_description（实体属性）。"""
    tasks: list[dict[str, Any]] = []
    if llm_config is None or not getattr(llm_config, "enabled", False):
        layer["agent_enrichment"] = {
            "enabled": False,
            "note": "未启用 LLM/视觉；跳过图片描述",
            "tasks": tasks,
        }
        return layer

    from ..agent.vision import _mime_for_path, describe_image

    by_md5: dict[str, tuple[str, bytes]] = {}
    try:
        for ev in kb.events:
            if ev.get("event_type") != "SMTPMailDataEvent":
                continue
            for filename, data in _decode_mime_attachments(_mail_mime_text(ev)):
                if not (filename.lower().endswith(".docx") or data[:2] == b"PK"):
                    continue
                try:
                    zf = zipfile.ZipFile(io.BytesIO(data))
                except zipfile.BadZipFile:
                    continue
                for name in zf.namelist():
                    if not name.startswith("word/media/"):
                        continue
                    blob = zf.read(name)
                    by_md5[hashlib.md5(blob).hexdigest()] = (name, blob)
        for path, data in _rendezvous_docx_images(kb):
            by_md5.setdefault(hashlib.md5(data).hexdigest(), (path, data))
    except Exception as exc:
        layer["agent_enrichment"] = {
            "enabled": True,
            "note": f"读取内嵌图失败: {exc}",
            "tasks": tasks,
        }
        return layer

    n_filled = 0
    for att in layer.get("attachments") or []:
        images = att.get("images") or att.get("embedded_images")
        if not isinstance(images, list):
            continue
        for img in images:
            if not isinstance(img, dict):
                continue
            existing = str(img.get("visual_description") or img.get("visual_text") or "").strip()
            if existing:
                img.setdefault("visual_description", existing)
                img.setdefault("visual_text", existing)
                tasks.append(
                    {
                        "task": "embedded_image.visual_description",
                        "path": img.get("path"),
                        "status": "skip",
                        "reason": "已有描述",
                    }
                )
                continue
            md5 = str(img.get("md5") or "")
            hit = by_md5.get(md5)
            if not hit:
                for p, data in by_md5.values():
                    if p == img.get("path"):
                        hit = (p, data)
                        break
            if not hit:
                tasks.append(
                    {
                        "task": "embedded_image.visual_description",
                        "path": img.get("path"),
                        "status": "fail",
                        "reason": "无图像字节",
                    }
                )
                continue
            path, data = hit
            try:
                text = describe_image(llm_config, data, mime_type=_mime_for_path(path))
            except Exception as exc:
                tasks.append(
                    {
                        "task": "embedded_image.visual_description",
                        "path": path,
                        "status": "fail",
                        "reason": str(exc)[:200],
                    }
                )
                continue
            if text:
                img["visual_description"] = text
                img["visual_text"] = text
                img["visual_text_source"] = "vlm"
                n_filled += 1
                tasks.append(
                    {
                        "task": "embedded_image.visual_description",
                        "path": path,
                        "status": "ok",
                        "value": text[:120],
                    }
                )
            else:
                tasks.append(
                    {
                        "task": "embedded_image.visual_description",
                        "path": path,
                        "status": "fail",
                        "reason": "VLM 无有效输出",
                    }
                )

    docx = layer.get("docx")
    if isinstance(docx, dict):
        for img in docx.get("embedded_images") or []:
            if not isinstance(img, dict):
                continue
            if img.get("visual_description") or img.get("visual_text"):
                continue
            md5 = str(img.get("md5") or "")
            for att in layer.get("attachments") or []:
                for aimg in att.get("embedded_images") or []:
                    if str(aimg.get("md5") or "") == md5 and (
                        aimg.get("visual_description") or aimg.get("visual_text")
                    ):
                        desc = aimg.get("visual_description") or aimg.get("visual_text")
                        img["visual_description"] = desc
                        img["visual_text"] = desc
                        img["visual_text_source"] = aimg.get("visual_text_source", "vlm")

    layer["agent_enrichment"] = {
        "enabled": True,
        "n_visual_description_filled": n_filled,
        "tasks": tasks,
    }
    return layer


def build_content_layer(
    kb: TrafficKnowledgeBase,
    *,
    llm_config: Any | None = None,
    enrich_with_agent: bool = False,
) -> dict[str, Any]:
    """读取内容层：优先 TTL 内 L4 三元组，否则自 L3 计算。

    enrich_with_agent=True 且提供 llm_config 时，用智能体补全 visual_text 等。
    """
    from ..l4_rdf import content_layer_present, load_content_layer_from_graph
    from ..query import load_graph

    g = kb._graph
    if g is None and kb.graph_path and Path(kb.graph_path).exists():
        g = load_graph(kb.graph_path)
        kb._graph = g
    if g is not None and content_layer_present(g):
        loaded = load_content_layer_from_graph(
            g,
            graph_path=kb.graph_path,
            pcap_name=kb.pcap_name,
        )
        if loaded:
            _enrich_docx_from_attachments(loaded)
            if enrich_with_agent:
                enrich_content_layer_with_agent(loaded, kb, llm_config)
            return loaded
    layer = build_content_layer_from_l3(kb)
    layer["source"] = "l3-projection"
    _enrich_docx_from_attachments(layer)
    if enrich_with_agent:
        enrich_content_layer_with_agent(layer, kb, llm_config)
    return layer


def _protocols_summary(kb) -> dict[str, Any]:
    """Aggregate non-SMTP protocol events into a small LLM-friendly digest.

    The built-in ``kb.events`` only contains app-layer events whose type is
    in a hard-coded allowlist (SMTP / HTTP / DNS / FTP / etc.).  For
    PCAPs that lean on a protocol outside that list (YMSG, custom
    binary, etc.) we additionally scan the TTL directly so the LLM
    can read the *actual* protocol evidence instead of hallucinating.
    """
    from collections import Counter

    proto_counter: Counter = Counter()
    flows: dict[tuple[str, str, str], dict[str, Any]] = {}
    plaintext_samples: dict[str, list[str]] = {}

    # 1) High-fidelity data from kb.events (limited but typed).
    for ev in getattr(kb, "events", []) or []:
        proto = ev.get("protocol") or "?"
        proto_counter[proto] += 1
        key = (proto, ev.get("dst_ip") or "", str(ev.get("dst_port") or ""))
        slot = flows.setdefault(key, _empty_flow(*key))
        slot["event_count"] += 1
        if ev.get("timestamp") and not slot.get("first_ts"):
            slot["first_ts"] = ev["timestamp"]
        pt = (ev.get("plaintext") or ev.get("http_url") or ev.get("ymsg_user")
              or ev.get("ymsg_message") or "")
        if pt:
            slot["sample_text"] = _trim(pt) or slot["sample_text"]

    # 2) Direct TTL scan to catch protocols the KB allowlist missed.
    ttl_path = getattr(kb, "graph_path", "") or ""
    if ttl_path and Path(str(ttl_path)).is_file():
        try:
            from rdflib import Graph, URIRef
            g = Graph()
            g.parse(str(ttl_path), format="turtle")
            FTO = "http://forensic.traffic/ontology#"
            # NB: triple-pattern matching with a string predicate is brittle
            # in rdflib (it sometimes returns 0 hits depending on whether
            # the literal was bound as a URIRef or string).  Always pass an
            # explicit URIRef.
            proto_pred = URIRef(FTO + "hasProtocol")
            src_pred = URIRef(FTO + "hasSourceIP")
            dst_pred = URIRef(FTO + "hasDestIP")
            port_pred = URIRef(FTO + "hasDestPort")
            ts_pred = URIRef(FTO + "hasTimestamp")
            pt_pred = URIRef(FTO + "hasPlaintext")

            for s, _, o in g.triples((None, proto_pred, None)):
                proto = str(o)
                if not proto or proto in ("TCP", "UDP"):
                    continue
                proto_counter[proto] += 1
                dst = str(g.value(s, dst_pred) or "")
                dport_v = g.value(s, port_pred)
                dport = str(dport_v) if dport_v is not None else ""
                ts = str(g.value(s, ts_pred) or "")
                pt_v = g.value(s, pt_pred)
                pt = str(pt_v) if pt_v is not None else ""
                key = (proto, dst, dport)
                slot = flows.setdefault(key, _empty_flow(*key))
                slot["event_count"] += 1
                if ts and not slot.get("first_ts"):
                    slot["first_ts"] = ts
                if pt and not slot["sample_text"]:
                    slot["sample_text"] = _trim(pt)
        except Exception as exc:
            # Never let the TTL scan break the rest of content-layer.
            import logging
            logging.getLogger(__name__).warning("protocols scan failed: %s", exc)

    # Group flows by protocol and pick the top-N per protocol, but
    # surface *all* protocols (even low-volume ones like YMSG) so
    # the LLM sees the full picture of what the PCAP actually
    # contains.
    by_proto: dict[str, list[dict[str, Any]]] = {}
    for f in flows.values():
        by_proto.setdefault(f["protocol"], []).append(f)
    for proto in by_proto:
        by_proto[proto].sort(key=lambda x: -x["event_count"])
    top_flows: list[dict[str, Any]] = []
    # Pass 1: 3 best flows per protocol.
    for fs in by_proto.values():
        top_flows.extend(fs[:3])
    # Pass 2: if we still have headroom, top up with the next-most-
    # busy flows (regardless of protocol) so the dominant protocol
    # (HTTP) gets the remaining slots.
    if len(top_flows) < 30:
        seen = {(f["protocol"], f["dst_ip"], f["dst_port"]) for f in top_flows}
        all_remaining = sorted(
            flows.values(), key=lambda x: -x["event_count"]
        )
        for f in all_remaining:
            key = (f["protocol"], f["dst_ip"], f["dst_port"])
            if key in seen:
                continue
            top_flows.append(f)
            seen.add(key)
            if len(top_flows) >= 30:
                break

    return {
        "protocol_counts": dict(proto_counter.most_common()),
        "top_flows": top_flows,
    }


def _empty_flow(proto: str, dst_ip: str, dst_port: str) -> dict[str, Any]:
    return {
        "protocol": proto,
        "dst_ip": dst_ip,
        "dst_port": int(dst_port) if dst_port.isdigit() else 0,
        "event_count": 0,
        "first_ts": "",
        "sample_text": "",
    }


def _trim(s: str, n: int = 120) -> str:
    s = s.replace("\r", " ").replace("\n", " ").strip()
    if len(s) > n:
        s = s[: n - 3] + "..."
    return s


def load_guide_spec(path: str | Path) -> LabExperimentSpec:
    from .orchestrator import load_spec_from_json

    return load_spec_from_json(path)


def ensure_traffic_graph(
    *,
    pcap_path: str | Path | None = None,
    ttl_path: str | Path = "output/your.ttl",
    json_path: str | Path = "output/app-layer-events.json",
) -> tuple[Path, Path]:
    """若提供 PCAP 则重建 TTL+JSON；否则要求 TTL 已存在。"""
    ttl = Path(ttl_path)
    js = Path(json_path)
    if pcap_path:
        from ..pipeline import process_pcap
        from ..rdf_export import export_rdf

        pcap = Path(pcap_path)
        if not pcap.exists():
            raise FileNotFoundError(f"找不到 PCAP: {pcap}")
        ttl.parent.mkdir(parents=True, exist_ok=True)
        js.parent.mkdir(parents=True, exist_ok=True)
        packets, flows, events = process_pcap(str(pcap))
        export_rdf(packets, flows, events, str(ttl), pcap_name=pcap.stem)
        report = {
            "summary": {
                "packets": len(packets),
                "flows": len(flows),
                "events": len(events),
            },
            "flows": [
                {
                    "flow_id": f.flow_id,
                    "src_ip": f.src_ip,
                    "dst_ip": f.dst_ip,
                    "src_port": f.src_port,
                    "dst_port": f.dst_port,
                    "protocol": f.protocol,
                    "stats": f.stats,
                }
                for f in flows.values()
            ],
            "events": [
                {
                    "event_id": e.event_id,
                    "event_type": e.event_type,
                    "protocol": e.protocol,
                    "timestamp": e.timestamp.isoformat(),
                    "src_ip": e.src_ip,
                    "dst_ip": e.dst_ip,
                    "src_port": e.src_port,
                    "dst_port": e.dst_port,
                    "flow_id": e.flow_id,
                    "plaintext": e.plaintext[:500],
                    "fields": e.fields,
                }
                for e in events
            ],
        }
        js.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return ttl, js
    if not ttl.exists():
        raise FileNotFoundError(f"找不到 TTL: {ttl}（请提供 --pcap 或先运行 main.py）")
    return ttl, js


def export_content_layer(
    *,
    pcap_path: str | Path | None = None,
    ttl_path: str | Path = "output/your.ttl",
    json_path: str | Path = "output/app-layer-events.json",
    guide_spec_path: str | Path | None = "output/lab/guide-spec.json",
    guide_docx_path: str | Path | None = None,
    output_path: str | Path | None = None,
    llm_config: Any | None = None,
    enrich_with_agent: bool = False,
) -> tuple[dict[str, Any], Path]:
    """从 TTL 读取 L4 内容层；仅当 output_path 指定时才写出 JSON 副本。

    enrich_with_agent：启用后用视觉智能体补全内嵌图 visual_text 等。
    """
    ttl, js = ensure_traffic_graph(pcap_path=pcap_path, ttl_path=ttl_path, json_path=json_path)
    kb = TrafficKnowledgeBase.from_ttl(str(ttl), json_path=str(js) if js.exists() else None)
    if not kb.events:
        kb = TrafficKnowledgeBase.from_ttl(str(ttl))
        kb._load_events_from_graph()

    layer = build_content_layer(
        kb,
        llm_config=llm_config,
        enrich_with_agent=enrich_with_agent,
    )
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(layer, ensure_ascii=False, indent=2), encoding="utf-8")
    return layer, Path(ttl)
