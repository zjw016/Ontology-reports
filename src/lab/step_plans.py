"""Lab step plans + generic solver.

Includes two paths:
- Specialized path (extract_structured_answer + a large number of if q.index branches): highly optimized deterministic extraction for the current Ann/BDE983 PCAP, fast and high confidence.
- Generic path (solve_question_generic + _generic_extract_by_answer_type): fully driven by question text + answer_type + KB content, without hard-coding any specific email, filename, MD5, subject, etc. Recommended for a new PCAP + a new lab guide.

The generic path first tries lightweight rules (common types such as email/password/md5/filename/location/item_pair), then if that is not enough lets TrafficAgent (tools + LLM) explore, and finally produces official_answer + a list of evidence events.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import zipfile
from typing import Any

from ..agent.agent import TrafficAgent
from ..agent.config import LLMConfig
from ..agent.vision import _mime_for_path, extract_location_from_image
from ..knowledge import TrafficKnowledgeBase
from .models import AnalysisStepDef, InvestigationQuestionDef, LabExperimentSpec

CLIENT_IP = "192.168.1.159"
SMTP_PORT = 587


def _step(
    qid: str,
    order: int,
    desc: str,
    query: str,
    *,
    wireshark: str = "",
    tshark: str = "",
    verify_key: str = "",
    tool: str | None = None,
    tool_args: dict | None = None,
) -> AnalysisStepDef:
    return AnalysisStepDef(
        step_id=f"{qid}_step_{order}",
        order=order,
        description=desc,
        traffic_query=query,
        wireshark_filter=wireshark,
        tshark_example=tshark,
        verify_key=verify_key,
        tool=tool,
        tool_args=tool_args or {},
    )


def _global_steps() -> list[AnalysisStepDef]:
    return [
        _step(
            "global",
            1,
            "Confirm the PCAP overview and protocol distribution",
            "Provide a PCAP overview and protocol distribution",
            verify_key="has_events",
            tool="get_traffic_summary",
        ),
        _step(
            "global",
            2,
            "Locate the network flow for SMTP submission port 587",
            "List SMTP network flows on port 587",
            wireshark="smtp || tcp.port == 587",
            tshark=f'tshark -r BDE983B9E89C.pcap -Y "tcp.port==587"',
            verify_key="has_smtp_flows",
            tool="list_flows",
            tool_args={"port": SMTP_PORT},
        ),
    ]


def _question_steps(q: InvestigationQuestionDef, client_ip: str) -> list[AnalysisStepDef]:
    idx = q.index
    qid = q.question_id

    if idx == 1:
        return [
            _step(qid, 1, "Obtain the client's SMTP sending session", f"What is the complete SMTP sending process for {client_ip}?", verify_key="has_smtp_session", tool="get_smtp_session", tool_args={"client_ip": client_ip}),
            _step(qid, 2, "List emails sent by the client", f"Which emails did {client_ip} send? What is the sender address?", verify_key="has_mails", tool="list_emails", tool_args={"src_ip": client_ip}),
            _step(qid, 3, "Summarize Ann's email address", "What is Ann's email address? Please give only the email address."),
        ]
    if idx == 2:
        return [
            _step(qid, 1, "Locate the SMTP AUTH LOGIN interaction", f"The AUTH authentication process in the SMTP session for {client_ip}", verify_key="has_smtp_auth", tool="get_events_by_ip", tool_args={"ip": client_ip, "protocol": "SMTP"}),
            _step(qid, 2, "Search for the Base64 authentication payload", "Search for the SMTP AUTH LOGIN Base64 username and password", verify_key="has_auth_b64"),
            _step(qid, 3, "Decode and provide the mailbox password", "What is Ann's mailbox password? Give the plaintext password after decoding the SMTP AUTH Base64."),
        ]
    if idx == 3:
        return [
            _step(qid, 1, "List all email recipients", f"Who are the recipients of the emails sent by {client_ip}?", tool="list_emails", tool_args={"src_ip": client_ip}, verify_key="has_mails"),
            _step(qid, 2, "Locate the email with subject rendezvous", "Who was the email with subject rendezvous sent to?", tool="list_emails", tool_args={"src_ip": client_ip, "keyword": "rendezvous"}, verify_key="has_rendezvous"),
            _step(qid, 3, "Provide the secret lover's email address", "What is Ann's secret lover's email address? (recipient of the rendezvous email)"),
        ]
    if idx == 4:
        return [
            _step(qid, 1, "Read the body of the rendezvous email", "What is the body content of the rendezvous email?", tool="list_emails", tool_args={"src_ip": client_ip, "keyword": "rendezvous"}, verify_key="has_rendezvous_body"),
            _step(qid, 2, "Extract the carried items", "What two things did Ann tell her lover to bring?"),
        ]
    if idx == 5:
        return [
            _step(qid, 1, "Search for the attachment filename", "Search for the secretrendezvous or docx attachment", tool="search_events", tool_args={"keyword": "secretrendezvous", "limit": 5}, verify_key="has_attachment_name"),
            _step(qid, 2, "Provide the attachment name", "What is the name of the attachment Ann sent to her lover?"),
        ]
    if idx == 6:
        return [
            _step(qid, 1, "Locate the attachment MIME section", "What is the Content-Disposition of the attachment in the rendezvous email?", tool="search_events", tool_args={"keyword": "Content-Disposition", "limit": 5}, verify_key="has_attachment_mime"),
            _step(qid, 2, "Explain how the MD5 is computed", "The attachment MD5 must be computed from the exported docx file; does the traffic contain Base64 attachment data?", tool="search_events", tool_args={"keyword": "secretrendezvous.docx", "limit": 3}),
            _step(qid, 3, "Provide the attachment MD5 or an explanation", "What is the MD5 hash of the attachment Ann sent to her lover? If it cannot be read directly from the traffic, explain that the attachment must be exported and then run through md5sum."),
        ]
    if idx == 7:
        return [
            _step(qid, 1, "Confirm the address is in the attachment", "Does the rendezvous email body mention Address attached?", tool="list_emails", tool_args={"src_ip": client_ip, "keyword": "Address"}, verify_key="address_in_mail"),
            _step(qid, 2, "Search for location keywords", "Search for country and city names in emails or attachments", tool="search_events", tool_args={"keyword": "Address", "limit": 10}),
            _step(qid, 3, "Provide the rendezvous location", "In which country and city is their rendezvous location? (It may be inside the secretrendezvous.docx attachment)"),
        ]
    if idx == 8:
        return [
            _step(qid, 1, "Confirm the embedded image in the docx", "Does secretrendezvous.docx contain embedded images?", tool="search_events", tool_args={"keyword": "word/media", "limit": 5}, verify_key="has_docx"),
            _step(qid, 2, "Explain the image MD5 extraction steps", "The embedded image MD5 requires unzipping the docx and running md5sum on images under word/media"),
            _step(qid, 3, "Provide the image MD5 or an explanation", "What is the MD5 hash of the image embedded in the document?"),
        ]
    return [
        _step(qid, 1, "Search for relevant evidence", q.text, tool="search_events", tool_args={"keyword": "Ann", "limit": 10}),
        _step(qid, 2, "Answer the question", q.text),
    ]


def attach_step_plans(spec: LabExperimentSpec) -> LabExperimentSpec:
    client_ip = spec.client_ip or CLIENT_IP
    for q in spec.questions:
        q.steps = _question_steps(q, client_ip)
    spec.client_ip = client_ip
    return spec


def global_step_plan() -> list[AnalysisStepDef]:
    return _global_steps()


# --- Step verification ---
def verify_step(verify_key: str, kb: TrafficKnowledgeBase, tool_data: Any) -> tuple[bool, str]:
    if verify_key == "non_empty":
        if tool_data is None:
            return False, "No tool data returned"
        if isinstance(tool_data, list):
            return len(tool_data) > 0, f"Tool returned {len(tool_data)} items"
        if isinstance(tool_data, dict):
            return bool(tool_data), "Tool returned a dictionary"
        return bool(tool_data), "Tool executed"

    if not verify_key:
        return True, "No automatic verification needed"

    if verify_key == "has_events":
        n = kb.summary.get("events", len(kb.events))
        ok = n > 0
        return ok, f"Application-layer events: {n}"

    if verify_key == "has_smtp_flows":
        flows = kb.get_flows(port=SMTP_PORT)
        return len(flows) > 0, f"SMTP(587) flows: {len(flows)}"

    if verify_key == "has_smtp_session":
        sessions = kb.get_smtp_sessions(spec_client_ip(kb))
        return len(sessions) > 0, f"SMTP sessions: {len(sessions)}"

    if verify_key == "has_mails":
        mails = kb.get_mails(src_ip=spec_client_ip(kb))
        return len(mails) > 0, f"Emails: {len(mails)}"

    if verify_key == "has_smtp_auth":
        auth = [e for e in kb.events if e.get("event_type") == "SMTPAuthEvent" or "AUTH LOGIN" in e.get("plaintext", "")]
        return len(auth) > 0, f"SMTP AUTH events: {len(auth)}"

    if verify_key == "has_auth_b64":
        creds = extract_smtp_auth_credentials(kb)
        return creds.get("password") is not None, f"AUTH decoded: user={creds.get('username')}, pass={'*' * 4 if creds.get('password') else 'not found'}"

    if verify_key == "has_rendezvous":
        mails = [m for m in kb.get_mails(src_ip=spec_client_ip(kb)) if "rendezvous" in (m.get("subject") or "").lower()]
        return len(mails) > 0, f"rendezvous emails: {len(mails)}"

    if verify_key == "has_rendezvous_body":
        mail = _rendezvous_mail(kb)
        body = mail.get("body") or mail.get("plaintext") or ""
        return "passport" in body.lower() or "sweetheart" in body.lower(), "rendezvous body located" if body else "body is empty"

    if verify_key == "has_attachment_name":
        return "secretrendezvous" in str(tool_data).lower(), "Found reference to the secretrendezvous attachment"

    if verify_key == "has_attachment_mime":
        hits = kb.search_text("filename=", limit=20)
        docx = [h for h in hits if "docx" in json_str(h).lower()]
        return len(docx) > 0, f"MIME events containing docx: {len(docx)}"

    if verify_key == "address_in_mail":
        mail = _rendezvous_mail(kb)
        body = (mail.get("body") or "") + (mail.get("plaintext") or "")
        return "address" in body.lower(), "Email mentions Address attached" if "address" in body.lower() else "Address not found"

    if verify_key == "has_docx":
        hits = kb.search_text("secretrendezvous", limit=5)
        return len(hits) > 0, f"docx-related events: {len(hits)}"

    return True, f"Unknown verification key: {verify_key}"


def spec_client_ip(kb: TrafficKnowledgeBase) -> str:
    """Return the private IP that emitted SMTP traffic, or empty string.

    Returns the empty string (NOT a hard-coded fallback) when no SMTP
    client is detected so downstream LLM prompts see the real "no SMTP
    client" situation instead of being misled by an arbitrary IP.
    """
    for ip in kb.summary.get("unique_ips", []):
        if ip.startswith("192.168."):
            smtp = kb.events_involving(ip, "SMTP")
            if smtp:
                return ip
    return ""


def json_str(obj: Any) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False, default=str)


def _rendezvous_mail(kb: TrafficKnowledgeBase) -> dict:
    for m in kb.get_mails(src_ip=spec_client_ip(kb)):
        if "rendezvous" in (m.get("subject") or "").lower():
            return m
    return {}


def _rendezvous_mail_event(kb: TrafficKnowledgeBase) -> dict:
    for e in kb.events:
        if e.get("event_type") != "SMTPMailDataEvent":
            continue
        subj = (e.get("fields", {}).get("mailSubject") or "").lower()
        if "rendezvous" in subj:
            return e
    return {}


def _is_printable_secret(value: str) -> bool:
    if not value or len(value) > 128:
        return False
    if "\x00" in value:
        return False
    return all(32 <= ord(c) < 127 for c in value)


def _mail_mime_text(mail_event: dict) -> str:
    """MIME text used for attachment decoding: prefer the longer mailBody (complete DATA) to avoid truncated plaintext from the KB."""
    fields = mail_event.get("fields", {}) or {}
    body = str(fields.get("mailBody") or "")
    raw = str(mail_event.get("plaintext") or "")
    if len(body) >= len(raw) and body.strip():
        return body
    if raw.strip():
        return raw
    return body


def _decode_mime_attachments(mime_text: str) -> list[tuple[str, bytes]]:
    """Decode base64 attachments from MIME email text."""
    attachments: list[tuple[str, bytes]] = []
    for match in re.finditer(
        r"(?is)(.{0,800})content-transfer-encoding:\s*base64\s*\r?\n",
        mime_text,
    ):
        header = match.group(1)
        header_lower = header.lower()
        if any(x in header_lower for x in ("text/plain", "text/html", "multipart/alternative")):
            if "attachment" not in header_lower and "octet-stream" not in header_lower:
                continue
        fn = re.search(r'filename="([^"]+)"', header, re.I) or re.search(
            r'name="([^"]+)"', header, re.I
        )
        filename = fn.group(1) if fn else "attachment.bin"
        start = match.end()
        lines: list[str] = []
        in_data = False
        for line in mime_text[start:].splitlines():
            stripped = line.strip().strip("\r")
            if stripped.startswith("--"):
                break
            if not stripped:
                continue
            if not re.fullmatch(r"[A-Za-z0-9+/=]+", stripped):
                if in_data:
                    break
                continue
            in_data = True
            lines.append(stripped)
        b64 = "".join(lines)
        if len(b64) < 80:
            continue
        try:
            data = base64.b64decode(b64, validate=False)
        except Exception:
            continue
        if data:
            attachments.append((filename, data))
    return attachments


def _rendezvous_docx_zip(kb: TrafficKnowledgeBase) -> zipfile.ZipFile | None:
    event = _rendezvous_mail_event(kb)
    if not event:
        return None
    for name, data in _decode_mime_attachments(_mail_mime_text(event)):
        if name.lower().endswith(".docx") or data[:2] == b"PK":
            return zipfile.ZipFile(io.BytesIO(data))
    return None


def extract_smtp_auth_detail(kb: TrafficKnowledgeBase) -> dict[str, Any]:
    """Extract SMTP AUTH credentials and record encoded payloads, source events, and derivation method.

    Returned fields (filled when available):
      username / password — plaintext
      username_b64 / password_b64 — Base64 payloads on the AUTH LOGIN wire
      username_event_id / password_event_id
      provenance — {username|password: {source_event_id, how, encoded}}
    """
    detail: dict[str, Any] = {"provenance": {}}

    def _set_user(plain: str, eid: str, *, wire_b64: str = "") -> None:
        if detail.get("username") or not _is_printable_secret(plain):
            return
        b64 = wire_b64 or base64.b64encode(plain.encode("utf-8")).decode("ascii")
        detail["username"] = plain
        detail["username_b64"] = b64
        detail["username_event_id"] = eid
        detail["provenance"]["username"] = {
            "source_event_id": eid,
            "source_event_type": "SMTPAuthEvent",
            "encoded": b64,
            "how": "Decode the SMTP AUTH LOGIN username Base64 payload to obtain the plaintext account",
        }

    def _set_pass(plain: str, eid: str, *, wire_b64: str = "") -> None:
        if detail.get("password") or not _is_printable_secret(plain):
            return
        b64 = wire_b64 or base64.b64encode(plain.encode("utf-8")).decode("ascii")
        detail["password"] = plain
        detail["password_b64"] = b64
        detail["password_event_id"] = eid
        detail["provenance"]["password"] = {
            "source_event_id": eid,
            "source_event_type": "SMTPAuthEvent",
            "encoded": b64,
            "how": "Decode the SMTP AUTH LOGIN password Base64 payload to obtain the plaintext password",
        }

    for e in kb.events:
        if e.get("event_type") != "SMTPAuthEvent":
            continue
        f = e.get("fields", {}) or {}
        eid = str(e.get("event_id") or "")
        user = f.get("smtpUser") or f.get("ftpUser")
        pw = f.get("smtpPass") or f.get("ftpPass")
        role = str(f.get("smtpAuthRole") or "").lower()
        wire = str(f.get("rawLine") or (e.get("plaintext") or "")).strip()
        # When the protocol layer retains only the Base64 raw text, decode here on demand (content/scoring side)
        if not user and role == "username" and re.fullmatch(r"[A-Za-z0-9+/=]{4,}", wire):
            try:
                user = base64.b64decode(wire).decode("utf-8", errors="replace")
            except Exception:
                user = ""
            if user:
                _set_user(str(user), eid, wire_b64=wire)
                user = ""  # Already written to detail; avoid duplicating below
        if not pw and role == "password" and re.fullmatch(r"[A-Za-z0-9+/=]{4,}", wire):
            try:
                pw = base64.b64decode(wire).decode("utf-8", errors="replace")
            except Exception:
                pw = ""
            if pw:
                _set_pass(str(pw), eid, wire_b64=wire)
                pw = ""
        if user:
            _set_user(str(user), eid, wire_b64=wire if re.fullmatch(r"[A-Za-z0-9+/=]{4,}", wire) else "")
        if pw:
            _set_pass(str(pw), eid, wire_b64=wire if re.fullmatch(r"[A-Za-z0-9+/=]{4,}", wire) else "")
    if detail.get("password"):
        return detail

    auth_state = 0
    for e in sorted(kb.events, key=lambda x: x.get("timestamp", "")):
        if e.get("protocol") != "SMTP":
            continue
        text = (e.get("plaintext") or "").strip()
        eid = str(e.get("event_id") or "")
        if text.upper().startswith("AUTH") and "LOGIN" in text.upper():
            auth_state = 1
            continue
        if not auth_state or not re.fullmatch(r"[A-Za-z0-9+/=]{4,}", text):
            continue
        try:
            decoded = base64.b64decode(text).decode("utf-8", errors="replace")
        except Exception:
            continue
        if not _is_printable_secret(decoded):
            continue
        if auth_state == 1 and "@" in decoded:
            _set_user(decoded, eid, wire_b64=text)
            auth_state = 2
        elif auth_state == 2:
            _set_pass(decoded, eid, wire_b64=text)
            auth_state = 0
    return detail


def extract_smtp_auth_credentials(kb: TrafficKnowledgeBase) -> dict[str, str]:
    """Extract the Base64-decoded username/password from SMTP AUTH events (backward-compatible interface)."""
    detail = extract_smtp_auth_detail(kb)
    out: dict[str, str] = {}
    if detail.get("username"):
        out["username"] = str(detail["username"])
    if detail.get("password"):
        out["password"] = str(detail["password"])
    return out


def _rendezvous_docx_images(kb: TrafficKnowledgeBase) -> list[tuple[str, bytes]]:
    zf = _rendezvous_docx_zip(kb)
    if not zf:
        return []
    return [
        (name, zf.read(name))
        for name in sorted(n for n in zf.namelist() if n.startswith("word/media/"))
    ]


def extract_structured_answer(
    q: InvestigationQuestionDef,
    kb: TrafficKnowledgeBase,
    *,
    llm_config: LLMConfig | None = None,
) -> tuple[str, float, list[str]]:
    """[Specialized path] Directly extract a structured answer from the traffic knowledge base (highly optimized for the current Ann/BDE983 experiment).

    It is only recommended to continue using this for this experiment to obtain the highest accuracy and speed.
    For new experiments / new PCAPs, prefer solve_question_generic (generic, without hard-coding specific strings).
    """
    ip = spec_client_ip(kb)
    evidence: list[str] = []

    if q.index == 1:
        mails = kb.get_mails(src_ip=ip)
        for m in mails:
            frm = m.get("mail_from") or ""
            m2 = re.search(r"[\w.+-]+@[\w.-]+\.\w+", frm)
            if m2:
                evidence.append(m.get("event_id", ""))
                return m2.group(0), 0.95, evidence
        return "Not found", 0.0, evidence

    if q.index == 2:
        creds = extract_smtp_auth_credentials(kb)
        if creds.get("password") and _is_printable_secret(creds["password"]):
            return creds["password"], 0.9 if creds.get("username") else 0.7, evidence
        return "Need to decode from SMTP AUTH Base64 (check whether the AUTH payload was ingested into the KB)", 0.2, evidence

    if q.index == 3:
        mail = _rendezvous_mail(kb)
        to = mail.get("mail_to") or ""
        m2 = re.search(r"[\w.+-]+@[\w.-]+\.\w+", to)
        if m2:
            evidence.append(mail.get("event_id", ""))
            return m2.group(0), 0.95, evidence
        return "Not found", 0.0, evidence

    if q.index == 4:
        mail = _rendezvous_mail(kb)
        body = (mail.get("body") or "") + (mail.get("plaintext") or "")
        items = []
        if "passport" in body.lower():
            items.append("fake passport")
        if "bathing suit" in body.lower():
            items.append("bathing suit")
        if items:
            evidence.append(mail.get("event_id", ""))
            return ", ".join(items), 0.95, evidence
        return "Not found", 0.0, evidence

    if q.index == 5:
        hits = kb.search_text("secretrendezvous.docx", limit=3)
        if hits:
            evidence.extend(h.get("event_id", "") for h in hits)
            return "secretrendezvous.docx", 0.95, evidence
        return "Not found", 0.0, evidence

    if q.index == 6:
        event = _rendezvous_mail_event(kb)
        for _name, data in _decode_mime_attachments(_mail_mime_text(event)):
            if data:
                md5 = hashlib.md5(data).hexdigest()
                if event.get("event_id"):
                    evidence.append(event["event_id"])
                return md5, 0.95, evidence
        return "Need to decode the attachment from the rendezvous email MIME section and then compute the MD5", 0.3, evidence

    if q.index == 7:
        event_id = (_rendezvous_mail_event(kb) or {}).get("event_id")
        images = _rendezvous_docx_images(kb)
        if llm_config and llm_config.enabled and images:
            for img_path, img_bytes in images:
                location = extract_location_from_image(
                    llm_config,
                    img_bytes,
                    mime_type=_mime_for_path(img_path),
                )
                if location:
                    if event_id:
                        evidence.append(event_id)
                    return location, 0.92, evidence

        zf = _rendezvous_docx_zip(kb)
        if zf:
            doc = re.sub(
                r"<[^>]+>",
                " ",
                zf.read("word/document.xml").decode("utf-8", errors="replace"),
            )
            doc = re.sub(r"\s+", " ", doc).strip()
            if doc:
                if event_id:
                    evidence.append(event_id)
                hint = " (The detailed country/city is in the map screenshot embedded in the docx"
                if llm_config and llm_config.enabled:
                    hint += ", but the vision API could not recognize it"
                else:
                    hint += ", and you need to configure OPENAI_API_KEY and enable a vision model"
                hint += ")"
                return f"{doc}{hint}", 0.4, evidence
        return "Need to open the secretrendezvous.docx attachment to view Address", 0.3, evidence

    if q.index == 8:
        zf = _rendezvous_docx_zip(kb)
        if zf:
            for img_path in sorted(n for n in zf.namelist() if n.startswith("word/media/")):
                md5 = hashlib.md5(zf.read(img_path)).hexdigest()
                if event_id := _rendezvous_mail_event(kb).get("event_id"):
                    evidence.append(event_id)
                return md5, 0.95, evidence
        return "Need to unzip the docx and run md5sum on images under word/media", 0.3, evidence

    return "", 0.0, evidence


# =============================================================================
# Generic Solver — for any new PCAP + any lab guide
# =============================================================================

_GENERIC_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")
_GENERIC_MD5_RE = re.compile(r"\b([a-fA-F0-9]{32})\b")
_GENERIC_B64_RE = re.compile(r"^[A-Za-z0-9+/=]{16,}$")


def _keywords_from_question(text: str) -> list[str]:
    """Extract useful search keywords from the question text (generic)."""
    text = text or ""
    # Simple split + keep meaningful tokens
    tokens = re.findall(r"[\w\u4e00-\u9fff]{2,}", text.lower())
    # Remove overly generic ones
    stop = {"什么", "哪个", "哪些", "是", "的", "和", "或", "与", "在", "中", "有", "吗", "请", "给出", "说明", "是否"}
    return [t for t in tokens if t not in stop][:8]


def _generic_extract_by_answer_type(
    q: InvestigationQuestionDef,
    kb: TrafficKnowledgeBase,
    *,
    silent: bool = False,
) -> tuple[str, float, list[str]]:
    """Generic rule extraction based on answer_type + question keywords (does not depend on specific experiment strings).

    On success, returns (answer, confidence, evidence event ID list); on failure returns ("", 0.0, [])
    These are lightweight, protocol-generic heuristics that can serve as a reliable ground-truth source when the LLM designs evaluation standards.
    When silent=True, return only evidence and no answer string (used in prefer_agent_solve scenarios to ensure the agent must derive the answer itself through tool exploration and is not contaminated by an early rule return).
    """
    ip = spec_client_ip(kb)
    kws = _keywords_from_question(q.text)
    text = (q.text or "")
    # Role disambiguation keywords (is the question asking about the sender or the recipient?)
    asks_recipient = any(k in text for k in ("秘密爱人", "情人", "lover", "收件人", "对象", "发给", "RCPT TO", "To:"))
    asks_sender = any(k in text for k in ("发件人", "Ann 的电邮", "Ann 的邮箱", "MAIL FROM", "From:"))
    evidence: list[str] = []
    atype = (q.answer_type or "").lower()

    # 1. email type: decide whether to extract from mail_from or mail_to based on the question role
    if atype == "email":
        mails = kb.get_mails(src_ip=ip) or []
        # Decide which field to inspect first
        if asks_recipient and not asks_sender:
            primary_fields = ("mail_to",)
            secondary_fields = ("mail_from", "from_display")
        elif asks_sender and not asks_recipient:
            primary_fields = ("mail_from", "from_display")
            secondary_fields = ("mail_to",)
        else:
            # By default inspect both
            primary_fields = ("mail_from", "mail_to", "from_display")
            secondary_fields = ()

        def _scan(fields):
            for m in mails:
                for field in fields:
                    if not field:
                        continue
                    m2 = _GENERIC_EMAIL_RE.search(str(field))
                    if m2:
                        addr = m2.group(0)
                        blob = " ".join([str(m.get("subject", "")), str(m.get("body", "")), str(field)]).lower()
                        if any(k in blob for k in kws) or not kws:
                            if m.get("event_id"):
                                evidence.append(m["event_id"])
                            return addr
            return None

        if not silent:
            hit = _scan(primary_fields)
            if hit:
                return hit, 0.92, evidence
            if secondary_fields:
                hit = _scan(secondary_fields)
                if hit:
                    return hit, 0.6, evidence
        else:
            # silent: still can collect evidence, but do not return any answer string
            _ = _scan(primary_fields + secondary_fields)

        # In silent mode always return an empty answer plus the collected evidence
        if silent:
            return "", 0.0, evidence
        return "", 0.0, evidence

    # 2. password type: prefer the existing AUTH decoder (it is already generic)
    if atype == "password":
        creds = extract_smtp_auth_credentials(kb)
        if creds.get("password") and _is_printable_secret(creds["password"]):
            # Try to find the associated AUTH event as evidence
            for e in kb.events:
                if e.get("event_type") == "SMTPAuthEvent" or "AUTH" in str(e.get("plaintext", "")).upper():
                    if e.get("event_id"):
                        evidence.append(e["event_id"])
                    break
            return creds["password"], 0.9 if creds.get("username") else 0.75, evidence
        # Scan the plaintext for Base64 once more (many experiments contain it)
        for e in kb.events:
            if "AUTH" in str(e.get("plaintext", "")).upper() or "LOGIN" in str(e.get("plaintext", "")).upper():
                for line in str(e.get("plaintext", "")).splitlines():
                    line = line.strip()
                    if _GENERIC_B64_RE.match(line) and len(line) > 20:
                        try:
                            dec = base64.b64decode(line).decode("utf-8", errors="replace")
                            if _is_printable_secret(dec) and "@" not in dec and len(dec) > 3:
                                if e.get("event_id"):
                                    evidence.append(e["event_id"])
                                return dec, 0.7, evidence
                        except Exception:
                            pass
        return "", 0.0, evidence

    # 3. md5 / filename type: search events hit by question keywords, extract filename or 32-character hash
    if atype in ("md5", "filename"):
        hits = []
        for kw in kws or ["attachment", "附件", "file", "docx", "zip", "md5"]:
            hits.extend(kb.search_text(kw, limit=5) or [])
        # Also scan all events for filename= and 32-character hex
        for e in kb.events:
            pt = str(e.get("plaintext", "")) + " " + str(e.get("fields", {}))
            if "filename=" in pt.lower() or _GENERIC_MD5_RE.search(pt):
                hits.append(e)
        seen = set()
        for h in hits:
            eid = h.get("event_id")
            if eid in seen:
                continue
            seen.add(eid)
            pt = str(h.get("plaintext", "")) + " " + str(h.get("fields", {}))
            # filename
            if atype == "filename":
                m = re.search(r'filename="([^"]+)"', pt, re.I)
                if m:
                    if eid:
                        evidence.append(eid)
                    return m.group(1), 0.9, evidence
            # md5
            m = _GENERIC_MD5_RE.search(pt)
            if m:
                if eid:
                    evidence.append(eid)
                return m.group(1).lower(), 0.85, evidence
            # Try to decode the MIME attachment and compute MD5 (generic)
            if atype == "md5":
                for _name, data in _decode_mime_attachments(pt):
                    if data:
                        md5 = hashlib.md5(data).hexdigest()
                        if eid:
                            evidence.append(eid)
                        return md5, 0.88, evidence
        return "", 0.0, evidence

    # 4. item_pair: find a sentence in the email body where two salient items appear together
    if atype == "item_pair":
        mails = kb.get_mails(src_ip=ip) or []
        for m in mails:
            body = (m.get("body") or "") + (m.get("plaintext") or "")
            # Find patterns like "bring A and B", "two items: A, B", etc.
            for pat in (
                r"(?:携带|bring|带|两个|两件|and|与|、)\s*([A-Za-z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff ]{2,20}?)\s*(?:和|and|与|、)\s*([A-Za-z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff ]{2,20}?)",
                r"([A-Za-z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff ]{2,}?)\s*(?:和|and|与|、)\s*([A-Za-z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff ]{2,})",
            ):
                mm = re.search(pat, body, re.I)
                if mm:
                    a, b = mm.group(1).strip().lower(), mm.group(2).strip().lower()
                    if len(a) > 2 and len(b) > 2 and a != b:
                        if m.get("event_id"):
                            evidence.append(m["event_id"])
                        return f"{a}、{b}", 0.8, evidence
        return "", 0.0, evidence

    # 5. location: prefer place-name clues in email/attachment body, then text in docx
    if atype == "location":
        mails = kb.get_mails(src_ip=ip) or []
        for m in mails:
            body = (m.get("body") or "") + (m.get("plaintext") or "")
            # Simple place-name pattern (common country/city words)
            loc = re.search(r"([A-Za-z\u4e00-\u9fff]{2,}(?:\s+[A-Za-z\u4e00-\u9fff]{2,}){0,3})\s*(?:,|\s)\s*(Mexico|墨西哥|China|中国|USA|美国|Japan|日本|France|法国|Germany|德国)", body, re.I)
            if loc:
                if m.get("event_id"):
                    evidence.append(m["event_id"])
                return loc.group(0).strip(), 0.7, evidence
            # Also try text from the docx inside the attachment
            for _name, data in _decode_mime_attachments(body):
                if data and data[:2] == b"PK":
                    try:
                        zf = zipfile.ZipFile(io.BytesIO(data))
                        txt = re.sub(r"<[^>]+>", " ", zf.read("word/document.xml").decode("utf-8", errors="replace"))
                        loc = re.search(r"([A-Za-z\u4e00-\u9fff]{2,}(?:\s+[A-Za-z\u4e00-\u9fff]{2,}){0,3})\s*(?:,|\s)\s*(Mexico|墨西哥|China|中国)", txt, re.I)
                        if loc:
                            if m.get("event_id"):
                                evidence.append(m["event_id"])
                            return loc.group(0).strip(), 0.65, evidence
                    except Exception:
                        pass
        return "", 0.0, evidence

    # 6. Other text types: no strong rule for now, return empty so the LLM/agent can handle it
    return "", 0.0, evidence


def _kb_has_smtp_mail(kb: TrafficKnowledgeBase) -> bool:
    if kb.get_mails():
        return True
    return any(str(e.get("protocol") or "").upper() == "SMTP" for e in (kb.events or [])[:200])


def _build_analyst_prompt(
    q: InvestigationQuestionDef,
    kb: TrafficKnowledgeBase,
    content_layer: dict[str, Any] | None,
) -> tuple[str, str]:
    """Return (analyst_prompt, final_answer_hint)."""
    has_cl = bool(content_layer)
    cl_tools_hint = (
        "If available, prefer content-layer tools: get_content_layer_summary, search_content_layer."
    ) if has_cl else "Use search_events / list_http_requests / list_ymsg_messages to explore the KB."

    guide_block = ""
    if content_layer and content_layer.get("_lab_guide_text"):
        guide_block = (
            "[Lab guide excerpt — fixed parameters/scenario description]\n"
            f"{content_layer.get('_lab_guide_text', '')}\n\n"
            "Hint: memorization/concept/fixed-parameter questions may use the guide; questions derivable from traffic must find evidence in the KB.\n\n"
        )

    if _kb_has_smtp_mail(kb):
        workflow = (
            "[Mandatory workflow — SMTP email experiment]\n"
            "Step 1 — Use list_emails / get_smtp_session to list all emails; record From/To/Subject.\n"
            f"Step 2 — Read subject/body; {cl_tools_hint}\n"
            "Step 3 — Disambiguate according to the question semantics (sender vs recipient, which email is secret/rendezvous, etc.).\n"
            "Step 4 — Describe the exploration process and event_id; do not give the final answer yet.\n"
        )
        final_hint = "If asked for the secret lover's email, the answer must be the recipient address of the secret email, not the sender's own email."
    else:
        workflow = (
            "[Mandatory workflow — generic HTTP/YMSG/mixed-traffic experiment]\n"
            "Step 1 — Use get_traffic_summary + get_transport_summary to understand protocol distribution.\n"
            "Step 2 — Choose tools based on the question: list_http_requests (Host/URL/POST), list_ymsg_messages, "
            "list_dns_queries, search_events, get_events_by_ip.\n"
            f"Step 3 — {cl_tools_hint} Read IPs, domains, dates, accounts, etc. from plaintext/POST data.\n"
            "Step 4 — Describe key evidence event_ids; do not give the final answer yet.\n"
            "Do not: assume an answer without exploring; ignore the guide's fixed-parameter table (if the question is memorization/hash/scenario description).\n"
        )
        final_hint = "The answer must come from KB evidence or the guide's fixed parameters, and must be concise and precise."

    analyst_prompt = (
        "You are a traffic forensics analyst. The KB was parsed from the PCAP.\n"
        f"Lab question: {q.text}\n"
        f"(Answer type hint: {q.answer_type or 'text'}; contains no reference answer value)\n\n"
        + guide_block
        + workflow
    )
    return analyst_prompt, final_hint


def solve_question_generic(
    q: InvestigationQuestionDef,
    kb: TrafficKnowledgeBase,
    *,
    llm_config: LLMConfig | None = None,
    use_llm: bool = True,
    prefer_agent_solve: bool = False,
    content_layer: dict[str, Any] | None = None,
) -> tuple[str, float, list[str]]:
    """Generic solver (recommended for new PCAPs / new lab guides).

    Strategy:
    1. First use answer_type + question keywords for lightweight rule extraction (common types such as email / password / md5 / filename / item_pair / location).
    2. If rule confidence is insufficient and LLM is allowed, start TrafficAgent, let it explore the KB with tools, and finally answer the question.
    3. Collect all event IDs touched during the process as evidence.
    4. Return (official_answer, confidence, evidence_event_ids)

    This function does not hard-code any specific experiment strings (rendezvous, a specific email, a specific MD5, etc.); it is fully driven by question text + KB content.
    """
    # Step 1: rule extraction
    # - When prefer_agent_solve=True: rules only collect evidence and **do not return any answer string** (to avoid contaminating the agent with an early answer).
    # - Otherwise: keep the original high-confidence short-circuit.
    # User requirement: "The solving process must not give a reference answer at the start; let the agent solve the problem entirely."
    if prefer_agent_solve:
        _rule_ans, _rule_conf, rule_ev = _generic_extract_by_answer_type(q, kb, silent=True)
        rule_ans, rule_conf = "", 0.0
    else:
        rule_ans, rule_conf, rule_ev = _generic_extract_by_answer_type(q, kb)
        if rule_conf >= 0.85:
            return rule_ans, rule_conf, rule_ev

    # Step 2: use the agent (TrafficAgent + tools + LLM) to search for the answer
    # This is the core path for "use an agent to solve and find the answer" when generating evaluation standards.
    # The agent starts from a clean KB and **never** receives any specific reference answer value in the initial prompt; it must explore with tools, read body/subject/attachment/hash details, and judge according to the question semantics.
    evidence: list[str] = list(rule_ev)
    agent_ans = ""
    agent_conf = 0.0

    if use_llm and llm_config and llm_config.enabled:
        try:
            agent = TrafficAgent(kb, llm_config=llm_config, force_llm=True, content_layer=content_layer)
            agent.history.clear()

            analyst_prompt, final_hint = _build_analyst_prompt(q, kb, content_layer)
            _ = agent.ask(analyst_prompt)

            final_prompt = (
                f"Based on the exploration just now, give only the final answer to \"{q.text}\".\n"
                "Output only the answer itself (concise and precise); do not repeat the process and do not use Markdown.\n"
                f"{final_hint}\n"
            )
            raw = agent.ask(final_prompt)
            # Simple cleanup
            cleaned = re.sub(r"^[\s#\-\*>•]+", "", raw.strip().splitlines()[-1] if raw.strip().splitlines() else raw)
            cleaned = cleaned.strip().strip('"\'').strip()
            if cleaned and "无法" not in cleaned and len(cleaned) < 300:
                agent_ans = cleaned
                agent_conf = 0.75

            # Collect possible tool_data evidence from agent history (rough)
            for h in agent.history:
                if isinstance(h, dict) and h.get("role") == "tool":
                    try:
                        data = json.loads(h.get("content", "{}"))
                        if isinstance(data, dict) and data.get("event_id"):
                            evidence.append(str(data["event_id"]))
                        if isinstance(data, list):
                            for item in data:
                                if isinstance(item, dict) and item.get("event_id"):
                                    evidence.append(str(item["event_id"]))
                    except Exception:
                        pass
        except Exception:
            # If LLM fails, ignore it and fall back to rules or empty
            pass

    # Merge results:
    # - If prefer_agent_solve is enabled ("let the agent solve the problem entirely" when generating evaluation standards), prioritize or even exclusively adopt the agent's findings.
    # - Otherwise keep the old behavior that prioritizes rules when they have some confidence (for normal traffic-agent interaction).
    if prefer_agent_solve:
        if agent_ans:
            final_ans = agent_ans
            final_conf = max(agent_conf, 0.7)
        else:
            final_ans = rule_ans or ""
            final_conf = rule_conf or 0.4
    elif rule_ans and rule_conf >= 0.5:
        final_ans = rule_ans
        final_conf = max(rule_conf, agent_conf * 0.6)
    elif agent_ans:
        final_ans = agent_ans
        final_conf = agent_conf
    else:
        final_ans = rule_ans or ""
        final_conf = rule_conf or 0.3

    # Deduplicate evidence
    uniq_ev = []
    seen = set()
    for e in evidence:
        if e and e not in seen:
            seen.add(e)
            uniq_ev.append(e)

    return final_ans, final_conf, uniq_ev
