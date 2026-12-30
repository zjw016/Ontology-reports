"""Agent tool definitions and execution."""

from __future__ import annotations

import json
from typing import Any, Callable

from ..knowledge import TrafficKnowledgeBase

TOOL_SCHEMAS = [
    {
        "name": "get_traffic_summary",
        "description": "Get PCAP overview: packet count, flow count, event count, per-protocol distribution, and involved IPs",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "list_emails",
        "description": "List SMTP emails, including sender, recipient, subject, and body",
        "parameters": {
            "type": "object",
            "properties": {
                "src_ip": {"type": "string", "description": "Sender client IP"},
                "keyword": {"type": "string", "description": "Search keyword"},
            },
        },
    },
    {
        "name": "list_http_requests",
        "description": "List HTTP requests/responses: URL, method, parameters, POST data, and status code",
        "parameters": {
            "type": "object",
            "properties": {
                "src_ip": {"type": "string", "description": "Client IP"},
                "method": {"type": "string", "description": "HTTP method, e.g. GET/POST"},
                "keyword": {"type": "string", "description": "URL or content keyword"},
            },
        },
    },
    {
        "name": "list_dns_queries",
        "description": "List DNS queries/responses: domain, record type, and resolution result",
        "parameters": {
            "type": "object",
            "properties": {
                "src_ip": {"type": "string", "description": "Querier IP"},
                "domain": {"type": "string", "description": "Domain keyword"},
                "record_type": {"type": "string", "description": "A/AAAA/CNAME, etc."},
            },
        },
    },
    {
        "name": "list_ftp_transfers",
        "description": "List FTP activity: login username/password, uploaded/downloaded filenames",
        "parameters": {
            "type": "object",
            "properties": {
                "src_ip": {"type": "string", "description": "Client IP"},
                "keyword": {"type": "string", "description": "Username/filename keyword"},
            },
        },
    },
    {
        "name": "list_telnet_commands",
        "description": "List Telnet input commands and terminal echo",
        "parameters": {
            "type": "object",
            "properties": {
                "src_ip": {"type": "string", "description": "Client IP"},
                "keyword": {"type": "string", "description": "Command keyword"},
                "input_only": {"type": "boolean", "description": "Input commands only"},
            },
        },
    },
    {
        "name": "list_ymsg_messages",
        "description": "List Yahoo Messenger (YMSG) messages: login, chat, friend list, file transfer",
        "parameters": {
            "type": "object",
            "properties": {
                "src_ip": {"type": "string", "description": "Client IP"},
                "username": {"type": "string", "description": "Yahoo username"},
                "keyword": {"type": "string", "description": "Message/friend-name keyword"},
            },
        },
    },
    {
        "name": "get_transport_summary",
        "description": "Transport-layer and below summary: flow count, total bytes, TLS connection count, SYN/RST flows, MAC addresses",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "list_flows",
        "description": "List network flows and statistics: packet count, bytes, duration, TCP flags, TLS SNI",
        "parameters": {
            "type": "object",
            "properties": {
                "ip": {"type": "string"},
                "port": {"type": "integer"},
                "protocol": {"type": "string", "description": "TCP/UDP"},
                "has_tls": {"type": "boolean"},
            },
        },
    },
    {
        "name": "list_tls_connections",
        "description": "List TLS/HTTPS connections and SNI domains (contents are not decrypted)",
        "parameters": {
            "type": "object",
            "properties": {
                "ip": {"type": "string"},
                "domain": {"type": "string", "description": "SNI domain keyword"},
            },
        },
    },
    {
        "name": "get_events_by_ip",
        "description": "Query all application-layer events involving an IP (as source or destination)",
        "parameters": {
            "type": "object",
            "properties": {
                "ip": {"type": "string"},
                "protocol": {"type": "string", "description": "SMTP/HTTP/DNS/FTP/Telnet"},
            },
            "required": ["ip"],
        },
    },
    {
        "name": "get_smtp_session",
        "description": "Get the complete SMTP sending process for a client IP (SMTP session nodes recorded with ttl at the L3 session layer).",
        "parameters": {
            "type": "object",
            "properties": {"client_ip": {"type": "string"}},
            "required": ["client_ip"],
        },
    },
    {
        "name": "get_sessions",
        "description": "List L3 session nodes by protocol / client IP / server IP (fto:SmtpSession / fto:HttpSession / fto:FtpSession / fto:DnsQuerySession / fto:TlsHandshakeSession). Return the start/end event URIs, number of contained events, and flow ID for each session segment. A session is a sub-segment of an L2 flow split by the protocol state machine (split by start/end events).",
        "parameters": {
            "type": "object",
            "properties": {
                "protocol": {
                    "type": "string",
                    "enum": ["SMTP", "HTTP", "FTP", "DNS", "TLS"],
                },
                "client_ip": {"type": "string"},
                "server_ip": {"type": "string"},
            },
        },
    },
    {
        "name": "search_events",
        "description": "Full-text search across all protocol events",
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {"type": "string"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["keyword"],
        },
    },
    # ===================== Content Layer tools — enable the agent to "recognize" and use high-level structured facts =====================
    # The content layer has already done the heavy lifting such as docx decompression, body text extraction, embedded image MD5 calculation, and key email/attachment summaries.
    # With these tools, the agent can proactively call them to obtain structured information that is extremely helpful for solving lab questions
    # (instead of relying entirely on searching raw events for Base64/MIME/zip internal data).
    {
        "name": "get_content_layer_summary",
        "description": "Return a high-level structured summary of the content layer (mail count, IPs, subjects, SMTP auth, basic docx info, whether pre-extracted facts exist, etc.). Designed to let the agent understand what high-level evidence is available.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_docx_text",
        "description": "Return body text excerpts from the docx attachment, plus the MD5 of the docx file itself (whole-file hash, not embedded images). For questions about the \"attachment/docx file MD5\", prioritize the file_md5 field.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_attachments",
        "description": "List email attachments (including docx whole-file MD5, size, source event). To answer \"MD5 of secretrendezvous.docx\", use this tool or the file_md5 from get_docx_text, not get_embedded_images.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_embedded_images",
        "description": "List the paths and MD5s of images embedded under word/media/ inside the docx (image file hashes after unpacking the whole package, not the MD5 of the docx attachment itself).",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_attachment_or_body_excerpt",
        "description": "Get key body excerpts related to attachments or rendezvous (email body snippets + docx content). The agent can use this to find locations, country/city, item lists, and hash-related clues.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "search_content_layer",
        "description": "Search by keyword across high-value structured fields in the content layer (attachment MD5s, docx text, rendezvous excerpts, embedded image MD5s, etc.).",
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {"type": "string"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["keyword"],
        },
    },
    # ===================== Agent 1 evaluation tools: fused report lookup + submission =====================
    # These tools let Agent 1, during the "process description" phase:
    # - Actively query sections, screenshots, and search keywords in the fused report (fact-rubric / answer_key are fed into the user prompt in advance by the project, so no tool query is needed)
    # - Use the two submission tools, submit_process_description / submit_process_chain, for final output
    {
        "name": "get_report_outline",
        "description": "Get the section outline of the fused report (subsections split by question number + other body text), including the first line and character count of each section.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_report_section",
        "description": "Get the full text of a section of the fused report by section_id. section_id='q_<n>' gets the paragraph for question n, 'rest' gets the remaining body text, and an empty string gets everything.",
        "parameters": {
            "type": "object",
            "properties": {
                "section_id": {"type": "string", "description": "e.g. 'q_1', 'q_5', 'rest'; empty string = all"},
                "max_chars": {"type": "integer", "default": 6000},
            },
        },
    },
    {
        "name": "search_report_text",
        "description": "Search keywords in the fused report body and return up to N hits with surrounding context.",
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {"type": "string"},
                "max_results": {"type": "integer", "default": 8},
            },
            "required": ["keyword"],
        },
    },
    {
        "name": "get_image_transcripts",
        "description": "Batch-fetch transcript text for specified screenshots in the fused report. image_index_range supports '1-3', '2,4,5'; empty string = all.",
        "parameters": {
            "type": "object",
            "properties": {
                "image_index_range": {"type": "string", "description": "e.g. '1-3' or '2,4,5'; empty string = all"},
                "max_chars_each": {"type": "integer", "default": 1500},
            },
        },
    },
    {
        "name": "get_question_section",
        "description": "Get the fused report paragraphs related to a given question (content already split by question number during fusion).",
        "parameters": {
            "type": "object",
            "properties": {
                "question_index": {"type": "integer"},
                "max_chars": {"type": "integer", "default": 8000},
            },
            "required": ["question_index"],
        },
    },
    {
        "name": "submit_process_description",
        "description": "Agent 1 submits process_description, completeness_note, and student_final_answer.",
        "parameters": {
            "type": "object",
            "properties": {
                "student_final_answer": {"type": "string"},
                "process_description": {"type": "string"},
                "completeness_note": {"type": "string"},
            },
        },
    },
    {
        "name": "submit_process_chain",
        "description": "Agent 1 submits the structured process chain process_chain (according to the lab-process-chain/1 schema).",
        "parameters": {
            "type": "object",
            "properties": {
                "process_chain": {
                    "type": "object",
                    "description": "{schema, question_index, student_answer, steps[]}",
                },
            },
        },
    },
]


class AgentTools:
    def __init__(
        self,
        kb: TrafficKnowledgeBase,
        content_layer: dict | None = None,
        extra_dispatch: dict | None = None,
        extra_schemas: list | None = None,
    ):
        self.kb = kb
        self.content_layer = content_layer or {}
        self._dispatch: dict[str, Callable[..., Any]] = {
            "get_traffic_summary": lambda **_: self.kb.get_summary(),
            "list_emails": lambda src_ip=None, keyword=None, **_: self.kb.get_mails(src_ip=src_ip, keyword=keyword),
            "list_http_requests": lambda src_ip=None, method=None, keyword=None, **_: self.kb.get_http_requests(
                src_ip=src_ip, method=method, keyword=keyword
            ),
            "list_dns_queries": lambda src_ip=None, domain=None, record_type=None, **_: self.kb.get_dns_queries(
                src_ip=src_ip, domain=domain, record_type=record_type
            ),
            "list_ftp_transfers": lambda src_ip=None, keyword=None, **_: self.kb.get_ftp_transfers(
                src_ip=src_ip, keyword=keyword
            ),
            "list_telnet_commands": lambda src_ip=None, keyword=None, input_only=False, **_: self.kb.get_telnet_commands(
                src_ip=src_ip, keyword=keyword, input_only=input_only
            ),
            "list_ymsg_messages": lambda src_ip=None, username=None, keyword=None, **_: self.kb.get_ymsg_messages(
                src_ip=src_ip, username=username, keyword=keyword
            ),
            "get_transport_summary": lambda **_: self.kb.get_transport_summary(),
            "list_flows": lambda ip=None, port=None, protocol=None, has_tls=None, **_: self.kb.get_flows(
                ip=ip, port=port, protocol=protocol, has_tls=has_tls
            ),
            "list_tls_connections": lambda ip=None, domain=None, **_: self.kb.get_tls_connections(
                ip=ip, domain=domain
            ),
            "get_events_by_ip": lambda ip=None, protocol=None, **_: self.kb.events_involving(
                ip or self.infer_client_ip(), protocol
            ),
            "get_smtp_session": lambda client_ip=None, **_: self.kb.get_smtp_sessions(
                client_ip or self.infer_client_ip()
            ),
            "get_sessions": lambda protocol="", client_ip="", server_ip="", **_: self.kb.get_sessions(
                protocol=protocol or "", client_ip=client_ip or "", server_ip=server_ip or ""
            ),
            "search_events": lambda keyword=None, limit=10, **_: (
                self.kb.search_text(keyword, limit) if keyword else []
            ),
            # Content layer tool implementations (available if content_layer was passed during initialization; otherwise return a hint message)
            "get_content_layer_summary": lambda **_: self._get_content_layer_summary(),
            "get_docx_text": lambda **_: self._get_docx_text(),
            "get_attachments": lambda **_: self._get_attachments(),
            "get_embedded_images": lambda **_: self._get_embedded_images(),
            "get_attachment_or_body_excerpt": lambda **_: self._get_attachment_or_body_excerpt(),
            "search_content_layer": lambda keyword=None, limit=10, **_: self._search_content_layer(keyword, limit),
        }
        if extra_dispatch:
            self._dispatch.update(extra_dispatch)
        self._extra_schemas = list(extra_schemas) if extra_schemas else []

    def infer_client_ip(self) -> str:
        """Infer the SMTP sending client IP from the traffic data (prefer internal addresses)."""
        for ip in self.kb.summary.get("unique_ips", []):
            if ip.startswith("192.168."):
                if self.kb.events_involving(ip, "SMTP"):
                    return ip
        for e in self.kb.events:
            if e.get("protocol") == "SMTP" and e.get("src_ip"):
                return e["src_ip"]
        return ""

    def execute(self, name: str, arguments: dict | None = None) -> Any:
        fn = self._dispatch.get(name)
        if not fn:
            return {"error": f"unknown tool: {name}"}
        args = dict(arguments or {})
        if name == "get_smtp_session" and not args.get("client_ip"):
            inferred = self.infer_client_ip()
            if inferred:
                args["client_ip"] = inferred
        if name == "get_events_by_ip" and not args.get("ip"):
            inferred = self.infer_client_ip()
            if inferred:
                args["ip"] = inferred
        return fn(**args)

    def schemas_json(self) -> str:
        schemas = list(TOOL_SCHEMAS)
        if getattr(self, "_extra_schemas", None):
            schemas = list(schemas) + list(self._extra_schemas)
        return json.dumps(schemas, ensure_ascii=False, indent=2)

    @property
    def schemas(self) -> list:
        """Return all currently available tool schemas (base + injected extras)."""
        schemas = list(TOOL_SCHEMAS)
        extra = getattr(self, "_extra_schemas", None)
        if extra:
            schemas = schemas + list(extra)
        return schemas

    # ===================== Content layer tool implementations =====================

    def _safe_get(self, path: str, default: Any = None) -> Any:
        """Safely retrieve a value from self.content_layer by dot-separated path."""
        cur: Any = self.content_layer
        for part in path.split("."):
            if isinstance(cur, dict):
                cur = cur.get(part)
            else:
                return default
        return cur if cur is not None else default

    def _get_content_layer_summary(self) -> dict[str, Any]:
        if not self.content_layer:
            return {
                "available": False,
                "hint": "Content layer not loaded. The evaluation/rubric flow should project the content layer from TTL (L4) via TrafficKnowledgeBase.",
            }

        summary = {
            "available": True,
            "pcap": self._safe_get("pcap_file"),
            "mail_count": self._safe_get("summary.mail_count"),
            "smtp_flow_count": self._safe_get("summary.smtp_flow_count"),
            "client_ip": self._safe_get("client_ip") or self._safe_get("summary.client_ip"),
            "subjects": self._safe_get("summary.subjects") or self._safe_get("subjects"),
            "smtp_auth": self._safe_get("smtp_auth") or self._safe_get("summary.smtp_auth_username"),
            "has_docx": bool(self._safe_get("docx.filename")),
            "docx_filename": self._safe_get("docx.filename"),
            "docx_file_md5": self._safe_get("docx.md5"),
            "docx_size_bytes": self._safe_get("docx.size_bytes"),
            "attachment_count": len(self._safe_get("attachments") or []),
            "attachments": [
                {
                    "filename": a.get("filename"),
                    "md5": a.get("md5"),
                    "size_bytes": a.get("size_bytes"),
                }
                for a in (self._safe_get("attachments") or [])
            ],
            "embedded_image_count": len(self._safe_get("docx.embedded_images") or []),
            "has_rendezvous_excerpt": bool(self._safe_get("rendezvous_body_excerpt")),
            "person_count": len(self._safe_get("persons") or []),
            "note": "docx_file_md5 is the whole-file MD5 (DocxArtifact); embedded_images are MD5s of images inside the docx. Use get_docx_text / get_embedded_images for details.",
        }
        # Surface generic protocol evidence (HTTP / YMSG / DNS / FTP / …)
        # so non-SMTP PCAPs (e.g. YMSG-only pcap) still tell the LLM
        # what the traffic actually contains — without it the agent
        # fabricates SMTP answers from training memory.
        prot = self._safe_get("protocols") or {}
        if prot:
            counts = prot.get("protocol_counts") or {}
            top_flows = prot.get("top_flows") or []
            summary["protocol_counts"] = counts
            summary["top_protocol_flows"] = [
                {
                    "protocol": f.get("protocol"),
                    "dst_ip": f.get("dst_ip"),
                    "dst_port": f.get("dst_port"),
                    "event_count": f.get("event_count"),
                    "sample_text": (f.get("sample_text") or "")[:200],
                }
                for f in top_flows[:15]
            ]
            summary["traffic_kind"] = (
                "SMTP-dominant" if (counts.get("HTTP", 0) < counts.get("SMTP", 0))
                else "HTTP-dominant" if counts.get("HTTP")
                else "YMSG/other" if any(counts.get(p) for p in ("YMSG", "DNS", "FTP", "IRC"))
                else "mixed"
            )
        return summary

    def _get_docx_text(self) -> dict[str, Any]:
        if not self.content_layer:
            return {"available": False, "hint": "Content layer not loaded"}
        docx = self._safe_get("docx") or {}
        file_md5 = docx.get("md5") or self._docx_attachment_md5()
        return {
            "filename": docx.get("filename"),
            "file_md5": file_md5,
            "size_bytes": docx.get("size_bytes"),
            "text_excerpt": docx.get("text_excerpt") or self._safe_get("rendezvous_body_excerpt"),
            "note": "file_md5 is the whole-file MD5 of the docx attachment; for embedded image MD5s, call get_embedded_images.",
        }

    def _docx_attachment_md5(self) -> str:
        fn = str((self._safe_get("docx") or {}).get("filename") or "").lower()
        for att in self._safe_get("attachments") or []:
            if str(att.get("filename") or "").lower() == fn and att.get("md5"):
                return str(att["md5"])
        return ""

    def _get_attachments(self) -> list[dict[str, Any]]:
        if not self.content_layer:
            return []
        out: list[dict[str, Any]] = []
        for att in self._safe_get("attachments") or []:
            rec = {
                "filename": att.get("filename"),
                "md5": att.get("md5"),
                "size_bytes": att.get("size_bytes"),
                "content_type": att.get("content_type"),
                "source_event_id": att.get("source_event_id"),
            }
            emb = att.get("embedded_images")
            if emb:
                rec["embedded_image_count"] = len(emb)
            out.append(rec)
        return out

    def _get_embedded_images(self) -> dict[str, Any]:
        if not self.content_layer:
            return {"available": False, "images": []}
        images = self._safe_get("docx.embedded_images") or []
        return {
            "available": True,
            "docx_filename": self._safe_get("docx.filename"),
            "docx_file_md5": self._safe_get("docx.md5") or self._docx_attachment_md5(),
            "images": images,
            "note": "images are MD5s of images embedded under word/media/; docx_file_md5 is the MD5 of the whole docx attachment.",
        }

    def _get_attachment_or_body_excerpt(self) -> dict[str, Any]:
        if not self.content_layer:
            return {"available": False}
        return {
            "docx_filename": self._safe_get("docx.filename"),
            "docx_file_md5": self._safe_get("docx.md5") or self._docx_attachment_md5(),
            "docx_text": self._safe_get("docx.text_excerpt"),
            "rendezvous_body": self._safe_get("rendezvous_body_excerpt"),
            "subjects": self._safe_get("summary.subjects"),
            "attachments": self._get_attachments(),
        }

    def _search_content_layer(self, keyword: str | None, limit: int = 10) -> list[dict[str, Any]]:
        if not keyword or not self.content_layer:
            return []

        kw = keyword.lower()
        hits: list[dict[str, Any]] = []

        # Search docx text
        docx_text = (self._safe_get("docx.text_excerpt") or "") + " " + (self._safe_get("rendezvous_body_excerpt") or "")
        if kw in docx_text.lower():
            hits.append({"source": "docx/rendezvous_excerpt", "snippet": docx_text[:400]})

        # Search attachments / docx whole-file MD5
        docx_md5 = (self._safe_get("docx.md5") or self._docx_attachment_md5() or "").lower()
        if kw in docx_md5 or (kw == "md5" and docx_md5):
            hits.append({
                "source": "docx_file",
                "filename": self._safe_get("docx.filename"),
                "md5": docx_md5,
            })
        for att in (self._safe_get("attachments") or []):
            blob = f"{att.get('filename','')} {att.get('md5','')}".lower()
            if kw in blob:
                hits.append({"source": "attachment", "data": att})

        # Search embedded images md5 / path
        for img in (self._safe_get("docx.embedded_images") or []):
            blob = f"{img.get('path','')} {img.get('md5','')}".lower()
            if kw in blob:
                hits.append({"source": "embedded_image", "data": img})

        for person in (self._safe_get("persons") or []):
            blob = " ".join([
                str(person.get("label", "")),
                str(person.get("role", "")),
            ]).lower()
            if kw in blob:
                hits.append({
                    "source": "person",
                    "label": person.get("label"),
                    "role": person.get("role"),
                })

        return hits[:limit]
