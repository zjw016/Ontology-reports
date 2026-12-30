"""PCAP ontology question-answering agent."""

from __future__ import annotations

import json
import os
import re
import textwrap
from typing import Any

from ..knowledge import TrafficKnowledgeBase
from .config import LLMConfig
from .intent import match_intent
from .tools import AgentTools


def _is_moderation_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "sensitive" in msg
        or "1026" in msg
        or "1027" in msg
        or ("422" in msg and "unprocessable" in msg)
    )


def _sanitize_for_llm(value: Any, *, depth: int = 0) -> Any:
    """TTL tool query results are returned to the LLM as-is (no sanitization or truncation)."""
    return value


class TrafficAgent:
    def __init__(
        self,
        kb: TrafficKnowledgeBase,
        *,
        llm_config: LLMConfig | None = None,
        force_llm: bool = False,
        prefer_rules: bool = False,
        content_layer: dict[str, Any] | None = None,
    ):
        self.kb = kb
        self.content_layer = content_layer
        self.tools = AgentTools(kb, content_layer=content_layer)
        self.history: list[dict] = []
        self.llm_config = llm_config or LLMConfig.from_env()
        self.force_llm = force_llm
        self.prefer_rules = prefer_rules

    @property
    def mode(self) -> str:
        if self.prefer_rules and not self.force_llm:
            return "rules"
        if self.force_llm or self.llm_config.enabled:
            return "llm"
        return "rules"

    def ask(self, question: str) -> str:
        self.history.append({"role": "user", "content": question})

        if self.force_llm:
            self.llm_config.require()

        if self.mode == "llm":
            try:
                answer = self._ask_llm(question)
                self.history.append({"role": "assistant", "content": answer})
                return answer
            except Exception as exc:
                if self.force_llm and not _is_moderation_error(exc):
                    raise
                fallback = self._ask_rules(question)
                note = "LLM content moderation blocked" if _is_moderation_error(exc) else f"LLM call failed: {exc}"
                answer = f"{fallback}\n\n({note}; used rules engine)"
                self.history.append({"role": "assistant", "content": answer})
                return answer

        answer = self._ask_rules(question)
        self.history.append({"role": "assistant", "content": answer})
        return answer

    def _ask_rules(self, question: str) -> str:
        ips = self.kb.extract_ips_from_question(question)
        emails = self.kb.extract_emails_from_question(question)
        intent = match_intent(question, ips, emails)

        if intent:
            data = self.tools.execute(intent.tool, intent.arguments)
            return self._format_answer(intent.tool, data, question)

        # Default: provide summary + hints
        summary = self.kb.get_summary()
        return (
            f"I am the traffic analysis agent for PCAP '{summary.get('pcap', '')}'.\n\n"
            f"The current ontology contains {summary.get('events', 0)} application-layer events, "
            f"protocols: {summary.get('by_protocol', {})}.\n\n"
            f"You can ask me about:\n"
            f"  - Summary / protocol distribution\n"
            f"  - Email content / SMTP sending process\n"
            f"  - Which URLs were accessed over HTTP\n"
            f"  - Which domains were queried via DNS\n"
            f"  - FTP uploads/downloads / login accounts\n"
            f"  - Which commands were executed over Telnet\n"
            f"  - YMSG / Yahoo Messenger messages\n"
            f"  - TLS/HTTPS connections and SNI domains\n"
            f"  - Network flows / transport-layer statistics / MAC addresses\n"
            f"  - What 192.168.1.159 did\n"
        )

    def _format_answer(self, tool: str, data: Any, question: str) -> str:
        if tool == "get_traffic_summary":
            return self._fmt_summary(data)
        if tool == "list_emails":
            return self._fmt_mails(data)
        if tool == "list_http_requests":
            return self._fmt_http(data)
        if tool == "list_dns_queries":
            return self._fmt_dns(data)
        if tool == "list_ftp_transfers":
            return self._fmt_ftp(data)
        if tool == "list_telnet_commands":
            return self._fmt_telnet(data)
        if tool == "list_ymsg_messages":
            return self._fmt_ymsg(data)
        if tool == "get_transport_summary":
            return self._fmt_transport_summary(data)
        if tool == "list_flows":
            return self._fmt_flows(data)
        if tool == "list_tls_connections":
            return self._fmt_tls(data)
        if tool == "get_events_by_ip":
            return self._fmt_ip_events(data, question)
        if tool == "get_smtp_session":
            return self._fmt_smtp_sessions(data)
        if tool == "search_events":
            return self._fmt_search(data, question)
        return json.dumps(data, ensure_ascii=False, indent=2)

    def _fmt_summary(self, s: dict) -> str:
        lines = [
            f"## PCAP Summary: {s.get('pcap', 'unknown')}",
            "",
            f"- Packets: {s.get('packets', 'N/A')}",
            f"- Network flows: {s.get('flows', 'N/A')}",
            f"- Application-layer events: {s.get('events', 0)}",
            f"- SMTP emails: {s.get('mail_count', 0)}",
            f"- HTTP events: {s.get('http_count', 0)}",
            f"- DNS events: {s.get('dns_count', 0)}",
            f"- FTP events: {s.get('ftp_count', 0)}",
            f"- Telnet events: {s.get('telnet_count', 0)}",
            f"- YMSG events: {s.get('ymsg_count', 0)}",
            f"- TLS connections: {s.get('tls_flow_count', 0)}",
            f"- Network flows (transport layer): {s.get('flow_count', 0)}",
            f"- Protocol distribution: {s.get('by_protocol', {})}",
            f"- Event types: {s.get('by_event_type', {})}",
            f"- IPs involved: {', '.join(s.get('unique_ips', []))}",
        ]
        return "\n".join(lines)

    def _fmt_http(self, items: list[dict]) -> str:
        if not items:
            return "No HTTP request/response events found. The PCAP may not contain plaintext HTTP traffic."
        parts = [f"{len(items)} HTTP events total:\n"]
        for i, h in enumerate(items, 1):
            parts.append(f"### {i}. {h.get('method') or h.get('event_type')} {h.get('url', '')}")
            parts.append(f"- Time: {h.get('timestamp', '')}")
            parts.append(f"- {h.get('src_ip')} → {h.get('dst_ip')}")
            if h.get("host"):
                parts.append(f"- Host: {h['host']}")
            if h.get("params"):
                parts.append(f"- Parameters: {h['params']}")
            if h.get("status_code"):
                parts.append(f"- Status code: {h['status_code']}")
            if h.get("post_data"):
                parts.append(f"- POST data: {h['post_data'][:300]}")
            if h.get("filename"):
                parts.append(f"- Uploaded file: {h['filename']}")
            if h.get("cookie"):
                parts.append(f"- Cookie: {h['cookie'][:200]}")
            parts.append("")
        return "\n".join(parts)

    def _fmt_dns(self, items: list[dict]) -> str:
        if not items:
            return "No DNS query/response events found. The PCAP may not contain DNS traffic."
        parts = [f"{len(items)} DNS events total:\n"]
        for i, d in enumerate(items, 1):
            parts.append(f"### {i}. [{d.get('event_type')}] {d.get('domain', '(unknown domain)')}")
            parts.append(f"- Time: {d.get('timestamp', '')}")
            parts.append(f"- {d.get('src_ip')} → {d.get('dst_ip')}")
            if d.get("record_type"):
                parts.append(f"- Record type: {d['record_type']}")
            if d.get("answer"):
                parts.append(f"- Answer: {d['answer']}")
            parts.append("")
        return "\n".join(parts)

    def _fmt_ftp(self, items: list[dict]) -> str:
        if not items:
            return "No FTP activity events found. The PCAP may not contain plaintext FTP traffic."
        parts = [f"{len(items)} FTP activities total:\n"]
        for i, f in enumerate(items, 1):
            parts.append(f"### {i}. {f.get('event_type')}")
            parts.append(f"- Time: {f.get('timestamp', '')}")
            parts.append(f"- {f.get('src_ip')} → {f.get('dst_ip')}")
            if f.get("user"):
                parts.append(f"- Username: {f['user']}")
            if f.get("password"):
                parts.append(f"- Password: {f['password']}")
            if f.get("filename"):
                parts.append(f"- File: {f['filename']}")
            if f.get("command"):
                parts.append(f"- Command: {f['command']} {f.get('argument', '')}".strip())
            parts.append("")
        return "\n".join(parts)

    def _fmt_telnet(self, items: list[dict]) -> str:
        if not items:
            return "No Telnet commands/echoes found. The PCAP may not contain Telnet traffic."
        parts = [f"{len(items)} Telnet records total:\n"]
        for i, t in enumerate(items, 1):
            arrow = "→" if t.get("direction") == "input" else "←"
            parts.append(f"- [{t.get('timestamp')}] {arrow} {t.get('text', '')}")
            parts.append(f"  {t.get('src_ip')} → {t.get('dst_ip')}")
        return "\n".join(parts)

    def _fmt_ymsg(self, items: list[dict]) -> str:
        if not items:
            return "No YMSG (Yahoo Messenger) events found. YMSG is not Telnet and usually uses TCP port 5050."
        parts = [f"{len(items)} YMSG events total:\n"]
        for i, m in enumerate(items, 1):
            parts.append(f"### {i}. [{m.get('service')}] {m.get('event_type')}")
            parts.append(f"- Time: {m.get('timestamp', '')}")
            parts.append(f"- {m.get('src_ip')} → {m.get('dst_ip')}")
            if m.get("username"):
                parts.append(f"- User: {m['username']}")
            if m.get("recipient"):
                parts.append(f"- Recipient: {m['recipient']}")
            if m.get("message"):
                parts.append(f"- Message: {m['message'][:300]}")
            if m.get("status_message"):
                parts.append(f"- Status: {m['status_message'][:200]}")
            buddies = m.get("fields", {}).get("65") or m.get("fields", {}).get("7")
            if buddies:
                parts.append(f"- Friends/list: {buddies[:200]}")
            parts.append("")
        return "\n".join(parts)

    def _fmt_transport_summary(self, s: dict) -> str:
        if not s.get("flow_count"):
            return "No transport-layer flow data. Rebuild the ontology to generate flow statistics (main.py writes the JSON)."
        lines = [
            "## Transport-Layer and Below Summary",
            "",
            f"- Network flows: {s.get('flow_count', 0)}",
            f"- Total bytes: {s.get('total_bytes', 0):,}",
            f"- TLS connections (with SNI): {s.get('tls_connections', 0)}",
            f"- Flows with SYN: {s.get('syn_flows', 0)}",
            f"- Flows with RST: {s.get('rst_flows', 0)}",
            f"- Protocol distribution: {s.get('protocols', {})}",
        ]
        if s.get("unique_macs"):
            lines.append(f"- MAC addresses: {', '.join(s['unique_macs'][:10])}")
        return "\n".join(lines)

    def _fmt_flows(self, flows: list[dict]) -> str:
        if not flows:
            return "No matching network flows found."
        parts = [f"{len(flows)} network flows total:\n"]
        for i, f in enumerate(flows[:20], 1):
            st = f.get("stats", {})
            parts.append(
                f"### {i}. {f.get('src_ip')}:{f.get('src_port')} → "
                f"{f.get('dst_ip')}:{f.get('dst_port')} ({f.get('protocol')})"
            )
            parts.append(f"- Packets: {st.get('packet_count', '?')}, bytes: {st.get('byte_count', '?')}, "
                         f"duration: {st.get('duration_seconds', '?')}s")
            if st.get("tcp_flags_seen"):
                parts.append(f"- TCP flags: {','.join(st['tcp_flags_seen'])}")
            if st.get("tls_sni"):
                parts.append(f"- TLS SNI: {st['tls_sni']}")
            if f.get("src_mac"):
                parts.append(f"- MAC: {f.get('src_mac')} → {f.get('dst_mac')}")
            parts.append("")
        if len(flows) > 20:
            parts.append(f"... {len(flows) - 20} more flows")
        return "\n".join(parts)

    def _fmt_tls(self, conns: list[dict]) -> str:
        if not conns:
            return "No TLS connections found (or no ClientHello SNI)."
        parts = [f"{len(conns)} TLS connections total:\n"]
        for i, c in enumerate(conns[:20], 1):
            parts.append(f"### {i}. {c.get('tls_sni')}")
            parts.append(f"- {c.get('src_ip')}:{c.get('src_port')} → {c.get('dst_ip')}:{c.get('dst_port')}")
            parts.append(f"- Packets: {c.get('packet_count')}, bytes: {c.get('byte_count')}")
            parts.append("")
        return "\n".join(parts)

    def _fmt_mails(self, mails: list[dict]) -> str:
        if not mails:
            return (
                "No matching emails found.\n\n"
                "Tip: when querying the sender, use the **client IP** (e.g. 192.168.1.159), "
                "not the SMTP server IP (e.g. 64.12.102.142)."
            )
        parts = [f"Found {len(mails)} emails:\n"]
        for i, m in enumerate(mails, 1):
            body = self.kb._extract_text_from_mail({
                "plaintext": m.get("plaintext", ""),
                "body": m.get("body", ""),
                "fields": {"mailBody": m.get("body", "")},
            })
            attachment = ""
            if "filename=" in (m.get("plaintext") or ""):
                fn = re.search(r'filename="([^"]+)"', m.get("plaintext", ""))
                if fn:
                    attachment = fn.group(1)
            parts.append(f"### Email {i}")
            parts.append(f"- Time: {m.get('timestamp', '')}")
            parts.append(f"- Client IP: {m.get('src_ip', '')}")
            parts.append(f"- SMTP server: {m.get('dst_ip', '')}")
            parts.append(f"- From: {m.get('mail_from', '')}")
            parts.append(f"- To: {m.get('mail_to', '')}")
            parts.append(f"- Subject: {m.get('subject', '')}")
            if attachment:
                parts.append(f"- Attachment: {attachment}")
            parts.append(f"- Body:\n{textwrap.indent(body or '(failed to parse body)', '  ')}")
            parts.append("")
        return "\n".join(parts)

    def _fmt_ip_events(self, events: list[dict], question: str) -> str:
        if not events:
            return "No application-layer events related to this IP were found."
        ips = self.kb.extract_ips_from_question(question)
        ip = ips[0] if ips else "?"
        as_src = sum(1 for e in events if e.get("src_ip") == ip)
        as_dst = sum(1 for e in events if e.get("dst_ip") == ip)

        lines = [
            f"## Application-layer activity for IP {ip}",
            f"{len(events)} events total (as source: {as_src}, as destination: {as_dst})\n",
        ]
        if as_src == 0 and as_dst > 0:
            lines.append(
                f"⚠ This IP appears only as a **destination address** (possibly an SMTP server). "
                f"To query sent emails, use the client IP 192.168.1.159.\n"
            )

        by_type: dict[str, int] = {}
        for e in events:
            by_type[e["event_type"]] = by_type.get(e["event_type"], 0) + 1
        lines.append(f"Event types: {by_type}\n")

        for e in events[:15]:
            snippet = e.get("plaintext", "")[:120].replace("\n", " ")
            lines.append(
                f"- [{e['timestamp']}] {e['event_type']} "
                f"{e['src_ip']}:{e.get('src_port','?')} → {e['dst_ip']}:{e.get('dst_port','?')}"
            )
            if snippet:
                lines.append(f"  {snippet}")
        if len(events) > 15:
            lines.append(f"\n... {len(events) - 15} more events")
        return "\n".join(lines)

    def _fmt_smtp_sessions(self, sessions: list[dict]) -> str:
        if not sessions:
            return "No SMTP sending sessions found for this IP."
        parts = []
        for i, s in enumerate(sessions, 1):
            parts.append(f"## SMTP Session {i} (flow: {s['flow_id']})")
            parts.append(f"- Client: {s['client_ip']} → Server: {s['server_ip']}")
            parts.append(f"- Time: {s['timestamp']}")
            for m in s["mails"]:
                parts.append(f"- Email: {m['from']} → {m['to']}")
                parts.append(f"  Subject: {m['subject']}")
                parts.append(f"  Body: {m['body'][:300]}")
            parts.append("")
        return "\n".join(parts)

    def _fmt_search(self, hits: list[dict], question: str) -> str:
        if not hits:
            return f"No events matching '{question}' were found."
        lines = [f"Found {len(hits)} matching events:\n"]
        for h in hits:
            lines.append(
                f"- [{h['timestamp']}] {h['event_type']} "
                f"{h['src_ip']} → {h['dst_ip']}\n  {h['snippet'][:200]}"
            )
        return "\n".join(lines)

    def _ask_llm(self, question: str) -> str:
        client = self.llm_config.create_client()
        model = self.llm_config.model
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a PCAP traffic forensics analysis assistant. Answer questions based on the ontology data returned by tools. "
                    "The data comes from plaintext traffic parsing; answers should be accurate and concise, in Chinese. "
                    "Available tools cover five protocols: SMTP/HTTP/DNS/FTP/Telnet. "
                    "SMTP sending clients are usually internal IPs (192.168.x.x), while servers may be 64.12.x.x."
                ),
            },
            *[{"role": h["role"], "content": h["content"]} for h in self.history[-6:]],
        ]
        tools = [
            {"type": "function", "function": schema}
            for schema in json.loads(self.tools.schemas_json())
        ]

        for _ in range(5):
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
            )
            msg = resp.choices[0].message
            if not msg.tool_calls:
                return msg.content or ""

            messages.append(msg.model_dump(exclude_none=True))
            for call in msg.tool_calls:
                args = json.loads(call.function.arguments or "{}")
                result = self.tools.execute(call.function.name, args)
                print(f"  [LLM tool call] {call.function.name}({args})", flush=True)
                tool_result = _sanitize_for_llm(result)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(tool_result, ensure_ascii=False, default=str)[:8000],
                })

        return "Unable to complete the analysis; please rephrase your question."
