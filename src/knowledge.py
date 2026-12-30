"""PCAP 本体知识库：为智能体提供结构化查询能力。"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .query import load_graph, query_smtp_mails, _event_props
from rdflib.namespace import RDF
from rdflib import Namespace, Literal

FTO = Namespace("http://forensic.traffic/ontology#")

IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")


def _json_safe(value: Any) -> Any:
    """将 RDF 解析值转为 JSON 可序列化类型（如 Decimal → int/float）。"""
    from decimal import Decimal

    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)
        return float(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if hasattr(value, "isoformat") and not isinstance(value, str):
        return value.isoformat()
    return value


def _event_blob(event: dict) -> str:
    return json.dumps(event, ensure_ascii=False, default=str).lower()


@dataclass
class TrafficKnowledgeBase:
    """加载 PCAP 本体，提供智能体可调用的查询接口。"""

    graph_path: str
    pcap_name: str = ""
    summary: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    flows: list[dict] = field(default_factory=list)
    _graph: Any = field(default=None, repr=False)

    @classmethod
    def from_pipeline(
        cls,
        *,
        events: list[Any],
        flows: dict[str, Any] | list[Any],
        pcap_name: str = "",
        graph_path: str = "",
    ) -> TrafficKnowledgeBase:
        """从 PCAP pipeline 内存对象构建 KB（用于 L4 物化，无需先写 TTL）。"""
        from collections import Counter

        from .models import ApplicationLayerEvent, NetworkFlow

        event_dicts: list[dict[str, Any]] = []
        for e in events:
            if isinstance(e, ApplicationLayerEvent):
                event_dicts.append({
                    "event_id": e.event_id,
                    "event_type": e.event_type,
                    "protocol": e.protocol,
                    "timestamp": e.timestamp.isoformat(),
                    "src_ip": e.src_ip,
                    "dst_ip": e.dst_ip,
                    "src_port": e.src_port,
                    "dst_port": e.dst_port,
                    "flow_id": e.flow_id,
                    # SMTP DATA 可能很大（含附件），内容层派生需要完整载荷
                    "plaintext": (
                        e.plaintext
                        if e.event_type == "SMTPMailDataEvent"
                        else e.plaintext[:2000]
                    ),
                    "fields": dict(e.fields),
                })
            elif isinstance(e, dict):
                event_dicts.append(e)

        flow_dicts: list[dict[str, Any]] = []
        if isinstance(flows, dict):
            flow_iter = flows.values()
        else:
            flow_iter = flows
        for f in flow_iter:
            if isinstance(f, NetworkFlow):
                first = f.packets[0] if f.packets else None
                flow_dicts.append({
                    "flow_id": f.flow_id,
                    "src_ip": f.src_ip,
                    "dst_ip": f.dst_ip,
                    "src_port": f.src_port,
                    "dst_port": f.dst_port,
                    "protocol": f.protocol,
                    "src_mac": first.src_mac if first else "",
                    "dst_mac": first.dst_mac if first else "",
                    "stats": dict(f.stats),
                })
            elif isinstance(f, dict):
                flow_dicts.append(f)

        kb = cls(graph_path=graph_path, pcap_name=pcap_name or "pcap")
        kb.events = sorted(event_dicts, key=lambda x: x.get("timestamp", ""))
        kb.flows = flow_dicts
        kb.summary = {
            "events": len(event_dicts),
            "flows": len(flow_dicts),
            "by_protocol": dict(Counter(e.get("protocol", "") for e in event_dicts)),
            "by_event_type": dict(Counter(e.get("event_type", "") for e in event_dicts)),
        }
        return kb

    @classmethod
    def from_ttl(cls, ttl_path: str, json_path: str | None = None) -> TrafficKnowledgeBase:
        ttl = Path(ttl_path)
        kb = cls(graph_path=str(ttl), pcap_name=ttl.stem.replace("your", "BDE983B9E89C"))

        if json_path:
            json_file = Path(json_path)
            if json_file.exists():
                data = json.loads(json_file.read_text(encoding="utf-8"))
                kb.summary = data.get("summary", {})
                kb.events = data.get("events", [])
                kb.flows = data.get("flows", [])
            else:
                kb._graph = load_graph(str(ttl))
                kb._load_events_from_graph()
        else:
            kb._graph = load_graph(str(ttl))
            kb._load_events_from_graph()

        if not kb.flows:
            kb._load_flows_from_graph()

        if not kb.pcap_name or kb.pcap_name == "your":
            kb.pcap_name = ttl.stem

        # 预加载 TTL 图（含 L4 内容层三元组）
        if kb._graph is None and ttl.exists():
            kb._graph = load_graph(str(ttl))
        return kb

    def _load_events_from_graph(self) -> None:
        g = self._graph or load_graph(self.graph_path)
        self._graph = g
        events = []
        for uri in g.subjects(RDF.type, None):
            props = _event_props(g, uri)
            if "event_type" not in props:
                continue
            events.append(_json_safe({
                "event_id": props["uri"].split("/")[-1],
                "event_type": props["event_type"],
                "protocol": props.get("hasProtocol", ""),
                "timestamp": props.get("hasTimestamp", ""),
                "src_ip": props.get("hasSourceIP", ""),
                "dst_ip": props.get("hasDestIP", ""),
                "src_port": props.get("hasSourcePort"),
                "dst_port": props.get("hasDestPort"),
                "flow_id": str(props.get("reconstructedFrom", "")).split("/")[-1],
                "plaintext": str(props.get("hasPlaintext", ""))[:2000],
                "fields": {k: v for k, v in props.items()
                           if k not in ("uri", "event_type", "hasProtocol", "hasSourceIP",
                                        "hasDestIP", "hasSourcePort", "hasDestPort",
                                        "hasTimestamp", "hasPlaintext", "reconstructedFrom")},
            }))
        self.events = sorted(events, key=lambda e: e.get("timestamp", ""))
        self.summary = {
            "events": len(events),
            "by_protocol": dict(Counter(e["protocol"] for e in events)),
            "by_event_type": dict(Counter(e["event_type"] for e in events)),
        }

    def _load_flows_from_graph(self) -> None:
        """从 RDF 图加载 NetworkFlow 节点（JSON 无 flows 时的回退）。"""
        g = self._graph or load_graph(self.graph_path)
        self._graph = g
        flows = []
        for uri in g.subjects(RDF.type, FTO.NetworkFlow):
            props: dict[str, Any] = {}
            for p, o in g.predicate_objects(uri):
                key = str(p).split("#")[-1]
                if isinstance(o, Literal):
                    val = o.toPython()
                    if hasattr(val, "isoformat"):
                        val = val.isoformat()
                    props[key] = val
                else:
                    props[key] = str(o).split("#")[-1] if "#" in str(o) else str(o)
            stats = {
                "packet_count": props.get("hasPacketCount"),
                "byte_count": props.get("hasByteCount"),
                "payload_bytes": props.get("hasPayloadBytes"),
                "duration_seconds": props.get("hasFlowDuration"),
                "tcp_flags_seen": (props.get("hasTcpFlagsSeen") or "").split(",") if props.get("hasTcpFlagsSeen") else [],
                "tls_sni": props.get("hasTlsSni", ""),
                "has_syn": "SYN" in (props.get("hasTcpFlagsSeen") or ""),
                "has_rst": "RST" in (props.get("hasTcpFlagsSeen") or ""),
            }
            flows.append({
                "flow_id": str(uri).split("/")[-1],
                "src_ip": props.get("hasSourceIP", ""),
                "dst_ip": props.get("hasDestIP", ""),
                "src_port": props.get("hasSourcePort"),
                "dst_port": props.get("hasDestPort"),
                "protocol": props.get("hasProtocol", ""),
                "src_mac": "",
                "dst_mac": "",
                "stats": stats,
            })
        self.flows = flows

    def get_summary(self) -> dict:
        ips = set()
        for e in self.events:
            ips.add(e["src_ip"])
            ips.add(e["dst_ip"])
        return {
            "pcap": self.pcap_name,
            "graph": self.graph_path,
            **self.summary,
            "unique_ips": sorted(ips),
            "mail_count": len(self.get_mails()),
            "http_count": len(self.get_http_requests()),
            "dns_count": len(self.get_dns_queries()),
            "ftp_count": len(self.get_ftp_transfers()),
            "telnet_count": len(self.get_telnet_commands()),
            "ymsg_count": len(self.get_ymsg_messages()),
            "tls_flow_count": len(self.get_tls_connections()),
            "flow_count": len(self.flows),
        }

    def get_flows(
        self,
        *,
        ip: str | None = None,
        port: int | None = None,
        protocol: str | None = None,
        has_tls: bool | None = None,
    ) -> list[dict]:
        """查询网络流及传输层统计。"""
        results = []
        for f in self.flows:
            if ip and f.get("src_ip") != ip and f.get("dst_ip") != ip:
                continue
            if port and f.get("src_port") != port and f.get("dst_port") != port:
                continue
            if protocol and f.get("protocol", "").upper() != protocol.upper():
                continue
            stats = f.get("stats", {})
            if has_tls is True and not stats.get("tls_sni"):
                continue
            if has_tls is False and stats.get("tls_sni"):
                continue
            results.append(f)
        return results

    def get_tls_connections(self, *, ip: str | None = None, domain: str | None = None) -> list[dict]:
        """TLS 连接（含 SNI，不解密内容）。"""
        results = []
        for f in self.flows:
            sni = f.get("stats", {}).get("tls_sni", "")
            if not sni:
                continue
            if ip and f.get("src_ip") != ip and f.get("dst_ip") != ip:
                continue
            if domain and domain.lower() not in sni.lower():
                continue
            results.append({
                "flow_id": f.get("flow_id"),
                "src_ip": f.get("src_ip"),
                "dst_ip": f.get("dst_ip"),
                "src_port": f.get("src_port"),
                "dst_port": f.get("dst_port"),
                "tls_sni": sni,
                "packet_count": f.get("stats", {}).get("packet_count"),
                "byte_count": f.get("stats", {}).get("byte_count"),
                "duration_seconds": f.get("stats", {}).get("duration_seconds"),
            })
        return results

    def get_transport_summary(self) -> dict:
        """传输层以下汇总统计。"""
        if not self.flows:
            return {"flow_count": 0}
        total_bytes = sum((f.get("stats", {}).get("byte_count") or 0) for f in self.flows)
        tls_count = len(self.get_tls_connections())
        syn_flows = sum(1 for f in self.flows if f.get("stats", {}).get("has_syn"))
        rst_flows = sum(1 for f in self.flows if f.get("stats", {}).get("has_rst"))
        macs = set()
        for f in self.flows:
            if f.get("src_mac"):
                macs.add(f["src_mac"])
            if f.get("dst_mac"):
                macs.add(f["dst_mac"])
        return {
            "flow_count": len(self.flows),
            "total_bytes": total_bytes,
            "tls_connections": tls_count,
            "syn_flows": syn_flows,
            "rst_flows": rst_flows,
            "unique_macs": sorted(macs)[:20],
            "protocols": dict(Counter(f.get("protocol") for f in self.flows)),
        }

    def events_as_source(self, ip: str, protocol: str | None = None) -> list[dict]:
        out = [e for e in self.events if e["src_ip"] == ip]
        if protocol:
            out = [e for e in out if e["protocol"] == protocol]
        return out

    def events_involving(self, ip: str, protocol: str | None = None) -> list[dict]:
        """IP 作为源或目的的所有事件。"""
        out = [e for e in self.events if e["src_ip"] == ip or e["dst_ip"] == ip]
        if protocol:
            out = [e for e in out if e["protocol"] == protocol]
        return out

    def get_mails(self, *, src_ip: str | None = None, keyword: str | None = None) -> list[dict]:
        if self._graph is not None:
            mails = query_smtp_mails(self._graph, src_ip=src_ip)
        elif self.graph_path and Path(self.graph_path).exists():
            self._graph = load_graph(self.graph_path)
            mails = query_smtp_mails(self._graph, src_ip=src_ip)
        else:
            mails = []
            for e in self.events:
                if e.get("event_type") != "SMTPMailDataEvent":
                    continue
                if src_ip and e.get("src_ip") != src_ip:
                    continue
                f = e.get("fields") or {}
                mails.append({
                    "event_id": e.get("event_id", ""),
                    "flow_id": e.get("flow_id", ""),
                    "src_ip": e.get("src_ip"),
                    "dst_ip": e.get("dst_ip"),
                    "timestamp": e.get("timestamp"),
                    "mail_from": f.get("mailFrom", ""),
                    "mail_to": f.get("mailTo", ""),
                    "subject": f.get("mailSubject", ""),
                    "body": f.get("mailBody", ""),
                    "plaintext": e.get("plaintext", ""),
                })
            mails.sort(key=lambda x: x.get("timestamp", ""))
        if keyword:
            kw = keyword.lower()
            mails = [
                m for m in mails
                if kw in (m.get("subject") or "").lower()
                or kw in (m.get("body") or "").lower()
                or kw in (m.get("plaintext") or "").lower()
                or kw in (m.get("mail_from") or "").lower()
                or kw in (m.get("mail_to") or "").lower()
            ]
        return mails

    def search_text(self, keyword: str, limit: int = 20) -> list[dict]:
        kw = keyword.lower()
        hits = []
        for e in self.events:
            blob = _event_blob(e)
            if kw in blob:
                hits.append({
                    "event_id": e["event_id"],
                    "event_type": e["event_type"],
                    "protocol": e["protocol"],
                    "timestamp": e["timestamp"],
                    "src_ip": e["src_ip"],
                    "dst_ip": e["dst_ip"],
                    "snippet": e.get("plaintext", "")[:300],
                })
                if len(hits) >= limit:
                    break
        return hits

    def get_http_requests(
        self,
        *,
        src_ip: str | None = None,
        method: str | None = None,
        keyword: str | None = None,
    ) -> list[dict]:
        http_types = {"HTTPRequestEvent", "HTTPPostEvent", "HTTPResponseEvent"}
        results = []
        for e in self.events:
            if e["event_type"] not in http_types:
                continue
            if src_ip and e["src_ip"] != src_ip:
                continue
            f = e.get("fields", {})
            if method and f.get("httpMethod", "").upper() != method.upper():
                continue
            if keyword:
                kw = keyword.lower()
                blob = _event_blob(e)
                if kw not in blob:
                    continue
            results.append({
                "event_id": e["event_id"],
                "event_type": e["event_type"],
                "timestamp": e["timestamp"],
                "src_ip": e["src_ip"],
                "dst_ip": e["dst_ip"],
                "method": f.get("httpMethod", ""),
                "url": f.get("hasURL", ""),
                "host": f.get("hasHost", ""),
                "params": f.get("hasParam", ""),
                "post_data": f.get("hasPostData", f.get("hasBody", "")),
                "status_code": f.get("hasStatusCode", ""),
                "cookie": f.get("hasCookie", ""),
                "filename": f.get("hasFileName", ""),
            })
        return results

    def get_dns_queries(
        self,
        *,
        src_ip: str | None = None,
        domain: str | None = None,
        record_type: str | None = None,
    ) -> list[dict]:
        dns_types = {"DNSQueryEvent", "DNSAnswerEvent"}
        results = []
        for e in self.events:
            if e["event_type"] not in dns_types:
                continue
            if src_ip and e["src_ip"] != src_ip:
                continue
            f = e.get("fields", {})
            qdomain = f.get("dnsQueryDomain", "")
            if domain and domain.lower() not in qdomain.lower():
                continue
            qtype = f.get("dnsQueryType", "")
            if record_type and qtype.upper() != record_type.upper():
                continue
            results.append({
                "event_id": e["event_id"],
                "event_type": e["event_type"],
                "timestamp": e["timestamp"],
                "src_ip": e["src_ip"],
                "dst_ip": e["dst_ip"],
                "domain": qdomain,
                "record_type": qtype,
                "answer": f.get("dnsAnswer", ""),
            })
        return results

    def get_ftp_transfers(
        self,
        *,
        src_ip: str | None = None,
        keyword: str | None = None,
    ) -> list[dict]:
        """FTP 登录、上传、下载及关键命令。"""
        ftp_types = {
            "FTPLoginEvent", "FTPUploadEvent", "FTPDownloadEvent",
            "FTPLoginSuccessEvent", "FTPCommandEvent",
        }
        results = []
        for e in self.events:
            if e["event_type"] not in ftp_types:
                continue
            if src_ip and e["src_ip"] != src_ip:
                continue
            f = e.get("fields", {})
            if keyword:
                kw = keyword.lower()
                blob = _event_blob(e)
                if kw not in blob:
                    continue
            results.append({
                "event_id": e["event_id"],
                "event_type": e["event_type"],
                "timestamp": e["timestamp"],
                "src_ip": e["src_ip"],
                "dst_ip": e["dst_ip"],
                "command": f.get("ftpCommand", ""),
                "argument": f.get("ftpArgument", ""),
                "user": f.get("ftpUser", ""),
                "password": f.get("ftpPass", ""),
                "filename": f.get("ftpFileName", f.get("hasFileName", "")),
                "response": f.get("ftpResponse", ""),
            })
        return results

    def get_telnet_commands(
        self,
        *,
        src_ip: str | None = None,
        keyword: str | None = None,
        input_only: bool = False,
    ) -> list[dict]:
        results = []
        for e in self.events:
            if e["protocol"] != "Telnet":
                continue
            if input_only and e["event_type"] != "TelnetInputEvent":
                continue
            if src_ip and e["src_ip"] != src_ip:
                continue
            f = e.get("fields", {})
            text = f.get("telnetCommand", f.get("telnetEcho", f.get("telnetText", e.get("plaintext", ""))))
            if keyword and keyword.lower() not in text.lower():
                continue
            results.append({
                "event_id": e["event_id"],
                "event_type": e["event_type"],
                "timestamp": e["timestamp"],
                "src_ip": e["src_ip"],
                "dst_ip": e["dst_ip"],
                "direction": "input" if e["event_type"] == "TelnetInputEvent" else "output",
                "text": text,
            })
        return results

    def get_ymsg_messages(
        self,
        *,
        src_ip: str | None = None,
        username: str | None = None,
        keyword: str | None = None,
    ) -> list[dict]:
        """Yahoo Messenger (YMSG) 消息与登录事件。"""
        ymsg_types = {
            "YMSGPacketEvent", "YMSGLogonEvent", "YMSGLogoffEvent",
            "YMSGBuddyListEvent", "YMSGMessageEvent", "YMSGFileTransferEvent",
        }
        results = []
        for e in self.events:
            if e["protocol"] != "YMSG" and e["event_type"] not in ymsg_types:
                continue
            if src_ip and e["src_ip"] != src_ip:
                continue
            f = e.get("fields", {})
            user = f.get("ymsgUsername", "")
            if username and username.lower() not in user.lower():
                continue
            if keyword:
                kw = keyword.lower()
                blob = _event_blob(e)
                if kw not in blob:
                    continue
            results.append({
                "event_id": e["event_id"],
                "event_type": e["event_type"],
                "timestamp": e["timestamp"],
                "src_ip": e["src_ip"],
                "dst_ip": e["dst_ip"],
                "service": f.get("ymsgService", ""),
                "username": user,
                "message": f.get("ymsgMessage", ""),
                "recipient": f.get("ymsgRecipient", ""),
                "status_message": f.get("ymsgStatusMessage", ""),
                "fields": f.get("ymsgFields", {}),
            })
        return results

    def list_by_protocol(self, protocol: str, src_ip: str | None = None) -> list[dict]:
        """按协议列出所有事件摘要。"""
        out = [e for e in self.events if e["protocol"].upper() == protocol.upper()]
        if src_ip:
            out = [e for e in out if e["src_ip"] == src_ip or e["dst_ip"] == src_ip]
        return [
            {
                "event_id": e["event_id"],
                "event_type": e["event_type"],
                "timestamp": e["timestamp"],
                "src_ip": e["src_ip"],
                "dst_ip": e["dst_ip"],
                "snippet": e.get("plaintext", "")[:200],
            }
            for e in out
        ]

    def get_smtp_sessions(self, client_ip: str) -> list[dict]:
        """客户端 IP 的完整 SMTP 发信会话。"""
        flows = sorted(set(
            e["flow_id"] for e in self.events
            if e["protocol"] == "SMTP" and e["src_ip"] == client_ip
        ))
        sessions = []
        for fid in flows:
            flow_events = [e for e in self.events if e["flow_id"] == fid]
            mails = [e for e in flow_events if e["event_type"] == "SMTPMailDataEvent"]
            sessions.append({
                "flow_id": fid,
                "client_ip": client_ip,
                "server_ip": next((e["dst_ip"] for e in flow_events if e["src_ip"] == client_ip), ""),
                "timestamp": flow_events[0]["timestamp"] if flow_events else "",
                "commands": [
                    e for e in flow_events
                    if e["event_type"] not in ("SMTPResponseEvent", "SMTPMailDataEvent")
                ],
                "mails": [
                    {
                        "from": m["fields"].get("mailFrom", ""),
                        "to": m["fields"].get("mailTo", ""),
                        "subject": m["fields"].get("mailSubject", ""),
                        "body": m["fields"].get("mailBody") or self._extract_text_from_mail(m),
                    }
                    for m in mails
                ],
            })
        return sessions

    def get_sessions(
        self,
        protocol: str = "",
        client_ip: str = "",
        server_ip: str = "",
    ) -> list[dict]:
        """走 ttl 读 L3 会话节点（由 l4_rdf.materialize_sessions 物化）。

        当 ttl 上没有 fto:SmtpSession / fto:HttpSession / fto:FtpSession /
        fto:DnsQuerySession / fto:TlsHandshakeSession 节点时，回退到内存聚合。
        """
        if self._graph is None:
            return []
        g = self._graph

        from .l4_rdf import FTO as _FTO  # 局部导入避免循环
        from rdflib import RDF

        sess_classes = [
            _FTO.SmtpSession, _FTO.HttpSession, _FTO.FtpSession,
            _FTO.DnsQuerySession, _FTO.TlsHandshakeSession,
        ]

        out: list[dict] = []
        for sess_class in sess_classes:
            for sess_uri in g.subjects(RDF.type, sess_class):
                start_evts = [str(u) for u in g.objects(sess_uri, _FTO.sessionStartEvent)]
                end_evts = [str(u) for u in g.objects(sess_uri, _FTO.sessionEndEvent)]
                evts = [str(u) for u in g.objects(sess_uri, _FTO.hasProtocolEvent)]
                if not evts:
                    # 兼容旧图若曾误用 containsEvent
                    contains = getattr(_FTO, "containsEvent", None)
                    if contains is not None:
                        evts = [str(u) for u in g.objects(sess_uri, contains)]
                # 反查所属流
                flow_uris = [str(u) for u in g.subjects(_FTO.hasSession, sess_uri)]
                flow_id = flow_uris[0].rsplit("/", 1)[-1] if flow_uris else ""
                # 协议标签从类名后缀拿
                sess_label = sess_class.split("#")[-1]
                out.append({
                    "session_uri": str(sess_uri),
                    "session_class": sess_label,
                    "protocol": sess_label.replace("Session", "").replace("Handshake", ""),
                    "flow_id": flow_id,
                    "start_event_uris": start_evts,
                    "end_event_uris": end_evts,
                    "event_uris": evts,
                    "event_count": len(evts),
                })
        # 简单过滤
        if protocol:
            want = protocol.upper()
            out = [s for s in out if s["protocol"].upper() == want]
        if client_ip or server_ip:
            # 用 start 事件反查 src/dst
            keep = []
            for s in out:
                eid = s["start_event_uris"][0].rsplit("/", 1)[-1] if s["start_event_uris"] else ""
                hit = next((e for e in self.events if e["event_id"] == eid), None)
                if hit:
                    if client_ip and hit.get("src_ip") != client_ip:
                        continue
                    if server_ip and hit.get("dst_ip") != server_ip:
                        continue
                keep.append(s)
            out = keep
        return out

    @staticmethod
    def _extract_text_from_mail(event: dict) -> str:
        text = event.get("plaintext", "")
        raw_body = event.get("fields", {}).get("mailBody") or event.get("body") or ""

        m = re.search(
            r"Content-Type: text/plain[^\r\n]*\r?\n(?:[^\r\n]*\r?\n)*?\r?\n(.+?)(?:\r?\n------|\Z)",
            text or raw_body, re.DOTALL | re.IGNORECASE,
        )
        if m:
            body = m.group(1).strip()
            body = re.sub(r"=\r?\n", "", body)
            body = body.replace("=20", " ").replace("=3D", "=").replace("=\n", "")
            return body[:2000]

        if raw_body and "Content-Type:" not in raw_body[:300]:
            return str(raw_body)[:2000]
        return (text or raw_body)[:500]

    def extract_ips_from_question(self, question: str) -> list[str]:
        return IP_RE.findall(question)

    def extract_emails_from_question(self, question: str) -> list[str]:
        return EMAIL_RE.findall(question)
