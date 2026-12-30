"""从已构建的 RDF 本体图中查询应用层事件。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rdflib import Graph, Literal, Namespace
from rdflib.namespace import RDF

FTO = Namespace("http://forensic.traffic/ontology#")


def load_graph(ttl_path: str) -> Graph:
    g = Graph()
    g.bind("fto", FTO)
    g.parse(ttl_path, format="turtle")
    return g


def _event_props(g: Graph, event_uri) -> dict:
    props: dict = {"uri": str(event_uri)}
    for p, o in g.predicate_objects(event_uri):
        key = str(p).split("#")[-1]
        if key == "type":
            props["event_type"] = str(o).split("#")[-1]
        elif isinstance(o, Literal):
            val = o.toPython()
            if hasattr(val, "isoformat"):
                val = val.isoformat()
            props[key] = val
        else:
            props[key] = str(o).split("#")[-1] if "#" in str(o) else str(o)
    return props


def query_by_ip(g: Graph, ip: str, *, protocol: str | None = None) -> list[dict]:
    """查询指定 IP 作为源地址的所有应用层事件。"""
    return query_ip_involved(g, ip, role="src", protocol=protocol)


def query_ip_involved(
    g: Graph, ip: str, *, role: str = "any", protocol: str | None = None
) -> list[dict]:
    """查询 IP 相关事件。role: src / dst / any"""
    results: list[dict] = []
    seen: set[str] = set()
    for event_uri in set(g.subjects(FTO.hasSourceIP, ip)) | set(g.subjects(FTO.hasDestIP, ip)):
        props = _event_props(g, event_uri)
        if protocol and props.get("hasProtocol") != protocol:
            continue
        if role == "src" and props.get("hasSourceIP") != ip:
            continue
        if role == "dst" and props.get("hasDestIP") != ip:
            continue
        uid = props["uri"]
        if uid not in seen:
            seen.add(uid)
            results.append(props)
    results.sort(key=lambda x: x.get("hasTimestamp", ""))
    return results


def query_smtp_mails(g: Graph, src_ip: str | None = None) -> list[dict]:
    """查询 SMTP 邮件事件，返回完整邮件内容（发件人/收件人/主题/正文）。"""
    mails: list[dict] = []
    for event_uri in g.subjects(RDF.type, FTO.SMTPMailDataEvent):
        props = _event_props(g, event_uri)
        if src_ip and props.get("hasSourceIP") != src_ip:
            continue
        mails.append({
            "event_id": props["uri"].split("/")[-1],
            "src_ip": props.get("hasSourceIP"),
            "dst_ip": props.get("hasDestIP"),
            "timestamp": props.get("hasTimestamp"),
            "mail_from": props.get("mailFrom", ""),
            "mail_to": props.get("mailTo", ""),
            "subject": props.get("mailSubject", ""),
            "body": props.get("mailBody", ""),
            "plaintext": props.get("hasPlaintext", ""),
        })
    mails.sort(key=lambda x: x.get("timestamp", ""))
    return mails


def query_smtp_session(g: Graph, src_ip: str) -> dict:
    """查询某 IP 的完整 SMTP 发信过程（HELO → MAIL FROM → RCPT TO → 邮件正文）。"""
    smtp_events = query_by_ip(g, src_ip, protocol="SMTP")
    mail_data = query_smtp_mails(g, src_ip=src_ip)
    return {
        "src_ip": src_ip,
        "smtp_commands": [e for e in smtp_events if e.get("event_type") != "SMTPMailDataEvent"],
        "mails": mail_data,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="从本体图查询应用层事件")
    parser.add_argument("graph", help="RDF 本体图路径 (.ttl)")
    parser.add_argument("--json", help="JSON 事件文件路径")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ip = sub.add_parser("by-ip", help="按 IP 查询事件（源或目的）")
    p_ip.add_argument("ip", help="IP 地址")
    p_ip.add_argument("--protocol", help="过滤协议 (HTTP/DNS/FTP/Telnet/SMTP)")

    p_mail = sub.add_parser("smtp-mails", help="查询 SMTP 邮件及正文")
    p_mail.add_argument("--src-ip", help="过滤发件方 IP")

    p_session = sub.add_parser("smtp-session", help="查询某 IP 完整发信过程")
    p_session.add_argument("ip", help="发件方 IP")

    p_http = sub.add_parser("http", help="查询 HTTP 请求/响应")
    p_http.add_argument("--src-ip", help="客户端 IP")
    p_http.add_argument("--method", help="GET/POST")
    p_http.add_argument("--keyword", help="URL 关键词")

    p_dns = sub.add_parser("dns", help="查询 DNS 记录")
    p_dns.add_argument("--src-ip", help="查询方 IP")
    p_dns.add_argument("--domain", help="域名关键词")

    p_ftp = sub.add_parser("ftp", help="查询 FTP 活动")
    p_ftp.add_argument("--src-ip", help="客户端 IP")

    p_telnet = sub.add_parser("telnet", help="查询 Telnet 命令")
    p_telnet.add_argument("--src-ip", help="客户端 IP")
    p_telnet.add_argument("--keyword", help="命令关键词")

    p_ymsg = sub.add_parser("ymsg", help="查询 Yahoo Messenger (YMSG)")
    p_ymsg.add_argument("--src-ip", help="客户端 IP")
    p_ymsg.add_argument("--username", help="Yahoo 用户名")
    p_ymsg.add_argument("--keyword", help="消息/好友关键词")

    p_flows = sub.add_parser("flows", help="查询网络流及传输层统计")
    p_flows.add_argument("--ip", help="过滤 IP（源或目的）")
    p_flows.add_argument("--port", type=int, help="过滤端口")
    p_flows.add_argument("--protocol", help="TCP/UDP")
    p_flows.add_argument("--tls", action="store_true", help="仅含 TLS SNI 的流")

    p_tls = sub.add_parser("tls", help="查询 TLS/HTTPS 连接及 SNI")
    p_tls.add_argument("--ip", help="过滤 IP")
    p_tls.add_argument("--domain", help="SNI 域名关键词")

    p_transport = sub.add_parser("transport", help="传输层汇总（流数、字节、MAC、TLS）")

    args = parser.parse_args()

    from .knowledge import TrafficKnowledgeBase
    kb = TrafficKnowledgeBase.from_ttl(args.graph, args.json)

    if args.cmd == "by-ip":
        results = kb.events_involving(args.ip, args.protocol)
        print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
        print(f"\n共 {len(results)} 条事件", flush=True)

    elif args.cmd == "smtp-mails":
        results = kb.get_mails(src_ip=args.src_ip)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"\n共 {len(results)} 封邮件", flush=True)

    elif args.cmd == "smtp-session":
        result = kb.get_smtp_sessions(args.ip)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))

    elif args.cmd == "http":
        results = kb.get_http_requests(src_ip=args.src_ip, method=args.method, keyword=args.keyword)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"\n共 {len(results)} 条 HTTP 事件", flush=True)

    elif args.cmd == "dns":
        results = kb.get_dns_queries(src_ip=args.src_ip, domain=args.domain)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"\n共 {len(results)} 条 DNS 事件", flush=True)

    elif args.cmd == "ftp":
        results = kb.get_ftp_transfers(src_ip=args.src_ip)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"\n共 {len(results)} 条 FTP 事件", flush=True)

    elif args.cmd == "telnet":
        results = kb.get_telnet_commands(src_ip=args.src_ip, keyword=args.keyword, input_only=True)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"\n共 {len(results)} 条 Telnet 记录", flush=True)

    elif args.cmd == "ymsg":
        results = kb.get_ymsg_messages(src_ip=args.src_ip, username=args.username, keyword=args.keyword)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"\n共 {len(results)} 条 YMSG 事件", flush=True)

    elif args.cmd == "flows":
        results = kb.get_flows(
            ip=args.ip, port=args.port, protocol=args.protocol, has_tls=True if args.tls else None
        )
        print(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"\n共 {len(results)} 条网络流", flush=True)

    elif args.cmd == "tls":
        results = kb.get_tls_connections(ip=args.ip, domain=args.domain)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        print(f"\n共 {len(results)} 条 TLS 连接", flush=True)

    elif args.cmd == "transport":
        result = kb.get_transport_summary()
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
