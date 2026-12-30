"""规则意图识别：无 LLM 时的离线问答。"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Intent:
    tool: str
    arguments: dict
    confidence: float = 1.0


def match_intent(question: str, ips: list[str], emails: list[str]) -> Intent | None:
    q = question.lower().strip()
    client_ip = _pick_client_ip(ips)

    # 概况
    if any(k in q for k in ("概况", "摘要", "总结", "overview", "summary")):
        return Intent("get_traffic_summary", {})

    if any(k in q for k in ("包", "流", "事件", "协议", "packet", "flow", "event")) and any(
        k in q for k in ("多少", "几", "几个", "how many")
    ):
        return Intent("get_traffic_summary", {})

    if re.search(r"(多少|几)(封|个).{0,4}邮件", q) or "mail count" in q:
        return Intent("get_traffic_summary", {})

    # 传输层 / TLS
    if any(k in q for k in ("tls", "ssl", "https", "sni", "加密连接", "443")):
        args: dict = {}
        if ips:
            args["ip"] = ips[0]
        domain = re.search(r"([a-z0-9][-a-z0-9.]+\.[a-z]{2,})", q)
        if domain:
            args["domain"] = domain.group(1)
        return Intent("list_tls_connections", args)

    if any(k in q for k in ("流", "flow", "传输层", "tcp标志", "syn", "包数", "字节")):
        args = {}
        if ips:
            args["ip"] = ips[0]
        port_m = re.search(r"端口\s*(\d+)|port\s*(\d+)", q)
        if port_m:
            args["port"] = int(port_m.group(1) or port_m.group(2))
        if "tls" in q or "加密" in q:
            args["has_tls"] = True
        return Intent("list_flows", args)

    if any(k in q for k in ("mac", "mac地址", "链路层")):
        return Intent("get_transport_summary", {})

    # YMSG (Yahoo Messenger)
    if any(k in q for k in ("ymsg", "yahoo", "yahoo messenger", "雅虎", "即时消息", "聊天")):
        args: dict = {}
        if client_ip:
            args["src_ip"] = client_ip
        user = re.search(r"amy789smith|([\w.-]+@yahoo\.com)", q)
        if user:
            args["username"] = user.group(0)
        for kw in ("lilytuckrige", "buddies", "buddy"):
            if kw in q:
                args["keyword"] = kw
                break
        return Intent("list_ymsg_messages", args)

    # HTTP
    if any(k in q for k in ("http", "url", "网页", "网站", "访问", "请求", "post", "get")):
        args: dict = {}
        if client_ip:
            args["src_ip"] = client_ip
        if "post" in q:
            args["method"] = "POST"
        elif "get" in q and "wget" not in q:
            args["method"] = "GET"
        quoted = re.search(r"[「\"']([^「\"']+)[」\"']", question)
        if quoted:
            args["keyword"] = quoted.group(1)
        return Intent("list_http_requests", args)

    # DNS
    if any(k in q for k in ("dns", "域名", "domain", "解析", "查询域名")):
        args = {}
        if client_ip:
            args["src_ip"] = client_ip
        domain = re.search(r"([a-z0-9][-a-z0-9.]+\.[a-z]{2,})", q)
        if domain:
            args["domain"] = domain.group(1)
        return Intent("list_dns_queries", args)

    # FTP
    if any(k in q for k in ("ftp", "上传", "下载", "upload", "download")) or (
        "登录" in q and any(k in q for k in ("ftp", "账号", "密码", "用户"))
    ):
        args = {}
        if client_ip:
            args["src_ip"] = client_ip
        return Intent("list_ftp_transfers", args)

    # Telnet
    if any(k in q for k in ("telnet", "终端", "命令", "command", "shell")):
        args: dict = {"input_only": True}
        if client_ip:
            args["src_ip"] = client_ip
        quoted = re.search(r"[「\"']([^「\"']+)[」\"']", question)
        if quoted:
            args["keyword"] = quoted.group(1)
        return Intent("list_telnet_commands", args)

    # 邮件
    if any(k in q for k in ("邮件", "email", "mail", "smtp")) and any(
        k in q for k in ("内容", "正文", "主题", "发件", "收件", "谁发", "发给", "列出", "有哪些", "什么")
    ):
        args = {}
        if client_ip:
            args["src_ip"] = client_ip
        if emails:
            args["keyword"] = emails[0]
        for kw in ("rendezvous", "lunch", "passport", "ann", "sneaky"):
            if kw in q:
                args["keyword"] = kw
                break
        return Intent("list_emails", args)

    if any(k in q for k in ("邮件", "email")) and not ips:
        return Intent("list_emails", {})

    # SMTP 会话
    if any(k in q for k in ("发信", "smtp会话", "发送过程")) and ips:
        return Intent("get_smtp_session", {"client_ip": client_ip or ips[0]})

    # IP 相关（带协议过滤）
    if ips:
        protocol = None
        for p in ("SMTP", "HTTP", "DNS", "FTP", "Telnet"):
            if p.lower() in q:
                protocol = p
                break
        return Intent("get_events_by_ip", {"ip": ips[0], "protocol": protocol})

    # 全文搜索
    for kw in ("rendezvous", "lunch", "passport", "sneakyg33k", "sec558", "annlaptop", "mistersecret"):
        if kw in q:
            return Intent("search_events", {"keyword": kw})

    quoted = re.search(r"[「\"']([^「\"']+)[」\"']", question)
    if quoted:
        return Intent("search_events", {"keyword": quoted.group(1)})

    return None


def _pick_client_ip(ips: list[str]) -> str | None:
    private = [ip for ip in ips if ip.startswith(("192.168.", "10.", "172."))]
    return private[0] if private else (ips[0] if ips else None)
