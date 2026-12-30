"""HTTP 明文应用层事件提取（请求↔响应配对 + 可导出对象元数据）。"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlparse

if TYPE_CHECKING:
    from ..models import ApplicationLayerEvent, NetworkFlow, NetworkPacket

HTTP_METHODS = {"GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH", "CONNECT", "TRACE"}
HTTP_PORTS = {80, 8080, 8000, 8888}

# 内容层关注的可导出文件类型（扩展名 / Content-Type）
KIND_BY_EXT = {
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".js": "js",
    ".mjs": "js",
    ".png": "png",
    ".ico": "ico",
    ".jpg": "jpg",
    ".jpeg": "jpg",
    ".gif": "gif",
    ".svg": "svg",
    ".webp": "webp",
    ".json": "json",
    ".txt": "txt",
    ".woff": "font",
    ".woff2": "font",
    ".ttf": "font",
}
KIND_BY_CONTENT_TYPE = {
    "text/html": "html",
    "application/xhtml+xml": "html",
    "text/css": "css",
    "application/javascript": "js",
    "text/javascript": "js",
    "application/x-javascript": "js",
    "image/png": "png",
    "image/x-icon": "ico",
    "image/vnd.microsoft.icon": "ico",
    "image/jpeg": "jpg",
    "image/gif": "gif",
    "image/svg+xml": "svg",
    "image/webp": "webp",
    "application/json": "json",
    "text/plain": "txt",
}
TEXT_KINDS = {"html", "css", "js", "json", "txt", "svg"}

_FOCUS_KEYS = (
    "limited",
    "restrict",
    "withdraw",
    "more information",
    "security review",
    "without your permission",
    "sensitive account features",
)


def _html_focus_excerpt(html: str, *, max_len: int = 1600) -> str:
    """从完整 HTML 抽取与账户受限等相关的可见文案窗口。"""
    if not html:
        return ""
    cleaned = re.sub(r"(?is)<script[^>]*>.*?</script>", " ", html)
    cleaned = re.sub(r"(?is)<style[^>]*>.*?</style>", " ", cleaned)
    cleaned = re.sub(r"(?i)<br\s*/?>", "\n", cleaned)
    cleaned = re.sub(r"(?i)</p>", "\n", cleaned)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n\s*\n+", "\n", cleaned)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    hits: list[str] = []
    for ln in lines:
        low = ln.lower()
        if any(k in low for k in _FOCUS_KEYS) and len(ln) >= 16:
            hits.append(ln)
    if hits:
        out: list[str] = []
        seen: set[str] = set()
        for h in hits:
            key = h.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(h)
            if len(out) >= 5:
                break
        return " ".join(out)[:max_len]
    low = cleaned.lower()
    for k in _FOCUS_KEYS:
        i = low.find(k)
        if i >= 0:
            return cleaned[max(0, i - 60) : i + 280].strip()[:max_len]
    return ""


def _header_map(header_block: bytes) -> dict[str, str]:
    headers: dict[str, str] = {}
    for line in header_block.split(b"\r\n")[1:]:
        if not line or b":" not in line:
            continue
        k, v = line.split(b":", 1)
        headers[k.decode("latin-1", errors="replace").strip().lower()] = (
            v.decode("latin-1", errors="replace").strip()
        )
    return headers


def _decode_chunked(body: bytes) -> bytes:
    if not body:
        return body
    # chunked: <hex>\r\n<data>\r\n ... 0\r\n\r\n
    if not re.match(rb"^[0-9a-fA-F]+\r\n", body):
        return body
    parts: list[bytes] = []
    rest = body
    while rest:
        m = re.match(rb"^([0-9a-fA-F]+)\r\n", rest)
        if not m:
            break
        size = int(m.group(1), 16)
        rest = rest[m.end() :]
        if size == 0:
            break
        parts.append(rest[:size])
        rest = rest[size:]
        if rest.startswith(b"\r\n"):
            rest = rest[2:]
    return b"".join(parts) if parts else body


def _is_http_message_start(buf: bytes, pos: int) -> bool:
    if pos >= len(buf):
        return False
    # 请求
    for m in HTTP_METHODS:
        token = m.encode() + b" "
        if buf.startswith(token, pos):
            return True
    # 响应
    if buf.startswith(b"HTTP/", pos):
        return True
    return False


def _chunked_body_end(buf: bytes, start: int) -> int:
    """返回 chunked body 结束后的下标（含最后 0\\r\\n\\r\\n）。"""
    i = start
    while i < len(buf):
        line_end = buf.find(b"\r\n", i)
        if line_end < 0:
            return len(buf)
        size_line = buf[i:line_end].split(b";", 1)[0].strip()
        try:
            size = int(size_line, 16)
        except ValueError:
            return len(buf)
        i = line_end + 2
        if size == 0:
            # trailer 直到空行
            while True:
                next_end = buf.find(b"\r\n", i)
                if next_end < 0:
                    return len(buf)
                if next_end == i:
                    return next_end + 2
                i = next_end + 2
        i += size
        if buf.startswith(b"\r\n", i):
            i += 2
    return len(buf)


def _split_http_messages(payload: bytes) -> list[bytes]:
    """按 Content-Length / chunked 顺序切分，避免二进制 body 内假起始行。"""
    if not payload:
        return []
    out: list[bytes] = []
    i = 0
    n = len(payload)
    while i < n:
        while i < n and payload[i] in (0x0D, 0x0A, 0x20, 0x09):
            i += 1
        if i >= n or not _is_http_message_start(payload, i):
            # 找不到合法起始则放弃剩余（避免误切）
            break
        sep = payload.find(b"\r\n\r\n", i)
        if sep < 0:
            out.append(payload[i:])
            break
        header_block = payload[i:sep]
        headers = _header_map(header_block)
        body_start = sep + 4
        te = headers.get("transfer-encoding", "").lower()
        cl = headers.get("content-length")
        if "chunked" in te:
            body_end = _chunked_body_end(payload, body_start)
        elif cl and cl.isdigit():
            body_end = min(n, body_start + int(cl))
        else:
            # 无长度：body 为空且下一报文紧挨着，或扫到下一报文起始
            if _is_http_message_start(payload, body_start):
                body_end = body_start
            else:
                j = body_start
                body_end = n
                while j < n:
                    nl = payload.find(b"\r\n", j)
                    if nl < 0:
                        break
                    nxt = nl + 2
                    if _is_http_message_start(payload, nxt):
                        body_end = nxt
                        break
                    j = nxt
        out.append(payload[i:body_end])
        i = body_end
    return out


def _parse_message(msg: bytes) -> dict[str, Any] | None:
    sep = msg.find(b"\r\n\r\n")
    if sep < 0:
        header_block, body = msg, b""
    else:
        header_block, body = msg[:sep], msg[sep + 4 :]
    lines = header_block.split(b"\r\n")
    if not lines:
        return None
    first = lines[0].decode("latin-1", errors="replace")
    headers = _header_map(header_block)
    te = headers.get("transfer-encoding", "").lower()
    if "chunked" in te:
        body = _decode_chunked(body)
    cl = headers.get("content-length")
    if cl and cl.isdigit():
        n = int(cl)
        if n >= 0 and len(body) > n:
            body = body[:n]

    parts = first.split(" ")
    method0 = parts[0]
    if method0 in HTTP_METHODS:
        url = parts[1] if len(parts) > 1 else ""
        return {
            "kind": "request",
            "method": method0,
            "url": url,
            "headers": headers,
            "body": body,
            "raw_text": msg.decode("utf-8", errors="replace"),
        }
    if first.startswith("HTTP/"):
        status_code = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        status_text = " ".join(parts[2:]) if len(parts) > 2 else ""
        return {
            "kind": "response",
            "status_code": status_code,
            "status_text": status_text,
            "headers": headers,
            "body": body,
            "raw_text": msg.decode("utf-8", errors="replace"),
        }
    return None


def _pair_requests_responses(
    reqs: list[dict[str, Any]], resps: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """按顺序配对；多余请求挂空响应。"""
    pairs: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    ri = 0
    used_resp: set[int] = set()
    for i, resp in enumerate(resps):
        if ri >= len(reqs):
            break
        req = reqs[ri]
        pairs.append((req, resp))
        used_resp.add(i)
        if ri + 1 >= len(reqs):
            continue
        n_rem_req = len(reqs) - ri - 1
        n_rem_resp = len(resps) - i - 1
        # 重定向可能连发多响应对应同一逻辑导航；仍按 1:1 推进，除非响应明显多于请求
        if resp.get("status_code") in (301, 302, 303, 307, 308) and n_rem_resp > n_rem_req:
            continue
        ri += 1
    while ri < len(reqs):
        pairs.append((reqs[ri], None))
        ri += 1
    return pairs


def _guess_kind(url: str, content_type: str, filename: str) -> str:
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct in KIND_BY_CONTENT_TYPE:
        return KIND_BY_CONTENT_TYPE[ct]
    for name in (filename, url):
        path = urlparse(name).path if "://" in name or name.startswith("/") else name
        path = unquote(path.split("?")[0]).lower()
        for ext, kind in KIND_BY_EXT.items():
            if path.endswith(ext):
                return kind
    return ""


def _guess_filename(url: str, content_disposition: str, kind: str) -> str:
    cd = content_disposition or ""
    m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', cd, re.I)
    if m:
        return unquote(m.group(1).strip())
    path = unquote(urlparse(url).path if url else "")
    base = path.rsplit("/", 1)[-1] if path else ""
    if base and "." in base:
        return base
    if kind == "html":
        return (base or "index") + ("" if base.endswith((".html", ".htm")) else ".html")
    if kind and base:
        return base
    if kind:
        return f"object.{kind}"
    return base or "object.bin"


def _client_server(flow: NetworkFlow) -> tuple[str, int, str, int]:
    if flow.dst_port in HTTP_PORTS:
        return flow.src_ip, flow.src_port, flow.dst_ip, flow.dst_port
    if flow.src_port in HTTP_PORTS:
        return flow.dst_ip, flow.dst_port, flow.src_ip, flow.src_port
    # 兜底：看谁先发请求
    c2s_try = b"".join(
        p.payload for p in flow.packets if p.src_ip == flow.src_ip and p.src_port == flow.src_port
    )
    if c2s_try.lstrip().startswith(tuple(m.encode() + b" " for m in HTTP_METHODS)):
        return flow.src_ip, flow.src_port, flow.dst_ip, flow.dst_port
    return flow.dst_ip, flow.dst_port, flow.src_ip, flow.src_port


def _direction_payloads(flow: NetworkFlow) -> tuple[bytes, bytes, str, int, str, int]:
    client_ip, client_port, server_ip, server_port = _client_server(flow)
    c2s = b"".join(
        p.payload
        for p in flow.packets
        if p.payload and p.src_ip == client_ip and p.src_port == client_port
    )
    s2c = b"".join(
        p.payload
        for p in flow.packets
        if p.payload and p.src_ip == server_ip and p.src_port == server_port
    )
    return c2s, s2c, client_ip, client_port, server_ip, server_port


def _event_id(flow_id: str, tag: str, seq: int, raw: bytes) -> str:
    digest = hashlib.sha1(raw[:2048] + str(seq).encode()).hexdigest()[:10]
    return f"evt_{flow_id}_http_{tag}_{seq}_{digest}"


def extract_http_events(flow: NetworkFlow) -> list[ApplicationLayerEvent]:
    from ..models import ApplicationLayerEvent

    c2s, s2c, client_ip, client_port, server_ip, server_port = _direction_payloads(flow)
    if not c2s and not s2c:
        # 兼容旧路径：整段 payload
        blob = flow.reassembled_payload or b""
        if not blob:
            return []
        text = blob[:64].decode("latin-1", errors="replace")
        if not (
            text.startswith("GET ")
            or text.startswith("POST ")
            or text.startswith("HTTP/")
            or flow.dst_port in HTTP_PORTS
            or flow.src_port in HTTP_PORTS
        ):
            return []
        c2s, s2c = blob, b""

    if (
        flow.dst_port not in HTTP_PORTS
        and flow.src_port not in HTTP_PORTS
        and not c2s.lstrip()[:8].upper().startswith(
            (b"GET ", b"POST ", b"PUT ", b"HEAD ", b"OPTI", b"DELE", b"PATC")
        )
        and not s2c.lstrip().startswith(b"HTTP/")
    ):
        return []

    ts = flow.packets[0].timestamp if flow.packets else None
    if ts is None:
        return []

    req_msgs = [
        m for raw in _split_http_messages(c2s) if (m := _parse_message(raw)) and m["kind"] == "request"
    ]
    # 有些抓包把双向拼在一起时，请求也可能出现在 s2c；再扫一遍 c2s 失败的兜底
    if not req_msgs and c2s:
        req_msgs = [
            m
            for raw in _split_http_messages(c2s + s2c)
            if (m := _parse_message(raw)) and m["kind"] == "request"
        ]
    resp_msgs = [
        m
        for raw in _split_http_messages(s2c)
        if (m := _parse_message(raw)) and m["kind"] == "response"
    ]
    if not resp_msgs and s2c:
        resp_msgs = [
            m
            for raw in _split_http_messages(c2s + s2c)
            if (m := _parse_message(raw)) and m["kind"] == "response"
        ]

    pairs = _pair_requests_responses(req_msgs, resp_msgs)
    events: list[ApplicationLayerEvent] = []
    seq = 0

    for req, resp in pairs:
        seq += 1
        req_raw = req["raw_text"].encode("utf-8", errors="replace")
        req_id = _event_id(flow.flow_id, "req", seq, req_raw)
        headers = req["headers"]
        url = str(req.get("url") or "")
        host = headers.get("host", "")
        method = str(req.get("method") or "GET")
        req_fields: dict[str, Any] = {
            "httpMethod": method,
            "hasURL": url,
            "hasHost": host,
            "hasUserAgent": headers.get("user-agent", ""),
        }
        if "cookie" in headers:
            req_fields["hasCookie"] = headers["cookie"]
        if "?" in url:
            req_fields["hasParam"] = url.split("?", 1)[1]
        body = req.get("body") or b""
        if body:
            try:
                req_fields["hasBody"] = body.decode("utf-8", errors="replace")[:16384]
            except Exception:
                req_fields["hasBody"] = ""
        if method == "POST":
            req_fields["hasPostData"] = req_fields.get("hasBody", "")
            cd = headers.get("content-disposition", "")
            if "filename=" in cd:
                m = re.search(r'filename="?([^";\r\n]+)"?', cd)
                if m:
                    req_fields["hasFileName"] = m.group(1)

        resp_id = ""
        if resp is not None:
            seq += 1
            resp_raw = resp["raw_text"].encode("utf-8", errors="replace")
            resp_id = _event_id(flow.flow_id, "resp", seq, resp_raw)
            req_fields["hasHttpResponse"] = resp_id

        events.append(
            ApplicationLayerEvent(
                event_id=req_id,
                event_type="HTTPPostEvent" if method == "POST" else "HTTPRequestEvent",
                protocol="HTTP",
                timestamp=ts,
                src_ip=client_ip,
                dst_ip=server_ip,
                src_port=client_port,
                dst_port=server_port,
                flow_id=flow.flow_id,
                plaintext=str(req.get("raw_text") or "")[:8000],
                fields=req_fields,
            )
        )

        if resp is None:
            continue

        rh = resp["headers"]
        rbody: bytes = resp.get("body") or b""
        content_type = rh.get("content-type", "")
        cd = rh.get("content-disposition", "")
        status_code = int(resp.get("status_code") or 0)
        # 扩展名优先于错误页 Content-Type（如 favicon.ico → 404 text/html）
        kind = _guess_kind(url, "", cd) or _guess_kind(url, content_type, cd)
        filename = _guess_filename(url, cd, kind)
        if not kind:
            kind = _guess_kind(filename, content_type, filename)

        resp_fields: dict[str, Any] = {
            "hasStatusCode": status_code,
            "hasStatusText": str(resp.get("status_text") or ""),
            "hasContentType": content_type,
            "hasContentLength": rh.get("content-length", str(len(rbody))),
            "respondsTo": req_id,
            "hasURL": url,
            "hasHost": host,
        }
        if filename:
            resp_fields["hasFileName"] = filename
        if rbody:
            resp_fields["hasBodyMd5"] = hashlib.md5(rbody).hexdigest()
            resp_fields["sizeBytes"] = len(rbody)
            if kind in TEXT_KINDS or (not kind and content_type.lower().startswith("text/")):
                try:
                    # HTML 等文本正文需足够长，否则尾部「账户受限」文案会丢失
                    text_cap = 131072 if kind == "html" else 32768
                    body_text = rbody.decode("utf-8", errors="replace")[:text_cap]
                    resp_fields["hasBody"] = body_text
                    if kind == "html":
                        focus = _html_focus_excerpt(body_text)
                        if focus:
                            resp_fields["hasFocusExcerpt"] = focus
                except Exception:
                    pass
        # 仅成功响应且有正文的对象进入内容层（跳过 3xx/4xx 空壳或错误页冒充）
        ok = 200 <= status_code < 300 and bool(rbody) and bool(kind)
        if ok:
            resp_fields["artifactKind"] = kind
            resp_fields["extractable"] = True
        elif kind:
            # 仍记录猜测类型，但不标 extractable
            resp_fields["artifactKind"] = kind

        events.append(
            ApplicationLayerEvent(
                event_id=resp_id,
                event_type="HTTPResponseEvent",
                protocol="HTTP",
                timestamp=ts,
                src_ip=server_ip,
                dst_ip=client_ip,
                src_port=server_port,
                dst_port=client_port,
                flow_id=flow.flow_id,
                plaintext=str(resp.get("raw_text") or "")[:16384],
                fields=resp_fields,
            )
        )

    return events


def extract_http_from_packet(pkt: NetworkPacket) -> list[ApplicationLayerEvent]:
    """单包 HTTP（短连接或独立报文）。"""
    from ..models import NetworkFlow

    payload = pkt.payload
    if not payload:
        return []
    head = payload[:16].decode("latin-1", errors="replace")
    if not (
        head.startswith("GET ")
        or head.startswith("POST ")
        or head.startswith("HTTP/")
        or head.startswith("HEAD ")
        or head.startswith("PUT ")
    ):
        return []
    flow = NetworkFlow(
        flow_id=pkt.flow_id,
        src_ip=pkt.src_ip,
        dst_ip=pkt.dst_ip,
        src_port=pkt.src_port,
        dst_port=pkt.dst_port,
        protocol=pkt.protocol,
        packets=[pkt],
        reassembled_payload=pkt.payload,
    )
    return extract_http_events(flow)
