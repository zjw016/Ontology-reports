"""SMTP 明文应用层事件提取（协议层：命令/响应原文字段，不做内容层派生）。"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models import ApplicationLayerEvent, NetworkFlow

SMTP_COMMANDS = {
    "HELO", "EHLO", "MAIL", "RCPT", "DATA", "RSET", "VRFY",
    "EXPN", "HELP", "NOOP", "QUIT", "AUTH", "STARTTLS",
}


def _split_smtp_lines(payload: str) -> list[str]:
    return [ln.strip() for ln in re.split(r"\r?\n", payload) if ln.strip()]


def _parse_mail_data_block(raw: str) -> dict:
    """解析 SMTP DATA 段：headers + 空行 + body，以单独一行的 . 结束。"""
    headers: dict[str, str] = {}
    body_lines: list[str] = []
    in_body = False
    for line in raw.splitlines():
        if not in_body:
            if line == ".":
                break
            if line == "":
                in_body = True
                continue
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        else:
            if line == ".":
                break
            body_lines.append(line)
    return {
        "mailFrom": headers.get("from", ""),
        "mailTo": headers.get("to", ""),
        "mailSubject": headers.get("subject", ""),
        "mailBody": "\n".join(body_lines),
        "mailHeadersJson": json.dumps(headers, ensure_ascii=False),
    }


def _extract_data_blocks(payload: str) -> list[tuple[int, str]]:
    """从原始载荷中提取所有 DATA ... . 邮件块。"""
    blocks: list[tuple[int, str]] = []
    for m in re.finditer(r"(?:^|\r?\n)DATA\r?\n", payload, re.IGNORECASE):
        start = m.end()
        rest = payload[start:]
        # 跳过 354 响应行
        nl = rest.find("\n")
        if nl != -1 and rest[:3].isdigit():
            rest = rest[nl + 1:]
        end_m = re.search(r"\r?\n\.\r?\n", rest)
        if not end_m:
            continue
        blocks.append((m.start(), rest[: end_m.start()]))
    return blocks


def extract_smtp_events(flow: NetworkFlow) -> list[ApplicationLayerEvent]:
    smtp_ports = {25, 465, 587, 2525}
    if flow.dst_port not in smtp_ports and flow.src_port not in smtp_ports:
        payload = flow.reassembled_payload.decode("utf-8", errors="replace")
        if not any(c in payload for c in ("HELO ", "EHLO ", "MAIL FROM:", "RCPT TO:")):
            return []

    payload = flow.reassembled_payload.decode("utf-8", errors="replace")
    ts = flow.packets[0].timestamp if flow.packets else None
    if ts is None:
        return []

    from ..models import ApplicationLayerEvent

    events: list[ApplicationLayerEvent] = []
    mail_blocks = _extract_data_blocks(payload)
    auth_state = 0  # 0=idle, 1=await user b64, 2=await pass b64

    for i, line in enumerate(_split_smtp_lines(payload)):
        parts = line.split(" ", 1)
        token = parts[0].upper()
        arg = parts[1] if len(parts) > 1 else ""

        # SMTP AUTH LOGIN：线缆侧 Base64 凭证行（不在协议层解码）
        if auth_state and re.fullmatch(r"[A-Za-z0-9+/=]+", line) and len(line) >= 4:
            fields = {
                "smtpCommand": "AUTH",
                "smtpAuth": "LOGIN",
                "rawLine": line,
            }
            if auth_state == 1:
                fields["smtpAuthRole"] = "username"
                auth_state = 2
            else:
                fields["smtpAuthRole"] = "password"
                auth_state = 0
            events.append(
                ApplicationLayerEvent(
                    event_id=f"evt_{flow.flow_id}_smtp_auth_{i}",
                    event_type="SMTPAuthEvent",
                    protocol="SMTP",
                    timestamp=ts,
                    src_ip=flow.src_ip,
                    dst_ip=flow.dst_ip,
                    src_port=flow.src_port,
                    dst_port=flow.dst_port,
                    flow_id=flow.flow_id,
                    plaintext=line,
                    fields=fields,
                )
            )
            continue

        if token == "AUTH" and "LOGIN" in line.upper():
            auth_state = 1
        elif line.startswith("334") or line.startswith("235"):
            if line.startswith("235"):
                auth_state = 0

        if token == "DATA":
            events.append(
                ApplicationLayerEvent(
                    event_id=f"evt_{flow.flow_id}_smtp_data_start_{i}",
                    event_type="SMTPDataStartEvent",
                    protocol="SMTP",
                    timestamp=ts,
                    src_ip=flow.src_ip,
                    dst_ip=flow.dst_ip,
                    src_port=flow.src_port,
                    dst_port=flow.dst_port,
                    flow_id=flow.flow_id,
                    plaintext=line,
                    fields={"smtpCommand": "DATA"},
                )
            )
            continue

        if token in SMTP_COMMANDS or line.upper().startswith("MAIL FROM:") or line.upper().startswith("RCPT TO:"):
            fields: dict = {"smtpCommand": token, "rawLine": line}
            if line.upper().startswith("MAIL FROM:"):
                fields["mailFrom"] = re.search(r"<([^>]+)>", line, re.I).group(1) if "<" in line else arg
                token = "MAIL"
            elif line.upper().startswith("RCPT TO:"):
                fields["mailTo"] = re.search(r"<([^>]+)>", line, re.I).group(1) if "<" in line else arg
                token = "RCPT"
            elif token in ("HELO", "EHLO"):
                fields["smtpHelo"] = arg
            elif token == "AUTH":
                fields["smtpAuth"] = arg

            event_map = {
                "MAIL": "SMTPMailFromEvent",
                "RCPT": "SMTPRcptToEvent",
                "HELO": "SMTPHeloEvent",
                "EHLO": "SMTPHeloEvent",
                "AUTH": "SMTPAuthEvent",
                "QUIT": "SMTPQuitEvent",
            }
            event_type = event_map.get(token, "SMTPCommandEvent")

            events.append(
                ApplicationLayerEvent(
                    event_id=f"evt_{flow.flow_id}_smtp_{i}",
                    event_type=event_type,
                    protocol="SMTP",
                    timestamp=ts,
                    src_ip=flow.src_ip,
                    dst_ip=flow.dst_ip,
                    src_port=flow.src_port,
                    dst_port=flow.dst_port,
                    flow_id=flow.flow_id,
                    plaintext=line,
                    fields=fields,
                )
            )
        elif re.match(r"^\d{3}\s", line):
            code = line[:3]
            events.append(
                ApplicationLayerEvent(
                    event_id=f"evt_{flow.flow_id}_smtp_resp_{i}",
                    event_type="SMTPResponseEvent",
                    protocol="SMTP",
                    timestamp=ts,
                    src_ip=flow.dst_ip,
                    dst_ip=flow.src_ip,
                    src_port=flow.dst_port,
                    dst_port=flow.src_port,
                    flow_id=flow.flow_id,
                    plaintext=line,
                    fields={"smtpResponseCode": code, "smtpResponse": line},
                )
            )

    for j, (_, raw_mail) in enumerate(mail_blocks):
        mail = _parse_mail_data_block(raw_mail)
        events.append(
            ApplicationLayerEvent(
                event_id=f"evt_{flow.flow_id}_smtp_mail_{j}",
                event_type="SMTPMailDataEvent",
                protocol="SMTP",
                timestamp=ts,
                src_ip=flow.src_ip,
                dst_ip=flow.dst_ip,
                src_port=flow.src_port,
                dst_port=flow.dst_port,
                flow_id=flow.flow_id,
                plaintext=raw_mail,
                fields=mail,
            )
        )

    return events
