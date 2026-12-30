"""FTP 明文应用层事件提取。"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models import ApplicationLayerEvent, NetworkFlow

FTP_COMMANDS = {
    "USER", "PASS", "ACCT", "CWD", "CDUP", "SMNT", "QUIT", "REIN",
    "PORT", "PASV", "TYPE", "STRU", "MODE", "RETR", "STOR", "STOU",
    "APPE", "ALLO", "REST", "RNFR", "RNTO", "ABOR", "DELE", "RMD",
    "MKD", "PWD", "LIST", "NLST", "SITE", "SYST", "STAT", "HELP", "NOOP",
}


def _split_ftp_lines(payload: str) -> list[str]:
    return [ln.strip() for ln in re.split(r"\r?\n", payload) if ln.strip()]


def extract_ftp_events(flow: NetworkFlow) -> list[ApplicationLayerEvent]:
    if flow.dst_port not in (20, 21) and flow.src_port not in (20, 21):
        payload = flow.reassembled_payload.decode("utf-8", errors="replace")
        if not any(cmd in payload for cmd in ("USER ", "PASS ", "230 ", "220 ", "RETR ", "STOR ")):
            return []

    payload = flow.reassembled_payload.decode("utf-8", errors="replace")
    ts = flow.packets[0].timestamp if flow.packets else None
    if ts is None:
        return []

    from ..models import ApplicationLayerEvent

    events: list[ApplicationLayerEvent] = []
    for i, line in enumerate(_split_ftp_lines(payload)):
        fields: dict = {"rawLine": line}

        # 客户端命令
        parts = line.split(" ", 1)
        cmd = parts[0].upper()
        arg = parts[1] if len(parts) > 1 else ""

        if cmd in FTP_COMMANDS:
            fields["ftpCommand"] = cmd
            if arg:
                fields["ftpArgument"] = arg
            event_type = f"FTP{cmd.capitalize()}Event" if cmd in ("USER", "PASS", "RETR", "STOR", "QUIT") else "FTPCommandEvent"
            if cmd == "USER":
                fields["ftpUser"] = arg
                event_type = "FTPLoginEvent"
            elif cmd == "PASS":
                fields["ftpPass"] = arg
                event_type = "FTPLoginEvent"
            elif cmd == "RETR":
                fields["ftpFileName"] = arg
                event_type = "FTPDownloadEvent"
            elif cmd == "STOR":
                fields["ftpFileName"] = arg
                event_type = "FTPUploadEvent"
            events.append(
                ApplicationLayerEvent(
                    event_id=f"evt_{flow.flow_id}_ftp_cmd_{i}",
                    event_type=event_type,
                    protocol="FTP",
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
        # 服务端响应（3 位数字码）
        elif re.match(r"^\d{3}\s", line):
            code = line[:3]
            fields["ftpResponseCode"] = code
            fields["ftpResponse"] = line
            event_type = "FTPLoginSuccessEvent" if code == "230" else "FTPResponseEvent"
            if code == "230":
                fields["loginSuccess"] = True
            events.append(
                ApplicationLayerEvent(
                    event_id=f"evt_{flow.flow_id}_ftp_resp_{i}",
                    event_type=event_type,
                    protocol="FTP",
                    timestamp=ts,
                    src_ip=flow.dst_ip,
                    dst_ip=flow.src_ip,
                    src_port=flow.dst_port,
                    dst_port=flow.src_port,
                    flow_id=flow.flow_id,
                    plaintext=line,
                    fields=fields,
                )
            )
    return events
