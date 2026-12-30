"""三智能体评估管线：过程描述 → TTL 可验证性描述 → 评分与反馈。"""

from __future__ import annotations

import re

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..agent.agent import TrafficAgent, _sanitize_for_llm
logger = logging.getLogger(__name__)
from ..agent.config import LLMConfig
from ..agent.llm_json import chat_extra_body, parse_agent_json, parse_llm_json
from ..agent.vision import _mime_for_path
from ..knowledge import TrafficKnowledgeBase
from .evaluate_fact_rubric import FUSED_SCORE_WEIGHTS
from .forensics_context import (
    FORENSICS_SCENE,
    chat_completions_create,
    prepend_forensics_user_context,
)
from .grading import DEFAULT_ANSWER_KEY, compare_answer
from .parse_report import DocxBlock, classify_image
from .process_chain import normalize_evidence, validate_chain

# 向 LLM/内容审核说明：高校 PCAP 取证实验批改场景（教学数据，非真实攻击）
_FORENSICS_SCENE = FORENSICS_SCENE


# ---------------------------------------------------------------------------
# 本体字段字典（Agent 1 / Agent 2 必读）
# ---------------------------------------------------------------------------
# 来源：ontology/forensic-traffic.ttl 的 Class / Property。
# 把这张字典塞进 prompt，让 LLM 能把"学生描述的工具动作"准确翻译成"本体类 + 属性"。

_ONTOLOGY_FIELD_DICTIONARY = r"""
═══════════════════════════════════════════════════════════════════════════════
【本体字段字典 — 必读，请在分析学生操作前先在心里翻一遍】
═══════════════════════════════════════════════════════════════════════════════

◇ L0 字节流层（操作对象是 PCAP 文件或导出的字节）

  类: fto:ByteStreamFile  (PCAP 本身)
  属性:
    fto:file_path    / fto:packets         / fto:sizeBytes
    fto:firstPacket  / fto:lastPacket
  常见问题: "PCAP 里多少 packets？""pcap 大小？""pcap MD5？""certutil md5 附件"

◇ L1 数据包层（单包 IP/TCP 头字段）

  类: fto:NetworkPacket
  属性:
    fto:hasSourceIP / fto:hasDestIP / fto:hasSourcePort / fto:hasDestPort
    fto:hasProtocol / fto:hasTimestamp
    fto:hasIpTTL / fto:hasIpTos / fto:hasIpId / fto:hasIpFlags
    fto:hasTcpFlags / fto:hasTcpSeq
    fto:hasPacketLength / fto:hasPayloadLength
  常见问题: "TTL？""TCP Flags？""包长？"

◇ L2 流层（五元组流、过滤）

  类: fto:NetworkFlow
  属性: fto:hasSourceIP / fto:hasDestIP / fto:hasSourcePort / fto:hasDestPort /
        fto:hasProtocol / fto:hasPacketCount / fto:hasByteCount / fto:hasPayloadBytes /
        fto:hasFlowDuration / fto:hasTcpFlagsSeen / fto:hasTlsSni / fto:hasSourceMAC /
        fto:hasDestMAC
  常见问题: "过滤 tcp.port==587 找到 N 条流""流源端口、目的端口、字节数"
  ⚠ 关键：流 ≠ 会话；一条 SMTP 流 = 一次 SMTP 会话（按流起止事件切分）。

◇ L3 会话层（一次完整协议交互）

  类 (按协议选其一):
    fto:SmtpSession    / fto:HttpSession  / fto:FtpSession
    fto:DnsQuerySession / fto:TlsHandshakeSession
  桥接属性: fto:hasSession (flow→sessions), fto:hasProtocolEvent (session→events),
            fto:sessionStartEvent / fto:sessionEndEvent
  常见操作:
    Wireshark Follow TCP Stream → 看到完整 SMTP/HTTP/FTP 客户端↔服务器字节
    把整段 ASCII 导出成 .eml / .txt 文件 → 这仍是 L3 (字节本身仍在)

◇ L4 协议层（按协议规则解析后的语义事件，关键的"答案来源"层）

  — SMTP 事件类（精确选一个）：
    fto:SMTPHeloEvent           (EHLO/HELO 命令)
    fto:SMTPAuthEvent           (AUTH LOGIN/AUTH PLAIN)
    fto:SMTPMailFromEvent       (MAIL FROM:<...> 命令)
    fto:SMTPMailToEvent         (RCPT TO:<...> 命令)
    fto:SMTPDataStartEvent      (DATA 命令本身，标志正文开始)
    fto:SMTPMailDataEvent       (DATA payload：邮件头 Subject/Date/From/To/... 解析后的事件)
    fto:SMTPResponseEvent       (250 OK 等服务器响应)
    fto:SMTPQuitEvent           (QUIT 命令)

  — SMTP 字段属性（key=value）：
    fto:smtpCommand          (命令动词 HELO/MAIL FROM/RCPT TO/DATA/QUIT)
    fto:smtpResponseCode     (3 位数字 250/354/221)
    fto:smtpResponse         (响应文本)
    fto:mailFrom             (邮件发件人)
    fto:mailTo               (收件人)
    fto:mailSubject          (邮件主题，从 DATA 段 Subject: 头解析)
    fto:mailBody             (DATA 段正文文字)
    fto:ftpUser / fto:ftpPass (SMTP AUTH 解码后的用户名密码)

  — HTTP:
    fto:HTTPRequestEvent / fto:HTTPPostEvent / fto:HTTPResponseEvent
    fto:httpMethod / fto:hasURL / fto:hasParam / fto:hasPostData / fto:hasBody /
    fto:hasCookie / fto:hasUserAgent / fto:hasStatusCode / fto:hasStatusText /
    fto:hasContentType / fto:hasFileName / fto:hasHost
    ⚠ hasFileName 在 HTTP 协议层就已经解析出来（来自 Content-Disposition: filename=...）

  — DNS:
    fto:DNSQueryEvent / fto:DNSAnswerEvent
    fto:dnsQueryDomain / fto:dnsQueryType / fto:dnsAnswerIP

  — FTP:
    fto:FTPCommandEvent / fto:FTPResponseEvent
    fto:ftpCommand / fto:ftpArgument / fto:ftpResponse / fto:ftpResponseCode /
    fto:ftpUser / fto:ftpPass

  — Telnet / YMSG / TLS:
    fto:TelnetCommandEvent (telnetCommand / telnetEcho)
    fto:YMSGEvent          (ymsgService / ymsgUsername / ymsgMessage / ymsgRecipient / ymsgStatusMessage)
    fto:TLSConnectionEvent (hasTlsSni)

  兜底: fto:ApplicationLayerEvent (不确定具体子类时使用)

◇ L5 内容层（**只有当学生明确在邮件客户端 / Outlook / 浏览器里"打开对象"才归这里**）

  类 (按实体类型选):
    fto:Email             (邮件聚合：含主题、发件人、收件人、正文、附件列表)
    fto:DocxArtifact      (docx 文件被解压/解析后的 artifact)
    fto:ProtocolSummary   (协议层汇总报告)

  L5 字段属性:
    fto:hasClient / fto:hasEmail / fto:hasDocxArtifact /
    fto:hasProtocolSummary / fto:hasClientIP / fto:hasSmtpServerIP /
    fto:smtpAuthUsername / fto:smtpAuthPassword /
    fto:mailIndex / fto:fromAddress / fto:toAddress / fto:mailBodyExcerpt /
    fto:hasAttachmentFlag / fto:isRendezvous /
    fto:hasMd5 (附件哈希) / fto:sizeBytes (附件大小) /
    fto:textContent (附件文本内容) / fto:hasImage→Image (其他含图片) /
    fto:personLabel / fto:personRole / fto:hasTextExcerpt /
    fto:rendezvousBodyExcerpt / fto:summaryJson / fto:protocolSummaryJson / fto:evidenceAnchorsJson

  桥接属性:
    fto:extractedAsEml / fto:decodedByBase64 / fto:extractedAsHttpObject (L5 → L4)

═══════════════════════════════════════════════════════════════════════════════
【层位判定逻辑（必读）】
═══════════════════════════════════════════════════════════════════════════════

判断一个 step 在哪一层的标准 — **不是看工具，是看「新事实来自哪里」**：

  ▶ 事实以 PCAP 文件整体属性形式得到         → L0
  ▶ 事实以单包 IP/TCP 头字段形式得到         → L1
  ▶ 事实以五元组流属性形式得到               → L2
  ▶ 事实以一次协议会话的字节重组形式得到    → L3 (Follow TCP Stream；会话≠邮件文件)
  ▶ 事实以协议规则解析后的字段/事件形式得到 → L4
    （mailFrom / mailTo / mailSubject / mailBody / hasFileName /
      ftpUser / ftpPass / dnsAnswerIP / httpMethod / url / dnsQueryDomain ...）
  ▶ 事实以内容层对象形式得到               → L5
    （从 DATA 提取的 .eml / 打开邮件读头与正文 / 打开附件 docx / 内嵌图）

⚠ 关键澄清（最常错的边界）：
  0. **`.eml` 不能从会话直接另存得到。** 正确链路：
     L3 SmtpSession → L4 SMTPMailDataEvent（DATA/RFC822）→ extractedAsEml → L5 Email。
     Follow Stream 只得到会话；必须定位 DATA 事件后再提取为 .eml。
  1. Follow TCP Stream 后**直接肉眼读** `From: ...` / `Subject: ...` / `Content-Disposition: filename=...`
     这些字面字段已经在协议解析后呈现在你眼前 → **L4 (SMTPMailDataEvent + 属性名 mailSubject/...)**，
     **不是 L5**。如果此时学生只是"读出字段值"，写到 L4 就够了，**不需要再造一个 L5 步骤**。
  2. "附件文件名 secretrendezvous.docx" —— 这件事 student 是在 DATA 段
     Content-Disposition: attachment; filename=... 看到的，**归 L4 (SMTPMailDataEvent)**，
     **不是 L5**。只在打开 .eml/Outlook 看到附件图标列表才是 L5.Email。
  3. "从 `From:` 头提取 Ann 的电邮地址 sneakyg33k@aol.com 作为答案"
     —— 这是 fto:mailFrom 字段值的直接抽取，**仍归 L4**。无需 L5 步骤，因为没有"新对象被打开"。
  4. "打开提取得到的 .eml / 在邮件客户端打开，看到正文里写 'Will you…go on a trip with me?'"
     —— 这是 L5 (fto:Email)；跟 L4 协议层 "DATA 段 mailBody" 不同层次：
     L4 mailBody 是协议解析后的 ASCII 文本；L5 是 .eml/客户端呈现的邮件对象。
     若学生明确说"打开 eml/Outlook 看到…" 才算 L5；仅说"DATA 段有…"仍是 L4。
  5. "邮件里有两个附件：secretrendezvous.docx + 嵌入图"
     —— 打开 .eml 后在附件栏看到 → L5.Email (attachmentFileNames)；
     但若学生说"在 DATA 段看到 2 个 Content-Disposition" → L4 多次。
  6. 同一题答案的事实**不会跨层**重复出现。
     例：学生已经在 L4 SMTPMailFromEvent 拿到 Ann 的电邮；
     又在 L5 Email 拿到 fromAddress = sneakyg33k@aol.com；
     这两条是**同一答案的两条证据**，不是"两层过程"。在 process_chain 里**只保留一条**
     （通常是 L4 那条 — 更早、更具溯源性），并把另外一条判为冗余。

⚠ 缺省与压力：
  不要因为 prompt 暗示「写满 L0–L5」就硬塞 step。
  没涉及的层**不必写 step**；
  process_chain.steps 只列**真正做了的操作**对应的 step。
  (例：Q1 只问 packets/size，单 L0 一条 step 就够；Q8 直接 certutil hash 附件，单 L0 step 就够。)

═══════════════════════════════════════════════════════════════════════════════
【操作模板表 (v3 · 重排后)】
═══════════════════════════════════════════════════════════════════════════════

⚠ 这是判断 expected_class 与 layer 的唯一权威表。请按行复用。

| 学生报告里的具体动作描述                                                                                                  | 落层 | expected_class                       |
|---------------------------------------------------------------------------------------------------------------------------|------|--------------------------------------|
| 打开 / 加载 .pcap 文件                                                                                                      | L0   | (空，允许 fto:ByteStream)            |
| 用 Wireshark Statistics 等查看整包 packets/size                                                                              | L0   | (空，允许 fto:ByteStream)            |
| 对整个 pcap / 某文件执行 certutil/md5sum 算哈希（单独一步）                                                                  | L0   | (空，fto:ByteStream 也可)            |
| 看到 IP/TCP 头字段 (TTL / Flags / Seq / 长度等具体包元信息)                                                                | L1   | fto:NetworkPacket                    |
| 应用显示过滤器 `smtp`/`tcp.port==587`/按 IP 过滤，定位目标流                                                                 | L2   | fto:NetworkFlow                      |
| Follow TCP Stream 打开流窗口，看到完整 SMTP/HTTP/FTP 对话                                                                   | L3   | fto:SmtpSession / HttpSession / ... |
| 在会话中定位 DATA / 读到 DATA 段 RFC822 载荷（尚未提取为邮件文件）                                                          | L4   | fto:SMTPMailDataEvent                |
| 从 SMTPMailDataEvent（DATA）提取/另存为 .eml（**禁止**写成「从会话直接另存 eml」）                                          | L4→L5 | fto:SMTPMailDataEvent → fto:Email   |
| 打开已提取的 .eml，读取 From/To/Subject/正文                                                                                | L5   | fto:Email                            |
| 在会话中读到 `MAIL FROM:<...>`（只读这一字段）                                                                               | L4   | fto:SMTPMailFromEvent                |
| 在会话中读到 `RCPT TO:<...>`（只读这一字段）                                                                                 | L4   | fto:SMTPMailToEvent                  |
| 在 DATA 段读到 `Subject:` / `Date:` / `From:` / `To:` 头（每个字段可各写一步）                                               | L4   | fto:SMTPMailDataEvent                |
| 在 DATA 段读到 `Content-Disposition: attachment; filename=...`                                                               | L4   | fto:SMTPMailDataEvent                |
| 在 DATA 段 multipart 里看到附件二进制 / base64 块                                                                            | L4   | fto:SMTPMailDataEvent                |
| 看到 SMTP `AUTH LOGIN` 交换（尚未解码）                                                                                      | L4   | fto:SMTPAuthEvent                    |
| 对 AUTH 用户名/口令做 Base64 解码得到明文（与「看到 AUTH」分开写）                                                           | L4   | fto:SMTPAuthEvent                    |
| SMTP 命令 `EHLO/HELO`                                                                                                     | L4   | fto:SMTPHeloEvent                    |
| SMTP 服务器响应 250/354/221                                                                                                | L4   | fto:SMTPResponseEvent                |
| SMTP QUIT                                                                                                                  | L4   | fto:SMTPQuitEvent                    |
| HTTP `GET /xxx HTTP/1.1`                                                                                                  | L4   | fto:HTTPRequestEvent                 |
| HTTP `POST /xxx` 含 Content-Type/Content-Length/filename                                                                   | L4   | fto:HTTPPostEvent                    |
| HTTP `200 OK` 响应                                                                                                         | L4   | fto:HTTPResponseEvent                |
| DNS Query / Answer                                                                                                          | L4   | fto:DNSQueryEvent / DNSAnswerEvent   |
| FTP `USER/PASS/RETR/STOR`                                                                                                  | L4   | fto:FTPCommandEvent                  |
| TLS ClientHello 中读 SNI                                                                                                    | L4   | fto:TLSConnectionEvent               |
| Telnet 命令                                                                                                                  | L4   | fto:TelnetCommandEvent               |
| **在 Outlook / Foxmail / Thunderbird / 邮件客户端 打开邮件**，看到邮件正文                                                   | L5   | fto:Email                            |
| 在邮件客户端里看到附件列表 / 附件文件名                                                                                      | L5   | fto:Email (attachmentFileNames)      |
| 用 NetworkMiner（或同类）打开 pcap（单独一步）                                                                                | L5   | fto:Email                            |
| 在 Files 标签选中/导出某个附件文件（与打开工具、算哈希分开）                                                                  | L5   | fto:DocxArtifact                     |
| 双击 / 打开 .docx 附件看到正文文字                                                                                          | L5   | fto:DocxArtifact                     |
| 解压 .docx 定位到 word/media/image*.png（不算哈希）                                                                          | L5   | fto:DocxArtifact                     |
| 对内嵌图片执行 certutil/md5sum 算 MD5（单独一步）                                                                            | L0/L5| (空或 fto:DocxArtifact)              |
| 在地图/截图中识别地点文字                                                                                                    | L5   | fto:DocxArtifact / fto:Email         |
| Outlook / 浏览器 截屏里看到 client = "Outlook"                                                                              | L5   | fto:ProtocolSummary                  |
| 看到截图里有发件人显示名 = "Ann Dercover"                                                                                    | L5   | fto:Person                           |

★ 反例（绝对禁止 — 看到下面这种情况要改）：

  ❌ "在邮件头读 From 头读到 Ann 的电邮" → L5 (fto:Email)
     ✅ 改：L4 (fto:SMTPMailDataEvent + field_values.mailFrom)

  ❌ "读附件名 secretrendezvous.docx" → L5 (fto:Email)
     ✅ 改：L4 (fto:SMTPMailDataEvent + field_values.contentDispositionFilename)

  ❌ "读邮件正文里写了 'go on a trip with me'" → L5 (fto:Email)
     若学生明确说"Outlook 打开" → ✅ L5 才正确；
     若学生只说"DATA 段" → 应是 L4 (fto:SMTPMailDataEvent + field_values.mailBody)

  ❌ "在 Outlook 看附件 MD5 = 9e42..." → L0 (fto:ByteStream)
     ✅ 改：L5 (fto:DocxArtifact + field_values.hasMd5)，因为这件事的语义落点是 Outlook 截图
     （若学生是命令行 certutil 算 .docx 的 MD5，那才是 L0）

═══════════════════════════════════════════════════════════════════════════════
"""


# ---------------------------------------------------------------------------
# Agent 1：过程描述
# ---------------------------------------------------------------------------

_PROCESS_SYSTEM = _FORENSICS_SCENE + (
    r"""
You analyse the investigative process in a network-forensics laboratory report.

Input: the full fused report (body text + detailed screenshot transcripts).
For the specified question, do three things:
1. Extract student_final_answer: the conclusion string for this question only (including results sections). No process text.
   - Hard constraint: must be a contiguous substring of the report/transcript. No Base64/quoted-printable decoding; no picking among candidates; no guessing from the stem; no injecting ontology/TTL values.
   - Unnumbered answer lists align by order to Q1, Q2, ... and must be copied verbatim.
   - If not found, leave student_final_answer as "".
2. process_description: structured L0-L5 checklist of how this answer was obtained (operation + cited prose/screenshot evidence). No narrative prose; omit unused layers.
3. process_chain: ProcessChainStep list aligned 1:1 with the Lx blocks above.

Requirements:
- Read the whole report but output only this question
- Focus on this question's conclusion; do not import other questions
- If a passage/screenshot covers multiple questions, keep only the part that supports this conclusion

"""
    + _ONTOLOGY_FIELD_DICTIONARY
    + r"""
**结构化过程链（process_chain 字段，必输出）**：除 prose 的 process_description 外，**必须**额外输出 `process_chain` 字段，按 `lab-process-chain/1` schema 把每一步写成 ProcessChainStep 对象：

- `step`：1-indexed 顺序号，与 process_description 描述顺序一致
- `layer`：`"L0"` ~ `"L5"` 之一（参考"层位判定逻辑"）
  - **同一 Lx 可出现多次**（如 L4 多个 SMTPMailXxxEvent step）
- `action`：中文动词短语，**一步只写一个原子动作**（见下方「原子动作拆分」）。**只有正文叙述或截图转写里看得见的操作才写**（如 Follow Stream 窗口、命令行算哈希界面）。
  - **只给终值 ≠ 操作**：答题区单独列出 MD5/口令/文件名，但未见对应计算/解码/导出的文字或截图 → **不要写任何过程步**（该题 steps 可为空）；终值只进 `question_answers` / `student_final_answer`。
  - **禁止**按「得出这个结果通常要做什么」脑补动作（如见哈希就写「计算 MD5」）。
  - **禁止**写 Agent 2 / TTL 反推细节。
  - **禁止**把多个动作用「并 / 且 / ， / 然后」揉进同一条 action。
- **`expected_class`（L1–L5 必填，L0 可空）**：本步操作的 Lx 对象对应的本体类（**精确到子类**），按"操作模板表"选择，不允许凭印象瞎填
- `evidence`：**用自然语言描述本步证据，禁止 invent URI 占位符**：
  - L1–L5 必填 `{"description": "<中文描述本步看到了什么/做了什么>"}`；可选 `reference`（如"图3"）与 `field_values`（如 `{"mailFrom":"sneakyg33k@aol.com"}`）
  - L0：`{"file_path":"..."}` 或 `{"tool_called":"..."}`（任选；也可写 `description`）
  - **禁止**填 `packet_uris` / `flow_uris` / `session_uris` / `event_uris` / `content_uris`（这些是旧版占位符，Agent 2 在 TTL 中查不到会误判）
- `cross_layer_bridge`（可选）：若这一步明确是跨层跳转（如 Follow Stream 从 L2 跳到 L3），填 `flow_to_session` / `follow_stream` / `session_to_event` / `event_to_content` / `content_to_bytes` / `packet_to_flow` 之一
- `confidence`（可选）：`"explicit"`/`"inferred"`/`"unclear"`，默认 `explicit`

**输出原则**：
- 同一题的事实**不应在多个层重复**记录（去重）。
- process_chain.steps **只写报告正文/截图转写里能直接看见的操作**；**禁止**为「凑齐答案推导路径」脑补未见步骤。
- 没涉及的层不必写 step；本题完全无过程证据时 `steps` 允许为 `[]`。
- **禁止想象**：不得根据题干、标答、常识或「通常取证流程」补写报告里没有的动作（含过滤器、Follow Stream、导出、解码、算哈希等）。

【原子动作拆分 · 强制】
每条 step = **一个可观察的单一动作**（一个主要动词 + 一个操作对象）。截图/正文里若连续做了多件事，必须拆成多条 step，按时间顺序编号。

✅ 正确（各算一步）：
  1. 用 Wireshark 打开 xxx.pcap
  2. 应用显示过滤器 smtp
  3. Follow TCP Stream 打开流窗口
  4. 在会话中定位 DATA（SMTPMailDataEvent）
  5. 从 DATA 提取/另存为 .eml（非「会话直接另存」）
  6. 打开 .eml 读 From / 或在 DATA 中读 MAIL FROM 字段
  7. 读 RCPT TO 字段
  8. 看到 AUTH LOGIN 交换
  9. Base64 解码 AUTH 口令得到明文
  10. 用 NetworkMiner 打开同一 pcap
  11. 在 Files 中导出 secretrendezvous.docx
  12. 对 docx 执行 certutil 计算 MD5
  13. 解压 docx 定位 word/media/image1.png
  14. 对 image1.png 执行 certutil 计算 MD5

❌ 错误（禁止揉在一起）：
  · 「应用过滤器 http.request，看到 10.0.0.88→… 的流量」→ 过滤器 与 观察端点 拆开（观察端点可并入过滤器步的 evidence.field_values，但 action 只写「应用过滤器 …」）
  · 「Follow TCP Stream，导出为 mail_dump.eml」→ 错误：不能把会话直接另存为 eml；应拆成 Follow（L3）、定位 DATA（L4）、从 DATA 提取 eml（L4→L5）
  · 「Follow TCP Stream，导出为 mail_dump.eml」若学生原文如此，仍拆步，但 expected_class 应对齐 DATA→Email，勿标成「会话导出」
  · 「读到 AUTH LOGIN 并 Base64 解码用户名和口令」→ 看到 AUTH 与 解码 拆成两步；用户名/口令可同一步解码或分两步，但不要和别的协议命令混写
  · 「读到 MAIL FROM 与 RCPT TO」→ 两个字段两步、两个 expected_class
  · 「用 NetworkMiner 打开 pcap，在 Files 提取附件并读取 MD5」→ 打开 / 导出附件 / 算 MD5 至少三步
  · 「解压 docx 定位内嵌图并算 MD5」→ 定位 与 算哈希 拆开
  · 「读到 Subject、正文物品与附件名」→ Subject / 正文要点 / 附件名 尽量分步（不同证据点）

判定口诀：若 action 里出现「并/且/然后/，…并…」连接两个动词，或同时命中上表两行模板 → **必须拆步**。

**过程评判重点**（论文 §3.2 口径，其余规则与之前一致）：
- **R_i = 本题相关的过程性步骤**（来自全局链按 `question_keys` 归属切分）。
  - **实现机制**（v2 全局链）：每步 `question_keys` 标明该步支撑哪些题（**可多标**）；
    凡 `Q_i ∈ question_keys` 的步都进入本题 R_i——一步可同时服务多题并分别计分（如过滤 SMTP 同时支撑 Q1/Q5）。
  - **关键步骤 = R_i**；未标到本题的步不计入本题过程分。
  - process_chain.steps 是全局有序全链；R_i 由归属字段派生。
- **本题 rubric 不列关键步骤点**：rubric 在本流水线中**不提供步骤清单**；你只需按报告叙述产出本题过程。R_i 完全由你**按本题独有原则**产出。
- **主要看过程**：本题相关证据是否充分、能否经 Agent 2 验证。
- **区分「本题过程」与「前置/关联截图」**：
  · 学生只看到前置/上游证据（看到附件名、看到邮件流、看到 outlook）但未触及本题新发生的取证动作 → 算「过程可复现性弱」，在 completeness_note 里写明。
  · 学生做了本题新发生的取证动作且附截图 → 算覆盖了本题关键环节。
- **截图即过程**：截图转写里能看见的操作界面/命令/对话框，与正文叙述同等有效，应写入过程链。
- **终值 ≠ 过程**：答题列表里单独出现的哈希/口令/文件名，**只**进 question_answers；**不要**为此编造过程步（含「列出终值」「未见截图」这类伪步骤也不要写）。
- 不要把 TTL 查询结果或常识推理出来的内容当作学生已写出的过程。
- 若学生在正文某处写了结论但未按题号排版，仍须从全文提取 student_final_answer。
- 若确实未给出本题结论，student_final_answer 留空字符串。
- JSON 字符串内的双引号须写成 \"，换行写成 \n。
- 输出 JSON，不要 Markdown。"""
)


_PROCESS_SYSTEM_DOCX = _FORENSICS_SCENE + (
    r"""你是网络取证实验报告的过程分析员。

输入：**docx 解析正文**（含 [图N] 占位）与**嵌入截图**（多模态附件；非 VLM 转写文本）。
任务：针对**指定题目**完成三件事：
1. **提取学生本题最终结论**（student_final_answer）—— **仅**报告原文/截图中能原样子串定位到的连续字符串；禁止解码 Base64 / quoted-printable；禁止在多个候选里自行排除；禁止按题干语义编造报告里没有的串；无题号答案列表按出现顺序对齐题号原样照抄。
2. **过程描述**（process_description）：**按涉及到的层**分组的结构化清单（每行「Lx <层名>：<操作> [依据: 正文/图N]」；未涉及的层不写；禁止叙述性散文）
3. **结构化过程链**（process_chain）：按 lab-process-chain/1 schema 输出 ProcessChainStep 列表，与 process_description 各层一一对应
"""
    + _ONTOLOGY_FIELD_DICTIONARY
    + r"""要求同融合报告模式：聚焦本题、过程评判重点、依据规则、JSON 格式。"""
)


def _process_user_prompt(
    *,
    question_index: int,
    question_text: str,
    student_answer: str,
    fused_report_text: str,
    text_limit: int = 32000,
    docx_direct: bool = False,
) -> str:
    body = fused_report_text[:text_limit]
    if len(fused_report_text) > text_limit:
        body += "\n\n…（下文已截断）"
    report_label = (
        "docx 解析正文（[图N] 占位；截图见多模态输入）"
        if docx_direct
        else "完整融合报告（正文 + 全部截图转写，请通读后在全文中定位本题相关内容）"
    )
    return f"""【待分析题目】Q{question_index}：{question_text}
规则预抽取答案（可能为空或不完整，仅供参考）：{student_answer or "（无）"}

【{report_label}】：
---
{body}
---

请**仅针对 Q{question_index}**（不要混入其他题目），输出 JSON：
{{
  "student_final_answer": "学生在本题的最终结论（仅答案本身；未写出则空字符串）",
  "process_description": "按 L0–L5 分组的结构化操作清单（每层一行或多行，每行格式「Lx <层名>：<操作> [依据: 正文/图N]」；未涉及的层写「L? <层名>：（未涉及）」；禁止叙述性散文）：\nL0 字节流层：用 Wireshark 打开潜逃之谜.pcap 文件 [依据: 正文(1)、图1]\nL1 数据包层：（未涉及）\nL2 流层：应用显示过滤器 smtp 定位到 SMTP 流量 [依据: 图3]\nL3 会话层：对第一封邮件流执行 Follow TCP Stream（tcp.stream eq 0）重建完整 SMTP 会话 [依据: 图4]\nL4 协议层：在 SMTP 会话中观察到 MAIL FROM: <sneakyg33k@aol.com> 命令 [依据: 图4 DATA 段]\nL5 内容层：从邮件 From 头读到 Ann 电邮 = sneakyg33k@aol.com [依据: 图5 邮件头]",
  "completeness_note": "文字是否简略；截图是否可见本题必经步骤（非仅前置环节）；若缺关键步骤须明确列出",
  "process_chain": {{
    "schema": "lab-process-chain/1",
    "question_index": "Q{question_index}",
    "student_answer": "从 student_final_answer 复制",
    "steps": [
      {{
        "step": 1,
        "layer": "L0",
        "action": "用 Wireshark 打开 BDE983B9E89C.pcap",
        "expected_class": "",
        "evidence": {{"file_path": "BDE983B9E89C.pcap"}}
      }},
      {{
        "step": 2,
        "layer": "L2",
        "action": "过滤 tcp.port==587 找到 SMTP 流",
        "expected_class": "fto:NetworkFlow",
        "evidence": {{"description": "应用 Wireshark 显示过滤器 smtp，筛选 192.168.1.159 与 64.12.102.142 之间的 SMTP 流", "reference": "图2"}}
      }},
      {{
        "step": 3,
        "layer": "L3",
        "action": "Follow TCP Stream 看到完整 SMTP 会话",
        "expected_class": "fto:SmtpSession",
        "evidence": {{"description": "在 SMTP 流上右键选择 Follow TCP Stream，弹出流窗口显示两段 SMTP 会话（lunch next week / rendezvous）", "reference": "图4", "field_values": {{"session_count": 2}}}},
        "cross_layer_bridge": "follow_stream"
      }},
      {{
        "step": 4,
        "layer": "L4",
        "action": "读 MAIL FROM 字段",
        "expected_class": "fto:SMTPMailFromEvent",
        "evidence": {{"description": "Follow Stream 中 MAIL FROM:<sneakyg33k@aol.com>", "reference": "图4", "field_values": {{"mailFrom": "sneakyg33k@aol.com"}}}}
      }},
      {{
        "step": 5,
        "layer": "L4",
        "action": "读 RCPT TO 字段",
        "expected_class": "fto:SMTPMailToEvent",
        "evidence": {{"description": "Follow Stream 中 RCPT TO:<sec558@gmail.com>", "reference": "图4", "field_values": {{"mailTo": "sec558@gmail.com"}}}}
      }},
      {{
        "step": 6,
        "layer": "L5",
        "action": "从邮件 From 头读到发件邮箱",
        "expected_class": "fto:Email",
        "evidence": {{"description": "邮件头 From: Ann Dercover <sneakyg33k@aol.com>", "reference": "图5", "field_values": {{"from": "sneakyg33k@aol.com"}}}}
      }},
      {{
        "step": 7,
        "layer": "L4",
        "action": "读 Content-Disposition 得到附件文件名",
        "expected_class": "fto:SMTPMailDataEvent",
        "evidence": {{"description": "filename=secretrendezvous.docx", "reference": "图7", "field_values": {{"filename": "secretrendezvous.docx"}}}}
      }},
      {{
        "step": 8,
        "layer": "L0",
        "action": "对 secretrendezvous.docx 执行 certutil 计算 MD5",
        "expected_class": "",
        "evidence": {{"description": "certutil -hashfile secretrendezvous.docx MD5", "reference": "图8", "field_values": {{"md5": "9e423e11db88f01bbff81172839e1923"}}}}
      }}
    ]
  }}
}}

**硬约束（违反任意一条 = 输出作废）**：
1. `process_description` **必须**按 L0–L5 **逐层**写出（即使某层未涉及也要显式写「Lx 层名：（未涉及）」），禁止叙述性散文
2. `process_description` 中**每一行**的 Lx 标签必须与该行所述操作的**对象层级**一致（操作对象 = 包 → L1；= 流 → L2；= 会话整体 → L3；= 单条协议事件 → L4；= 邮件/附件/docx/人 → L5；= 文件本身 → L0）
3. `process_chain.steps` 与 `process_description` 中各层操作**一一对应**：process_description 写了 N 行非「未涉及」的层操作 → process_chain.steps 必须至少有 N 步（顺序可按时间重排，但 layer 集合必须一致）
4. 若学生**完全没有过程**（student_final_answer 不为空但 report 里找不到任何正文/截图支撑），`process_description` 全部写「Lx 层名：（未涉及，正文与截图均无）」，`process_chain.steps` 留空数组 `[]`
5. **禁止**在 process_description 中出现"学生先…然后…最后…"这种时间序列叙述；只允许「Lx <层名>：<动作> [依据]」
6. **原子动作**：process_description 每一行、process_chain 每一条 step 都只含**一个**主要动作；MAIL FROM 与 RCPT TO、Follow 与导出、打开工具与算哈希等必须分行/分步
"""


def _build_multimodal_user_content(
    user_text: str,
    image_blocks: list[tuple[int, DocxBlock]],
) -> list[dict[str, Any]] | str:
    user_text = prepend_forensics_user_context(user_text)
    if not image_blocks:
        return user_text
    import base64

    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for idx, b in image_blocks:
        if not b.image_bytes:
            continue
        mime = _mime_for_path(b.image_name or "image.png")
        b64 = base64.b64encode(b.image_bytes).decode("ascii")
        content.append(
            {"type": "text", "text": f"--- [图{idx}]（{classify_image(b.image_bytes)}）---"}
        )
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
        )
    return content


def _validate_agent1_chain(proc: dict[str, Any]) -> str | None:
    """校验 Agent 1 的 process_chain 是否合规；返回首个错误文本，否则 None。"""
    from .process_chain import ProcessChain, ProcessChainStep

    pc = proc.get("process_chain")
    if not isinstance(pc, dict) or not pc:
        return "process_chain 缺失或为空 dict"
    steps = pc.get("steps") or []
    if not isinstance(steps, list) or len(steps) == 0:
        return "process_chain.steps 为空（应至少对应 process_description 中的关键操作）"
    try:
        # validate_chain 要 ProcessChain dataclass，不能直接塞 dict
        chain_steps: list[ProcessChainStep] = []
        for s in steps:
            if not isinstance(s, dict):
                continue
            raw_layer = str(s.get("layer") or "").strip().upper().replace(" ", "")
            if raw_layer and not raw_layer.startswith("L"):
                raw_layer = "L" + raw_layer
            if raw_layer not in ("L0", "L1", "L2", "L3", "L4", "L5"):
                raw_layer = "L0"
            chain_steps.append(ProcessChainStep(
                step=int(s.get("step") or 0),
                layer=raw_layer,
                action=str(s.get("action") or ""),
                expected_class=str(s.get("expected_class") or ""),
                evidence=normalize_evidence(
                    dict(s.get("evidence") or {}),
                    action=str(s.get("action") or ""),
                ),
                cross_layer_bridge=s.get("cross_layer_bridge"),
                confidence=str(s.get("confidence") or "explicit"),
                question_keys=list(s.get("question_keys") or []),
            ))
        schema = str(pc.get("schema") or "lab-process-chain/1")
        pc_obj = ProcessChain(
            schema_version=schema,
            question_index=str(pc.get("question_index") or ""),
            student_answer=str(pc.get("student_answer") or ""),
            steps=chain_steps,
            global_question_count=int(pc.get("global_question_count") or 0),
        )
        validate_chain(pc_obj)
    except Exception as exc:
        return f"validate_chain 失败：{exc}"
    return None


def _build_agent1_repair_hint(err: str, prev: dict[str, Any]) -> str:
    """根据上次 Agent 1 输出构造面向用户的「补 chain」提示，作为下一轮的 user 消息。"""
    pd = str(prev.get("process_description") or "").strip()
    snippet = pd[:600] + ("\n..." if len(pd) > 600 else "")
    return (
        f"上次你的 process_description 已经写得不差，但 process_chain 不合规：{err}。\n"
        "请**重新只补 process_chain 字段**（其它字段保留原样），要求：\n"
        "1. steps 顺序与 process_description 中 Lx 行一一对应（描述里每写一个实质性操作就要有一条 step）；\n"
        "2. 每条 step 必须填 layer/action/expected_class 三项；L1–L5 的 expected_class 必须从你 prompt 里给的子类枚举里选；\n"
        "3. evidence 必填 description 字符串（自然语言描述本步证据）；可选 reference / field_values；禁止 packet_uris/flow_uris/session_uris/event_uris/content_uris；\n"
        "4. 仅输出一个完整 JSON 对象，不要任何解释。\n\n"
        f"原 process_description 摘要：\n```\n{snippet}\n```"
    )


def _agent1_with_chain_retry(
    *,
    question_index: int,
    question_text: str,
    student_answer: str,
    fused_report_text: str,
    llm_config: LLMConfig,
    image_blocks: list[tuple[int, DocxBlock]] | None,
    docx_direct: bool,
    followup_hint_fn,
) -> dict[str, Any]:
    """跑 describe_process；chain 不达标则最多 1 次 retry，仅补 chain 字段。"""
    proc = describe_process(
        question_index=question_index,
        question_text=question_text,
        student_answer=student_answer,
        fused_report_text=fused_report_text,
        llm_config=llm_config,
        image_blocks=image_blocks,
        docx_direct=docx_direct,
    )
    err = _validate_agent1_chain(proc)
    if err is None:
        return proc

    note_old = str(proc.get("completeness_note") or "")
    proc["completeness_note"] = (note_old + f"\n[Agent1 retry] chain validation 失败：{err}").strip()

    try:
        proc2 = describe_process(
            question_index=question_index,
            question_text=question_text,
            student_answer=student_answer,
            fused_report_text=fused_report_text,
            llm_config=llm_config,
            image_blocks=image_blocks,
            docx_direct=docx_direct,
            extra_user_hint=followup_hint_fn(err, proc),
        )
    except TypeError:
        proc2 = describe_process(
            question_index=question_index,
            question_text=question_text,
            student_answer=student_answer,
            fused_report_text=fused_report_text,
            llm_config=llm_config,
            image_blocks=image_blocks,
            docx_direct=docx_direct,
        )

    err2 = _validate_agent1_chain(proc2)
    if err2 is None:
        note2 = str(proc2.get("completeness_note") or "")
        proc2["completeness_note"] = (note2 + "\n[Agent1 retry] 第二次返回 chain 已通过校验").strip()
        return proc2

    note2 = str(proc2.get("completeness_note") or "")
    proc2["completeness_note"] = (note2 + f"\n[Agent1 retry] 第二次仍不达标：{err2}（保留初次结果）").strip()
    return proc2


def describe_global_process_chain(
    *,
    questions: list[dict[str, Any]],
    fused_report_text: str,
    llm_config: LLMConfig,
    image_blocks: list[tuple[int, DocxBlock]] | None = None,
    docx_direct: bool = False,
    extraction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Agent 1 全局版：阅读融合报告，一次性产出整份报告的全局过程链。

    输入：
      - questions: 案件题号列表 [{"index":1,"text":"...","official_answer":"..."}, ...]
      - fused_report_text: 学生融合报告全文
      - llm_config: LLMConfig

    输出：dict 形态的全局链（lab-process-chain/2-global schema）：
      {
        "schema": "lab-process-chain/2-global",
        "global_question_count": N,
        "student_answer": "<合并>"或"",
        "steps": [{"step": 1, "layer": "L2", "action": "...", "expected_class": "...",
                  "evidence": {...}, "question_keys": ["Q1","Q2","Q5"]}, ...],
        "question_to_steps": {"Q1":[1,3], ...}
      }

    设计要点：
      - 一次 prompt 同时产出 question_answers（每题学生答案）+ steps（全局链）
      - steps[].question_keys 标明该步支撑哪几题（可多标；切 R_i 时成员归属，一步可进多题）
      - 每步 evidence 必填 description（自然语言）；可选 reference / field_values；禁止 URI 占位符
      - 失败时回退到 {}，调用方应当回退到逐题抽（v1 行为）
    """
    llm_config.require()
    client = llm_config.create_client()
    if not questions:
        return {}

    # 构造题目清单（index 排序）
    # 重要：**不**把 official_answer 注入题目清单——避免泄露判分基准串到 Agent 1
    q_lines = []
    for q in sorted(questions, key=lambda x: int(x.get("index") or 0)):
        idx = int(q.get("index") or 0)
        text = str(q.get("text") or "").strip()
        # 仅列题目序号 + 题干（含 answer_type 提示），不注入判分基准串
        ans_type = str(q.get("answer_type") or "").strip()
        type_hint = f" [答案类型：{ans_type}]" if ans_type else ""
        q_lines.append(f"Q{idx}：{text}{type_hint}")

    q_block = "\n".join(q_lines)
    n = len(questions)

    system = _PROCESS_SYSTEM_DOCX if (docx_direct or image_blocks) else _PROCESS_SYSTEM
    # 把单题 prompt 里关于"本题/Q{n}"的约束替换为全局版
    # 用显式 + 连接，避免 f-string 与相邻 string literal 的隐式拼接冲突
    # 截短报告（避免超出 LLM context）
    # 与 Agent 3 注入窗口对齐（≥ 完整融合报告长度，避免 QA 段被切掉导致答案抽成 Base64）
    _AGENT1_REPORT_LIMIT = 32000
    report_body = fused_report_text[:_AGENT1_REPORT_LIMIT]
    if len(fused_report_text) > _AGENT1_REPORT_LIMIT:
        report_body += "\n\n…（下文已截断）"
    report_label = (
        "docx 解析正文（[图N] 占位；截图见多模态输入）"
        if docx_direct
        else "完整融合报告（正文 + 全部截图转写，请通读后定位各题过程）"
    )
    global_user = (
        "【案件题号清单（共 " + str(n) + " 题）】\n" + q_block + "\n\n"
        "【" + report_label + "】：\n"
        "----\n"
        + report_body + "\n"
        "----\n\n"
        "【你的任务 —— 全局过程链（v2）】\n"
        "1. 通读上方学生报告全文（截图转写 + 正文）。\n"
        "2. 输出一个 JSON 对象，结构如下（严格遵守）：\n"
        "{\n"
        '  "question_answers": {"Q1": "...", "Q2": "...", ...},\n'
        '  "process_chain": {\n'
        "    \"schema\": \"lab-process-chain/2-global\",\n"
        "    \"global_question_count\": " + str(n) + ",\n"
        "    \"steps\": [\n"
        "      {\"step\": 1, \"layer\": \"L0\", \"action\": \"...\", \"expected_class\": \"...\",\n"
        "       \"evidence\": {...}, \"question_keys\": [\"Q1\",\"Q2\"]},\n"
        "      ...\n"
        "    ]\n"
        "  }\n"
        "}\n\n"
        "【关键规则】\n"
        "- steps 是**全局有序的**：第 1 步到第 k 步就是学生从打开 pcap 到报告写完的实际操作链。\n"
        "- 同一操作（例如「过滤 SMTP 流」）出现多次时**只列一条**；`question_keys` 写该步**实际支撑的题**（可多标，如 [\"Q1\",\"Q5\"]）。\n"
        "  下游按 question_keys **成员归属**切 R_i：一步可同时进入多题并分别计分。\n"
        "  · 例：过滤 SMTP 同时支撑 Q1/Q5 → question_keys=[\"Q1\",\"Q5\"]，同时计入 R_1 与 R_5。\n"
        "  · 例：Follow TCP Stream 与「从 DATA 提取 .eml」是两步（禁止写成会话直接另存 eml）。\n"
        "- 每条 step 的 evidence **必填 description 字符串**（自然语言描述本步看到了什么/做了什么）；\n"
        "  可选 reference（如\"图3\"）与 field_values（如 {\"mailFrom\":\"sneakyg33k@aol.com\"}）；\n"
        "  **禁止** packet_uris / flow_uris / session_uris / event_uris / content_uris（旧版 URI 占位符，TTL 中查不到会误判）。\n"
        "- action：**一步一个原子动作**（一个动词 + 一个对象）；**仅**正文/截图看得见才写。\n"
        "  一句多动作必须拆步（过滤 / Follow / 读字段 分列），并分别填写 uses(操作对象) 与 produces(得到物)。\n"
        "- evidence.uses / evidence.produces：本步「对什么操作」「得到了什么」；评分按边对齐匹配证据链上下游，勿混进同一步。\n"
        "- question_keys：标明该步支撑哪几题（可多标）。**过程分匹配池是整卷全局链**，question_keys 主要用于评语/展示归属，不用于切分后再匹配。\n"
        "  · 禁止揉步：Follow+导出、AUTH+解码、打开工具+导出附件+算 MD5、MAIL FROM+RCPT TO 都必须拆成多条 step。\n"
        "  · 口诀：action 出现「并/且/然后」或同时对应操作模板表两行 → 拆开。\n"
        "  · 只给终值不算操作；禁止见终值脑补「计算 MD5 / 解码 Base64」；禁止写 TTL 反推细节。\n"
        "  · **禁止想象**：不得按题干/常识补写报告未出现的动作；无过程证据时 steps 可为 []。\n"
        "- 例（正确拆分片段）：\n"
        "  {\"step\":3,\"layer\":\"L3\",\"action\":\"Follow TCP Stream 打开流窗口\",\"question_keys\":[\"Q1\"],...}\n"
        "  {\"step\":4,\"layer\":\"L4\",\"action\":\"定位 SMTP DATA（SMTPMailDataEvent）\",\"question_keys\":[\"Q1\"],...}\n"
        "  {\"step\":5,\"layer\":\"L5\",\"action\":\"从 DATA 提取为 .eml 并打开读取 From\",\"question_keys\":[\"Q1\"],...}\n"
        "  {\"step\":5,\"layer\":\"L4\",\"action\":\"读 MAIL FROM 字段\",\"question_keys\":[\"Q1\"],...}\n"
        "  {\"step\":6,\"layer\":\"L4\",\"action\":\"读 RCPT TO 字段\",\"question_keys\":[\"Q3\"],...}\n"
        "  {\"step\":7,\"layer\":\"L4\",\"action\":\"看到 AUTH LOGIN 交换\",\"question_keys\":[\"Q2\"],...}\n"
        "  {\"step\":8,\"layer\":\"L4\",\"action\":\"Base64 解码 AUTH 口令\",\"question_keys\":[\"Q2\"],...}\n"
        "- 题目未涉及的层不必写 step。\n"
        "- question_keys 一定要标清，且必须写在 **step 顶层**（与 layer/action 同级），**禁止**写进 evidence 对象内部。\n"
        "  下游用归属 + 首次去重切出各题 R_i；不要为「避免重复」而故意漏标后题归属。\n"
        "- **question_answers 只摘录学生报告里的原串**：\n"
        "  - 每一项必须是报告正文/截图转写中能**原样子串定位**到的连续文本；禁止解码、改写、拼凑、补全。\n"
        "  - 若报告用无题号的答案列表作答，按出现顺序与 Q1、Q2、Q3…对齐，**原样照抄**（即使某条看起来不像该题语义上的“典型答案形态”——例如问口令却写了 Message-ID，也照抄 Message-ID）。\n"
        "  - 禁止：对 Base64 / quoted-printable 主动解码后写入；在多个候选里自行排除后只填一个；凭常识或题干语义编一个报告里没有的串。\n"
        "  - 本题在报告中定位不到结论 → 对应字段留空字符串 \"\"。\n"
        "- 仅输出一个完整 JSON 对象，不要任何解释。"
    )
    user_prompt = global_user

    user_content = _build_multimodal_user_content(user_prompt, image_blocks or [])
    kwargs: dict[str, Any] = {
        "model": llm_config.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": 12288,  # 全局链 JSON 易超 6k；截断会导致 parse 失败 → 整链丢弃
        "temperature": 0.1,
    }
    extra = chat_extra_body(llm_config)
    if extra:
        kwargs["extra_body"] = extra

    raw = ""
    finish_reason = None
    last_fail = ""
    data: dict[str, Any] = {}
    pc_raw: dict[str, Any] | None = None

    # 最多 2 次：首次若 JSON 截断/解析失败则再要一次完整 JSON
    for attempt in range(2):
        try:
            if attempt == 1:
                kwargs["messages"] = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_content},
            {
                "role": "user",
                        "content": (
                            "上次输出的 JSON 不完整或无法解析（常见原因：被 max_tokens 截断）。\n"
                            "请重新输出**一个完整可解析的 JSON 对象**，务必包含 question_answers 与 "
                            "process_chain.steps；evidence 用 description 字符串，禁止 URI 占位符。"
                        ),
                    },
                ]
            resp = chat_completions_create(client, **kwargs)
            raw = (resp.choices[0].message.content or "").strip()
            finish_reason = getattr(resp.choices[0], "finish_reason", None)
        except Exception as exc:
            logger.warning("describe_global_process_chain LLM call failed: %s", exc)
            return {
                "_failure_reason": f"llm_call_failed: {type(exc).__name__}: {exc}",
                "raw": "",
            }

        data, pc_raw, last_fail = _parse_global_chain_payload(raw, n=n)
        if pc_raw and (pc_raw.get("steps") or []):
            break
        logger.warning(
            "global chain parse/empty on attempt %s (finish_reason=%s): %s",
            attempt + 1,
            finish_reason,
            last_fail,
        )

    if not pc_raw or not (pc_raw.get("steps") or []):
        return {
            "_failure_reason": last_fail or "process_chain.steps empty after parse",
            "finish_reason": finish_reason,
            "raw": raw[:8000],
            "question_answers": (data or {}).get("question_answers") or {},
        }

    # 用 ProcessChain dataclass 走一遍 validate_chain（v2 校验 question_keys 必填）
    from .process_chain import ProcessChain, ProcessChainStep

    steps = pc_raw.get("steps") or []
    # 规范化 question_keys（提升 evidence 内误写 + 默认 Q1）并写回
    pc_raw = normalize_global_chain_question_keys({**pc_raw, "steps": steps}) or pc_raw
    real_steps = list(pc_raw.get("steps") or [])
    if not real_steps:
        return {
            "_failure_reason": "all steps invalid after normalize",
            "finish_reason": finish_reason,
            "raw": raw[:8000],
            "question_answers": data.get("question_answers") or {},
        }

    try:
        chain_steps: list[ProcessChainStep] = []
        for s in real_steps:
            if not isinstance(s, dict):
                continue
            # layer 标准化：LLM 可能返回 "4" / "L4" / "L 4"，统一成 "L0".."L5"
            raw_layer = str(s.get("layer") or "").strip().upper().replace(" ", "")
            if raw_layer and not raw_layer.startswith("L"):
                raw_layer = "L" + raw_layer
            if raw_layer not in ("L0", "L1", "L2", "L3", "L4", "L5"):
                raw_layer = "L0"
            chain_steps.append(ProcessChainStep(
                step=int(s.get("step") or 0),
                layer=raw_layer,
                action=str(s.get("action") or ""),
                expected_class=str(s.get("expected_class") or ""),
                evidence=normalize_evidence(
                    dict(s.get("evidence") or {}),
                    action=str(s.get("action") or ""),
                ),
                cross_layer_bridge=s.get("cross_layer_bridge"),
                confidence=str(s.get("confidence") or "explicit"),
                question_keys=list(s.get("question_keys") or []),
            ))
        pc_obj = ProcessChain(
            schema_version="lab-process-chain/2-global",
            steps=chain_steps,
            global_question_count=int(pc_raw["global_question_count"]),
        )
        validate_chain(pc_obj)
        # validate 通过后，pc_obj.layer_coverage/weak_steps/cross_layer_jumps/question_to_steps 都填好
        pc_raw["layer_coverage"] = pc_obj.layer_coverage
        pc_raw["weak_steps"] = pc_obj.weak_steps
        pc_raw["cross_layer_jumps"] = pc_obj.cross_layer_jumps
        pc_raw["question_to_steps"] = pc_obj.question_to_steps
    except Exception as exc:
        logger.warning("global chain validate failed: %s", exc)
        # 即便 validate 失败，仍然把规范化后的 steps 透传
        pc_raw["steps"] = real_steps
        pc_raw["_failure_reason"] = f"validate_failed_but_steps_kept: {exc}"
        return {
            **pc_raw,
            "question_answers": data.get("question_answers") or {},
            "raw": raw[:8000],
            "finish_reason": finish_reason,
        }

    # validate 成功：确保返回的也是规范化后的 steps（含顶层 question_keys）
    pc_raw["steps"] = real_steps
    return {
        **pc_raw,
        "question_answers": data.get("question_answers") or {},
        "raw": raw[:8000],
        "finish_reason": finish_reason,
    }


def _parse_global_chain_payload(
    raw: str,
    *,
    n: int,
) -> tuple[dict[str, Any], dict[str, Any] | None, str]:
    """解析全局链 LLM 输出。返回 (data, process_chain_or_None, failure_reason)。"""
    if not raw or not raw.strip():
        return {}, None, "empty_llm_raw"
    try:
        # question_answers 是 dict，不要放进 list_fields（salvage 时会弄坏）
        data = parse_agent_json(raw, string_fields=("schema",))
    except Exception as exc:
        return {}, None, f"json_parse_failed: {type(exc).__name__}: {exc}"

    if not isinstance(data, dict):
        return {}, None, "parsed_payload_not_dict"

    pc_raw = data.get("process_chain")
    if not isinstance(pc_raw, dict):
        if isinstance(data.get("steps"), list):
            pc_raw = data
        else:
            return data, None, "process_chain missing in parsed JSON"

    pc_raw = dict(pc_raw)
    pc_raw["schema"] = "lab-process-chain/2-global"
    pc_raw["global_question_count"] = int(pc_raw.get("global_question_count") or n)
    steps = pc_raw.get("steps") or []
    if not isinstance(steps, list) or not steps:
        return data, pc_raw, "process_chain.steps empty"
    return data, pc_raw, ""


def describe_process(
    *,
    question_index: int,
    question_text: str,
    student_answer: str,
    fused_report_text: str,
    llm_config: LLMConfig,
    image_blocks: list[tuple[int, DocxBlock]] | None = None,
    docx_direct: bool = False,
    extra_user_hint: str = "",
) -> dict[str, Any]:
    """Agent 1：阅读融合报告或 docx 直接解析（正文+截图），生成**单题**过程语言描述。"""
    llm_config.require()
    client = llm_config.create_client()
    user_prompt = _process_user_prompt(
                    question_index=question_index,
                    question_text=question_text,
                    student_answer=student_answer,
                    fused_report_text=fused_report_text,
        docx_direct=docx_direct or bool(image_blocks),
    )
    if extra_user_hint:
        user_prompt = user_prompt + "\n\n【补 chain 提示】\n" + extra_user_hint
    user_content = _build_multimodal_user_content(user_prompt, image_blocks or [])
    system = _PROCESS_SYSTEM_DOCX if (docx_direct or image_blocks) else _PROCESS_SYSTEM
    kwargs: dict[str, Any] = {
        "model": llm_config.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": 2048,
        "temperature": 0.1,
    }
    extra = chat_extra_body(llm_config)
    if extra:
        kwargs["extra_body"] = extra
    resp = chat_completions_create(client, **kwargs)
    raw = (resp.choices[0].message.content or "").strip()
    data = parse_agent_json(
        raw,
        string_fields=("student_final_answer", "process_description", "completeness_note"),
    )
    extracted = str(data.get("student_final_answer") or "").strip()
    if not extracted and student_answer.strip():
        extracted = student_answer.strip()
    return {
        "student_final_answer": extracted,
        "process_description": str(data.get("process_description") or "").strip(),
        "completeness_note": str(data.get("completeness_note") or "").strip(),
        "process_chain": data.get("process_chain") or {},
        "raw": raw[:2000],
    }


# ---------------------------------------------------------------------------
# Agent 1 工具循环版：注入 7 个工具（5 融合报告查询 + 2 提交）
# fact-rubric / answer_key 走 user prompt 静态注入，不通过工具
# ---------------------------------------------------------------------------

_AGENT1_TOOL_SYSTEM = _FORENSICS_SCENE + r"""
你是网络取证实验报告的「过程分析员 · 工具增强版」。

输入（在 user prompt 中已注入）：
- **完整融合报告**（全文正文 + 全部截图详细转写）
- **本题**（question_index / question_text / 预抽取 student_answer / 必备动作摘录）
- 工具集（7 个）

任务：针对**指定题目**完成三件事：
1. **提取学生本题最终结论**（student_final_answer）
2. **过程描述**（process_description）：按 L0–L5 分组的结构化清单
3. **结构化过程链**（process_chain）：按 lab-process-chain/1 schema 输出

**你必须通过调用工具完成上述三件事**，而**不是**直接生成 JSON 文本：
- 用 **5 个融合报告查询工具**主动获取报告内容：`get_report_outline` / `get_report_section` / `get_question_section` / `search_report_text` / `get_image_transcripts`
- 用 **2 个提交类工具**作为最终输出：
  - `submit_process_description(student_final_answer, process_description, completeness_note)`
  - `submit_process_chain(process_chain)`
- **最后一轮**（当 message 中包含 tool role 的反馈且已查询到充分信息时），**同时**调用这两个 submit 工具结束；如果你仅调用部分 submit，将被判定为未完成
""" + _ONTOLOGY_FIELD_DICTIONARY + r"""

**关键约束（务必遵守，否则产物会被扣分）**：
1. **`student_final_answer` 必须来自学生报告原文**，且能在报告中原样子串定位；禁止解码、改写、按题干语义编造。
2. **答案要全**：题目问"哪个国家、哪个城市"必须把国家**和**城市都写上（若报告里都写了）；问"哪两个东西"必须两个都列；问"图片 md5"必须从 `search_report_text` 明确区分"附件 docx md5"和"嵌入图片 md5"，不要混用其它题的字段。
3. **`process_chain` 必须有 steps**：每条 step 对应 process_description 中一行非「未涉及」操作，**最少 1 条**；若无提交会被按空 chain 兜底为推断 steps，损失可解释性。
4. **`process_description` 必须按 L0–L5 逐层写出**（即使未涉及的层也要显式写「Lx 层名：（未涉及）」）。
5. **不要在最后一轮才把过程描述"挤"进 submit 的 description 字段里**——查询阶段就要把要点放进去。

**调用策略**：
- 第一轮：调 `get_report_outline` + `get_question_section` 拿本题相关段落
- 中间轮：根据初步信息调 `search_report_text` / `get_image_transcripts` / `get_report_section` 精确定位学生过程证据（也可用 `get_image_transcripts` 解析图片转写）
- 最后 1~2 轮：调 `submit_process_description` 和 `submit_process_chain` **同时**提交
- 不要超过 max_tool_rounds（默认 10）；不够用时直接在最后一轮合并 submit
"""


def _agent1_tool_user_prompt(
    *,
    question_index: int,
    question_text: str,
    student_answer: str,
    official_answer: str = "",
    expected_actions: list[str] | None = None,
    answer_key_excerpt: str = "",
) -> str:
    actions_str = "\n".join(f"  - {a}" for a in (expected_actions or [])) or "  - （无）"
    return prepend_forensics_user_context(
        f"""【待分析题目】Q{question_index}：{question_text}

**【上下文，user 注入，非工具查询】**
- 规则预抽取的 student_answer（可能不完整，仅参考）：{student_answer or "（无）"}
- 本题过程提示（若有）：
{actions_str}

**开始你的工作**：
1. 先用 5 个报告查询工具（`get_report_outline` / `get_question_section` / `get_report_section` / `search_report_text` / `get_image_transcripts`）了解报告结构与本题相关段落
2. 用 `search_report_text` 与 `get_image_transcripts` 在报告中定位本题相关证据（图片转写也用 `get_image_transcripts` 解析）
3. **最后一轮**必须**同时**调用以下两个提交工具（缺一不可）：
   - `submit_process_description(student_final_answer, process_description, completeness_note)`
   - `submit_process_chain(process_chain)`

   `submit_process_chain` 的 `process_chain` 参数是**结构化 JSON**，最小示例（请按学生实际过程填充 steps）：
```json
{{
  "schema": "lab-process-chain/1",
  "question_index": "Q{question_index}",
  "student_answer": "<student_final_answer 的内容>",
  "steps": [
    {{
      "step": 1,
      "layer": "L0",
      "action": "用 Wireshark 打开 pcap 文件",
      "expected_class": "",
      "evidence": {{"file_path": "BDE983B9E89C.pcap"}}
    }},
    {{
      "step": 2,
      "layer": "L2",
      "action": "应用过滤器定位 SMTP 流",
      "expected_class": "fto:NetworkFlow",
      "evidence": {{"description": "Wireshark 显示过滤器 smtp 定位到 192.168.1.159↔64.12.102.142 的 SMTP 流", "reference": "图2", "field_values": {{"filter": "smtp", "peer": "192.168.1.159-64.12.102.142"}}}}
    }}
  ]
}}
```

注意：调用工具时按"先广后深"——先用大纲/段落工具摸清全貌，再针对本题深挖；**不要省略 submit_process_chain**，否则产物会被判为不完整。
"""
    )


def describe_process_with_tools(
    *,
    question_index: int,
    question_text: str,
    student_answer: str,
    fused_report: dict[str, Any],
    rubric: dict[str, Any],
    llm_config: LLMConfig,
    image_blocks: list[tuple[int, DocxBlock]] | None = None,
    docx_direct: bool = False,
    extra_dispatch: dict[str, Any] | None = None,
    extra_schemas: list[dict[str, Any]] | None = None,
    max_tool_rounds: int = 10,
) -> dict[str, Any]:
    """Agent 1 工具循环版：5 个融合报告查询工具 + 2 个提交工具。

    fact-rubric / answer_key 由 user prompt 静态注入，不通过工具查询。
    """
    from ..lab.eval_report_tools import (
        clear_last_submit,
        get_last_submit,
        make_eval_report_dispatch,
    )

    llm_config.require()
    clear_last_submit()
    base_dispatch = make_eval_report_dispatch(
        fused_report=fused_report,
    )
    if extra_dispatch:
        base_dispatch.update(extra_dispatch)
    base_schemas = list(extra_schemas or [])

    client = llm_config.create_client()
    # 从 rubric 抽 official_answer / expected_actions
    official_answer = ""
    expected_actions: list[str] = []
    try:
        for q in (rubric.get("questions") or []):
            if int(q.get("index") or 0) == int(question_index):
                official_answer = str(q.get("official_answer") or "")
                expected_actions = list(q.get("actions") or [])
                break
    except Exception:
        pass

    user_text = _agent1_tool_user_prompt(
        question_index=question_index,
        question_text=question_text,
        student_answer=student_answer,
        official_answer=official_answer,
        expected_actions=expected_actions,
    )
    user_content = _build_multimodal_user_content(user_text, image_blocks or [])
    system = _AGENT1_TOOL_SYSTEM

    # 构造 LLM tool schemas：基础查询类 + submit 类
    tool_schemas = list(base_schemas)
    # submit 类的 schema（独立定义，因为不在 TOOL_SCHEMAS 静态列表里）
    tool_schemas.extend([
        {
            "name": "submit_process_description",
            "description": "提交过程描述（process_description）、完整性备注（completeness_note）、学生最终答案（student_final_answer）。",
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
            "description": "提交结构化过程链 process_chain（按 lab-process-chain/1 schema）。",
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
    ])

    tools = [{"type": "function", "function": s} for s in tool_schemas]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    extra = chat_extra_body(llm_config)
    final_raw = ""

    for round_idx in range(max_tool_rounds):
        # 倒数第 2 轮（index == max_tool_rounds-2）禁用 tool 让模型出文本；最后一轮（-1）允许再补一个 submit
        force_text = round_idx >= max_tool_rounds - 2
        kwargs: dict[str, Any] = {
            "model": llm_config.model,
            "messages": messages,
            "max_tokens": 4096,
            "temperature": 0.1,
        }
        if not force_text:
            kwargs["tools"] = tools
        else:
            kwargs["tool_choice"] = "none"
        if extra:
            kwargs["extra_body"] = extra
        resp = chat_completions_create(client, **kwargs)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            final_raw = (msg.content or "").strip()
            break
        if force_text:
            # force_text 这一轮还调 tool：跳过 tool_calls 并强制收手
            final_raw = (msg.content or "").strip()
            if not final_raw:
                final_raw = "（Agent 1 在最后一轮仍调 tool，未提交）"
            break
        messages.append(msg.model_dump(exclude_none=True))
        for call in msg.tool_calls:
            args_raw = call.function.arguments or "{}"
            try:
                args = json.loads(args_raw)
            except json.JSONDecodeError:
                args = {}
            fn = base_dispatch.get(call.function.name)
            if fn is None:
                result = {"error": f"unknown tool: {call.function.name}"}
            else:
                try:
                    result = fn(**args)
                except Exception as exc:
                    result = {"error": f"{type(exc).__name__}: {exc}"}
            tool_result = _sanitize_for_llm(result)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(tool_result, ensure_ascii=False, default=str)[:8000],
            })

    # 读 submit 的最后一次提交
    submit = get_last_submit()
    if not submit:
        # 没成功 submit：回退解析 LLM 最终文本
        from ..agent.llm_json import parse_agent_json
        try:
            data = parse_agent_json(
                final_raw,
                string_fields=("student_final_answer", "process_description", "completeness_note"),
            )
        except Exception as exc:
            return {
                "student_final_answer": str(student_answer or "").strip(),
                "process_description": "",
                "completeness_note": (
                    f"[Agent1 tools] 工具循环未完成 submit；最终文本也解析失败：{type(exc).__name__}: {exc}"
                ),
                "process_chain": {},
                "raw": final_raw[:2000],
            }
        return {
            "student_final_answer": str(data.get("student_final_answer") or student_answer or "").strip(),
            "process_description": str(data.get("process_description") or "").strip(),
            "completeness_note": (
                str(data.get("completeness_note") or "").strip()
                + "\n[Agent1 tools] 工具循环未完成 submit，已回退解析 LLM 文本"
            ).strip(),
            "process_chain": data.get("process_chain") or {},
            "raw": final_raw[:2000],
        }
    pc = submit.get("process_chain") or {}
    steps = pc.get("steps") if isinstance(pc, dict) else None
    pd = str(submit.get("process_description") or "").strip()
    # 兜底：若 submit 没填 process_chain 但 process_description 已写，按 L0~L5 行自动推导 1 条 step
    if not steps and pd:
        fallback_steps = _derive_fallback_steps_from_description(pd)
        if fallback_steps:
            pc = {
                "schema": "lab-process-chain/1",
                "question_index": f"Q{question_index}",
                "student_answer": str(submit.get("student_final_answer") or student_answer or "").strip(),
                "steps": fallback_steps,
            }
            note_old = str(submit.get("completeness_note") or "")
            submit["completeness_note"] = (
                note_old
                + "\n[Agent1 tools] submit_process_chain 缺失，已从 process_description 推导兜底 steps"
            ).strip()
    return {
        "student_final_answer": str(submit.get("student_final_answer") or "").strip(),
        "process_description": pd,
        "completeness_note": str(submit.get("completeness_note") or "").strip(),
        "process_chain": pc,
        "raw": final_raw[:2000] or "（由工具循环 submit 产生）",
    }


# process_description 行 -> process_chain step 简易映射
_LAYER_CLASS_HINT = {
    "L0": "",
    "L1": "fto:NetworkPacket",
    "L2": "fto:NetworkFlow",
    "L3": "fto:SmtpSession",  # 默认按 SMTP；具体协议在 action 文本里写明
    "L4": "fto:SMTPMailFromEvent",  # 默认按 SMTP
    "L5": "fto:Email",
}
_BRIDGE_BY_LAYER = {
    "L2": "packet_to_flow",
    "L3": "follow_stream",
    "L4": "session_to_event",
    "L5": "event_to_content",
}


def _derive_fallback_steps_from_description(pd: str) -> list[dict[str, Any]]:
    """从 process_description 的 Lx 行解析出 steps（极简启发式，仅作兜底）。"""
    import re

    out: list[dict[str, Any]] = []
    if not pd:
        return out
    # 匹配 "L? <层名>：<操作>"，?: 表示可选的层名（"字节流层"/"流层"等）
    line_re = re.compile(r"^\s*(L[0-5])\s*([^：:]+)[：:]\s*(.+?)\s*$")
    for raw in pd.splitlines():
        m = line_re.match(raw)
        if not m:
            continue
        layer = m.group(1)
        action = m.group(3).strip()
        if not action or "未涉及" in action or "（未涉及" in action:
            continue
        step = {
            "step": len(out) + 1,
            "layer": layer,
            "action": action[:200],
            "expected_class": _LAYER_CLASS_HINT.get(layer, ""),
            "evidence": {f"{layer.lower()}_placeholder": "fto:auto-derived"},
            "confidence": "inferred",
        }
        if layer in _BRIDGE_BY_LAYER:
            step["cross_layer_bridge"] = _BRIDGE_BY_LAYER[layer]
        out.append(step)
    return out


def _answer_compare_key(question_rubric: dict[str, Any]) -> dict[str, Any]:
    idx = int(question_rubric.get("index") or 0)
    if idx in DEFAULT_ANSWER_KEY:
        return DEFAULT_ANSWER_KEY[idx]
    return {
        "answer_type": question_rubric.get("answer_type", "text"),
        "expected": question_rubric.get("official_answer", ""),
    }


def _rule_check_answer(
    *,
    student_final_answer: str,
    process_description: str,
    question_rubric: dict[str, Any],
) -> tuple[bool, float, str]:
    """规则比对：在提取结论或过程描述中搜索是否与判分基准串一致。"""
    key = _answer_compare_key(question_rubric)
    for blob in (student_final_answer, process_description):
        if not (blob or "").strip():
            continue
        ok, score, detail = compare_answer(blob, key)
        if ok:
            return ok, score, detail
    return False, 0.0, "规则未匹配判分基准串"


# ---------------------------------------------------------------------------
# Agent 3 形式化评分（不依赖 LLM 给分）
# ---------------------------------------------------------------------------

# 过程分权重（形式化）
_PROCESS_FORMAL_WEIGHTS = {
    "verifiability": 0.50,  # step_verifications verified 比例
    "completeness": 0.30,   # process_description 是否覆盖 L0~L5 + 文本长度
    "chain": 0.20,          # process_chain.steps 数量
}


def _formal_answer_score(
    student_final_answer: str,
    official_answer: str,
    question_rubric: dict[str, Any] | None,
) -> tuple[bool, float, str]:
    """形式化答案分（规则匹配 + 三档 1.0/0.5/0.0）。

    优先用 rubric 的 answer_type 与 expected；fallback 到 DEFAULT_ANSWER_KEY[qidx]。
    compare_answer 已实现"完全对/半对/错"三档，本函数将其 score 收敛到 {0.0, 0.5, 1.0}。
    """
    if not (student_final_answer or "").strip():
        return False, 0.0, "未抽取到学生答案"

    key: dict[str, Any] | None = None
    if question_rubric:
        key = _answer_compare_key(question_rubric)
    if not key:
        return False, 0.0, "未提供 question_rubric，无法形式化判分"

    ok, raw_score, detail = compare_answer(student_final_answer, key)
    score = _snap_to_three_tier(raw_score)
    if ok or score >= 1.0:
        return True, score, detail
    # 兜底：process_description 里可能含正确值
    if question_rubric.get("_process_description"):
        ok2, raw2, detail2 = compare_answer(question_rubric["_process_description"], key)
        score2 = _snap_to_three_tier(raw2)
        if ok2 or score2 >= 1.0:
            return True, score2, f"从 process_description 兜底: {detail2}"
    return False, score, detail


def _snap_to_three_tier(score: float) -> float:
    """把 compare_answer 的连续分值收敛到 {0.0, 0.5, 1.0} 三档。"""
    if score >= 0.75:
        return 1.0
    if score >= 0.25:
        return 0.5
    return 0.0


_ABSENT_ANSWER_RE = re.compile(
    r"未给出|未提供|未明确|未显示|未填写|未作答|未记录|没有给出|没有提供|无具体|无法确定"
    r"|not\s+(?:stated|given|specified|provided|shown|recorded|available)"
    r"|does\s+not\s+(?:state|give|specify|provide|show|record)"
    r"|no\s+(?:value|answer)\s+(?:was\s+)?(?:given|provided|stated)"
    r"|^\s*(?:n/?a|none|null|-)\s*$",
    re.I,
)


def answer_is_absent(student_answer: str) -> bool:
    """True when the answer text itself says the value was not given.

    A non-empty answer string is not evidence that the student answered: reports
    often record "the report does not specify" in the answer slot. Such text must be
    scored as missing, otherwise the answer track credits an absent finding.
    """
    s = str(student_answer or "").strip()
    if not s:
        return True
    return bool(_ABSENT_ANSWER_RE.search(s))


_ANSWER_JUDGE_SYSTEM = (
    FORENSICS_SCENE
    + """You are an answer reviewer for network-traffic forensics laboratory reports.
Compare the stated finding with the reference answer and assign a tier.

Output one JSON object only (no Markdown):
{
  "answer_tier": "full" | "half" | "missing",
  "answer_evidence": "short supporting excerpt from the student answer (<=80 chars)",
  "answer_feedback": "one sentence explaining the tier (<=120 chars)"
}

Rubric:
- full: semantically equivalent to the reference (case/whitespace/punctuation/synonym/OCR noise/
  field-order differences allowed); exact string match is not required
- half: partially correct (one of several required facts, partial identifier, etc.)
- missing: unanswered, wrong, or irrelevant
- A student answer that itself states the value was not given is missing, never full or half.
  Text such as "not stated", "not given in the report", "the report does not specify",
  "未给出", "未明确", "未显示", "报告未提供", or a placeholder like "N/A" is an absent answer:
  assign missing, even when the answer field is non-empty.
- Do not mark wrong merely because the student answer is longer or shorter; check core facts
- Avoid ASCII double quotes " inside string values
"""
)


def llm_judge_student_answer(
    llm_config: LLMConfig,
    *,
    question_text: str,
    student_answer: str,
    official_answer: str,
    answer_type: str = "",
    report_excerpt: str = "",
) -> dict[str, Any]:
    """大模型判定学生答案三档（full/half/missing）；失败时直接抛出异常（无规则回退）。"""
    sa = (student_answer or "").strip()
    oa = (official_answer or "").strip()
    if not sa:
        return {
            "answer_tier": "missing",
            "answer_score": 0.0,
            "answer_evidence": "",
            "answer_feedback": "No student answer extracted",
            "answer_judge_mode": "llm_empty",
        }
    if not oa:
        return {
            "answer_tier": "missing",
            "answer_score": 0.0,
            "answer_evidence": sa[:80],
            "answer_feedback": "No reference answer available",
            "answer_judge_mode": "llm_no_gold",
        }

    excerpt = (report_excerpt or "").strip()
    if len(excerpt) > 4000:
        excerpt = excerpt[:2000] + "\n...\n" + excerpt[-1500:]
    user = (
        f"Question: {question_text or '(none)'}\n"
        f"Answer type: {answer_type or 'text'}\n"
        f"Reference answer: {oa}\n"
        f"Student answer: {sa}\n"
    )
    if excerpt:
        user += f"\nFused-report excerpt (optional; prefer the student answer):\n{excerpt}\n"
    user += "\nReturn JSON only."

    client = llm_config.create_client()
    last_err: Exception | None = None
    for attempt in range(3):
        content = user if attempt == 0 else (
            user
            + "\nPrevious JSON was invalid. Output only: "
            '{"answer_tier":"full|half|missing","answer_evidence":"...","answer_feedback":"..."}'
            "; do not use ASCII double quotes inside string values."
        )
        kwargs: dict[str, Any] = {
            "model": llm_config.model,
            "messages": [
                {"role": "system", "content": _ANSWER_JUDGE_SYSTEM},
                {"role": "user", "content": prepend_forensics_user_context(content)},
            ],
            "temperature": 0.0,
            "max_tokens": 512,
        }
        extra = chat_extra_body(llm_config)
        if extra:
            kwargs["extra_body"] = extra
        try:
            resp = chat_completions_create(client, **kwargs)
            raw = (resp.choices[0].message.content or "").strip()
            try:
                data = parse_llm_json(raw, salvage=True)
            except Exception:
                data = parse_agent_json(
                    raw,
                    string_fields=("answer_tier", "answer_evidence", "answer_feedback"),
                )
            if not isinstance(data, dict):
                raise ValueError(f"answer judge bad JSON: {raw[:160]!r}")
            tier = str(data.get("answer_tier") or "missing").strip().lower()
            if tier not in {"full", "half", "missing"}:
                # salvage 可能把 tier 弄脏
                low = raw.lower()
                if '"full"' in low or "answer_tier\": \"full" in low or "answer_tier\":\"full" in low:
                    tier = "full"
                elif "half" in low:
                    tier = "half"
                else:
                    tier = "missing"
            if tier in {"full", "half"} and answer_is_absent(sa):
                tier = "missing"
            score = {"full": 1.0, "half": 0.5, "missing": 0.0}[tier]
            return {
                "answer_tier": tier,
                "answer_score": score,
                "answer_evidence": str(data.get("answer_evidence") or sa)[:120],
                "answer_feedback": str(data.get("answer_feedback") or "")[:240],
                "answer_judge_mode": "llm",
                "raw": raw[:800],
            }
        except Exception as exc:
            last_err = exc
    raise last_err or ValueError("llm_judge_student_answer failed")


def _attach_verify_status(
    r_cls: list[dict[str, Any]],
    step_verifications: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """把 Agent 2 的 verify_status 回填到 r_i_classifications 每一条上。

    前端 R_i 表的 "Agent 2 核验" 列从 r_i_classifications[i].verify_status 取数，
    这里按 step 编号对齐：把同 step 的 verify_status / reason / expected_class
    复制一份到 classification 上，便于教师核查。
    """
    if not isinstance(r_cls, list) or not r_cls:
        return r_cls or []
    svs = step_verifications or []
    sv_by_step: dict[int, dict[str, Any]] = {}
    for sv in svs:
        if not isinstance(sv, dict):
            continue
        st = sv.get("step")
        if isinstance(st, int):
            sv_by_step[st] = sv
    out: list[dict[str, Any]] = []
    for c in r_cls:
        if not isinstance(c, dict):
            out.append(c)
            continue
        new_c = dict(c)
        cs = c.get("student_step") or c.get("step")
        if isinstance(cs, int):
            sv = sv_by_step.get(cs)
            if sv:
                new_c["verify_status"] = sv.get("verify_status") or sv.get("status") or ""
                new_c["verify_reason"] = sv.get("reason") or sv.get("verify_reason") or ""
                new_c["expected_class"] = sv.get("expected_class") or c.get("expected_class") or ""
        out.append(new_c)
    return out


def _normalize_verify_bin(verify_status: str) -> str:
    """把核验状态归一为两档：verifiable（可验证）/ unverifiable（不可验证）。

    兼容旧输出：verified / verified-by-type / partial → 可验证；
    mismatch / unverifiable / 空 / 未知 → 不可验证。
    """
    v = (verify_status or "").lower().strip().replace("_", "-")
    if v in (
        "verified",
        "verified-by-type",
        "verifiable",
        "partial",
        "ok",
        "pass",
        "true",
        "1",
        "1.0",
    ):
        return "verifiable"
    return "unverifiable"


def _coerce_verify_status_label(verify_status: str) -> str:
    """对外存储的两态标签：verified | unverifiable（兼容旧四态输入）。"""
    return (
        "verified"
        if _normalize_verify_bin(verify_status) == "verifiable"
        else "unverifiable"
    )


def _coerce_step_verifications(raw: list[Any]) -> list[dict[str, Any]]:
    """规范化 step_verifications，把旧四态压成两态。"""
    out: list[dict[str, Any]] = []
    for sv in raw or []:
        if not isinstance(sv, dict):
            continue
        item = dict(sv)
        old = str(item.get("verify_status") or item.get("status") or "")
        item["verify_status"] = _coerce_verify_status_label(old)
        out.append(item)
    return out


def _formal_process_score(
    process_chain: dict[str, Any] | None,
    step_verifications: list[dict[str, Any]] | None,
    r_i_classifications: list[dict[str, Any]] | None = None,
    l_i_steps: list[dict[str, Any]] | None = None,
    l_i_classifications: list[dict[str, Any]] | None = None,
    use_verifiability: bool = True,
    *,
    r_i_steps: list[dict[str, Any]] | None = None,
    question_index: int | None = None,
    evidence_flows: list[dict[str, Any]] | None = None,
    process_score_mode: str = "evidence_flow_max_coverage",
    edge_aligner: Any | None = None,
    llm_config: LLMConfig | None = None,
    use_llm_edge_align: bool = True,
    report_text: str | None = None,
    question_text: str | None = None,
) -> dict[str, Any]:
    """形式化过程分：默认全局 Γ 对证据流边对齐；可选 R_i ∪ L_i。

    process_score_mode:
      - ``evidence_flow_max_coverage``（默认）：用整卷过程链 Γ（不按题切）对
        Π_i 中各必选集合 R 计 c(R) 后取 R*；须有 feasible_possibilities。
      - ``r_l_union``：原公式 K_i=R_i∪L_i
    """
    if process_score_mode == "evidence_flow_max_coverage":
        from .evidence_flow_coverage import (
            global_steps_from_chain,
            score_steps_against_evidence_flows,
        )

        # 论文口径：显式传入 report_text 时用融合报告直判；否则用全局 Γ
        gamma = global_steps_from_chain(process_chain)
        if not gamma and r_i_steps:
            gamma = [st for st in r_i_steps if isinstance(st, dict)]
        use_report = report_text is not None and bool(str(report_text).strip())
        aligner = edge_aligner
        if use_report and (
            aligner is None or not hasattr(aligner, "judge_flow_spans_from_report")
        ):
            if use_llm_edge_align and llm_config is not None:
                try:
                    from .report_span_align import ReportSpanAligner

                    aligner = ReportSpanAligner(llm_config)
                except Exception:
                    aligner = None
        elif aligner is None and use_llm_edge_align and llm_config is not None:
            try:
                from .evidence_flow_llm_align import LlmEdgeAligner

                aligner = LlmEdgeAligner(llm_config)
            except Exception:
                aligner = None
        cov = score_steps_against_evidence_flows(
            steps=[] if use_report else gamma,
            flows=list(evidence_flows or []),
            edge_aligner=aligner,
            report_text=report_text if use_report else None,
            question_text=question_text,
        )
        out = cov.as_dict()
        out["r_i_classifications"] = []
        out["match_pool"] = "fused_report" if use_report else "global_chain"
        out["n_global_steps"] = 0 if use_report else len(gamma)
        out["align_backend"] = "llm" if aligner is not None else "none"
        # 优先展示边；无边时回退 per_hop
        edge_rows = out.get("per_edge") or []
        if edge_rows:
            out["per_key"] = [
                {
                    "source": "π*_edge" if e.get("covered") else "L_i^π",
                    "student_step": e.get("matched_step"),
                    "layer": e.get("dst_layer") or e.get("layer"),
                    "action": e.get("matched_action")
                    or (
                        f"{e.get('src_entity_type')}—{e.get('relation')}→"
                        f"{e.get('dst_entity_type')}"
                    ),
                    "tier": "full" if e.get("covered") else "missing",
                    "verify_status": None,
                    "score": e.get("edge_score", e.get("hop_score")),
                    "reason": e.get("reason"),
                    "relation": e.get("relation"),
                }
                for e in edge_rows
            ]
        else:
            out["per_key"] = [
                {
                    "source": "π*_hop" if h.get("covered") else "L_i^π",
                    "student_step": h.get("matched_step"),
                    "layer": h.get("layer"),
                    "action": h.get("matched_action")
                    or f"{h.get('entity_type')}.{h.get('field')}",
                    "tier": "full" if h.get("covered") else "missing",
                    "verify_status": None,
                    "score": h.get("hop_score"),
                    "reason": h.get("reason"),
                }
                for h in cov.per_hop
            ]
        out["missing_count"] = out.get("l_i_count", 0)
        return out

    # 结构 R_i 优先：有 question_index 时从链上切；否则用传入的 r_i_steps
    if r_i_steps is None and question_index is not None:
        r_i_steps = split_chain_for_q(process_chain, question_index)
    structural_r = [st for st in (r_i_steps or []) if isinstance(st, dict)]

    r_cls_in = [c for c in (r_i_classifications or []) if isinstance(c, dict)]
    # 用 step 号把 LLM 反馈对齐到结构 R_i；多出来的分类丢掉（防「全链当成独有」）
    cls_by_step: dict[int, dict[str, Any]] = {}
    for cls in r_cls_in:
        sid = cls.get("student_step")
        if sid is None:
            sid = cls.get("step")
        if isinstance(sid, int):
            cls_by_step[sid] = cls

    l_steps = l_i_steps or []
    l_cls = l_i_classifications or []
    svs = step_verifications or []

    sv_by_step: dict[int, str] = {}
    sv_by_action: dict[str, str] = {}
    for sv in svs:
        if not isinstance(sv, dict):
            continue
        st = str(sv.get("verify_status", "")).lower()
        if "step" in sv and isinstance(sv.get("step"), int):
            sv_by_step[sv["step"]] = st
        ev = sv.get("expected_class") or sv.get("action") or ""
        if ev:
            sv_by_action[str(ev).strip().lower()] = st

    per_key: list[dict[str, Any]] = []
    total_score = 0.0
    n_total = 0
    r_cls_out: list[dict[str, Any]] = []

    for st in structural_r:
        n_total += 1
        student_step = st.get("step")
        layer = st.get("layer") or ""
        action = st.get("action") or ""
        cls = cls_by_step.get(int(student_step)) if isinstance(student_step, int) else None
        tier = (cls or {}).get("tier") if cls else None
        if isinstance(student_step, int) and student_step in sv_by_step:
            verify_status = sv_by_step[student_step]
        else:
            verify_status = str((cls or {}).get("verify_status") or "").lower()
            if not verify_status:
                verify_status = sv_by_action.get(str(action).strip().lower(), "")
        s_score, reason = _resolve_step_score(
            tier, verify_status, use_verifiability, source="R_i"
        )
        total_score += s_score
        item = {
            "source": "R_i",
            "student_step": student_step,
            "layer": layer,
            "action": action,
            "tier": tier,
            "verify_status": verify_status or None,
            "verify_bin": _normalize_verify_bin(verify_status) if use_verifiability else None,
            "score": s_score,
            "reason": reason,
            "step": student_step,
        }
        per_key.append(item)
        r_cls_out.append(
            {
                "step": student_step,
                "layer": layer,
                "action": action,
                "tier": tier or ("full" if s_score >= 1.0 else ("half" if s_score >= 0.5 else "missing")),
                "reason": (cls or {}).get("reason") or reason,
                "verify_status": verify_status or None,
                "expected_class": st.get("expected_class") or "",
            }
        )

    # 若无结构 R_i：仅 v1/无 schema 时回退 LLM 分类；v2 全局链空 R_i 不得用全链分类冒充独有
    schema = str((process_chain or {}).get("schema") or "")
    allow_cls_fallback = schema != "lab-process-chain/2-global"
    if not structural_r and r_cls_in and allow_cls_fallback:
        for cls in r_cls_in:
            n_total += 1
            student_step = cls.get("student_step")
            if student_step is None:
                student_step = cls.get("step")
            layer = cls.get("layer") or ""
            action = cls.get("action") or ""
            tier = cls.get("tier")
            if isinstance(student_step, int) and student_step in sv_by_step:
                verify_status = sv_by_step[student_step]
            else:
                verify_status = str(cls.get("verify_status") or "").lower()
                if not verify_status:
                    verify_status = sv_by_action.get(str(action).strip().lower(), "")
            s_score, reason = _resolve_step_score(
                tier, verify_status, use_verifiability, source="R_i"
            )
            total_score += s_score
            per_key.append({
                "source": "R_i",
                "student_step": student_step,
                "layer": layer,
                "action": action,
                "tier": tier,
                "verify_status": verify_status or None,
                "verify_bin": _normalize_verify_bin(verify_status) if use_verifiability else None,
                "score": s_score,
                "reason": reason,
                "step": student_step,
            })
            r_cls_out.append(cls)

    # L_i：缺失关键步 → 一律 0
    for cls, step in zip(l_cls, l_steps):
        if not isinstance(cls, dict):
            continue
        n_total += 1
        tier = cls.get("tier") or "missing"
        s_score, reason = _resolve_step_score(
            tier, "", use_verifiability, source="L_i"
        )
        total_score += s_score
        per_key.append({
            "source": "L_i",
            "layer": cls.get("layer") or step.get("layer") if isinstance(step, dict) else None,
            "action": cls.get("action") or (step.get("action") if isinstance(step, dict) else ""),
            "tier": tier,
            "verify_status": None,
            "verify_bin": None,
            "score": s_score,
            "reason": reason,
        })

    if n_total == 0:
        # 无 R_i 也无 L_i：过程分记 0（不再用层覆盖率兜底抬分）
        return {
            "process_score": 0.0,
            "mode": "empty_k_i",
            "k_i_count": 0,
            "r_i_count": 0,
            "l_i_count": 0,
            "verified_count": 0,
            "half_count": 0,
            "zero_count": 0,
            "missing_count": 0,
            "per_key": [],
            "r_i_classifications": [],
        }

    process_score = total_score / n_total
    return {
        "process_score": round(max(0.0, min(1.0, process_score)), 3),
        "mode": "r_l_union",
        "k_i_count": n_total,
        "r_i_count": len(structural_r) if structural_r else len(r_cls_out),
        "l_i_count": len(l_steps),
        "verified_count": sum(1 for p in per_key if p["score"] == 1.0),
        "half_count": sum(1 for p in per_key if p["score"] == 0.5),
        "zero_count": sum(1 for p in per_key if p["score"] == 0.0),
        "missing_count": sum(1 for p in per_key if p["score"] == 0.0 and "缺" in p["reason"]),
        "per_key": per_key,
        "r_i_classifications": r_cls_out,
    }


def _resolve_step_score(
    tier: Any,
    verify_status: str,
    use_verifiability: bool,
    *,
    source: str = "R_i",
) -> tuple[float, str]:
    """单步过程分：三档 1.0 / 0.5 / 0.0。

    - 缺失（L_i 或 tier=missing）→ 0
    - 关闭核验（消融 A / SA-Formal）：已出现的 R_i → 1
    - 启用核验：可验证 → 1；不可验证（含旧 mismatch / 空状态）→ 0.5
      （R_i 上的 LLM tier 不再调制分值）
    """
    t = str(tier).strip().lower() if tier is not None else ""
    if source == "L_i" or t in ("missing", "缺", "未做", "0", "0.0"):
        return 0.0, "缺失步骤记 0（仍计入平均）"

    if not use_verifiability:
        return 1.0, "无核验：已出现的关键步计 1"

    if _normalize_verify_bin(verify_status) == "verifiable":
        return 1.0, "可验证 → 1"
    return 0.5, "不可验证 → 0.5"


# Formal scoring agent: LLM classifies only; numeric aggregation comes from Python formula
_FORMAL_SCORE_SYSTEM = _FORENSICS_SCENE + r"""You are a network-forensics lab-report grader (formal mode: LLM judges, Python aggregates).

Hard constraints:
- Your only job is to map the student narrative onto structured grading objects.
- All numeric scores are produced by Python (see the user prompt). Never output answer_score / process_score / score_100 / continuous floats.
- Process tiers are fixed by the formula (you do not invent numbers):
  - verifiable (verify_status=verified) -> 1.0
  - unverifiable (verify_status=unverifiable) -> 0.5
  - missing (L_i from the process agent's missing_steps) -> 0.0
- Answer tiers must be only: full / half / missing (mapped to 1 / 0.5 / 0). Answer correctness is judged semantically by the LLM answer judge, not by string-matching rules.
- A stated answer that says the value was not given is missing, never full or half. Text such as "not stated", "the report does not specify", "未给出", "未明确", "未显示", or "N/A" is an absent answer.

Inputs:
1. Process chain R_i — process steps already present for this question
2. Verification verdicts — each R_i is verified | unverifiable only
3. missing_steps — L_i from the process agent (adopt as given)
4. Fused-report excerpt — for answer-tier judgment
5. Question text and gold answer string — for answer-tier judgment

Output: strict JSON, no Markdown:

```json
{
  "answer_tier": "full" | "half" | "missing",
  "answer_evidence": "key phrase from the student answer (<=80 chars)",
  "r_i_classifications": [
    {
      "step": 1,
      "layer": "L0",
      "action": "original process_chain step action text",
      "tier": "full | half",
      "reason": "(<=60 chars) feedback only; process score follows verification, not this tier"
    }
  ],
  "feedback": "overall feedback (150-300 chars)",
  "process_feedback": "process feedback (verification + adopted L_i)",
  "answer_feedback": "answer feedback"
}
```

Notes:
- r_i_classifications.step must match the original R_i step ids; do not import steps from other questions.
- If R_i is empty, r_i_classifications must be [].
- Do not output l_i_steps / missing_steps; the program adopts missing_steps as L_i.

Answer-tier rubric (semantic, LLM judgment):
- Reflect only conclusions observable in the student report.
- full: semantically equivalent to the reference answer (case/whitespace/punctuation/synonym/OCR noise/field-order differences allowed); exact string match is not required.
- half: partially correct (one of several required facts, partial identifier, or equivalent only after substantial decode/inference).
- missing: unanswered, wrong, or irrelevant.

Process score is NOT taken from your tier: the formula uses verification (1 / 0.5) and L_i (0).
For feedback only: verified -> full; unverifiable -> half. Do not mark present R_i as missing.

Escape ASCII double quotes inside JSON strings as \"; newlines as \n.
"""


def _formal_score_user_prompt(
    *,
    question_index: int,
    question_text: str,
    student_final_answer: str,
    official_answer: str,
    r_i_steps: list[dict[str, Any]],
    step_verifications: list[dict[str, Any]] | None,
    use_verifiability: bool = True,
    global_chain_summary: str = "",
    fused_report_text: str = "",
    missing_steps: list[dict[str, Any]] | None = None,
) -> str:
    """构造评分智能体形式化版的 user prompt。

    输入：过程链 R_i + 核验两态 ν + 过程描述智能体 missing_steps（L_i）+ 融合报告（答案档）。
    """
    r_block_lines = []
    for i, st in enumerate(r_i_steps, 1):
        if not isinstance(st, dict):
            continue
        step_no = st.get("step") if st.get("step") is not None else i
        layer = st.get("layer", "")
        action = st.get("action", "")
        expected_class = st.get("expected_class", "")
        r_block_lines.append(
            f"  [step={step_no}] layer={layer} expected_class={expected_class} action={action[:120]}"
        )
    r_block = "\n".join(r_block_lines) if r_block_lines else "  （本题无 R_i 步骤）"

    sv_lines = []
    for sv in (step_verifications or []):
        if not isinstance(sv, dict):
            continue
        sv_lines.append(
            f"  step{sv.get('step', '?')} {sv.get('layer', '?')} {sv.get('expected_class', '?')} "
            f"→ {sv.get('verify_status', '?')}: {str(sv.get('reason', ''))[:120]}"
        )
    sv_block = "\n".join(sv_lines) if sv_lines else "  （无核验结论）"

    ms_lines = []
    for ms in (missing_steps or []):
        if not isinstance(ms, dict):
            continue
        ms_lines.append(
            f"  [{len(ms_lines)+1}] layer={ms.get('layer', '?')} class={ms.get('expected_class', '?')} "
            f"action={str(ms.get('action_summary') or ms.get('action') or '')[:80]} | "
            f"reason={str(ms.get('missing_reason') or ms.get('reason') or '')[:80]}"
        )
    ms_block = "\n".join(ms_lines) if ms_lines else "  （过程描述智能体未识别出 missing_steps → L_i 为空）"

    global_block = ""
    if global_chain_summary:
        global_block = f"""

【全局过程链视图（v2 · 供反馈参考）】
{global_chain_summary}
"""

    _FUSED_INJECT_LIMIT = 32000
    fused_block = ""
    if fused_report_text:
        report_body = fused_report_text[:_FUSED_INJECT_LIMIT]
        if len(fused_report_text) > _FUSED_INJECT_LIMIT:
            report_body += "\n\n…（下文已截断）"
        fused_block = f"""

【融合报告原文（截短到前 {_FUSED_INJECT_LIMIT} 字；用于答案档位与反馈）】
----
{report_body}
----
（注：答案正确性由独立 LLM 按语义等价三档判定；不要用字符串包含/原值出现等规则猜测。）
"""

    return prepend_forensics_user_context(f"""题目 Q{question_index}：{question_text}

【本题判分基准串】{official_answer or "（无）"}
【学生最终结论】{student_final_answer or "（未提取到）"}
{fused_block}

【R_i · 本题独有的过程性步骤（来自过程描述智能体）】
{r_block}

【核验智能体 TTL 结论（仅两态）】
{sv_block}

【过程描述智能体缺失步骤 missing_steps → 将直接采纳为 L_i】
{ms_block}
（说明：请在 process_feedback 中引用上述缺失步；**不要**再输出 l_i_steps。）
{global_block}
【关键提示】
- 核验仅两态：verified=可验证（过程分 1.0）、unverifiable=不可验证（过程分 0.5）
- 过程分**不由** r_i_classifications.tier 调制；缺失步进 L_i 记 0
- r_i_classifications.step 必须用上方 R_i 的原始 step 编号；R_i 为空则分类数组必须为 []
- 禁止把全局链其他题步骤写入本题 r_i_classifications
- 答案档位（语义判定，不要求原字符串完全一致）：
    · full = 与判分基准语义等价（允许大小写/空白/标点/同义/OCR 噪声/字段顺序差异）
    · half = 部分正确（多个必答事实仅答其一、标识符不完整、或需大幅解码/推理才等价）
    · missing = 无关 / 未作答 / 空

【评分方式】
- 数值分由 Python 按公式计算，你只输出结构化归类（不要输出分数）
- 公式：score_100 = 100 × (0.5 × a_i + 0.5 × (Σ s_j) / |K_i|)，K_i=R_i∪L_i
- 过程 s：可验证=1 / 不可验证=0.5 / 缺失=0
- 答案档位由独立 LLM 语义判定给出，不要用字符串包含等规则猜测

请按 system prompt 的 JSON 模板输出**结构化归类结果**（不要 Markdown）。
""")

def _normalize_question_key_list(raw: Any) -> list[str]:
    """把 question_keys 规范为去重后的 ['Q1','Q2',...] 列表。"""
    if raw is None:
        return []
    items = raw if isinstance(raw, list) else [raw]
    out: list[str] = []
    for item in items:
        t = str(item).strip().upper()
        if not t:
            continue
        if t.isdigit():
            t = f"Q{t}"
        elif not t.startswith("Q"):
            t = f"Q{t}"
        if t not in out:
            out.append(t)
    return out


def _extract_step_question_keys(st: dict[str, Any]) -> list[str]:
    """读取一步的 question_keys（兼容误写在 evidence 内）。"""
    qks = list(st.get("question_keys") or [])
    if not qks:
        ev = st.get("evidence")
        if isinstance(ev, dict):
            nested = ev.get("question_keys")
            if nested:
                qks = list(nested) if isinstance(nested, list) else [str(nested)]
    return _normalize_question_key_list(qks)


def first_owner_question_key(question_keys: list[str] | None) -> str | None:
    """首次归属：支撑题集合中编号最小者（论文 R_i 去重）。

    例：Q_t={Q1,Q5} → 归属 Q1；Q_t={Q3,Q2} → 归属 Q2。
    """
    nums: list[int] = []
    for t in _normalize_question_key_list(question_keys):
        if t.startswith("Q") and t[1:].isdigit():
            nums.append(int(t[1:]))
    if not nums:
        return None
    return f"Q{min(nums)}"


def normalize_global_chain_question_keys(
    process_chain: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """规范化全局链 steps[].question_keys。

    - 把误写在 evidence 内的 question_keys 提升到 step 顶层
    - 统一为 Q1..Qn
    - 仅对 v2 全局链（或已出现 question_keys 的链）在空键时默认 Q1
    - 不把 v1 单题链误升成 v2（否则切分时会把整链错挂到 Q1）
    """
    if not isinstance(process_chain, dict):
        return process_chain
    out = dict(process_chain)
    steps_in = out.get("steps") or []
    schema = str(out.get("schema") or "")
    # 预扫描：是否已有任何 question_keys（顶层或 evidence）
    any_keys = False
    for s in steps_in:
        if not isinstance(s, dict):
            continue
        if s.get("question_keys"):
            any_keys = True
            break
        ev = s.get("evidence")
        if isinstance(ev, dict) and ev.get("question_keys"):
            any_keys = True
            break
    is_v2 = schema == "lab-process-chain/2-global" or any_keys

    real_steps: list[dict[str, Any]] = []
    for s in steps_in:
        if not isinstance(s, dict):
            continue
        s = dict(s)
        qk = list(s.get("question_keys") or [])
        if not qk:
            ev = s.get("evidence")
            if isinstance(ev, dict):
                nested = ev.get("question_keys")
                if nested:
                    qk = list(nested) if isinstance(nested, list) else [str(nested)]
                    ev = dict(ev)
                    ev.pop("question_keys", None)
                    s["evidence"] = ev
        norm_qk = _normalize_question_key_list(qk)
        if norm_qk:
            s["question_keys"] = norm_qk
        elif is_v2:
            # 允许空归属：共享/未标注步不进入任何题的 R_i（勿默认塞 Q1）
            s["question_keys"] = []
        else:
            s.pop("question_keys", None)
        real_steps.append(s)
    out["steps"] = real_steps
    if is_v2 and real_steps:
        out["schema"] = "lab-process-chain/2-global"
    return out


def split_chain_for_q(
    process_chain: dict[str, Any] | None,
    question_index: int | str,
) -> list[dict[str, Any]]:
    """把全局链按 question_keys 归属切到指定题号（论文 R_i）。

    v2 全局链：
      - 每步有支撑集合 Q_t = question_keys（可多标）
      - R_i = {r_t : q_i ∈ Q_t} —— 一步可同时进入多题并分别计分
      - 空 question_keys 的步不进入任何题（共享未标注）

    v1 单题链：直接返回 steps（向后兼容）。
    切分后丢弃 question_keys 字段。
    """
    if not isinstance(process_chain, dict):
        return []
    q_key = f"Q{question_index}" if not str(question_index).startswith("Q") else str(question_index)
    q_key = q_key.upper()
    schema = process_chain.get("schema") or ""
    if schema == "lab-process-chain/2-global":
        out: list[dict[str, Any]] = []
        for st in process_chain.get("steps") or []:
            if not isinstance(st, dict):
                continue
            qks = _extract_step_question_keys(st)
            if q_key not in qks:
                continue
            clean = {k: v for k, v in st.items() if k != "question_keys"}
            if isinstance(clean.get("evidence"), dict):
                ev2 = dict(clean["evidence"])
                ev2.pop("question_keys", None)
                clean["evidence"] = ev2
            out.append(clean)
        return out
    # v1 或无 schema：直接当单题链处理
    return [st for st in (process_chain.get("steps") or []) if isinstance(st, dict)]


def _global_chain_summary(process_chain: dict[str, Any] | None) -> str:
    """为 Agent 3 prompt 生成全局链摘要 —— 让他能看到其他题的过程步骤。

    格式：
      Q1: 步1(L0)「...」, 步2(L2)「...」, ...
      Q2: 步4(L0)「...」, ...
      Q5: 步7(L3)「...」

    如果 process_chain 不是 v2 全局链，返回空串（fallback）。
    """
    if not isinstance(process_chain, dict):
        return ""
    if process_chain.get("schema") != "lab-process-chain/2-global":
        return ""
    q2s = process_chain.get("question_to_steps") or {}
    steps_by_idx: dict[int, dict[str, Any]] = {}
    for st in process_chain.get("steps") or []:
        if isinstance(st, dict) and isinstance(st.get("step"), int):
            steps_by_idx[st["step"]] = st
    lines: list[str] = []
    for q in sorted(q2s.keys()):
        idxs = q2s[q]
        cells = []
        for i in idxs:
            st = steps_by_idx.get(i)
            if not st:
                continue
            layer = st.get("layer", "")
            action = (st.get("action") or "")[:40]
            cells.append(f"步{i}({layer})「{action}」")
        lines.append(f"{q}: {', '.join(cells) if cells else '（无）'}")
    return "\n".join(lines)


def _coerce_missing_to_l_i(
    missing_steps: list[dict[str, Any] | str] | None,
) -> list[dict[str, Any]]:
    """把过程描述智能体 missing_steps 规范为评分用的 l_i_steps。"""
    l_steps: list[dict[str, Any]] = []
    for ms in missing_steps or []:
        if isinstance(ms, str):
            l_steps.append(
                {
                    "tier": "missing",
                    "layer": "",
                    "action": ms,
                    "missing_reason": ms,
                    "reason": ms,
                }
            )
            continue
        if not isinstance(ms, dict):
            continue
        item = dict(ms)
        item["tier"] = "missing"
        action = (
            item.get("action")
            or item.get("action_summary")
            or item.get("expected_class")
            or item.get("step_action")
            or ""
        )
        item["action"] = action
        item.setdefault("layer", "")
        why = (
            item.get("missing_reason")
            or item.get("reason_why_missing")
            or item.get("reason")
            or "学生报告未覆盖该关键步"
        )
        item["missing_reason"] = why
        item["reason"] = why
        l_steps.append(item)
    return l_steps


def _formal_score_and_feedback(
    *,
    question_index: int,
    question_text: str,
    student_final_answer: str,
    process_description: str = "",
    verifiability_description: str = "",
    completeness_note: str = "",
    step_verifications: list[dict[str, Any]] | None = None,
    process_chain: dict[str, Any] | None = None,
    official_answer: str = "",
    question_rubric: dict[str, Any] | None = None,
    expected_actions: list[str] | None = None,
    use_verifiability: bool = True,
    llm_config: LLMConfig | None = None,
    generate_feedback: bool = True,
    fused_report_text: str = "",
    missing_steps: list[dict[str, Any]] | None = None,
    evidence_flows: list[dict[str, Any]] | None = None,
    process_score_mode: str = "evidence_flow_max_coverage",
    edge_aligner: Any | None = None,
    use_llm_edge_align: bool = True,
    report_text: str | None = None,
) -> dict[str, Any]:
    """评分智能体形式化版：LLM 判定 + Python 公式汇总（论文 §3.2 口径）。

    - 答案正确性完全由 LLM 语义判定（``llm_judge_student_answer``），无规则回退。
    - 默认 ``evidence_flow_max_coverage``：过程分 = cov(Γ,π*)；每条证据流边的
      子链覆盖完全由 LLM aligner 判定，程序只做结构汇总与公式计算。
      仅当显式传入 ``report_text`` 时用融合报告直判子路径覆盖（BL-Report 消融）。
    - 兼容 ``r_l_union``：K_i=R_i∪L_i；启用核验时 R_i 按 ν 两态计分
    """
    # 1) R_i：从 process_chain 切分（v2 按 question_keys；v1 直接取 steps）
    r_i_steps: list[dict[str, Any]] = split_chain_for_q(process_chain, question_index)
    # 核验结论只保留本题 R_i 的 step，避免全局链 step 号错贴
    r_step_ids = {
        int(st["step"])
        for st in r_i_steps
        if isinstance(st, dict) and isinstance(st.get("step"), int)
    }
    svs_for_q = [
        sv
        for sv in (step_verifications or [])
        if isinstance(sv, dict)
        and isinstance(sv.get("step"), int)
        and int(sv["step"]) in r_step_ids
    ] if r_step_ids else []
    # R_i 为空时不要保留任何核验行（否则空集过滤器会误放行全链）
    if not r_step_ids:
        svs_for_q = []

    # 2) 调 LLM 归类（答案档 + R_i 反馈；L_i 不由 LLM 产出）
    client = None
    if llm_config is not None and generate_feedback:
        try:
            llm_config.require()
            client = llm_config.create_client()
        except Exception:
            client = None

    classification: dict[str, Any] = {
        "answer_tier": "missing",
        "r_i_classifications": [],
        "l_i_steps": [],
        "feedback": "",
        "process_feedback": "",
        "answer_feedback": "",
    }
    if client is not None and llm_config is not None:
        user_prompt = _formal_score_user_prompt(
            question_index=question_index,
            question_text=question_text,
            student_final_answer=student_final_answer,
            official_answer=official_answer,
            r_i_steps=r_i_steps,
            step_verifications=svs_for_q,
            use_verifiability=use_verifiability,
            global_chain_summary=_global_chain_summary(process_chain),
            fused_report_text=fused_report_text,
            missing_steps=missing_steps,
        )
        kwargs: dict[str, Any] = {
            "model": llm_config.model,
            "messages": [
                {"role": "system", "content": _FORMAL_SCORE_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": 4096,
            "temperature": 0.1,
        }
        extra = chat_extra_body(llm_config)
        if extra:
            kwargs["extra_body"] = extra
        try:
            resp = chat_completions_create(client, **kwargs)
            raw = (resp.choices[0].message.content or "").strip()
            classification = _parse_formal_classification(raw)
            classification["raw"] = raw[:2000]
        except Exception as exc:
            classification["raw"] = f"LLM 归类失败: {type(exc).__name__}: {exc}"

    # 3) 答案分：完全由 LLM 语义判定（三档 full/half/missing），不使用规则匹配
    if llm_config is None:
        raise RuntimeError("answer judgment requires an LLM configuration; rule fallback is disabled")
    judged = llm_judge_student_answer(
        llm_config,
        question_text=question_text,
        student_answer=student_final_answer,
        official_answer=official_answer,
        answer_type=str(
            (question_rubric or {}).get("answer_type")
            or (question_rubric or {}).get("type")
            or ""
        ),
        report_excerpt=fused_report_text or process_description or "",
    )
    answer_score = float(judged.get("answer_score") or 0.0)
    answer_judge_mode = str(judged.get("answer_judge_mode") or "llm")
    classification["answer_tier"] = judged.get("answer_tier") or "missing"
    if judged.get("answer_evidence"):
        classification["answer_evidence"] = judged["answer_evidence"]
    if judged.get("answer_feedback"):
        classification["answer_feedback"] = judged["answer_feedback"]
    answer_detail = (
        f"LLM判定={judged.get('answer_tier')}; "
        f"{judged.get('answer_feedback') or ''}"
    )
    answer_correct = answer_score >= 1.0

    # 4) 过程分（按 K_i = R_i ∪ L_i 查表）
    r_cls_raw = classification.get("r_i_classifications") or []
    # 兼容 LLM 直接返回字符串列表的异常情况
    r_cls: list[dict[str, Any]] = []
    for rc in r_cls_raw:
        if isinstance(rc, dict):
            r_cls.append(rc)
        elif isinstance(rc, str):
            r_cls.append({"tier": "missing", "action": rc})
    l_steps = _coerce_missing_to_l_i(missing_steps)
    # 若过程侧未给出 missing，但 LLM 仍误输出 l_i_steps，忽略之（职责在过程描述智能体）
    classification["l_i_steps"] = l_steps
    l_cls = [
        {"tier": "missing", "layer": ls.get("layer"), "action": ls.get("action")}
        for ls in l_steps
    ]
    proc_info = _formal_process_score(
        process_chain=process_chain,
        step_verifications=svs_for_q,
        r_i_classifications=r_cls,
        l_i_steps=l_steps,
        l_i_classifications=l_cls,
        use_verifiability=use_verifiability,
        r_i_steps=r_i_steps,
        question_index=question_index,
        evidence_flows=evidence_flows,
        process_score_mode=process_score_mode,
        edge_aligner=edge_aligner,
        llm_config=llm_config,
        use_llm_edge_align=use_llm_edge_align,
        report_text=report_text,
        question_text=question_text,
    )
    # 证据流覆盖模式：用 π* 未覆盖 hop 作为展示用 L_i
    if process_score_mode == "evidence_flow_max_coverage" and proc_info.get("missing_steps"):
        l_steps = list(proc_info.get("missing_steps") or [])
        classification["l_i_steps"] = l_steps

    # 5) 综合
    w = FUSED_SCORE_WEIGHTS
    score_100 = round(
        100 * (w["answer"] * answer_score + w["process"] * proc_info["process_score"]), 1
    )

    # 展示用 R_i 分类以结构切分为准（丢掉 LLM 对全链的臆造）
    r_cls_final = proc_info.get("r_i_classifications") or _attach_verify_status(
        [c for c in r_cls if isinstance(c.get("step"), int) and int(c["step"]) in r_step_ids],
        svs_for_q,
    )

    return {
        "answer_correct": answer_correct,
        "answer_score": round(answer_score, 3),
        "answer_tier": classification.get("answer_tier", "missing"),
        "answer_evidence": classification.get("answer_evidence", ""),
        "process_score": proc_info["process_score"],
        "process_rate": proc_info["process_score"],
        "score_100": score_100,
        "feedback": str(classification.get("feedback") or "").strip(),
        "process_feedback": str(classification.get("process_feedback") or "").strip(),
        "answer_feedback": str(classification.get("answer_feedback") or "").strip(),
        "rule_answer_detail": answer_detail,
        "answer_judge_mode": answer_judge_mode,
        "formal_breakdown": proc_info,
        "r_i_classifications": r_cls_final,
        "l_i_steps": l_steps,
        "raw": str(classification.get("raw") or "")[:2000],
        "formal_mode": "llm_answer_judge_plus_coverage",
    }


def _parse_formal_classification(raw: str) -> dict[str, Any]:
    """从 LLM 原始输出中解析三段结构化 JSON。"""
    fallback: dict[str, Any] = {
        "answer_tier": "missing",
        "r_i_classifications": [],
        "l_i_steps": [],
        "feedback": "",
        "process_feedback": "",
        "answer_feedback": "",
    }
    if not raw:
        return fallback
    data = parse_agent_json(
        raw,
        string_fields=(
            "answer_tier",
            "answer_evidence",
            "feedback",
            "process_feedback",
            "answer_feedback",
        ),
        list_fields=("r_i_classifications", "l_i_steps"),
    )
    fallback.update({k: data.get(k) for k in fallback if k in data})
    return fallback


def score_ablation_a_coverage(
    *,
    question_index: int,
    question_text: str = "",
    student_final_answer: str = "",
    process_chain: dict[str, Any] | None = None,
    missing_steps: list[dict[str, Any] | str] | None = None,
    official_answer: str = "",
    question_rubric: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """消融 A 正确口径：关闭 TTL 可验证性后，只按覆盖率计过程分。

    - 有的关键步 R_i（来自过程链）：一律 s=1
    - 缺失步 L_i：一律 s=0 仍计入平均
    - 不看 verify_status，也不重跑 LLM 对 R_i 再判档
    - 答案分仍走规则三档（_formal_answer_score）
    """
    r_steps = split_chain_for_q(process_chain, question_index)
    r_cls: list[dict[str, Any]] = []
    for i, st in enumerate(r_steps, 1):
        if not isinstance(st, dict):
            continue
        r_cls.append(
            {
                "step": st.get("step") if st.get("step") is not None else i,
                "layer": st.get("layer") or "",
                "action": st.get("action") or "",
                "expected_class": st.get("expected_class") or "",
                "tier": "full",
                "reason": "消融A：A2 已抽出的关键步按已完成计，不计可验证性",
            }
        )

    l_steps: list[dict[str, Any]] = []
    for ms in missing_steps or []:
        if isinstance(ms, str):
            l_steps.append(
                {
                    "tier": "missing",
                    "layer": "",
                    "action": ms,
                    "reason": "缺失关键步",
                    "missing_reason": ms,
                }
            )
            continue
        if not isinstance(ms, dict):
            continue
        item = dict(ms)
        item["tier"] = "missing"
        item.setdefault("action", item.get("expected_class") or item.get("step_action") or "")
        item.setdefault("layer", "")
        item.setdefault(
            "missing_reason",
            item.get("reason") or item.get("missing_reason") or "学生报告未覆盖该关键步",
        )
        item.setdefault("reason", item["missing_reason"])
        l_steps.append(item)

    l_cls = [
        {"tier": "missing", "layer": ls.get("layer"), "action": ls.get("action")}
        for ls in l_steps
    ]
    proc_info = _formal_process_score(
        process_chain=process_chain,
        step_verifications=None,
        r_i_classifications=r_cls,
        l_i_steps=l_steps,
        l_i_classifications=l_cls,
        use_verifiability=False,
        r_i_steps=r_steps,
        question_index=question_index,
    )

    _, answer_score, answer_detail = _formal_answer_score(
        student_final_answer=student_final_answer,
        official_answer=official_answer,
        question_rubric=question_rubric or {},
    )
    if answer_score >= 1.0:
        answer_tier = "full"
    elif answer_score >= 0.5:
        answer_tier = "half"
    else:
        answer_tier = "missing"

    w = FUSED_SCORE_WEIGHTS
    score_100 = round(
        100 * (w["answer"] * answer_score + w["process"] * proc_info["process_score"]),
        1,
    )
    n_r, n_l = len(r_cls), len(l_steps)
    return {
        "answer_correct": answer_score >= 1.0,
        "answer_score": round(answer_score, 3),
        "answer_tier": answer_tier,
        "answer_evidence": (student_final_answer or "")[:80],
        "process_score": proc_info["process_score"],
        "process_rate": proc_info["process_score"],
        "score_100": score_100,
        "feedback": (
            f"消融A覆盖率计分：R_i={n_r} 步按完成、L_i={n_l} 步缺失；"
            f"不计 TTL 可验证性。过程分={proc_info['process_score']:.2f}。"
        ),
        "process_feedback": (
            f"K_i=R_i∪L_i（|{n_r}|+|{n_l}|）；R_i 一律 full，L_i 一律 missing。"
        ),
        "answer_feedback": answer_detail,
        "rule_answer_detail": answer_detail,
        "formal_breakdown": proc_info,
        "r_i_classifications": r_cls,
        "l_i_steps": l_steps,
        "formal_mode": "ablation_a_coverage_no_ttl",
        "question_text": question_text,
    }


# ---------------------------------------------------------------------------
# Agent 2（论文编号 · 过程描述）：缺失关键步 M_i / L_i
# ---------------------------------------------------------------------------

_MISSING_STEPS_SYSTEM = _FORENSICS_SCENE + """You analyse missing critical steps (L_i) for a network-forensics lab question.

Given the student global process chain and the per-question observed steps R_i, read every R_i action for this question, then decide whether those steps alone explain how the answer was obtained.

Core test: given what the question asks (email / password / filename / MD5 / city...), does R_i contain an action that can directly yield that answer?
- Yes -> missing may be [] (do not over-split compounds or nitpick filenames)
- No -> you MUST list missing steps even if R_i is non-empty or the answer happens to be correct. Examples:
  - Q asks country/city; R_i only Follow Stream / save eml / open mail, with no open-docx/map/OCR -> missing must include opening the attachment/docx and reading the place
  - Q asks attachment/image MD5; R_i opens mail but never hashes -> missing must include computing MD5
  - Q asks AUTH password; R_i never Base64-decodes / reads AUTH -> missing must include that action

A correct final answer does not imply a complete process; L_i fills the "how obtained" gap.

Coverage guards (avoid over-splitting):
- A compound R_i action covers its sub-actions. Example: "save image then MD5" covers both save and MD5.
- Synonyms count: save≈export≈extract; hash≈MD5; open≈view≈read.
- Do not mark missing merely because the action was not a separate step or lacked a filename; belonging to the action family is enough.

Rules:
- List only observable forensic actions; do not repeat R_i / synonyms / compounds; do not invent cross-question steps; skip soft steps (summaries, caption-only)
- 0-4 items per question; when a gap is clear you must report it
- Do not query PCAP/TTL; do not invent steps absent from the report
- JSON only, no Markdown
"""


_SAVE_LIKE = ("另存", "导出", "保存", "提取", "另存为", "export", "save as")
_HASH_LIKE = ("md5", "哈希", "hash", "散列")
_OPEN_LIKE = ("打开", "查看", "阅读", "阅读正文", "follow", "追踪")


def _norm_action_text(text: str) -> str:
    return str(text or "").strip().lower().replace(" ", "")


def _missing_covered_by_ri(ri_blob: str, missing_summary: str) -> bool:
    """R_i 已含同义/复合覆盖时，丢弃该 missing（防 Agent2 过严拆步）。"""
    ms = _norm_action_text(missing_summary)
    ri = _norm_action_text(ri_blob)
    if not ms or not ri:
        return False
    # 直接子串：缺失摘要已嵌在某条 R_i 叙述里
    if len(ms) >= 6 and ms[: min(24, len(ms))] in ri:
        return True
    # 另存/导出族 + 同一对象线索
    if any(v in ms for v in _SAVE_LIKE) and any(v in ri for v in _SAVE_LIKE):
        for obj in ("图片", "png", "image", "docx", "附件", "eml", "内嵌"):
            if obj in ms and obj in ri:
                return True
    # 哈希族
    if any(v in ms for v in _HASH_LIKE) and any(v in ri for v in _HASH_LIKE):
        for obj in ("图片", "png", "docx", "附件", "md5"):
            if obj in ms and obj in ri:
                return True
    # 打开/查看族
    if any(v in ms for v in _OPEN_LIKE) and any(v in ri for v in _OPEN_LIKE):
        for obj in ("docx", "eml", "邮件", "附件", "正文", "地图"):
            if obj in ms and obj in ri:
                return True
    return False


def _filter_missing_already_in_ri(
    missing_list: list[dict[str, Any]],
    ri_steps: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not missing_list:
        return []
    ri_blob = "｜".join(
        str(st.get("action") or st.get("description") or "") for st in (ri_steps or [])
    )
    kept: list[dict[str, Any]] = []
    for item in missing_list:
        summary = str(
            item.get("action_summary") or item.get("action") or item.get("missing_reason") or ""
        )
        if _missing_covered_by_ri(ri_blob, summary):
            continue
        kept.append(item)
    return kept


def describe_missing_critical_steps(
    *,
    questions: list[dict[str, Any]],
    global_chain: dict[str, Any] | None,
    fused_report_text: str,
    llm_config: LLMConfig,
) -> dict[str, list[dict[str, Any]]]:
    """过程描述智能体：一次性给出各题 missing_steps（→ 评分侧 L_i）。

    返回形如 ``{"Q1": [...], "Q2": [], ...}``。失败时返回各题空列表。
    """
    llm_config.require()
    if not questions:
        return {}

    ri_lines: list[str] = []
    q_lines: list[str] = []
    for q in sorted(questions, key=lambda x: int(x.get("index") or 0)):
        idx = int(q.get("index") or 0)
        if not idx:
            continue
        at = str(q.get("answer_type") or "").strip()
        oa = str(q.get("official_answer") or "").strip()[:60]
        extra = ""
        if at or oa:
            extra = f"（答案类型={at or '?'}；参考答案形态≈{oa or '?'}）"
        q_lines.append(f"Q{idx}：{str(q.get('text') or '').strip()}{extra}")
        steps = split_chain_for_q(global_chain, idx) if global_chain else []
        if not steps:
            ri_lines.append(f"Q{idx} R_i：（空）")
            continue
        cells = []
        for st in steps:
            layer = st.get("layer") or "?"
            action = (st.get("action") or "")[:80]
            cells.append(f"[{layer}] {action}")
        ri_lines.append(f"Q{idx} R_i（{len(steps)} 步）：" + " › ".join(cells))

    report = (fused_report_text or "")[:12000]
    if len(fused_report_text or "") > 12000:
        report += "\n…（下文已截断）"

    user = prepend_forensics_user_context(
        "【题干】（含答案类型提示；用它判断 R_i 能否推出该题答案）\n"
        + "\n".join(q_lines)
        + "\n\n【各题已出现关键步 R_i（由全局链 question_keys 归属切分，可多题共享）】\n"
        + "\n".join(ri_lines)
        + "\n\n【融合报告摘要（供对照，勿把终值区答案当成过程）】\n----\n"
        + report
        + "\n----\n\n"
        "请输出 JSON：\n"
        "{\n"
        '  "missing_by_question": {\n'
        '    "Q1": [],\n'
        '    "Q7": [{"layer":"L5","expected_class":"fto:DocxArtifact",'
        '"action_summary":"打开 docx/地图读出约会国家城市",'
        '"missing_reason":"R_i 仅到打开邮件，未打开附件得出地点"}],\n'
        "    ...\n"
        "  }\n"
        "}\n"
        "说明：先问「R_i 能否说明本题答案怎么来的」；不能则必须写缺失。"
        "复合句已覆盖的子动作不要再拆；action_summary ≤30 字；missing_reason ≤40 字。"
    )

    client = llm_config.create_client()
    kwargs: dict[str, Any] = {
        "model": llm_config.model,
        "messages": [
            {"role": "system", "content": _MISSING_STEPS_SYSTEM},
            {"role": "user", "content": user},
        ],
        "max_tokens": 4096,
        "temperature": 0,
    }
    extra = chat_extra_body(llm_config)
    if extra:
        kwargs["extra_body"] = extra
    empty = {f"Q{int(q.get('index') or 0)}": [] for q in questions if q.get("index")}
    try:
        resp = chat_completions_create(client, **kwargs)
        raw = (resp.choices[0].message.content or "").strip()
        data = parse_agent_json(raw, list_fields=())
    except Exception as exc:
        logger.warning("describe_missing_critical_steps failed: %s", exc)
        return empty

    by_q = data.get("missing_by_question") if isinstance(data, dict) else None
    if not isinstance(by_q, dict):
        by_q = {}

    out: dict[str, list[dict[str, Any]]] = {}
    for q in questions:
        idx = int(q.get("index") or 0)
        if not idx:
            continue
        key = f"Q{idx}"
        raw_list = by_q.get(key) or by_q.get(str(idx)) or by_q.get(idx) or []
        cleaned: list[dict[str, Any]] = []
        if isinstance(raw_list, list):
            for item in raw_list:
                if isinstance(item, str) and item.strip():
                    cleaned.append(
                        {
                            "layer": "",
                            "expected_class": "",
                            "action_summary": item.strip()[:80],
                            "missing_reason": item.strip()[:80],
                        }
                    )
                elif isinstance(item, dict):
                    action = (
                        item.get("action_summary")
                        or item.get("action")
                        or item.get("missing_reason")
                        or ""
                    )
                    if not str(action).strip():
                        continue
                    cleaned.append(
                        {
                            "layer": str(item.get("layer") or ""),
                            "expected_class": str(item.get("expected_class") or ""),
                            "action_summary": str(action).strip()[:80],
                            "missing_reason": str(
                                item.get("missing_reason") or item.get("reason") or action
                            ).strip()[:120],
                        }
                    )
        ri_steps = split_chain_for_q(global_chain, idx) if global_chain else []
        out[key] = _filter_missing_already_in_ri(cleaned, ri_steps)[:4]
    return out


# ---------------------------------------------------------------------------
# Agent 3（论文编号 · 可验证性）：查询 TTL，仅两态 ν
# ---------------------------------------------------------------------------

_VERIFY_SYSTEM = _FORENSICS_SCENE + """You are a verifiability analyst for network-forensics labs. You may call tools to query the PCAP traffic ontology (TTL).

Input: structured student process_chain.steps (layer, expected_class, action, evidence with description / field_values / reference, cross_layer_bridge) plus the question.
Task: check each process_chain step in order.

Core strategy: look up evidence.description + field_values in the TTL. expected_class is a retrieval hint, not a hard gate.

- Do not require concrete URIs in evidence; descriptions already state what was done and which field values were seen.
- Class-name mismatch alone must NOT force unverifiable (e.g. Email vs DocxArtifact). If action semantics + key fields are supported in TTL, mark verified and note the class mismatch in reason.
- Lookup hints by layer: L0 list_pcaps; L1 packets; L2 flows; L3 sessions; L4 events; L5 emails/attachments/docx text — use description field values (md5, subject, from, ...).

Field-value match: if strings/numbers from description/field_values appear in TTL attributes, mark verified even without a URI and even if expected_class differs.

Cross-layer bridges (flow_to_session / follow_stream / session_to_event / ...): query hasSession / belongsToFlow / hasProtocolEvent when available. If the bridge triple is missing but both endpoints are verified and the action text says Follow Stream / similar, mark verified with an inferred-bridge reason.

verify_status is binary only:
- verified: TTL supports the step narration (fields/content agree or a semantically matching object exists). Exact rdf:type match is not required.
- unverifiable: no related object, contradictory attributes, or insufficient evidence. Do not use class-string mismatch alone.

Per-step independence: step N depends only on step N evidence/action/field_values — do not credit later steps' field hits to earlier steps. mismatch_points may aggregate issues but must cite step+layer.

Role boundary: output verified/unverifiable for present steps only. missing_steps must always be []. L_i missing steps come from the process agent. key_steps / student_step_map are optional.

At most 5 tool rounds; the last round disables tools — prepare step_verifications JSON ahead of time. Prefer 1-2 focused lookups over exhausting the budget.

Final JSON template:
```json
{
  "verifiability_description": "...",
  "ttl_queries_summary": "...",
  "verified_points": ["..."],
  "mismatch_points": ["..."],
  "step_verifications": [
    {"step": 1, "layer": "L0", "expected_class": "", "verify_status": "verified", "reason": "..."}
  ],
  "missing_steps": []
}
```
"""


def _verify_user_prompt(
    *,
    question_index: int,
    question_text: str,
    process_chain: dict[str, Any] | None = None,
    process_description: str = "",
) -> str:
    """Agent 2 的 user prompt：喂 process_chain.steps 的结构化 JSON + 题目。"""
    chain_block = ""
    if process_chain:
        steps = process_chain.get("steps") or []
        if steps:
            chain_block = f"""
学生过程链（process_chain.steps，共 {len(steps)} 步） — 按此顺序核对每一步：
```json
{json.dumps(process_chain, ensure_ascii=False, indent=2)}
```
"""
    pd_block = ""
    if process_description:
        pd_block = f"""
学生过程描述（process_description，供你理解上下文，可不直接从中抽 URI）：
{process_description}
"""
    return prepend_forensics_user_context(f"""题目 Q{question_index}：{question_text}
{pd_block}
{chain_block}
请按 process_chain.steps 顺序，每步：
1. 调 TTL 工具按 action / field_values / description 反查（URI 常为占位符）
2. **以字段/内容命中为主**；expected_class 仅作检索提示——类名与 TTL 不完全一致**不要紧**，不得单凭类名不一致判 unverifiable
3. 验证 field_values / 关键叙述在 TTL 实体属性中存在或语义可支撑
4. 输出每步的 verify_status（verified / unverifiable）

输出 JSON：
{{
  "verifiability_description": "整体可验证性描述（150~400字）",
  "ttl_queries_summary": "简要列出查询了哪些工具/参数",
  "step_verifications": [
    {{
      "step": 1,
      "layer": "L2",
      "expected_class": "fto:NetworkFlow",
      "verify_status": "verified" | "unverifiable",
      "reason": "具体说明（查到哪条 URI / 字段值匹配 / 类名不一致但证据命中 / 或不可验证原因）"
    }}
  ],
  "verified_points": ["与 TTL 一致的中间结果"],
  "mismatch_points": ["与 TTL 不一致或无法证实的点（勿把单纯类名不一致列入）"],
  "missing_steps": []
}}

**缺失步不在本智能体职责内**：`missing_steps` 必须为 `[]`（由过程描述智能体产出）。
""")


def describe_verifiability(
    *,
    question_index: int,
    question_text: str,
    process_description: str,
    kb: TrafficKnowledgeBase,
    llm_config: LLMConfig,
    process_chain: dict[str, Any] | None = None,
    content_layer: dict[str, Any] | None = None,
    max_tool_rounds: int = 5,
) -> dict[str, Any]:
    """Agent 2：按 process_chain.steps 逐步核对 TTL，生成可验证性语言描述。"""
    llm_config.require()
    agent = TrafficAgent(
        kb,
        llm_config=llm_config,
        force_llm=True,
        content_layer=content_layer,
    )
    client = llm_config.create_client()
    tools = [
        {"type": "function", "function": schema}
        for schema in json.loads(agent.tools.schemas_json())
    ]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _VERIFY_SYSTEM},
        {
            "role": "user",
            "content": _verify_user_prompt(
                question_index=question_index,
                question_text=question_text,
                process_chain=process_chain,
                process_description=process_description,
            ),
        },
    ]
    extra = chat_extra_body(llm_config)
    final_raw = ""

    for round_idx in range(max_tool_rounds):
        # 最后一轮：禁用 tool_calls，强制模型输出 JSON
        force_text = round_idx >= max_tool_rounds - 1
        kwargs: dict[str, Any] = {
            "model": llm_config.model,
            "messages": messages,
            "max_tokens": 4096,
            "temperature": 0.1,
        }
        if not force_text:
            kwargs["tools"] = tools
        else:
            kwargs["tool_choice"] = "none"
        if extra:
            kwargs["extra_body"] = extra
        resp = chat_completions_create(client, **kwargs)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            final_raw = (msg.content or "").strip()
            break
        if force_text:
            # 最后一轮还调 tool：把 tool 跳过、强制收手
            final_raw = (msg.content or "").strip()
            if not final_raw:
                final_raw = '{"verifiability_description": "Agent 2 在最后一轮仍调 tool，无法完成 JSON 输出。"}'
            break
        messages.append(msg.model_dump(exclude_none=True))
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            result = agent.tools.execute(call.function.name, args)
            tool_result = _sanitize_for_llm(result)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(tool_result, ensure_ascii=False, default=str)[:8000],
            })

    if not final_raw:
        final_raw = '{"verifiability_description": "TTL 查询未完成，无法给出可验证性描述。"}'

    try:
        data = parse_agent_json(
            final_raw,
            string_fields=("verifiability_description", "ttl_queries_summary"),
            list_fields=("verified_points", "mismatch_points", "step_verifications", "key_steps", "missing_steps", "student_step_map"),
        )
    except Exception:
        data = {"verifiability_description": final_raw[:800]}

    step_verifications = _coerce_step_verifications(data.get("step_verifications") or [])

    return {
        "verifiability_description": str(data.get("verifiability_description") or "").strip(),
        "ttl_queries_summary": str(data.get("ttl_queries_summary") or "").strip(),
        "verified_points": list(data.get("verified_points") or []),
        "mismatch_points": list(data.get("mismatch_points") or []),
        "step_verifications": step_verifications,
        "key_steps": list(data.get("key_steps") or []),
        # 缺失关键步改由过程描述智能体（论文 Agent 2）产出；核验侧强制为空
        "missing_steps": [],
        "student_step_map": list(data.get("student_step_map") or []),
        "raw": final_raw[:8000],
    }


# ---------------------------------------------------------------------------
# Agent 3：评分与反馈
# ---------------------------------------------------------------------------

_SCORE_SYSTEM = _FORENSICS_SCENE + """You grade network-forensics laboratory reports.

Inputs: process description (Agent 1), verifiability notes and verdicts (Agent 2), student final answer and gold string.

Weights:
- Answer 40%: semantic equivalence of student_final_answer to the gold string
- Process 50%+: whether the process stands given Agent 2 verification

Answer: use student_final_answer; empty rule extraction does not force wrong; format differences may be ignored when semantically equivalent.

Process score (process-first; scores must match feedback wording):
- Issues / mismatch_points from verification -> corresponding process deductions.
- Two cases — do not confuse them:
  1. Sparse prose but screenshots show required steps (filter hits, Follow Stream with target fields, certutil/md5sum, attachment export+hash) and verification agrees -> mid-high process (usually 0.6-0.85); do not crush the score only because prose is short.
  2. Missing required operations (completeness_note or reproducibility mismatch): even if the answer matches gold, TTL verifies, or upstream screenshots exist (mail/attachment name only) -> low process (usually 0.2-0.4); never give >=0.6 for upstream-only evidence.
- Upstream screenshots are not this question's process. When required steps are missing, feedback must say reproducibility is weak / steps are missing — do not claim "adequate process" with score >=0.5.
- Brief shared setup steps need not be heavily penalised.
- Very low (<=0.3): neither prose nor screenshots show required steps, answer-only submission, or critical verification errors.
- Wrong answer plus incoherent process -> lower process together.
- Full TTL agreement does not auto-boost process; score only what the report shows.

JSON only (no Markdown):
{
  "answer_correct": true,
  "answer_score": 1.0,
  "process_score": 0.75,
  "process_completeness_score": 0.8,
  "process_verifiability_score": 0.7,
  "feedback": "overall student feedback (150-300 chars)",
  "process_feedback": "process feedback tied to verification issues",
  "answer_feedback": "answer feedback"
}

answer_score / process_score in 0..1. Percent = 100*(0.4*answer_score + 0.6*process_score)
JSON 字符串内双引号写成 \\"，换行写成 \\n。"""


def _score_user_prompt(
    *,
    question_index: int,
    question_text: str,
    student_final_answer: str,
    rule_extracted_answer: str,
    official_answer: str,
    process_description: str,
    verifiability_description: str,
    completeness_note: str,
    verified_points: list[str] | None = None,
    mismatch_points: list[str] | None = None,
    ttl_queries_summary: str = "",
) -> str:
    vp = verified_points or []
    mp = mismatch_points or []
    verified_block = "\n".join(f"- {x}" for x in vp) if vp else "（无）"
    mismatch_block = "\n".join(f"- {x}" for x in mp) if mp else "（无）"
    return prepend_forensics_user_context(f"""题目 Q{question_index}：{question_text}
判分基准串：{official_answer or "（未知）"}
学生本题最终结论：{student_final_answer or "（未提取到）"}
规则预抽取（仅供参考）：{rule_extracted_answer or "（无）"}

【过程描述】
{process_description}

【完整性备注】{completeness_note or "无"}

【验证结论（Agent 2）】
{verifiability_description}

验证一致点：
{verified_block}

验证指出的问题：
{mismatch_block}

请判答案对错；过程分主要看学生报告中的本题必经步骤（非仅前置截图）：
- completeness_note 或 mismatch 已指出缺关键步骤/可复现性弱 → process_score 通常 0.2~0.4，feedback 勿写「过程适中」。
- 截图可见必经步骤且验证一致、仅文字少 → 可 0.6 以上。""")


def score_and_feedback(
    *,
    question_index: int,
    question_text: str,
    student_final_answer: str,
    rule_extracted_answer: str = "",
    official_answer: str,
    process_description: str,
    verifiability_description: str,
    completeness_note: str = "",
    verified_points: list[str] | None = None,
    mismatch_points: list[str] | None = None,
    ttl_queries_summary: str = "",
    llm_config: LLMConfig,
    question_rubric: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Agent 3：结合 Agent 2 验证结论与过程描述，给出评分与反馈。"""
    llm_config.require()
    client = llm_config.create_client()
    kwargs: dict[str, Any] = {
        "model": llm_config.model,
        "messages": [
            {"role": "system", "content": _SCORE_SYSTEM},
            {
                "role": "user",
                "content": _score_user_prompt(
                    question_index=question_index,
                    question_text=question_text,
                    student_final_answer=student_final_answer,
                    rule_extracted_answer=rule_extracted_answer,
                    official_answer=official_answer,
                    process_description=process_description,
                    verifiability_description=verifiability_description,
                    completeness_note=completeness_note,
                    verified_points=verified_points,
                    mismatch_points=mismatch_points,
                    ttl_queries_summary=ttl_queries_summary,
                ),
            },
        ],
        "max_tokens": 2048,
        "temperature": 0.1,
    }
    extra = chat_extra_body(llm_config)
    if extra:
        kwargs["extra_body"] = extra
    resp = chat_completions_create(client, **kwargs)
    raw = (resp.choices[0].message.content or "").strip()
    data = parse_agent_json(
        raw,
        string_fields=("feedback", "process_feedback", "answer_feedback"),
        bool_fields=("answer_correct",),
        number_fields=(
            "answer_score",
            "process_score",
            "process_completeness_score",
            "process_verifiability_score",
        ),
    )

    answer_score = float(data.get("answer_score", 1.0 if data.get("answer_correct") else 0.0))
    process_score = float(data.get("process_score", 0.0))
    answer_score = max(0.0, min(1.0, answer_score))
    process_score = max(0.0, min(1.0, process_score))

    answer_correct = bool(data.get("answer_correct"))
    rule_detail = ""

    w = FUSED_SCORE_WEIGHTS
    score_100 = round(100 * (w["answer"] * answer_score + w["process"] * process_score), 1)

    return {
        "answer_correct": answer_correct,
        "answer_score": round(answer_score, 3),
        "process_score": round(process_score, 3),
        "process_rate": round(process_score, 3),
        "process_completeness_score": data.get("process_completeness_score"),
        "process_verifiability_score": data.get("process_verifiability_score"),
        "score_100": score_100,
        "feedback": str(data.get("feedback") or "").strip(),
        "process_feedback": str(data.get("process_feedback") or "").strip(),
        "answer_feedback": str(data.get("answer_feedback") or "").strip(),
        "rule_answer_detail": rule_detail,
        "raw": raw[:2000],
    }


@dataclass
class ThreeAgentEvaluator:
    """三智能体串联评估器。"""

    kb: TrafficKnowledgeBase
    llm_config: LLMConfig
    content_layer: dict[str, Any] | None = None
    ttl_path: str = ""

    def evaluate_question(
        self,
        question_rubric: dict[str, Any],
        *,
        student_answer: str,
        fused_report_text: str,
        image_blocks: list[tuple[int, DocxBlock]] | None = None,
        docx_direct: bool = False,
    ) -> dict[str, Any]:
        qidx = int(question_rubric.get("index") or 0)
        qtext = str(question_rubric.get("text") or "")
        official = str(question_rubric.get("official_answer") or "")

        # ① 过程描述智能体（输入完整融合报告，输出本题过程描述）
        proc = _agent1_with_chain_retry(
            question_index=qidx,
            question_text=qtext,
            student_answer=student_answer,
            fused_report_text=fused_report_text,
            llm_config=self.llm_config,
            image_blocks=image_blocks,
            docx_direct=docx_direct,
            followup_hint_fn=lambda err, prev: _build_agent1_repair_hint(err, prev),
        )

        # ② 可验证性智能体（按 process_chain.steps 逐条核对 + TTL 查询）
        verify = describe_verifiability(
            question_index=qidx,
            question_text=qtext,
            process_description=proc["process_description"],
            process_chain=proc.get("process_chain") or None,
            kb=self.kb,
            llm_config=self.llm_config,
            content_layer=self.content_layer,
        )

        # ③ 评分反馈智能体（以 Agent1 提取的本题结论为准判答案对错）
        student_final = proc.get("student_final_answer") or student_answer
        scoring = score_and_feedback(
            question_index=qidx,
            question_text=qtext,
            student_final_answer=student_final,
            rule_extracted_answer=student_answer,
            official_answer=official,
            process_description=proc["process_description"],
            verifiability_description=verify["verifiability_description"],
            completeness_note=proc.get("completeness_note", ""),
            verified_points=verify.get("verified_points"),
            mismatch_points=verify.get("mismatch_points"),
            ttl_queries_summary=verify.get("ttl_queries_summary", ""),
            llm_config=self.llm_config,
            question_rubric=question_rubric,
        )

        process_rate = scoring["process_rate"]
        answer_ok = scoring["answer_correct"]
        if answer_ok and process_rate >= 0.7:
            tier, tier_label = "A", "答案正确且过程（完整性+可验证性）良好"
        elif answer_ok:
            tier, tier_label = "B", "答案正确"
        elif process_rate >= 0.5:
            tier, tier_label = "C", "答案有误但过程描述尚可"
        else:
            tier, tier_label = "D", "答案与过程均不足"

        return {
            "index": qidx,
            "question_id": question_rubric.get("question_id"),
            "text": qtext,
            "official_answer": official,
            "student_answer": student_final,
            "student_final_answer": student_final,
            "rule_extracted_answer": student_answer,
            "process_description": proc["process_description"],
            "completeness_note": proc.get("completeness_note", ""),
            "process_chain": proc.get("process_chain") or {},  # 顶层暴露（web 端读取用）
            "verifiability_description": verify["verifiability_description"],
            "ttl_queries_summary": verify.get("ttl_queries_summary", ""),
            "verified_points": verify.get("verified_points", []),
            "mismatch_points": verify.get("mismatch_points", []),
            "step_verifications": verify.get("step_verifications") or [],  # 顶层暴露
            "feedback": scoring["feedback"],
            "process_feedback": scoring["process_feedback"],
            "answer_feedback": scoring["answer_feedback"],
            "answer_correct": answer_ok,
            "answer_score": scoring["answer_score"],
            "process_score": scoring["process_score"],
            "process_rate": process_rate,
            "process_completeness_score": scoring.get("process_completeness_score"),
            "process_verifiability_score": scoring.get("process_verifiability_score"),
            "score_100": scoring["score_100"],
            "discrimination_tier": tier,
            "discrimination_label": tier_label,
            "grading_mode": "three_agent_fused",
            "evaluation_source": "three_agent_pipeline",
            "evaluation_flow": [
                "process_description_agent",
                "verifiability_agent_ttl",
                "scoring_feedback_agent",
            ],
            "agent_outputs": {
                "process": proc,
                "verifiability": verify,
                "scoring": scoring,
            },
        }


def evaluate_fused_report(
    *,
    fused_report: dict[str, Any],
    rubric: dict[str, Any],
    kb: TrafficKnowledgeBase,
    llm_config: LLMConfig,
    content_layer: dict[str, Any] | None = None,
    image_blocks_by_qidx: dict[int, list[tuple[int, Any]]] | None = None,
) -> dict[str, Any]:
    """对一份融合报告（fused-report.json）跑 3 agent 评估，返回顶层评估结果。

    fused_report: {student_id, student_name, questions: [{index, text_answer, ...}], fused_document_text, ...}
    rubric: fact-rubric.json 内容 {questions: [{index, text, official_answer, hard_facts, soft_process, ...}]}
    kb: TrafficKnowledgeBase
    llm_config: LLMConfig
    image_blocks_by_qidx: 可选，每题的 docx 嵌入图（docx-direct 模式用）
    """
    questions = fused_report.get("questions") or []
    rubric_questions = rubric.get("questions") or []
    rubric_by_idx = {int(q.get("index") or 0): q for q in rubric_questions}
    fused_text = fused_report.get("fused_document_text") or fused_report.get("full_document_text") or ""

    evaluator = ThreeAgentEvaluator(
        kb=kb, llm_config=llm_config, content_layer=content_layer,
    )

    per_q: list[dict[str, Any]] = []
    for q in questions:
        idx = int(q.get("index") or 0)
        if idx not in rubric_by_idx:
            continue
        question_rubric = rubric_by_idx[idx]
        student_answer = str(q.get("text_answer") or "")
        image_blocks = (image_blocks_by_qidx or {}).get(idx) if image_blocks_by_qidx else None
        try:
            res = evaluator.evaluate_question(
                question_rubric=question_rubric,
                student_answer=student_answer,
                fused_report_text=fused_text,
                image_blocks=image_blocks,
            )
        except Exception as e:  # noqa: BLE001
            res = {
                "index": idx,
                "text": question_rubric.get("text", ""),
                "official_answer": question_rubric.get("official_answer", ""),
                "error": f"{type(e).__name__}: {e}",
                "answer_correct": False,
                "answer_score": 0.0,
                "process_score": 0.0,
                "process_rate": 0.0,
                "score_100": 0.0,
                "discrimination_tier": "D",
                "discrimination_label": "评估异常",
                "feedback": f"评估失败: {e}",
            }
        per_q.append(res)

    # summary
    n = len(per_q)
    n_correct = sum(1 for r in per_q if r.get("answer_correct"))
    avg_score = (sum(r.get("score_100", 0.0) for r in per_q) / n) if n else 0.0
    avg_process = (sum(r.get("process_rate", 0.0) for r in per_q) / n) if n else 0.0
    tier_dist = {"A": 0, "B": 0, "C": 0, "D": 0}
    for r in per_q:
        t = r.get("discrimination_tier", "D")
        tier_dist[t] = tier_dist.get(t, 0) + 1

    return {
        "schema": "three_agent_fused_eval/1",
        "student_id": fused_report.get("student_id", ""),
        "student_name": fused_report.get("student_name", ""),
        "source_file": fused_report.get("source_file", ""),
        "ttl_path": getattr(kb, "graph_path", ""),
        "rubric_path": str(rubric.get("_path", "")) if isinstance(rubric.get("_path", ""), str) else "",
        "evaluated_at": _now_iso(),
        "questions": per_q,
        "summary": {
            "total_questions": n,
            "answers_correct": n_correct,
            "answers_correct_rate": (n_correct / n) if n else 0.0,
            "average_score_100": round(avg_score, 2),
            "average_process_rate": round(avg_process, 3),
            "tier_distribution": tier_dist,
        },
    }


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def evaluate_fused_report_from_paths(
    fused_report_path: str | Path,
    rubric_path: str | Path,
    ttl_path: str | Path,
    output_path: str | Path | None = None,
    *,
    llm_config: LLMConfig | None = None,
) -> dict[str, Any]:
    """便捷入口：从文件路径跑 3 agent 评估并写 JSON。"""
    fr_path = Path(fused_report_path)
    rb_path = Path(rubric_path)
    ttl = Path(ttl_path)
    if not fr_path.exists():
        raise FileNotFoundError(f"fused-report: {fr_path}")
    if not rb_path.exists():
        raise FileNotFoundError(f"rubric: {rb_path}")
    if not ttl.exists():
        raise FileNotFoundError(f"ttl: {ttl}")
    if llm_config is None:
        from ..agent.config import LLMConfig as _C
        llm_config = _C.from_env()
        llm_config.require()
    kb = TrafficKnowledgeBase.from_ttl(str(ttl))
    fused = json.loads(fr_path.read_text(encoding="utf-8"))
    rubric = json.loads(rb_path.read_text(encoding="utf-8"))
    rubric["_path"] = str(rb_path)
    result = evaluate_fused_report(
        fused_report=fused, rubric=rubric, kb=kb, llm_config=llm_config,
    )
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# 提示词导出（调试 / 文档）
# ---------------------------------------------------------------------------

SKIP_VERIFIABILITY_PLACEHOLDER = "（已跳过 TTL 可验证性查询）"


def build_agent1_messages(
    *,
    question_index: int,
    question_text: str,
    student_answer: str,
    fused_report_text: str,
    docx_direct: bool = False,
    with_forensics_user_prefix: bool = True,
) -> dict[str, Any]:
    """构造 Agent 1 发往 LLM 的 messages（不含真实截图 base64）。"""
    user_prompt = _process_user_prompt(
        question_index=question_index,
        question_text=question_text,
        student_answer=student_answer,
        fused_report_text=fused_report_text,
        docx_direct=docx_direct,
    )
    user_text = (
        prepend_forensics_user_context(user_prompt) if with_forensics_user_prefix else user_prompt
    )
    system = _PROCESS_SYSTEM_DOCX if docx_direct else _PROCESS_SYSTEM
    return {
        "agent": "Agent 1 · 过程描述",
        "variant": "docx_direct" if docx_direct else "fused_report",
        "temperature": 0.1,
        "max_tokens": 2048,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_text},
        ],
        "note": "docx_direct 或多模态时 user 还可含 image_url 块（此处仅文本部分）",
    }


def build_agent2_messages(
    *,
    question_index: int,
    question_text: str,
    process_description: str,
    tool_names: list[str] | None = None,
) -> dict[str, Any]:
    """构造 Agent 2 首轮发往 LLM 的 messages（不含 tool 往返）。"""
    return {
        "agent": "Agent 2 · TTL 可验证性",
        "temperature": 0.1,
        "max_tokens": 4096,
        "tools": tool_names or ["（运行时注入 TrafficAgent 全部 TTL 工具 schema）"],
        "messages": [
            {"role": "system", "content": _VERIFY_SYSTEM},
            {
                "role": "user",
                "content": _verify_user_prompt(
                    question_index=question_index,
                    question_text=question_text,
                    process_description=process_description,
                ),
            },
        ],
    }


def build_agent3_messages(
    *,
    question_index: int,
    question_text: str,
    student_final_answer: str,
    rule_extracted_answer: str,
    official_answer: str,
    process_description: str,
    verifiability_description: str,
    completeness_note: str = "",
    verified_points: list[str] | None = None,
    mismatch_points: list[str] | None = None,
    ttl_queries_summary: str = "",
) -> dict[str, Any]:
    """构造 Agent 3 发往 LLM 的 messages。"""
    return {
        "agent": "Agent 3 · 评分与反馈",
        "temperature": 0.1,
        "max_tokens": 2048,
        "messages": [
            {"role": "system", "content": _SCORE_SYSTEM},
            {
                "role": "user",
                "content": _score_user_prompt(
                    question_index=question_index,
                    question_text=question_text,
                    student_final_answer=student_final_answer,
                    rule_extracted_answer=rule_extracted_answer,
                    official_answer=official_answer,
                    process_description=process_description,
                    verifiability_description=verifiability_description,
                    completeness_note=completeness_note,
                    verified_points=verified_points,
                    mismatch_points=mismatch_points,
                    ttl_queries_summary=ttl_queries_summary,
                ),
            },
        ],
    }


def dump_agent_prompt_catalog(
    *,
    rubric_path: str | Path | None = None,
    fused_report_path: str | Path | None = None,
    question_index: int = 1,
    process_description_sample: str = "（Agent 1 输出的本题过程描述，示例占位）",
    verifiability_sample: str = "（Agent 2 输出的可验证性描述，示例占位）",
) -> dict[str, Any]:
    """汇总三智能体 LLM 提示词；可选 rubric / fused-report 填充真实题目与报告片段。"""
    from pathlib import Path as _Path

    from .forensics_context import FORENSICS_USER_PREFIX

    q_text = "（题目文本占位）"
    official = "（判分基准占位）"
    student_answer = ""
    fused_excerpt = "（融合报告正文占位；调用时可传入 fused_report_path）"

    if rubric_path:
        rubric = json.loads(_Path(rubric_path).read_text(encoding="utf-8"))
        for q in rubric.get("questions") or []:
            if int(q.get("index") or 0) == question_index:
                q_text = str(q.get("text") or q_text)
                official = str(q.get("official_answer") or official)
                break

    if fused_report_path:
        fused = json.loads(_Path(fused_report_path).read_text(encoding="utf-8"))
        text = str(fused.get("fused_document_text") or "")
        fused_excerpt = text[:3000] + ("\n\n…（已截断）" if len(text) > 3000 else "")

    return {
        "shared": {
            "forensics_scene_system_prefix": FORENSICS_SCENE,
            "forensics_user_prefix": FORENSICS_USER_PREFIX,
        },
        "agents": {
            "agent1_fused": build_agent1_messages(
                question_index=question_index,
                question_text=q_text,
                student_answer=student_answer,
                fused_report_text=fused_excerpt,
                docx_direct=False,
            ),
            "agent1_docx_direct": build_agent1_messages(
                question_index=question_index,
                question_text=q_text,
                student_answer=student_answer,
                fused_report_text=fused_excerpt,
                docx_direct=True,
            ),
            "agent2": build_agent2_messages(
                question_index=question_index,
                question_text=q_text,
                process_description=process_description_sample,
            ),
            "agent3": build_agent3_messages(
                question_index=question_index,
                question_text=q_text,
                student_final_answer="（Agent 1 提取的本题结论）",
                rule_extracted_answer=student_answer or "（规则预抽取，可能为空）",
                official_answer=official,
                process_description=process_description_sample,
                verifiability_description=verifiability_sample,
                completeness_note="（Agent 1 的 completeness_note）",
                verified_points=["（Agent 2 · 与 TTL 一致的中间结果，示例）"],
                mismatch_points=["（Agent 2 · 不一致或未证实，示例）"],
                ttl_queries_summary="（Agent 2 · list_emails / get_attachments 等）",
            ),
        },
        "meta": {
            "question_index": question_index,
            "rubric_path": str(rubric_path) if rubric_path else None,
            "fused_report_path": str(fused_report_path) if fused_report_path else None,
            },
        }
