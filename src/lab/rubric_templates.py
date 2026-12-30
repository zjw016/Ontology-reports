"""Student process rubric: chained quadruple (action → artifact → reasoning).

Each question's checkpoints are judged in chain_order; intermediate results must be verifiable artifacts of preceding actions,
and analysis must cite the intermediate results from the same question segment. Students may use equivalent paths such as Wireshark/eml/email clients.
"""

from __future__ import annotations

from typing import Any

_STUDENT_OPS = (
    r"Wireshark|Follow|流跟踪|跟流|追踪|重建|\.eml|导出|Export|"
    r"Outlook|邮件客户端|打开邮件|存储为|save|显示过滤器|587|SMTP"
)

GLOBAL_RUBRIC: dict[str, Any] = {
    "purposes": [
        {
            "label": "Filter or browse sessions in Wireshark to locate SMTP/587-related traffic",
            "patterns": [r"过滤|筛选|587|SMTP|会话|Wireshark", _STUDENT_OPS],
            "chain_order": 1,
            "role": "action",
            "depends_on": [],
        }
    ],
    "intermediate_results": [
        {
            "label": "Confirm the protocol/port is SMTP 587 (or a plaintext mail-sending session)",
            "patterns": [r"SMTP|587|submission|邮件.*端口"],
            "required": True,
            "chain_order": 2,
            "role": "artifact",
            "depends_on": [1],
        },
        {
            "label": "Write the email flow endpoints: internal 192.168.1.159 → external 64.12.102.142",
            "patterns": [
                r"192\.168\.1\.159.*64\.12\.102\.142",
                r"64\.12\.102\.142.*192\.168\.1\.159",
                r"159.*AOL|AOL.*159",
            ],
            "required": True,
            "chain_order": 3,
            "role": "artifact",
            "depends_on": [2],
        },
        {
            "label": "Identify the two email TCP streams (1036 and 1038, or write differentiating clues such as 36/454 packets)",
            "patterns": [
                r"1036|1038",
                r"两条|2\s*条|两.*流|2.*SMTP|共.*2",
                r"36\s*包.*454|454\s*包|1036.*1038",
            ],
            "required": True,
            "chain_order": 4,
            "role": "artifact",
            "depends_on": [3],
        },
    ],
    "analysis_hint": "Explain how to filter the above two email streams from all sessions (filters, session list, packet-count comparison, etc.)",
    "analysis_chain_order": 5,
    "analysis_depends_on": [2, 4],
    "intermediate_min_ratio": 1.0,
}

QUESTION_RUBRIC: dict[int, dict[str, Any]] = {
    1: {
        "purposes": [
            {
                "label": "Open the email-related stream or .eml and view the sender field (From/MAIL FROM)",
                "patterns": [r"From|MAIL\s*FROM|发件|eml|Follow|打开", _STUDENT_OPS],
                "chain_order": 1,
                "role": "action",
                "depends_on": [],
            }
        ],
        "intermediate_results": [
            {
                "label": "Extract the sender field or the original SMTP MAIL FROM",
                "patterns": [r"From|MAIL\s*FROM|发件人|sneakyg33k"],
                "required": True,
                "chain_order": 2,
                "role": "artifact",
                "depends_on": [1],
            },
            {
                "label": "Provide the sender address sneakyg33k@aol.com (or sender Ann)",
                "patterns": [r"sneakyg33k|Ann\s*Dercover|@aol\.com"],
                "required": True,
                "chain_order": 3,
                "role": "artifact",
                "depends_on": [2],
            },
        ],
        "analysis_hint": "Explain how to confirm that this address is Ann's mailbox (e.g., consistency with EHLO/subject email)",
        "analysis_chain_order": 4,
        "analysis_depends_on": [2, 3],
    },
    2: {
        "purposes": [
            {
                "label": "Locate AUTH LOGIN in the SMTP stream (or equivalent 334 authentication exchange)",
                "patterns": [r"AUTH\s*LOGIN|AUTH|334|LOGIN|认证", _STUDENT_OPS],
                "chain_order": 1,
                "role": "action",
                "depends_on": [],
            }
        ],
        "intermediate_results": [
            {
                "label": "Extract the AUTH payload (Base64 line for username/password or the 334 response)",
                "patterns": [r"Base64|334|VXNlcm5hbWU|UGFzc3dvcmQ|NTU4cjAwbHo"],
                "required": True,
                "chain_order": 2,
                "role": "artifact",
                "depends_on": [1],
            },
            {
                "label": "Base64-decode to obtain username sneakyg33k@aol.com",
                "patterns": [r"sneakyg33k|Base64.*解码|VXNlcm5hbWU|334.*VXN"],
                "required": True,
                "chain_order": 3,
                "role": "artifact",
                "depends_on": [2],
            },
            {
                "label": "Base64-decode to obtain plaintext password 558r00lz (or write NTU4cjAwbHo=)",
                "patterns": [r"558r00lz|NTU4cjAwbHo|口令|密码.*明文|UGFzc3dvcmQ"],
                "required": True,
                "chain_order": 4,
                "role": "artifact",
                "depends_on": [3],
            },
        ],
        "analysis_hint": "Explain how the password was recovered from the traffic (Base64 decoding steps, not encryption, etc.)",
        "analysis_chain_order": 5,
        "analysis_depends_on": [2, 4],
    },
    3: {
        "purposes": [
            {
                "label": "Open/extract the two SMTP email streams respectively (short stream 1036 and main stream 1038) or two .eml files",
                "patterns": [r"1036|1038|两.*流|两条|\.eml|Follow", _STUDENT_OPS],
                "chain_order": 1,
                "role": "action",
                "depends_on": [],
            },
            {
                "label": "View the recipient field (To/RCPT TO) or headers of the two emails",
                "patterns": [r"To|RCPT|收件人|邮件头", _STUDENT_OPS],
                "chain_order": 3,
                "role": "action",
                "depends_on": [2],
            },
            {
                "label": "Read the body of the rendezvous subject email (email to a lover)",
                "patterns": [r"rendezvous|正文|阅读|打开|sweetheart", _STUDENT_OPS],
                "chain_order": 5,
                "role": "action",
                "depends_on": [4],
            },
        ],
        "intermediate_results": [
            {
                "label": "Write the respective recipients of the two emails: sec558@gmail.com and mistersecretx@aol.com (or stream numbers + recipients)",
                "patterns": [
                    r"sec558@gmail\.com",
                    r"mistersecretx@aol\.com|mistersecretx",
                ],
                "require_all_patterns": True,
                "required": True,
                "chain_order": 2,
                "role": "artifact",
                "depends_on": [1],
            },
            {
                "label": "Cite the rendezvous email subject or body fragment (rendezvous/sweetheart, etc.)",
                "patterns": [r"rendezvous|sweetheart|爱人|秘密"],
                "required": True,
                "chain_order": 4,
                "role": "artifact",
                "depends_on": [3],
            },
        ],
        "analysis_hint": "Compare the two emails and explain that mistersecretx@aol.com is the secret lover (rendezvous meaning an email to a lover, not the contact in the lunch email)",
        "analysis_chain_order": 6,
        "analysis_depends_on": [2, 4],
    },
    4: {
        "purposes": [
            {
                "label": "Open/extract the rendezvous subject email (stream, .eml, or email client)",
                "patterns": [r"rendezvous|eml|Follow|打开|阅读|提取", _STUDENT_OPS],
                "chain_order": 1,
                "role": "action",
                "depends_on": [],
            }
        ],
        "intermediate_results": [
            {
                "label": "Locate the rendezvous subject or email to a lover (write the subject/recipient clue)",
                "patterns": [r"rendezvous|mistersecretx|爱人|秘密.*邮件"],
                "required": True,
                "chain_order": 2,
                "role": "artifact",
                "depends_on": [1],
            },
            {
                "label": "Cite a body fragment (statements related to items to bring)",
                "patterns": [r"正文|bring|passport|bathing|sweetheart|携带|泳装|护照"],
                "required": True,
                "chain_order": 3,
                "role": "artifact",
                "depends_on": [2],
            },
        ],
        "analysis_hint": "Infer the two items required to be brought from the body semantics (fake passport and swimsuit)",
        "analysis_chain_order": 4,
        "analysis_depends_on": [2, 3],
    },
    5: {
        "purposes": [
            {
                "label": "View attachment information in the rendezvous email stream or MIME structure",
                "patterns": [r"附件|MIME|filename|Disposition|Content-Disposition", _STUDENT_OPS],
                "chain_order": 1,
                "role": "action",
                "depends_on": [],
            }
        ],
        "intermediate_results": [
            {
                "label": "Write the attachment filename secretrendezvous.docx (or extract the MIME filename)",
                "patterns": [r"filename|Content-Disposition|secretrendezvous|\.docx|附件名"],
                "required": True,
                "chain_order": 2,
                "role": "artifact",
                "depends_on": [1],
            }
        ],
        "analysis_hint": "Explain which rendezvous email stream the attachment comes from and how it was located",
        "analysis_chain_order": 3,
        "analysis_depends_on": [2],
    },
    6: {
        "purposes": [
            {
                "label": "Recover/export the attachment file secretrendezvous.docx from the email stream",
                "patterns": [r"导出|还原|解码|attachment|secretrendezvous|保存", _STUDENT_OPS],
                "chain_order": 1,
                "role": "action",
                "depends_on": [],
            },
            {
                "label": "Compute the MD5 of the exported attachment",
                "patterns": [r"md5|MD5|md5sum|哈希|计算", _STUDENT_OPS],
                "chain_order": 3,
                "role": "action",
                "depends_on": [2],
            },
        ],
        "intermediate_results": [
            {
                "label": "Confirm the attachment file has been obtained (write the filename or export path)",
                "patterns": [r"secretrendezvous|\.docx|导出|保存|还原"],
                "required": True,
                "chain_order": 2,
                "role": "artifact",
                "depends_on": [1],
            },
            {
                "label": "Write the attachment MD5 value 9e423e11… or the computation process/command output",
                "patterns": [r"md5|MD5|md5sum|哈希|9e423e11"],
                "required": True,
                "chain_order": 4,
                "role": "artifact",
                "depends_on": [3],
            },
        ],
        "analysis_hint": "Explain which email stream the attachment comes from and how the MD5 was computed",
        "analysis_chain_order": 5,
        "analysis_depends_on": [2, 4],
    },
    7: {
        "purposes": [
            {
                "label": "Open secretrendezvous.docx or the map/address content in it",
                "patterns": [r"docx|打开|地图|Address|附件|rendezvous", _STUDENT_OPS],
                "chain_order": 1,
                "role": "action",
                "depends_on": [],
            }
        ],
        "intermediate_results": [
            {
                "label": "Cite location clues in the attachment (map text, city, or country name)",
                "patterns": [r"墨西哥|Mexico|Playa|卡门|Carmen|城市|国家|Address|地图"],
                "required": True,
                "chain_order": 2,
                "role": "artifact",
                "depends_on": [1],
            },
            {
                "label": "Provide the location conclusion clue (Playa del Carmen / Carmen, Mexico, etc.)",
                "patterns": [r"墨西哥|Mexico|Playa|卡门|Carmen"],
                "required": True,
                "chain_order": 3,
                "role": "artifact",
                "depends_on": [2],
            },
        ],
        "analysis_hint": "Explain how the location information is read from the docx/map content",
        "analysis_chain_order": 4,
        "analysis_depends_on": [2, 3],
    },
    8: {
        "purposes": [
            {
                "label": "Open the docx as a container or unzip it to locate embedded images under word/media",
                "patterns": [r"docx|zip|解压|word/media|容器|内嵌", _STUDENT_OPS],
                "chain_order": 1,
                "role": "action",
                "depends_on": [],
            },
            {
                "label": "Compute the MD5 of the embedded image file",
                "patterns": [r"md5|MD5|image|图片|media|计算", _STUDENT_OPS],
                "chain_order": 3,
                "role": "action",
                "depends_on": [2],
            },
        ],
        "intermediate_results": [
            {
                "label": "Explain the embedded image path or filename (e.g., word/media/image1.png)",
                "patterns": [r"word/media|media/|image\d|内嵌|嵌入"],
                "required": True,
                "chain_order": 2,
                "role": "artifact",
                "depends_on": [1],
            },
            {
                "label": "Write the embedded image MD5 value aadeace5… or the computation output",
                "patterns": [r"md5|MD5|aadeace5|image|图片"],
                "required": True,
                "chain_order": 4,
                "role": "artifact",
                "depends_on": [3],
            },
        ],
        "analysis_hint": "Explain where the embedded image is located in the docx and what object the MD5 corresponds to",
        "analysis_chain_order": 5,
        "analysis_depends_on": [2, 4],
    },
}

QUESTION_EVIDENCE: dict[int, dict[str, Any]] = {
    1: {
        "label": "Screenshot of sender address or MAIL FROM / From field",
        "patterns": [r"截图|图\s*\d|Wireshark|From|MAIL\s*FROM|发件|@aol"],
    },
    2: {
        "label": "AUTH authentication screenshot or Base64/password decoding process",
        "patterns": [r"截图|AUTH|认证|334|Base64|LOGIN|口令|密码"],
    },
    3: {
        "label": "Screenshot of recipients of the two emails or To/RCPT/rendezvous field",
        "patterns": [r"截图|To|RCPT|收件|mistersecretx|sec558|rendezvous"],
    },
    4: {
        "label": "rendezvous email body/screenshot",
        "patterns": [r"截图|rendezvous|正文|bring|passport|bathing|sweetheart"],
    },
    5: {
        "label": "Attachment name MIME/filename screenshot",
        "patterns": [r"截图|filename|Content-Disposition|secretrendezvous|\.docx|附件"],
    },
    6: {
        "label": "Screenshot of attachment export or MD5 computation",
        "patterns": [r"截图|md5|MD5|md5sum|哈希|导出|secretrendezvous"],
    },
    7: {
        "label": "Screenshot of map/docx location",
        "patterns": [r"截图|地图|docx|Address|墨西哥|Mexico|卡门|Playa|Carmen"],
    },
    8: {
        "label": "Screenshot of embedded image in docx or word/media MD5",
        "patterns": [r"截图|word/media|嵌入|图片|docx|zip|MD5|md5"],
    },
}
