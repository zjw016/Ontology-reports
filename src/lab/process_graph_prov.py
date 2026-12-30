"""PROV-DM 风格确定性构图：LLM 仅转写截图，正文+转写按时间线建过程图。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..agent.config import LLMConfig
from .image_transcript import transcribe_figures_from_blocks
from .parse_report import (
    DocxBlock,
    _detect_student_meta,
    extract_entities_from_text,
    extract_filenames_from_text,
    filter_blocks_for_evidence,
    iter_docx_blocks,
    segment_questions,
)
from .entity_resolver import artifact_entity_key, consolidate_graph_entities
from .process_graph import (
    NODE_ACTION,
    NODE_INFERENCE,
    NODE_OBSERVATION,
    REL_PRODUCES,
    REL_SUPPORTS,
    REL_USES,
    _SCHEMA,
    _GraphBuilder,
    _norm_key,
    build_global_timeline_chain,
    backfill_question_answers_in_understanding,
    build_question_chain_from_semantic,
    infer_answer_from_semantic,
    chain_step_reachable,
    format_chain_demo_markdown,
    summarize_process_graph,
    validate_question_chain,
)

# PROV-DM: Activity --used--> Entity; Activity --wasGeneratedBy--> Entity; Entity --supports--> Inference
PROV_ACTIVITY = "prov:Activity"
PROV_ENTITY = "prov:Entity"
PROV_AGENT = "prov:Agent"
PROV_USED = "prov:used"

_OBS_INPUT_RE = re.compile(
    r"base64\s*输入|输入\s*=|密文|encoded|编码后|待解码|源文件|源数据|"
    r"username\s*[:=]|password\s*[:=]",
    re.I,
)
_OBS_OUTPUT_RE = re.compile(
    r"结果|解码后|decoded|明文|输出|识别为|发现|hash|md5|mail from|rcpt to|"
    r"235\s|250\s|subject|auth\s*login",
    re.I,
)
_SPLIT_COMPOUND_ACTION_RE = re.compile(
    r"^(?P<a>.+?)\s*(?:并|，并|然后|再)\s*(?:(?:用|使用)\s*)?(?P<b>Base64\s*解码.*)$",
    re.I,
)
_SMTP_OBS_RE = re.compile(r"auth|login|334|smtp|mail from|rcpt to|username|password", re.I)
_ARTIFACT_FILE_RE = re.compile(r"([\w.-]+\.(?:eml|pcap|docx|png|jpg))", re.I)
_ARTIFACT_PCAP_OBS_RE = re.compile(r"\.pcap|pcap\s*文件|文件名.*pcap", re.I)
_ARTIFACT_EML_OBS_RE = re.compile(r"\.eml|保存文件.*eml|文件名.*eml", re.I)
_ARTIFACT_DOCX_OBS_RE = re.compile(r"\.docx|secretrendezvous", re.I)

# action label 模式 → 隐式 operand（observation 匹配模式, 最多链接数）
_IMPLICIT_USE_RULES: list[tuple[re.Pattern[str], re.Pattern[str], int]] = [
    (re.compile(r"过滤|filter", re.I), _ARTIFACT_PCAP_OBS_RE, 1),
    (re.compile(r"跟流|追踪|follow|tcp\.stream", re.I), _ARTIFACT_PCAP_OBS_RE, 1),
    (re.compile(r"打开.*pcap|pcap.*打开|Wireshark 打开", re.I), _ARTIFACT_PCAP_OBS_RE, 1),
    (re.compile(r"查找|定位", re.I), _ARTIFACT_PCAP_OBS_RE, 1),
    (re.compile(r"AUTH|RCPT|MAIL FROM|SMTP|MAIL", re.I), _ARTIFACT_PCAP_OBS_RE, 1),
    (re.compile(r"打开.*eml|eml.*打开|邮件客户端|打开 eml", re.I), _ARTIFACT_EML_OBS_RE, 1),
    (re.compile(r"打开.*docx|docx.*查看|docx.*嵌入|word.*media", re.I), _ARTIFACT_DOCX_OBS_RE, 1),
    (re.compile(r"计算图片.*md5|图片.*md5.*哈希", re.I), re.compile(r"\.png|图片\d*\.png|image\.png", re.I), 1),
    (re.compile(r"计算.*md5|md5.*哈希|文件.*哈希|哈希", re.I), re.compile(r"\.png|图片\d*\.png|image\.png", re.I), 1),
    (re.compile(r"计算.*md5|md5.*哈希|文件.*哈希|哈希", re.I), _ARTIFACT_DOCX_OBS_RE, 1),
    (re.compile(r"另存.*eml|保存.*eml", re.I), _ARTIFACT_PCAP_OBS_RE, 1),
    (re.compile(r"base64|解码", re.I), re.compile(r"base64\s*输入|NTU4cjAwbHo|输入\s*=", re.I), 1),
    (re.compile(r"重复|上述|第二封|两封", re.I), _ARTIFACT_PCAP_OBS_RE, 1),
    (re.compile(r"图片|png|嵌入|media", re.I), re.compile(r"png|image|嵌入|media|word/", re.I), 1),
]

_ACTION_RE = re.compile(
    r"(打开|过滤|筛选|追踪|跟踪|Follow|Save\s*As|另存|导出|解码|计算|解压|查看|定位|"
    r"Wireshark|smtp\.|tcp\.port|AUTH|MAIL\s*FROM|RCPT\s*TO|md5|MD5|存为|保存成)",
    re.I,
)
_INFERENCE_RE = re.compile(
    r"(因此|所以|说明|推断|故|可见|得出|判断|比对|比较|证实|证明|可以得出|秘密爱人|"
    r"即为|就是|表明|意味着)",
)
_STEP_RE = re.compile(r"^[（(]?\s*\d+\s*[）).、．]\s*")
_QUESTION_HDR = re.compile(
    r"^[（(]?\s*([1-8])\s*[）)]\s*(?:Ann|他们|嵌入|附件|图片|约会)",
    re.I,
)

# 每题关键实体锚点（用于答案匹配辅助，链路由 answer_node 回溯生成）
@dataclass
class TimelineItem:
    block_index: int
    kind: str  # text | figure_transcript
    figure: str = ""
    text: str = ""
    scope: str = "global"
    question_index: int = 0
    span_id: str = ""
    transcript: dict[str, Any] = field(default_factory=dict)
    entities: dict[str, list[str]] = field(default_factory=dict)
    # LLM 正文标注：同一段可有多条（action + observation 拆分）
    llm_spans: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class FusedProcessStep:
    """正文段落 + 关联截图概要说明，作为过程图抽取的统一输入。"""

    block_index: int
    span_id: str
    text: str
    fused_narrative: str
    scope: str = "global"
    question_index: int = 0
    figure: str = ""
    figure_caption: str = ""
    figure_block_index: int = 0
    transcript: dict[str, Any] = field(default_factory=dict)
    figures: list[dict[str, Any]] = field(default_factory=list)
    llm_spans: list[dict[str, Any]] = field(default_factory=list)


def _figure_caption_from_transcript(tr: dict[str, Any], figure: str = "") -> str:
    """Screenshot caption: the full visible summary plus every field and raw line.

    The screenshots are the student's primary evidence, so the caption must carry
    what the pane actually displays (Host, request line, title, form items, ...).
    Without them the process extractor can only see the surrounding prose, and a
    report whose narrative is thin looks like it did nothing.
    """
    parts: list[str] = []
    seen: set[str] = set()

    def _add(text: str) -> None:
        item = str(text or "").strip()
        if not item or item in seen:
            return
        seen.add(item)
        parts.append(item)

    _add(str(tr.get("visible_summary") or ""))
    for field in tr.get("fields") or []:
        if not isinstance(field, dict):
            continue
        name = str(field.get("name") or "").strip()
        value = str(field.get("value") or "").strip()
        if name and value:
            _add(f"{name}: {value}")
        elif name:
            _add(name)
        elif value:
            _add(value)
    for line in tr.get("raw_lines") or []:
        _add(str(line or "").strip().rstrip("\\r\\n"))
    if parts:
        return " | ".join(parts)
    fig = figure or str(tr.get("figure") or "")
    return f"{fig} 界面截图" if fig else ""


def build_fused_steps(timeline: list[TimelineItem]) -> list[FusedProcessStep]:
    """将「正文 + 其后连续多张截图说明」融合为过程抽取步骤。"""
    steps: list[FusedProcessStep] = []
    i = 0
    while i < len(timeline):
        item = timeline[i]
        if item.kind != "text":
            i += 1
            continue

        fig_items: list[TimelineItem] = []
        j = i + 1
        while j < len(timeline) and timeline[j].kind == "figure_transcript":
            fig_items.append(timeline[j])
            j += 1

        figure_entries: list[dict[str, Any]] = []
        fused_parts = [item.text.strip()]
        for fig_item in fig_items:
            tr = dict(fig_item.transcript or {})
            figure = fig_item.figure or str(tr.get("figure") or "")
            caption = _figure_caption_from_transcript(tr, figure)
            figure_entries.append(
                {
                    "figure": figure,
                    "caption": caption,
                    "block_index": fig_item.block_index,
                    "transcript": tr,
                }
            )
            if caption and figure:
                fused_parts.append(f"[{figure}：{caption}]")

        text = item.text.strip()
        fused = "\n".join(fused_parts)
        primary = figure_entries[0] if figure_entries else {}
        steps.append(
            FusedProcessStep(
                block_index=item.block_index,
                span_id=item.span_id or f"t_{item.block_index}",
                text=text,
                fused_narrative=fused,
                scope=item.scope,
                question_index=item.question_index,
                figure=str(primary.get("figure") or ""),
                figure_caption=str(primary.get("caption") or ""),
                figure_block_index=int(primary.get("block_index") or 0),
                transcript=dict(primary.get("transcript") or {}),
                figures=figure_entries,
                llm_spans=list(item.llm_spans),
            )
        )
        i = j
    return steps


def _build_entity_properties(
    label: str,
    facts: list[str],
    entity_key: str,
) -> dict[str, str]:
    """实体属性：类型、标识符及 label 中的键值对。"""
    props: dict[str, str] = {}
    if entity_key.startswith("file:"):
        fn = entity_key[5:]
        props["type"] = "file"
        props["filename"] = fn
        if "." in fn:
            props["extension"] = fn.rsplit(".", 1)[-1]
    elif entity_key.startswith("email:"):
        props["type"] = "email"
        props["email"] = entity_key[6:]
    elif entity_key.startswith("md5:"):
        props["type"] = "hash"
        props["hash"] = entity_key[4:]
        props["algorithm"] = "md5"
    m = re.match(r"^(.+?)\s*=\s*(.+)$", (label or "").strip())
    if m:
        props[m.group(1).strip().lower()] = m.group(2).strip()
    for fact in facts or []:
        if "@" in fact and "email" not in props:
            props.setdefault("email", fact.lower())
        elif re.fullmatch(r"[a-f0-9]{32}", fact, re.I) and "hash" not in props:
            props.setdefault("hash", fact.lower())
    return props


def _name_from_docx_stem(path: Path) -> tuple[str, str]:
    stem = path.stem
    m = re.search(r"(\d{8,12})", stem)
    sid = m.group(1) if m else ""
    name = re.sub(r"\d{8,12}", "", stem)
    name = re.sub(r"[-_\s副本()（）\[\]]+", "", name).strip()
    return name, sid


def apply_text_span_labels(
    timeline: list[TimelineItem],
    grouped: dict[str, list[dict[str, Any]]],
) -> None:
    """将 LLM 标注写回时间线正文项（一段可对应多条 role）。"""
    for item in timeline:
        if item.kind != "text" or not item.span_id:
            continue
        spans = grouped.get(item.span_id)
        if spans:
            item.llm_spans = list(spans)


def _normalize_action_label(label: str, context: str = "") -> str:
    """action 只写操作；具体文件名、邮箱等由 observation 承载。"""
    text = (label or "").strip()
    if not text:
        return text
    blob = f"{text} {context}".lower()
    if re.search(r"保存|另存|存为|save\s*as|export", text, re.I) and re.search(r"eml", blob):
        return "Wireshark 另存 TCP 流为 eml"
    if re.search(r"base64|解码", text, re.I) and re.search(r"334|下一包|口令|密码", text, re.I):
        return "Base64 解码"
    if re.search(r"打开.*eml|eml.*打开|邮件客户端", text, re.I):
        m = re.search(r"([\w.-]+\.eml)", text, re.I)
        if m:
            return f"打开 eml 查看 {m.group(1)}"
        return "打开 eml 查看邮件"
    if re.search(r"打开.*docx|docx.*打开", text, re.I):
        return "打开 docx 查看正文/嵌入内容"
    if re.search(r"另存|导出|提取", text, re.I) and re.search(r"图片|png|嵌入|media", blob):
        return "另存 docx 嵌入图片"
    if re.search(r"md5|哈希", text, re.I) and re.search(r"图片|png|嵌入|media", blob):
        return "计算图片 MD5 哈希"
    if re.search(r"md5|哈希", text, re.I) and not re.search(r"另存|导出|提取", text, re.I):
        return "计算文件 MD5 哈希"
    cleaned = _ARTIFACT_FILE_RE.sub("", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ，,;；")
    return cleaned or text


def refine_text_span_labels(
    grouped: dict[str, list[dict[str, Any]]],
    *,
    apply_hardcoded_refinement: bool = False,
) -> None:
    """可选的确定性修正（默认关闭；LLM 抽取结果应原样入库）。"""
    if not apply_hardcoded_refinement:
        return
    for sid, spans in grouped.items():
        refined: list[dict[str, Any]] = []
        for sp in spans:
            role = sp.get("role")
            if role == NODE_OBSERVATION:
                lab = str(sp.get("label") or "")
                if re.search(r"558r00lz", lab, re.I) and re.search(r"密码|口令|邮箱", lab, re.I):
                    refined.append({**sp, "label": "Base64输出 = 558r00lz"})
                    continue
            if role != NODE_ACTION:
                refined.append(sp)
                continue
            raw = str(sp.get("label") or "")
            parts = _split_compound_action_label(raw)
            for part in parts:
                refined.append({**sp, "label": _normalize_action_label(part)})
            seen: set[str] = set()
            skip_artifact_split = bool(
                re.search(r"保存|另存", raw, re.I)
                and re.search(r"eml", raw, re.I)
                and not _ARTIFACT_FILE_RE.search(raw)
            )
            if not skip_artifact_split:
                for m in _ARTIFACT_FILE_RE.finditer(raw):
                    fn = m.group(1)
                    key = fn.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    refined.append(
                        {
                            "span_id": sid,
                            "role": NODE_OBSERVATION,
                            "label": f"保存文件 {fn}",
                            "related_questions": list(sp.get("related_questions") or []),
                        }
                    )
        grouped[sid] = refined


def _spawn_file_artifacts_from_label(
    builder: ProvGraphBuilder,
    item: TimelineItem,
    raw_label: str,
    *,
    base_src: dict[str, Any],
    role_source: str,
) -> None:
    seen: set[str] = set()
    for m in _ARTIFACT_FILE_RE.finditer(raw_label):
        fn = m.group(1)
        key = fn.lower()
        if key in seen:
            continue
        seen.add(key)
        src = dict(base_src)
        src["role_source"] = f"{role_source}+artifact_split"
        builder._add(
            ntype=NODE_OBSERVATION,
            label=f"保存文件 {fn}",
            item=item,
            source=src,
            facts=[fn],
        )


def _observation_facts(label: str, context: str = "") -> list[str]:
    """observation 节点：从 label 抽取可核对实体；action/inference 不用。"""
    blob = f"{label} {context}".strip()
    ents = extract_entities_from_text(blob)
    facts: list[str] = []
    for v in ents.values():
        facts.extend(v)
    if not facts and label.strip():
        facts = [label.strip()[:80]]
    return sorted(set(facts))


def _spawn_observations_from_text(
    builder: ProvGraphBuilder,
    item: TimelineItem,
    text: str,
) -> None:
    """规则兜底：action 段落后自动拆出 observation（实体来自正文）。"""
    ents = extract_entities_from_text(text)
    seen: set[str] = set()
    for kind in ("emails", "md5", "filenames", "filters", "ports", "ips"):
        for val in ents.get(kind) or []:
            key = val.lower()
            if key in seen:
                continue
            seen.add(key)
            src = _source_for_item(item, kind="text", quote=text)
            src["prov_role"] = PROV_ENTITY
            src["role_source"] = "rules_split"
            builder._add(
                ntype=NODE_OBSERVATION,
                label=val[:160],
                item=item,
                source=src,
                facts=[val],
            )


def _classify_text_role(text: str) -> str:
    t = (text or "").strip()
    if not t or len(t) < 4:
        return "skip"
    if _INFERENCE_RE.search(t):
        return NODE_INFERENCE
    if _ACTION_RE.search(t) or _STEP_RE.match(t):
        return NODE_ACTION
    ents = extract_entities_from_text(t)
    if any(ents.values()):
        return NODE_OBSERVATION
    if len(t) >= 12:
        return NODE_OBSERVATION
    return "skip"


# ---------------------------------------------------------------------------
# 截图转写 → observation：只 materialize canonical 实体 + 少量取证事实
# （不依赖 scene 枚举、不依赖固定字段名；适用于字段缺失/结构不同的报告）
# ---------------------------------------------------------------------------

_TRANSCRIPT_UI_NOISE_RE = re.compile(
    r"窗口标题|保存类型|当前路径|所有文件|工作盘|Save Stream Content As|"
    r"计算耗时|加载数据|fakepath|Backwards|分组[:：]\s*\d+|"
    r"^\s*X-(?:Priority|Mailer|MSMail)|^This is a multi-part|^--=NextPart|"
    r"^\s*Ethernet II,|^\s*Internet Protocol|^\s*User Datagram|^\s*Syslog",
    re.I | re.M,
)


def _transcript_text_blob(tr: dict[str, Any]) -> str:
    parts: list[str] = [str(tr.get("visible_summary") or "")]
    for f in tr.get("fields") or []:
        parts.append(f"{f.get('name', '')} {f.get('value', '')}")
    parts.extend(str(x) for x in (tr.get("raw_lines") or []))
    parts.extend(str(x) for x in (tr.get("filenames") or []))
    parts.extend(str(x) for x in (tr.get("emails") or []))
    parts.extend(str(x) for x in (tr.get("md5") or []))
    return " ".join(p for p in parts if p)


def _is_transcript_ui_noise(text: str) -> bool:
    t = (text or "").strip()
    if not t or len(t) < 2:
        return True
    if _TRANSCRIPT_UI_NOISE_RE.search(t):
        return True
    if re.fullmatch(r"[\W\d\s]+", t):
        return True
    return False


def _canonical_label_for_entity_key(entity_key: str) -> str:
    kind, _, val = entity_key.partition(":")
    if kind == "file":
        return f"eml 文件 {val}" if val.endswith(".eml") else f"文件 {val}"
    if kind == "email":
        return f"邮箱 {val}"
    if kind == "md5":
        return f"MD5 {val}"
    return val


def _filename_hints_from_actions(action_labels: list[str]) -> set[str]:
    hints: set[str] = set()
    for label in action_labels:
        h = _filename_hint_from_label(label)
        if h:
            hints.add(h.lower())
    return hints


def _primary_filename_hint(action_labels: list[str], blob: str) -> str | None:
    hints = _filename_hints_from_actions(action_labels)
    if len(hints) == 1:
        return next(iter(hints))
    if hints:
        return sorted(hints)[0]
    names = extract_filenames_from_text(blob)
    if not names:
        return None
    if len(names) == 1:
        return names[0]
    emls = [n for n in names if n.endswith(".eml")]
    if emls:
        return emls[-1]
    return names[-1]


def _collect_entity_observations_from_blob(blob: str) -> list[dict[str, Any]]:
    """从任意形状转写文本抽取 canonical 实体 observation（按 entity_key 去重）。"""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []

    def add(label: str, facts: list[str]) -> None:
        if _is_transcript_ui_noise(label):
            return
        ek = artifact_entity_key(label, facts)
        if not ek or ek in seen:
            return
        seen.add(ek)
        out.append(
            {
                "label": _canonical_label_for_entity_key(ek),
                "facts": facts,
                "entity_key": ek,
            }
        )

    ents = extract_entities_from_text(blob)
    for fn in ents.get("filenames") or []:
        add(f"文件 {fn}", [fn])
    for email in ents.get("emails") or []:
        add(f"邮箱 {email}", [email])
    for md5 in ents.get("md5") or []:
        add(f"MD5 {md5}", [md5.lower()])
    return out


def _is_metadata_header_line(line: str) -> bool:
    return bool(
        re.match(
            r"^(发件人|收件人|主题|时间|附件|from|to|subject|date|主\s*题|时\s*间)\s*[:：]",
            line.strip(),
            re.I,
        )
    )


def _action_needs_content_observations(action_labels: list[str]) -> bool:
    if any(_action_produces_file(al) for al in action_labels):
        return False
    return any(
        re.search(r"打开|查看|跟流|读|smtp|邮件|正文|客户端", al, re.I)
        for al in action_labels
    )


def _is_mime_or_header_line(line: str) -> bool:
    return bool(
        re.match(
            r"^(content-|x-mime|mime-version|message-id|received:|return-path|"
            r"this is a multi|boundary=|--[0-9a-f]{8,})",
            line.strip(),
            re.I,
        )
    )


def _collect_content_lines_from_transcript(tr: dict[str, Any]) -> list[dict[str, Any]]:
    """从 raw_lines / summary 抽取非实体、非 UI 的正文类 observation。"""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for line in list(tr.get("raw_lines") or []) + [str(tr.get("visible_summary") or "")]:
        text = str(line).strip()
        if len(text) < 12 or _is_transcript_ui_noise(text) or _is_metadata_header_line(text):
            continue
        if _is_mime_or_header_line(text):
            continue
        if artifact_entity_key(text, [text]):
            continue
        key = text[:80].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({"label": text[:160], "facts": [text], "entity_key": ""})
    return out


def _collect_protocol_facts_from_transcript(tr: dict[str, Any]) -> list[dict[str, Any]]:
    """无 entity_key 但可核对的协议/过滤器/Base64 字段事实（每条独立，不 dump raw_lines）。"""
    blob = _transcript_text_blob(tr)
    ents = extract_entities_from_text(blob)
    seen: set[str] = set()
    out: list[dict[str, Any]] = []

    def add_fact(label: str, facts: list[str]) -> None:
        if _is_transcript_ui_noise(label):
            return
        if artifact_entity_key(label, facts):
            return
        k = label[:80].lower()
        if k in seen:
            return
        seen.add(k)
        out.append({"label": label[:160], "facts": facts, "entity_key": ""})

    for filt in ents.get("filters") or []:
        add_fact(f"过滤器 = {filt}", [filt])
    for cmd in tr.get("smtp_commands") or []:
        add_fact(f"SMTP {cmd}", [str(cmd).lower()])
    for f in tr.get("fields") or []:
        name, value = str(f.get("name", "")), str(f.get("value", "")).strip()
        if not value:
            continue
        pair = f"{name} = {value}"
        if _is_transcript_ui_noise(pair):
            continue
        if artifact_entity_key(value, [value]):
            continue
        if re.search(
            r"过滤|filter|base64|解码|MAIL FROM|RCPT TO|Subject|主题|发件|收件|AUTH",
            name,
            re.I,
        ):
            add_fact(pair, [value])
    return out


def _entity_matches_action_context(
    entity_key: str,
    action_labels: list[str],
    blob: str,
) -> bool:
    if not action_labels:
        return True
    hints = _filename_hints_from_actions(action_labels)
    if not hints:
        ph = _primary_filename_hint(action_labels, blob)
        if ph:
            hints = {ph}

    if entity_key.startswith("file:"):
        fn = entity_key.split(":", 1)[1]
        if hints:
            return fn in hints
        if any(re.search(r"图片|png|嵌入", al, re.I) for al in action_labels):
            return fn.endswith(".png")
        if any(re.search(r"md5|哈希", al, re.I) for al in action_labels):
            return fn.endswith((".docx", ".png", ".jpg", ".jpeg"))
        return True
    if entity_key.startswith("email:"):
        return any(
            re.search(r"smtp|mail|rcpt|auth|邮件|邮箱|eml", al, re.I) for al in action_labels
        )
    if entity_key.startswith("md5:"):
        return any(re.search(r"md5|哈希", al, re.I) for al in action_labels)
    return True


def _extract_figure_observations(
    tr: dict[str, Any],
    action_labels: list[str],
) -> list[dict[str, Any]]:
    """
    Action 驱动的截图 observation 抽取：
    - 实体：email / file / md5（全局 canonical，按 action 上下文过滤预览噪声）
    - 事实：过滤器、SMTP 命令、Base64 字段等
    """
    blob = _transcript_text_blob(tr)
    entities = _collect_entity_observations_from_blob(blob)
    selected = [
        e
        for e in entities
        if _entity_matches_action_context(e["entity_key"], action_labels, blob)
    ]
    if not selected and entities and action_labels:
        primary = _primary_filename_hint(action_labels, blob)
        if primary:
            selected = [
                e for e in entities if e["entity_key"] == f"file:{primary.lower()}"
            ]
    if not selected:
        selected = entities

    protocol = _collect_protocol_facts_from_transcript(tr)
    if _action_needs_content_observations(action_labels):
        protocol.extend(_collect_content_lines_from_transcript(tr))
    seen = {e["entity_key"] for e in selected if e.get("entity_key")}
    out = list(selected)
    for fact in protocol:
        if fact["label"][:80].lower() not in {x["label"][:80].lower() for x in out}:
            out.append(fact)
    return out


def _action_produces_file(label: str) -> bool:
    return bool(re.search(r"另存|保存|导出|save", label or "", re.I))


def _action_consumes_file(label: str) -> bool:
    return bool(
        re.search(r"打开|查看|计算|md5|哈希|解码|base64", label or "", re.I)
    )


def _observation_label_from_transcript(tr: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """兼容旧调用：无 action 上下文时仅返回 canonical 实体。"""
    return [
        (o["label"], o["facts"])
        for o in _extract_figure_observations(tr, [])
    ]


def _split_compound_action_label(label: str) -> list[str]:
    """复合 action 拆成多个独立操作（如 另存图片 + 计算哈希）。"""
    text = (label or "").strip()
    if not text:
        return []
    m = _SPLIT_COMPOUND_ACTION_RE.match(text)
    if m:
        return [m.group("a").strip(), m.group("b").strip()]
    if re.search(r"查找.*AUTH.*LOGIN", text, re.I) and re.search(r"Base64|解码", text, re.I):
        head = re.split(r"\s*(?:并|，并|然后|再)\s*", text, maxsplit=1)[0].strip()
        head = re.sub(r"\s*(?:并|，).*$", "", head).strip() or head
        return [head, "Base64 解码"]
    if re.search(r"另存|导出|提取", text, re.I) and re.search(r"哈希|md5", text, re.I):
        save_raw = re.split(r"\s*(?:并|，|,|然后|再)\s*", text, maxsplit=1)[0].strip()
        save_raw = re.sub(r"\s*(?:并|，)\s*计算.*$", "", save_raw).strip() or save_raw
        return [_normalize_action_label(save_raw), "计算图片 MD5 哈希"]
    return [text]


def _action_from_transcript(tr: dict[str, Any]) -> str | None:
    acts = _actions_from_transcript(tr)
    return acts[0] if acts else None


def _actions_from_transcript(tr: dict[str, Any]) -> list[str]:
    scene = str(tr.get("scene") or "")
    fields = tr.get("fields") or []
    fields_blob = " ".join(f"{f.get('name','')} {f.get('value','')}" for f in fields)
    summary = str(tr.get("visible_summary") or "")
    blob = f"{summary} {fields_blob}".lower()
    smtp_cmds = [str(c).upper() for c in (tr.get("smtp_commands") or [])]
    has_base64_field = any(re.search(r"base64|解码", str(f.get("name", "")), re.I) for f in fields)
    has_auth = "AUTH LOGIN" in smtp_cmds or bool(re.search(r"auth\s*login", blob, re.I))

    if has_base64_field and has_auth:
        return ["查找 AUTH LOGIN 命令", "Base64 解码"]
    if has_base64_field and re.search(r"base64|解码", blob):
        return ["Base64 解码"]

    if any(re.search(r"base64|解码", str(f.get("name", "")), re.I) for f in fields):
        if has_auth or re.search(r"auth|口令|密码|password", blob, re.I):
            return ["查找 AUTH LOGIN 命令", "Base64 解码"]
        return ["Base64 解码截图字段"]
    if re.search(r"base64|解码", blob) and re.search(r"auth|smtp|wireshark|口令", blob, re.I):
        if has_auth:
            return ["查找 AUTH LOGIN 命令", "Base64 解码"]
        return ["Base64 解码"]

    if scene == "wireshark_filter" or "filter" in fields_blob.lower() or "过滤" in fields_blob:
        filt = next(
            (f.get("value") for f in fields if "过滤" in str(f.get("name", ""))),
            fields_blob[:60],
        )
        return [f"Wireshark 过滤：{filt or tr.get('visible_summary', '截图过滤器')}"]
    if scene in ("wireshark_follow", "wireshark_smtp", "wireshark_list"):
        if "AUTH LOGIN" in smtp_cmds:
            return [f"查找 AUTH LOGIN 命令（{tr.get('figure', '')}）"]
        return [f"Wireshark 跟流/读 SMTP（{tr.get('figure', '')}）"]
    if scene == "md5_tool" or (
        re.search(r"md5|哈希", blob, re.I) and re.search(r"计算|工具|hash", blob, re.I)
    ):
        if re.search(r"\.png|图片", blob, re.I):
            return ["计算图片 MD5 哈希"]
        return ["计算文件 MD5 哈希"]
    if re.search(r"save\s*stream|另存.*tcp|保存.*流|save as", blob, re.I) and re.search(
        r"\.eml", blob, re.I
    ):
        fn = _primary_filename_hint([], _transcript_text_blob(tr))
        if fn:
            return [f"Wireshark 另存 TCP 流为 {fn}"]
        return ["Wireshark 另存 TCP 流为 eml"]
    if re.search(r"打开|查看|邮件客户端|wps|outlook", blob, re.I) and re.search(
        r"\.eml", blob, re.I
    ):
        fn = _primary_filename_hint([], _transcript_text_blob(tr))
        if fn:
            return [f"打开 eml 查看 {fn}"]
        return ["打开 eml 查看邮件"]
    if scene == "docx_view" or (
        re.search(r"docx|word|wps", blob, re.I) and re.search(r"打开|查看|正文|嵌入", blob, re.I)
    ):
        return ["打开 docx 查看正文/嵌入内容"]
    if scene == "attachment_list":
        return ["查看邮件附件列表"]
    if scene == "map" and not re.search(r"wireshark|smtp|base64|tcp\.stream|跟流", blob, re.I):
        return ["查看地图/地点截图"]
    if fields or tr.get("emails") or tr.get("md5") or tr.get("filenames"):
        return [f"查看截图 {tr.get('figure', '')}"]
    return []


def _is_md5_tool_input_label(label: str) -> bool:
    lab = (label or "").strip()
    if re.search(r"文件路径|文件名|fakepath|待哈希|源文件|开始计算", lab, re.I):
        return True
    if re.search(r"^文件\s", lab, re.I) and re.search(r"\.(?:png|docx|jpg|jpeg)", lab, re.I):
        return True
    return False


def _is_md5_tool_output_label(label: str) -> bool:
    lab = (label or "").strip()
    if re.search(r"\b[a-f0-9]{32}\b", lab, re.I):
        return True
    if re.search(r"MD5值|md5值|哈希值", lab, re.I):
        return True
    return False


def _observation_io_role(label: str) -> str:
    """同屏/同段 observation 相对当前 action 是输入还是产出。"""
    if _OBS_INPUT_RE.search(label):
        return "input"
    if _OBS_OUTPUT_RE.search(label):
        return "output"
    return "output"


def _is_base64_decode_input_label(label: str) -> bool:
    lab = (label or "").strip()
    if re.search(r"base64\s*输入", lab, re.I):
        return True
    if _OBS_INPUT_RE.search(lab) and re.search(r"base64|NTU4|UGFzc3|密文", lab, re.I):
        return True
    if re.match(r"^334\s", lab, re.I):
        return False
    if "NTU4cjAwbHo=" in lab:
        return True
    if re.fullmatch(r"NTU4cjAwbHo=", lab):
        return True
    return False


def _is_base64_decode_output_label(label: str) -> bool:
    lab = (label or "").strip()
    if re.search(r"base64\s*(输出|解码结果)|解码结果", lab, re.I):
        return True
    if re.search(r"(口令|密码|输出)\s*[=＝]", lab, re.I) and re.search(r"558r00lz", lab, re.I):
        return True
    if re.search(r"558r00lz", lab, re.I) and re.search(r"密码|口令|输出|解码", lab, re.I):
        return True
    return False


def _is_auth_find_output_label(label: str) -> bool:
    lab = (label or "").strip()
    if _is_base64_decode_input_label(lab) or _is_base64_decode_output_label(lab):
        return False
    if re.match(r"^334\s", lab, re.I):
        return True
    if _SMTP_OBS_RE.search(lab):
        return True
    if re.search(r"^250-|^235\s", lab, re.I):
        return True
    return False


def _decode_input_score(label: str) -> int:
    lab = (label or "").strip()
    if re.search(r"base64\s*输入", lab, re.I):
        return 100
    if "NTU4cjAwbHo=" in lab:
        return 90
    if re.fullmatch(r"[A-Za-z0-9+/=]{8,}=?", lab):
        return 60
    if re.match(r"^334\s", lab, re.I):
        return 0
    return 10


def _artifact_entity_key(label: str, facts: list[str] | None = None) -> str:
    return artifact_entity_key(label, facts)


def _observation_entity_key(
    label: str,
    facts: list[str] | None = None,
    source: dict[str, Any] | None = None,
) -> str:
    """观测 dedupe：同一邮箱/文件/哈希全局唯一；1.eml 与 11.eml 保持不同。"""
    return artifact_entity_key(label, facts)


def _resolve_observation_entity_key(
    label: str,
    facts: list[str] | None,
    properties: dict[str, str] | None,
    source: dict[str, Any] | None = None,
) -> str:
    """截图节点用 screenshot:图N，避免摘要中的文件名导致与 eml 节点合并。"""
    props = properties or {}
    if str(props.get("type") or "").lower() == "screenshot" or props.get("role") == "screenshot_evidence":
        ck = str(props.get("canonical_key") or "").strip()
        if ck.startswith("screenshot:"):
            return ck
        fig = str(props.get("figure") or "").strip()
        if fig:
            return f"screenshot:{fig}"
    preset = str(props.get("canonical_key") or "").strip()
    if preset:
        return preset
    return _observation_entity_key(label, facts, source)


def _artifact_category(entity_key: str) -> str:
    if not entity_key:
        return ""
    if entity_key.startswith("file:"):
        ext = entity_key.rsplit(".", 1)[-1]
        return f"file.{ext}"
    return entity_key.split(":", 1)[0]


def _filename_hint_from_label(label: str) -> str:
    names = extract_filenames_from_text(label or "")
    if not names:
        return ""
    emls = [n for n in names if n.endswith(".eml")]
    if emls:
        return emls[-1]
    return names[-1]


def _entity_tokens(text: str) -> set[str]:
    ents = extract_entities_from_text(text)
    tokens: set[str] = set()
    for vals in ents.values():
        for v in vals:
            tokens.add(v.lower())
    for m in re.finditer(r"[\w.+-]+@[\w.-]+\.\w+", text, re.I):
        tokens.add(m.group(0).lower())
    for m in re.finditer(r"\b[a-f0-9]{32}\b", text, re.I):
        tokens.add(m.group(0).lower())
    return {t for t in tokens if len(t) >= 3}


def _obs_blob(n: dict[str, Any]) -> str:
    return (_node_blob(n) if "facts" in n else (n.get("label") or "")).lower()


def build_timeline(
    blocks: list[DocxBlock],
    transcripts: list[dict[str, Any]],
) -> list[TimelineItem]:
    """正文块 + 图转写合并为带 scope 的时间线。"""
    evidence = filter_blocks_for_evidence(blocks)
    tr_by_figure = {t["figure"]: t for t in transcripts}
    current_q = 0
    timeline: list[TimelineItem] = []
    fig_counter = 0

    for bi, b in enumerate(evidence):
        if b.kind == "text":
            from .process_scoring import is_guide_boilerplate_line

            if is_guide_boilerplate_line(b.text):
                continue
            m = _QUESTION_HDR.search(b.text)
            if m:
                current_q = int(m.group(1))
            # Short rows are kept: in the answer summary table the question number
            # and the answer itself are both short lines ("3", "2"), so dropping
            # them would hide the student's own conclusion from the extractor.
            if not b.text.strip():
                continue
            scope = f"Q{current_q}" if current_q else "global"
            timeline.append(
                TimelineItem(
                    block_index=bi,
                    kind="text",
                    text=b.text.strip(),
                    scope=scope,
                    question_index=current_q,
                    span_id=f"t_{bi}",
                    entities=extract_entities_from_text(b.text),
                )
            )
        elif b.kind == "image":
            fig_counter += 1
            label = f"图{fig_counter}"
            scope = f"Q{current_q}" if current_q else "global"
            tr = tr_by_figure.get(label, {})
            timeline.append(
                TimelineItem(
                    block_index=bi,
                    kind="figure_transcript",
                    figure=label,
                    text=(b.text or "").strip(),
                    scope=scope,
                    question_index=current_q,
                    transcript=tr,
                    entities=extract_entities_from_text(
                        " ".join(
                            [
                                tr.get("visible_summary") or "",
                                " ".join(tr.get("emails") or []),
                                " ".join(tr.get("md5") or []),
                                " ".join(tr.get("filenames") or []),
                            ]
                        )
                    ),
                )
            )
    return timeline


def _source_for_item(
    item: TimelineItem,
    *,
    kind: str,
    quote: str = "",
) -> dict[str, Any]:
    figs = [item.figure] if item.figure else []
    note = ""
    if item.kind == "figure_transcript":
        note = (item.transcript.get("visible_summary") or "")[:200]
        kind = "screenshot"
    src: dict[str, Any] = {
        "kind": kind,
        "section": "四、实验过程",
        "text_quote": (quote or item.text)[:200],
        "figure_refs": figs,
        "note": note[:300],
        "verified": item.kind == "figure_transcript" and bool(item.transcript),
        "prov_role": PROV_ACTIVITY if kind == "text" else "",
    }
    sid = str(getattr(item, "span_id", None) or "").strip()
    if sid:
        src["span_id"] = sid
    return src


class ProvGraphBuilder:
    """按 PROV-DM 语义从时间线构图。"""

    def __init__(self) -> None:
        self.gb = _GraphBuilder()
        self._item_activity: str | None = None
        self._item_obs: list[str] = []
        self._global_obs: list[str] = []
        self._node_block: dict[str, int] = {}
        self._node_scopes: dict[str, set[str]] = {}
        self._node_figures: dict[str, list[str]] = {}
        self._inferred_operand_ids: list[str] = []
        self._timeline: list[TimelineItem] = []
        self._block_actions: dict[int, list[str]] = {}
        # canonical_key → observation node id（语义物化时确定性复用）
        self._entity_registry: dict[str, str] = {}
        # True：uses/produces 仅来自语义物化的 process_chain，不跑启发式补边
        self._trust_llm_relations: bool = False

    def _preceding_text_block_index(self, block_index: int) -> int | None:
        prev = [
            t.block_index
            for t in self._timeline
            if t.kind == "text" and t.block_index < block_index
        ]
        return max(prev) if prev else None

    def _preceding_text_actions(self, item: TimelineItem) -> list[str]:
        prev_bi = self._preceding_text_block_index(item.block_index)
        if prev_bi is None:
            return []
        return list(self._block_actions.get(prev_bi, []))

    def _append_figure_ref(self, action_id: str, figure: str) -> None:
        if not figure:
            return
        node = self.gb.nodes.get(action_id)
        if not node:
            return
        src = dict(node.get("source") or {})
        figs = list(src.get("figure_refs") or [])
        if figure not in figs:
            figs.append(figure)
            src["figure_refs"] = figs
            src["verified"] = True
            node["source"] = src
            self._node_figures[action_id] = figs

    @staticmethod
    def _is_auth_decode_pair(labels: list[str]) -> bool:
        if len(labels) < 2:
            return False
        has_auth = any(re.search(r"auth|login", lab, re.I) for lab in labels)
        has_decode = any(re.search(r"base64|解码", lab, re.I) for lab in labels)
        return has_auth and has_decode

    def _figure_evidence_matches_actions(
        self,
        wiring_hints: list[str],
        text_labels: list[str],
        tr: dict[str, Any],
    ) -> bool:
        if not text_labels:
            return False
        if not wiring_hints:
            return False
        norm_hints = {_norm_key(_normalize_action_label(h)) for h in wiring_hints}
        norm_text = {_norm_key(_normalize_action_label(t)) for t in text_labels}
        if norm_hints & norm_text:
            return True
        hint_blob = " ".join(wiring_hints).lower()
        text_blob = " ".join(text_labels).lower()
        summary = str(tr.get("visible_summary") or "").lower()
        blob = f"{hint_blob} {summary}"
        if re.search(r"docx|word|wps|嵌入|地图|正文", blob) and re.search(
            r"附件|docx|打开", text_blob
        ):
            return True
        if re.search(r"md5|哈希", blob):
            if re.search(r"图片|png", blob):
                return bool(re.search(r"图片|png|嵌入", text_blob))
            return bool(re.search(r"md5|哈希", text_blob))
        if re.search(r"eml|邮件", blob) and re.search(r"eml|邮件|第二|重复", text_blob):
            return True
        if re.search(r"另存|保存", blob) and re.search(r"另存|保存", text_blob):
            return True
        if re.search(r"filter|跟流|追踪|auth|rcpt|mail", blob, re.I) and re.search(
            r"过滤|跟流|追踪|auth|rcpt|mail", text_blob, re.I
        ):
            return True
        return False

    def _resolve_figure_text_actions(
        self, item: TimelineItem, tr: dict[str, Any]
    ) -> tuple[list[str], list[str]]:
        """按截图内容回溯匹配正文 action，避免误绑到中间插入的其他步骤。"""
        wiring_hints = _actions_from_transcript(tr)
        text_blocks = sorted(
            [
                t.block_index
                for t in self._timeline
                if t.kind == "text" and t.block_index < item.block_index
            ],
            reverse=True,
        )
        if wiring_hints:
            for bi in text_blocks:
                act_ids = self._block_actions.get(bi, [])
                if not act_ids:
                    continue
                labels = [
                    str((self.gb.nodes.get(aid) or {}).get("label") or "")
                    for aid in act_ids
                ]
                if self._figure_evidence_matches_actions(wiring_hints, labels, tr):
                    return act_ids, labels
        prev_bi = self._preceding_text_block_index(item.block_index)
        if prev_bi is not None:
            act_ids = list(self._block_actions.get(prev_bi, []))
            labels = [
                str((self.gb.nodes.get(aid) or {}).get("label") or "")
                for aid in act_ids
            ]
            return act_ids, labels
        return [], []

    def _action_has_uses(self, action_id: str) -> bool:
        return any(
            e["from"] == action_id and e.get("relation") == REL_USES for e in self.gb.edges
        )

    def _observation_has_action_producer(self, oid: str) -> bool:
        return any(
            e["to"] == oid
            and e.get("relation") == REL_PRODUCES
            and (self.gb.nodes.get(e["from"]) or {}).get("type") == NODE_ACTION
            for e in self.gb.edges
        )

    def _is_root_entity(self, oid: str) -> bool:
        """根实体：实验起点 pcap / 工具，只作 uses，不由操作产生。"""
        if self._observation_has_action_producer(oid):
            return False
        obs = self.gb.nodes.get(oid) or {}
        props = obs.get("properties") or {}
        blob = _obs_blob(obs).lower()
        bi = self._node_block.get(oid, 9999)
        if props.get("type") == "tool" or blob.strip() == "wireshark":
            return bi <= 5
        if re.search(r"\.pcap|pcap\s*文件|流量包", blob):
            return bi <= 5
        return False

    def _nearest_action_for_block(self, block_index: int) -> str | None:
        act_ids = self._block_actions.get(block_index) or []
        if act_ids:
            return act_ids[-1]
        prior = [bi for bi in self._block_actions if bi <= block_index]
        if not prior:
            return None
        ids = self._block_actions.get(max(prior)) or []
        return ids[-1] if ids else None

    def _wire_step_actions_missing_uses(
        self,
        action_ids: list[str],
        item: TimelineItem,
    ) -> None:
        """段内 action 缺 uses 时：先链已有实体，再按操作类型推理。"""
        for aid in action_ids:
            if self._action_has_uses(aid):
                continue
            label = str((self.gb.nodes.get(aid) or {}).get("label") or "")
            if self._link_implicit_uses(aid, item, label):
                continue
            if re.search(r"重复|上述|第二封", label):
                if self._link_uses_artifact(aid, item, _ARTIFACT_PCAP_OBS_RE):
                    continue
            if re.search(r"base64|解码", label, re.I):
                self._link_decode_uses_input(aid, item)
                if self._action_has_uses(aid):
                    continue
            if re.search(
                r"wireshark|smtp|auth|rcpt|过滤|跟流|追踪|tcp|mail from|另存|保存.*流",
                label,
                re.I,
            ):
                if self._link_uses_artifact(aid, item, _ARTIFACT_PCAP_OBS_RE):
                    continue
            if re.search(r"打开.*eml|eml|wps|邮件", label, re.I) and not re.search(
                r"重复|上述|第二封", label
            ):
                if self._link_uses_artifact(aid, item, _ARTIFACT_EML_OBS_RE):
                    continue
            if re.search(r"docx|附件|word", label, re.I):
                if self._link_uses_artifact(aid, item, _ARTIFACT_DOCX_OBS_RE):
                    continue
            if re.search(r"png|图片|media", label, re.I):
                if self._link_uses_artifact(
                    aid, item, re.compile(r"\.png|图片\d*\.png", re.I)
                ):
                    continue
            self._create_inferred_operand(aid, item, label)

    def _observation_is_action_operand(self, oid: str) -> bool:
        """实体是否已是某 action 的操作对象（uses 目标）。"""
        return any(
            e["to"] == oid
            and e.get("relation") == REL_USES
            and (self.gb.nodes.get(e["from"]) or {}).get("type") == NODE_ACTION
            for e in self.gb.edges
        )

    def _ensure_entity_provenance(self) -> None:
        """非根 entity 须由某 action produces；已是 uses 操作对象的不补 produces。"""
        for oid, node in list(self.gb.nodes.items()):
            if node.get("type") != NODE_OBSERVATION:
                continue
            if self._is_root_entity(oid):
                continue
            if self._observation_has_action_producer(oid):
                continue
            if self._observation_is_action_operand(oid):
                continue
            bi = self._node_block.get(oid, 0)
            aid = self._nearest_action_for_block(bi)
            if not aid:
                continue
            if any(
                e["from"] == aid and e["to"] == oid and e.get("relation") == REL_USES
                for e in self.gb.edges
            ):
                continue
            src = dict(node.get("source") or {})
            if not src.get("inferred"):
                src["provenance_inferred"] = True
                src.setdefault("note", "报告未写明产出步骤，由最近操作推理归属")
            node["source"] = src
            self.gb._edge(aid, oid, REL_PRODUCES)

    def _dedupe_dual_action_entity_edges(self) -> None:
        """同一 action↔entity 不能同时 uses 与 produces（保留 uses=操作对象）。
        例外：同一截图节点可同时 uses（操作对象截图）+ produces（证据截图）。"""
        by_pair: dict[tuple[str, str], list[int]] = {}
        for i, e in enumerate(self.gb.edges):
            if e.get("relation") not in (REL_USES, REL_PRODUCES):
                continue
            act = self.gb.nodes.get(e["from"]) or {}
            obs = self.gb.nodes.get(e["to"]) or {}
            if act.get("type") != NODE_ACTION or obs.get("type") != NODE_OBSERVATION:
                continue
            by_pair.setdefault((e["from"], e["to"]), []).append(i)
        remove: set[int] = set()
        for (aid, oid), idxs in by_pair.items():
            rels = {self.gb.edges[i]["relation"] for i in idxs}
            if REL_USES not in rels or REL_PRODUCES not in rels:
                continue
            obs = self.gb.nodes.get(oid) or {}
            props = obs.get("properties") or {}
            if str(props.get("type") or "").lower() == "screenshot":
                continue
            for i in idxs:
                if self.gb.edges[i]["relation"] == REL_PRODUCES:
                    remove.add(i)
        if remove:
            self.gb.edges = [e for i, e in enumerate(self.gb.edges) if i not in remove]

    def _collect_artifact_names(self, ext: str, *, before_block: int | None = None) -> list[str]:
        counts: dict[str, int] = {}
        for oid in self._global_obs:
            bi = self._node_block.get(oid, 0)
            if before_block is not None and bi > before_block:
                continue
            blob = _obs_blob(self.gb.nodes[oid])
            for m in re.finditer(rf"([\w.\u4e00-\u9fff-]+\.{ext})", blob, re.I):
                fn = m.group(1)
                counts[fn.lower()] = counts.get(fn.lower(), 0) + 1
        return sorted(counts.keys(), key=lambda k: (-counts[k], k))

    def _resolve_pcap_name(self, before_block: int) -> str:
        names = self._collect_artifact_names("pcap", before_block=before_block)
        for prefer in ("逃逸事件.pcap", "潜逃之谜.pcap"):
            if prefer.lower() in [n.lower() for n in names]:
                return prefer
        return names[0] if names else "逃逸事件.pcap"

    def _resolve_eml_name(self, before_block: int, *, second: bool = False) -> str:
        names = self._collect_artifact_names("eml", before_block=before_block)
        if second and len(names) >= 2:
            return names[-1]
        for prefer in ("1.eml", "11.eml", "222.eml"):
            for n in names:
                if n.lower() == prefer:
                    return n
        return names[-1] if names else "1.eml"

    def _resolve_docx_name(self, before_block: int) -> str:
        names = self._collect_artifact_names("docx", before_block=before_block)
        for prefer in ("secretrendezvous.docx",):
            if prefer.lower() in [n.lower() for n in names]:
                return prefer
        return names[0] if names else "secretrendezvous.docx"

    def _create_inferred_operand(
        self,
        action_id: str,
        item: TimelineItem,
        label: str,
    ) -> str | None:
        """报告中未写出时，推理并创建操作对象（observation）。"""
        blob = label.lower()
        spec: tuple[str, list[str]] | None = None

        if re.search(r"打开.*pcap|pcap.*打开|wireshark 打开", blob):
            fn = self._resolve_pcap_name(item.block_index)
            spec = (f"pcap 文件 {fn}", [fn])
        elif re.search(r"过滤|跟流|追踪|查找|定位|auth|rcpt|mail|smtp|wireshark", blob):
            fn = self._resolve_pcap_name(item.block_index)
            spec = (f"流量包 {fn}", [fn])
        elif re.search(r"base64|解码", blob):
            spec = ("AUTH LOGIN 口令 Base64 密文", ["base64", "auth"])
        elif re.search(r"打开.*eml|eml|邮件客户端", blob):
            fn = _filename_hint_from_label(label) or self._resolve_eml_name(
                item.block_index, second=bool(re.search(r"第二|222", blob))
            )
            spec = (f"eml 文件 {fn}", [fn])
        elif re.search(r"docx|嵌入|word", blob):
            fn = self._resolve_docx_name(item.block_index)
            spec = (f"文档 {fn}", [fn])
        elif re.search(r"图片|png|media|嵌入.*哈希", blob):
            fn = "图片1.png"
            png_names = self._collect_artifact_names("png", before_block=item.block_index)
            if png_names:
                fn = png_names[-1]
            spec = (f"文件 {fn}", [fn])
        elif re.search(r"md5|哈希", blob):
            if re.search(r"图片|png|media|嵌入", blob):
                fn = "图片1.png"
                png_names = self._collect_artifact_names("png", before_block=item.block_index)
                if png_names:
                    fn = png_names[-1]
                spec = (f"文件 {fn}", [fn])
            else:
                fn = self._resolve_docx_name(item.block_index)
                spec = (f"待哈希文件 {fn}", [fn])
        elif re.search(r"另存|保存", blob) and "eml" in blob:
            fn = self._resolve_pcap_name(item.block_index)
            spec = (f"SMTP 流（来自 {fn}）", [fn])

        if not spec:
            return None

        lab, facts = spec
        src = _source_for_item(item, kind="inferred", quote=item.text)
        src["inferred"] = True
        src["operand_inference"] = True
        src["prov_role"] = PROV_ENTITY
        src["note"] = "报告未写明，由操作类型推理的操作对象"
        oid = self.gb._add_node(
            ntype=NODE_OBSERVATION,
            label=lab[:160],
            scope=(self.gb.nodes.get(action_id) or {}).get("scope") or item.scope,
            source=src,
            facts=facts,
            entity_key=_artifact_entity_key(lab, facts) or None,
        )
        self._remember(oid, item, src)
        self._global_obs.append(oid)
        self._inferred_operand_ids.append(oid)
        self.gb._edge(action_id, oid, REL_USES)
        return oid

    def _ensure_all_action_operands(self) -> None:
        """每个 action 必须有 uses 对象：先链接已有 observation，不足则推理创建。"""
        for nid, node in list(self.gb.nodes.items()):
            if node.get("type") != NODE_ACTION or self._action_has_uses(nid):
                continue
            label = str(node.get("label") or "")
            bi = self._node_block.get(nid, 0)
            quote = (node.get("source") or {}).get("text_quote") or ""
            item = TimelineItem(block_index=bi, kind="text", text=quote)
            if self._link_implicit_uses(nid, item, label):
                continue
            if re.search(r"base64|解码", label, re.I):
                self._link_decode_uses_input(nid, item)
                if self._action_has_uses(nid):
                    continue
            if re.search(r"wireshark|smtp|auth|rcpt|mail|tcp|过滤|跟流|追踪", label, re.I):
                if self._link_uses_artifact(nid, item, _ARTIFACT_PCAP_OBS_RE):
                    continue
            if re.search(r"重复|上述|第二封", label):
                if self._link_uses_artifact(nid, item, _ARTIFACT_PCAP_OBS_RE):
                    continue
            if re.search(r"eml|邮件", label, re.I):
                if self._link_uses_artifact(nid, item, _ARTIFACT_EML_OBS_RE):
                    continue
            self._create_inferred_operand(nid, item, label)

    def _begin_item(self) -> None:
        """每个时间线条目独立连边，避免跨段落/跨图污染。"""
        self._item_activity = None
        self._item_obs = []

    def _remember(self, nid: str, item: TimelineItem, source: dict[str, Any] | None) -> None:
        self._node_block[nid] = item.block_index
        scopes = self._node_scopes.setdefault(nid, set())
        scopes.add(item.scope)
        figs = list((source or {}).get("figure_refs") or [])
        if figs:
            self._node_figures[nid] = figs

    def _action_operand_hint(self, action_id: str) -> str:
        label = str((self.gb.nodes.get(action_id) or {}).get("label") or "")
        return _filename_hint_from_label(label)

    def _obs_entity_key(self, obs: dict[str, Any]) -> str:
        recomputed = artifact_entity_key(obs.get("label", ""), obs.get("facts"))
        if recomputed:
            return recomputed
        return str(obs.get("entity_key") or "")

    def _operand_matches_hint(self, obs: dict[str, Any], hint: str) -> bool:
        if not hint:
            return True
        ek = self._obs_entity_key(obs)
        return ek == f"file:{hint}" or ek.startswith(f"file:{hint}@") or hint in ek

    def _consolidate_decode_uses(self) -> None:
        """Base64 解码只保留得分最高的一条 uses（密文输入）。"""
        remove: set[int] = set()
        for aid, node in self.gb.nodes.items():
            if node.get("type") != NODE_ACTION or not re.search(
                r"base64|解码", str(node.get("label") or ""), re.I
            ):
                continue
            idxs = [
                i
                for i, e in enumerate(self.gb.edges)
                if e["from"] == aid and e.get("relation") == REL_USES
            ]
            if len(idxs) <= 1:
                continue
            best_i = max(
                idxs,
                key=lambda i: _decode_input_score(
                    _obs_blob(self.gb.nodes[self.gb.edges[i]["to"]])
                ),
            )
            best_to = self.gb.edges[best_i]["to"]
            for i in idxs:
                if self.gb.edges[i]["to"] != best_to:
                    remove.add(i)
        if remove:
            self.gb.edges = [e for i, e in enumerate(self.gb.edges) if i not in remove]

    def _finalize_implicit_uses(self) -> None:
        """第二遍：补 uses / 实体归属；LLM 信任模式下仅做去重，不改关系语义。"""
        if self._trust_llm_relations:
            self._dedupe_dual_action_entity_edges()
            return
        self._consolidate_action_operands()
        self._ensure_all_action_operands()
        self._consolidate_action_operands()
        self._consolidate_decode_uses()
        self._ensure_entity_provenance()
        self._dedupe_dual_action_entity_edges()

    def _score_operand_obs(self, action_id: str, item: TimelineItem, oid: str) -> int:
        bi = self._node_block.get(oid, 0)
        if bi > item.block_index:
            return -1
        obs = self.gb.nodes.get(oid)
        if not obs:
            return -1
        score = bi
        action_figs = set(self._node_figures.get(action_id, []))
        obs_figs = set((obs.get("source") or {}).get("figure_refs") or [])
        if action_figs and obs_figs:
            score += 10000 if action_figs & obs_figs else -100
        elif action_figs and not obs_figs:
            score -= 50
        scopes = obs.get("scopes") or [obs.get("scope")]
        if item.scope in scopes:
            score += 200
        action_label = str((self.gb.nodes.get(action_id) or {}).get("label") or "")
        obs_ekey = obs.get("entity_key") or _artifact_entity_key(obs.get("label", ""), obs.get("facts"))
        hint = _filename_hint_from_label(action_label)
        if hint and obs_ekey == f"file:{hint}":
            score += 5000
        return score

    def _consolidate_action_operands(self) -> None:
        """每个 action 对同类文件只保留得分最高的一条 uses（如只连一个 eml / 一个 pcap）。"""
        remove: set[int] = set()
        for aid, node in self.gb.nodes.items():
            if node.get("type") != NODE_ACTION:
                continue
            idxs = [
                i
                for i, e in enumerate(self.gb.edges)
                if e["from"] == aid and e.get("relation") == REL_USES
            ]
            if len(idxs) <= 1:
                continue
            bi = self._node_block.get(aid, 0)
            item = TimelineItem(
                block_index=bi,
                kind="text",
                text=(node.get("source") or {}).get("text_quote") or "",
                scope=node.get("scope") or "global",
            )
            best_by_cat: dict[str, tuple[int, str]] = {}
            hint = _filename_hint_from_label(str(node.get("label") or ""))
            for i in idxs:
                oid = self.gb.edges[i]["to"]
                obs = self.gb.nodes.get(oid) or {}
                if hint and re.search(r"eml|邮件客户端", str(node.get("label") or ""), re.I):
                    if not (
                        (self._obs_entity_key(obs).startswith(f"file:{hint}"))
                        or self._obs_entity_key(obs) == f"file:{hint}"
                    ):
                        remove.add(i)
                        continue
                ekey = self._obs_entity_key(obs)
                cat = _artifact_category(ekey) if ekey else oid
                score = self._score_operand_obs(aid, item, oid)
                prev = best_by_cat.get(cat)
                if prev is None or score > prev[0]:
                    best_by_cat[cat] = (score, oid)
            keep = {v[1] for v in best_by_cat.values()}
            for i in idxs:
                if self.gb.edges[i]["to"] not in keep:
                    remove.add(i)
        if remove:
            self.gb.edges = [e for i, e in enumerate(self.gb.edges) if i not in remove]

    def _link_uses_artifact(
        self,
        action_id: str,
        item: TimelineItem,
        obs_pat: re.Pattern[str],
        *,
        limit: int = 1,
        exclude_item_obs: bool = True,
    ) -> int:
        """将 action 连到时间上更早、匹配模式的 observation（隐式 operand）。"""
        item_obs = set(self._item_obs) if exclude_item_obs else set()
        scored: list[tuple[int, str]] = []
        for oid in self._global_obs:
            if oid in item_obs:
                continue
            obs = self.gb.nodes.get(oid)
            if not obs or obs.get("type") != NODE_OBSERVATION:
                continue
            if not obs_pat.search(_obs_blob(obs)):
                continue
            score = self._score_operand_obs(action_id, item, oid)
            scored.append((score, oid))
        if not scored:
            return 0
        hint = self._action_operand_hint(action_id)
        if hint and obs_pat is _ARTIFACT_EML_OBS_RE:
            hinted = [(s, o) for s, o in scored if self._operand_matches_hint(self.gb.nodes[o], hint)]
            if hinted:
                scored = hinted
        scored.sort(key=lambda x: (-x[0], -self._node_block.get(x[1], 0)))
        linked = 0
        seen_cat: set[str] = set()
        for _, oid in scored:
            obs = self.gb.nodes[oid]
            ekey = obs.get("entity_key") or _artifact_entity_key(obs.get("label", ""), obs.get("facts"))
            cat = _artifact_category(ekey) if ekey else oid
            if cat in seen_cat:
                continue
            seen_cat.add(cat)
            before = len(self.gb.edges)
            self.gb._edge(action_id, oid, REL_USES)
            if len(self.gb.edges) > before:
                linked += 1
            if linked >= limit:
                break
        return linked

    def _link_implicit_uses(self, action_id: str, item: TimelineItem, label: str) -> bool:
        """按操作类型链接隐式对象（pcap / eml / docx 等）。"""
        linked_any = False
        image_md5 = bool(re.search(r"计算图片|图片.*md5|png", label, re.I))
        for act_pat, obs_pat, limit in _IMPLICIT_USE_RULES:
            if not act_pat.search(label):
                continue
            if image_md5 and obs_pat == _ARTIFACT_DOCX_OBS_RE:
                continue
            n = self._link_uses_artifact(action_id, item, obs_pat, limit=limit)
            linked_any = linked_any or n > 0
        return linked_any

    def _link_action_uses_prior(
        self,
        action_id: str,
        item: TimelineItem,
        label: str,
    ) -> None:
        """action 引用更早出现的实体 → uses 边（PROV used）。"""
        blob = f"{label} {item.text}".strip()

        if re.search(r"base64|解码", label, re.I):
            self._link_decode_uses_input(action_id, item)
            return

        if self._link_implicit_uses(action_id, item, label):
            return

        tokens = _entity_tokens(blob)
        if not tokens:
            return
        item_obs = set(self._item_obs)
        scored: list[tuple[int, int, str]] = []
        for oid in self._global_obs:
            if oid in item_obs or oid == action_id:
                continue
            bi = self._node_block.get(oid, 0)
            if bi > item.block_index:
                continue
            obs = self.gb.nodes.get(oid)
            if not obs or obs.get("type") != NODE_OBSERVATION:
                continue
            obs_text = _obs_blob(obs)
            if _SMTP_OBS_RE.search(obs_text) and not re.search(r"pcap|\.docx|\.eml", obs_text, re.I):
                continue
            hit = sum(1 for t in tokens if t in obs_text)
            if not hit:
                continue
            score = self._score_operand_obs(action_id, item, oid) + hit * 10
            scored.append((score, bi, oid))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        by_cat: dict[str, tuple[int, str]] = {}
        for score, _, oid in scored:
            obs = self.gb.nodes[oid]
            ekey = obs.get("entity_key") or _artifact_entity_key(obs.get("label", ""), obs.get("facts"))
            cat = _artifact_category(ekey) if ekey else oid
            if cat not in by_cat or score > by_cat[cat][0]:
                by_cat[cat] = (score, oid)
        for _, oid in by_cat.values():
            self.gb._edge(action_id, oid, REL_USES)

    def _link_decode_uses_input(self, action_id: str, item: TimelineItem) -> None:
        """Base64 解码只 uses 先前的 Base64 输入类 observation。"""
        item_obs = set(self._item_obs)
        cands: list[tuple[int, str]] = []
        for oid in self._global_obs:
            if oid in item_obs:
                continue
            bi = self._node_block.get(oid, 0)
            if bi > item.block_index:
                continue
            obs = self.gb.nodes.get(oid)
            if not obs or obs.get("type") != NODE_OBSERVATION:
                continue
            lab = _obs_blob(obs)
            if not _is_base64_decode_input_label(lab):
                continue
            score = _decode_input_score(lab)
            if score <= 0:
                continue
            cands.append((score * 100 + bi, oid))
        if not cands:
            return
        _, best = max(cands, key=lambda x: x[0])
        self.gb._edge(action_id, best, REL_USES)

    def _wire_obs_to_action(self, action_id: str, oid: str, lab: str, action_label: str) -> None:
        """单条 observation 与 action 的 produces/uses。"""
        hint = _filename_hint_from_label(action_label)
        file_in_lab = _filename_hint_from_label(lab)
        if hint and file_in_lab == hint:
            self.gb._edge(action_id, oid, REL_USES)
            return
        if _observation_io_role(lab) == "input":
            self.gb._edge(action_id, oid, REL_USES)
        elif _ARTIFACT_PCAP_OBS_RE.search(lab) and re.search(
            r"过滤|跟流|追踪|filter|follow|另存", action_label, re.I
        ):
            self.gb._edge(action_id, oid, REL_USES)
        else:
            self.gb._edge(action_id, oid, REL_PRODUCES)

    def _wire_figure_observations(
        self, action_id: str, batch: list[tuple[str, str]], *, action_label: str = ""
    ) -> None:
        """同一张截图：输入/隐式 operand → uses，其余 → produces。"""
        is_decode = bool(re.search(r"base64|解码", action_label, re.I))
        is_md5 = bool(re.search(r"md5|哈希", action_label, re.I))
        for oid, lab in batch:
            if is_decode:
                if _is_base64_decode_input_label(lab):
                    self.gb._edge(action_id, oid, REL_USES)
                elif _is_base64_decode_output_label(lab):
                    self.gb._edge(action_id, oid, REL_PRODUCES)
                continue
            if is_md5:
                if _is_md5_tool_input_label(lab):
                    self.gb._edge(action_id, oid, REL_USES)
                elif _is_md5_tool_output_label(lab):
                    self.gb._edge(action_id, oid, REL_PRODUCES)
                elif re.search(r"耗时|加载数据", lab, re.I):
                    self.gb._edge(action_id, oid, REL_PRODUCES)
                continue
            obs = self.gb.nodes.get(oid) or {}
            ek = obs.get("entity_key") or ""
            if ek.startswith("file:"):
                if _action_produces_file(action_label):
                    self.gb._edge(action_id, oid, REL_PRODUCES)
                elif _action_consumes_file(action_label):
                    self.gb._edge(action_id, oid, REL_USES)
                continue
            if ek.startswith("md5:") and _action_consumes_file(action_label):
                self.gb._edge(action_id, oid, REL_PRODUCES)
                continue
            self._wire_obs_to_action(action_id, oid, lab, action_label)
        if not self._action_has_uses(action_id):
            self._link_action_uses_prior(
                action_id,
                TimelineItem(
                    block_index=self._node_block.get(action_id, 0),
                    kind="figure_transcript",
                    text="",
                    scope=(self.gb.nodes.get(action_id) or {}).get("scope") or "global",
                ),
                action_label or str((self.gb.nodes.get(action_id) or {}).get("label") or ""),
            )

    def _wire_multi_action_figure(
        self,
        act_ids: list[str],
        action_labels: list[str],
        batch: list[tuple[str, str]],
    ) -> None:
        """查找 AUTH + Base64 解码等同屏多步：先定位再解码。"""
        if len(act_ids) == 1:
            self._wire_figure_observations(act_ids[0], batch, action_label=action_labels[0])
            return
        find_id, decode_id = act_ids[0], act_ids[1]
        find_label, decode_label = action_labels[0], action_labels[1]
        for oid, lab in batch:
            if _is_base64_decode_input_label(lab):
                self.gb._edge(find_id, oid, REL_PRODUCES)
                self.gb._edge(decode_id, oid, REL_USES)
            elif _is_base64_decode_output_label(lab):
                self.gb._edge(decode_id, oid, REL_PRODUCES)
            elif _is_auth_find_output_label(lab):
                self.gb._edge(find_id, oid, REL_PRODUCES)
            elif re.fullmatch(r"[A-Za-z0-9+/=]{10,}=?", lab.strip()):
                self.gb._edge(find_id, oid, REL_PRODUCES)
            elif _ARTIFACT_PCAP_OBS_RE.search(lab):
                self.gb._edge(find_id, oid, REL_USES)
            elif _observation_io_role(lab) == "input" or _OBS_INPUT_RE.search(lab):
                self.gb._edge(find_id, oid, REL_PRODUCES)
                self.gb._edge(decode_id, oid, REL_USES)
            elif re.search(r"base64.*(输出|解码结果)|输出\s*=", lab, re.I):
                self.gb._edge(decode_id, oid, REL_PRODUCES)
            elif _SMTP_OBS_RE.search(lab):
                self.gb._edge(find_id, oid, REL_PRODUCES)
            elif _ARTIFACT_PCAP_OBS_RE.search(lab) and re.search(
                r"过滤|跟流|追踪|filter|follow", find_label + decode_label, re.I
            ):
                for aid, alab in zip(act_ids, action_labels):
                    if re.search(r"过滤|跟流|追踪|filter|follow", alab, re.I):
                        self.gb._edge(aid, oid, REL_USES)
                        break

    def _add(
        self,
        *,
        ntype: str,
        label: str,
        item: TimelineItem,
        source: dict[str, Any] | None = None,
        facts: list[str] | None = None,
        obs_link: str | None = "produces",
        properties: dict[str, str] | None = None,
        dedupe_scope: str | None = None,
    ) -> str:
        src = source or {}
        action_dedupe = dedupe_scope or ""
        if ntype == NODE_ACTION and not action_dedupe and src.get("kind") == "screenshot":
            figs = src.get("figure_refs") or []
            if figs:
                action_dedupe = str(figs[0])
        entity_key = ""
        node_facts = facts if ntype == NODE_OBSERVATION else []
        node_props = dict(properties or {})
        if ntype == NODE_OBSERVATION:
            entity_key = _resolve_observation_entity_key(label, node_facts, node_props, src)
            if entity_key and not node_props:
                node_props = _build_entity_properties(label, node_facts, entity_key)
            elif entity_key:
                node_props.setdefault("canonical_key", entity_key)
        nid = self.gb._add_node(
            ntype=ntype,
            label=label,
            scope=item.scope,
            source=source,
            facts=node_facts,
            entity_key=entity_key or None,
            dedupe_scope=action_dedupe or None,
            properties=node_props or None,
        )
        self._remember(nid, item, source)
        if ntype == NODE_ACTION:
            self._item_activity = nid
            if src.get("kind") == "text":
                bucket = self._block_actions.setdefault(item.block_index, [])
                if nid not in bucket:
                    bucket.append(nid)
            if src.get("kind") != "screenshot" and src.get("role_source") != "llm":
                self._link_action_uses_prior(nid, item, label)
        elif ntype == NODE_OBSERVATION:
            self._item_obs.append(nid)
            self._global_obs.append(nid)
            if obs_link == "produces" and self._item_activity:
                self.gb._edge(self._item_activity, nid, REL_PRODUCES)
            elif obs_link == "uses" and self._item_activity:
                self.gb._edge(self._item_activity, nid, REL_USES)
        if ntype == NODE_INFERENCE and not self._trust_llm_relations:
            for oid in self._item_obs[-4:]:
                self.gb._edge(oid, nid, REL_SUPPORTS)
            self._item_obs = []
        return nid

    def _spawn_image_file_observation(
        self,
        action_id: str,
        item: TimelineItem,
    ) -> str:
        """另存图片操作的产出：png 文件 observation。"""
        fn = "图片1.png"
        for m in re.finditer(r"([\w.\u4e00-\u9fff-]+\.png)", item.text, re.I):
            fn = m.group(1)
            break
        src = _source_for_item(item, kind="text", quote=item.text)
        src["role_source"] = "split_action_output"
        src["prov_role"] = PROV_ENTITY
        oid = self._add(
            ntype=NODE_OBSERVATION,
            label=f"文件 {fn}",
            item=item,
            source=src,
            facts=[fn],
            obs_link=None,
        )
        self.gb._edge(action_id, oid, REL_PRODUCES)
        return oid

    def _wire_split_action_sequence(
        self,
        prev_id: str,
        next_id: str,
        item: TimelineItem,
    ) -> None:
        """同段拆出的连续 action：另存图片 → 计算 MD5。"""
        prev_lab = str((self.gb.nodes.get(prev_id) or {}).get("label") or "")
        next_lab = str((self.gb.nodes.get(next_id) or {}).get("label") or "")
        if not (
            re.search(r"另存|导出|提取", prev_lab, re.I)
            and re.search(r"md5|哈希", next_lab, re.I)
        ):
            return
        png_oid: str | None = None
        for oid in self._item_obs:
            blob = _obs_blob(self.gb.nodes[oid])
            if re.search(r"\.png|图片", blob, re.I):
                png_oid = oid
                break
        if not png_oid:
            png_oid = self._spawn_image_file_observation(prev_id, item)
        if not any(
            e["from"] == next_id and e["to"] == png_oid and e.get("relation") == REL_USES
            for e in self.gb.edges
        ):
            self.gb._edge(next_id, png_oid, REL_USES)

    def _ingest_text_span(
        self,
        item: TimelineItem,
        *,
        role: str,
        label: str,
        role_source: str,
        properties: dict[str, str] | None = None,
        obs_link: str | None = "produces",
    ) -> None:
        if role == "skip" or not label:
            return
        src = _source_for_item(item, kind="text", quote=item.text)
        src["prov_role"] = {
            NODE_ACTION: PROV_ACTIVITY,
            NODE_OBSERVATION: PROV_ENTITY,
            NODE_INFERENCE: PROV_AGENT,
        }.get(role, "")
        src["role_source"] = role_source
        node_facts: list[str] = []
        if role == NODE_OBSERVATION:
            node_facts = _observation_facts(label, item.text)
            if properties and str(properties.get("inferred") or "").lower() in (
                "true",
                "1",
                "yes",
            ):
                src["inferred"] = True
                src["note"] = "语义阶段推理对象（explicit=false）"
        if role == NODE_ACTION:
            split_ids: list[str] = []
            if role_source in ("llm", "semantic"):
                parts = [label]
            else:
                parts = _split_compound_action_label(label)
            for part in parts:
                norm = (
                    part
                    if role_source in ("llm", "semantic")
                    else _normalize_action_label(part, item.text)
                )
                step_scope = item.span_id or str(item.block_index)
                split_ids.append(
                    self._add(
                        ntype=NODE_ACTION,
                        label=norm[:160],
                        item=item,
                        source=src,
                        facts=[],
                        obs_link=None,
                        dedupe_scope=step_scope if role_source == "semantic" else None,
                    )
                )
                if role_source not in ("llm", "semantic"):
                    _spawn_file_artifacts_from_label(
                        self,
                        item,
                        part,
                        base_src=src,
                        role_source=role_source,
                    )
            for i in range(len(split_ids) - 1):
                self._wire_split_action_sequence(split_ids[i], split_ids[i + 1], item)
            return
        self._add(
            ntype=role,
            label=label[:160],
            item=item,
            source=src,
            facts=node_facts,
            properties=properties if role == NODE_OBSERVATION else None,
            obs_link=obs_link if role == NODE_OBSERVATION else None,
        )

    def _ingest_figure_caption(
        self,
        step: FusedProcessStep,
        action_ids: list[str],
    ) -> None:
        """截图仅作概要说明节点，不抽取字段级实体；绑回正文 action。"""
        if not step.figure or not step.figure_caption:
            return
        fig_item = TimelineItem(
            block_index=step.figure_block_index or step.block_index,
            kind="figure_transcript",
            figure=step.figure,
            scope=step.scope,
            question_index=step.question_index,
            transcript=step.transcript,
        )
        bind_ids = list(action_ids)
        if step.transcript:
            resolved, _ = self._resolve_figure_text_actions(fig_item, step.transcript)
            if resolved:
                bind_ids = resolved
        caption_targets = list(dict.fromkeys(action_ids or bind_ids))
        for aid in bind_ids:
            self._append_figure_ref(aid, step.figure)
        src = _source_for_item(fig_item, kind="screenshot")
        src["prov_role"] = PROV_ENTITY
        src["note"] = step.figure_caption
        oid = self._add(
            ntype=NODE_OBSERVATION,
            label=f"截图 {step.figure}：{step.figure_caption}"[:160],
            item=fig_item,
            source=src,
            facts=[step.figure_caption],
            obs_link=None,
            properties={
                "kind": "screenshot",
                "figure": step.figure,
                "summary": step.figure_caption,
            },
        )
        for aid in caption_targets:
            if not any(
                e["from"] == aid and e["to"] == oid and e.get("relation") == REL_PRODUCES
                for e in self.gb.edges
            ):
                self.gb._edge(aid, oid, REL_PRODUCES)

    def _wire_repeat_action_uses_pcap(self, action_id: str, item: TimelineItem) -> None:
        """「重复上述操作」应对 pcap 重复 Wireshark 分析，而非误连前步 eml。"""
        if self._action_has_uses(action_id):
            return
        label = str((self.gb.nodes.get(action_id) or {}).get("label") or "")
        if not re.search(r"重复|上述|第二封", label, re.I):
            return
        self._link_uses_artifact(action_id, item, _ARTIFACT_PCAP_OBS_RE)

    def _wire_auth_base64_in_step(self, action_ids: list[str]) -> None:
        """同段 AUTH 查找 + Base64 解码：密文由 AUTH 产出，Base64 只 uses 密文。"""
        auth_id = decode_id = None
        for aid in action_ids:
            lab = str((self.gb.nodes.get(aid) or {}).get("label") or "").lower()
            if re.search(r"auth|login", lab):
                auth_id = aid
            elif re.search(r"base64|解码", lab):
                decode_id = aid
        if not auth_id or not decode_id or auth_id == decode_id:
            return
        cipher_oid: str | None = None
        for e in self.gb.edges:
            if e["from"] == decode_id and e.get("relation") == REL_USES:
                cipher_oid = e["to"]
                break
        if not cipher_oid:
            return
        self.gb.edges = [
            e
            for e in self.gb.edges
            if not (
                e["from"] == decode_id
                and e["to"] == cipher_oid
                and e.get("relation") == REL_PRODUCES
            )
        ]
        if not any(
            e["from"] == auth_id and e["to"] == cipher_oid and e.get("relation") == REL_PRODUCES
            for e in self.gb.edges
        ):
            self.gb._edge(auth_id, cipher_oid, REL_PRODUCES)

    def _finalize_llm_step_wiring(
        self,
        step: FusedProcessStep,
        action_ids: list[str],
        item: TimelineItem,
    ) -> None:
        if self._trust_llm_relations:
            return
        self._wire_step_actions_missing_uses(action_ids, item)
        for aid in action_ids:
            self._wire_repeat_action_uses_pcap(aid, item)
        self._wire_auth_base64_in_step(action_ids)

    def _ingest_fused_step(self, step: FusedProcessStep, *, text_role_mode: str) -> None:
        """融合步骤：从正文抽 action/实体，截图只补概要说明。"""
        item = TimelineItem(
            block_index=step.block_index,
            kind="text",
            text=step.text,
            scope=step.scope,
            question_index=step.question_index,
            span_id=step.span_id,
            llm_spans=step.llm_spans,
        )
        self._begin_item()
        if text_role_mode == "llm" and step.llm_spans:
            last_action_id: str | None = None
            current_action: str | None = None
            pending_entities: list[str] = []
            for sp in step.llm_spans:
                role = sp.get("role") or "skip"
                props = sp.get("properties") if isinstance(sp.get("properties"), dict) else None
                io = str(sp.get("io") or "").strip().lower()
                if role == NODE_ACTION:
                    self._ingest_text_span(
                        item,
                        role=role,
                        label=sp.get("label") or step.text,
                        role_source="llm",
                    )
                    cur_action = self._item_activity
                    if io != "uses":
                        for eid in pending_entities:
                            if cur_action:
                                self.gb._edge(cur_action, eid, REL_USES)
                    pending_entities = []
                    if last_action_id and cur_action and last_action_id != cur_action:
                        self._wire_split_action_sequence(last_action_id, cur_action, item)
                    last_action_id = cur_action
                    current_action = cur_action
                elif role == NODE_OBSERVATION:
                    before = set(self.gb.nodes.keys())
                    self._ingest_text_span(
                        item,
                        role=role,
                        label=sp.get("label") or step.text,
                        role_source="llm",
                        properties=props,
                    )
                    new_ids = [n for n in self.gb.nodes if n not in before]
                    if current_action and new_ids and io in ("uses", "produces"):
                        rel = REL_USES if io == "uses" else REL_PRODUCES
                        for eid in new_ids:
                            self.gb._edge(current_action, eid, rel)
                    else:
                        pending_entities.extend(new_ids)
                else:
                    self._ingest_text_span(
                        item,
                        role=role,
                        label=sp.get("label") or step.text,
                        role_source="llm",
                    )
            if self._item_activity and pending_entities:
                for eid in pending_entities:
                    self.gb._edge(self._item_activity, eid, REL_PRODUCES)
            step_actions = list(self._block_actions.get(step.block_index, []))
            self._finalize_llm_step_wiring(step, step_actions, item)
        else:
            role = _classify_text_role(step.text)
            if role != "skip":
                if role == NODE_ACTION:
                    self._ingest_text_span(
                        item,
                        role=NODE_ACTION,
                        label=step.text[:160],
                        role_source="rules",
                    )
                    _spawn_observations_from_text(self, item, step.text)
                else:
                    self._ingest_text_span(
                        item,
                        role=role,
                        label=step.text[:160],
                        role_source="rules",
                    )

        step_actions = list(self._block_actions.get(step.block_index, []))
        if step.figure and step.figure_caption:
            self._ingest_figure_caption(step, step_actions)

    def _figure_produced_in_chain(self, figure: str, chain: list[dict[str, Any]]) -> bool:
        if not figure:
            return False
        for entry in chain:
            for prod in entry.get("produces") or []:
                props = prod.get("properties") or {}
                if props.get("kind") == "screenshot" and props.get("figure") == figure:
                    return True
                if figure in str(prod.get("label") or ""):
                    return True
        return False

    def _ingest_chain_entity(
        self,
        item: TimelineItem,
        ent: dict[str, Any],
        action_id: str,
        io: str,
    ) -> str | None:
        """语义物化实体：按 canonical_key 确定性建点/复用，再连 uses/produces。"""
        label = str(ent.get("label") or "")[:160]
        props = ent.get("properties") if isinstance(ent.get("properties"), dict) else None
        if io == "uses":
            rel = REL_USES
        elif io in ("produces", "screenshot"):
            rel = REL_PRODUCES
        else:
            rel = REL_PRODUCES
        canon = _resolve_observation_entity_key(label, [label], props)
        eid: str | None = self._entity_registry.get(canon) if canon else None
        if not eid:
            before = set(self.gb.nodes.keys())
            self._ingest_text_span(
                item,
                role=NODE_OBSERVATION,
                label=label,
                role_source="semantic",
                properties=props,
                obs_link=None,
            )
            new_ids = [n for n in self.gb.nodes if n not in before]
            eid = new_ids[-1] if new_ids else None
            if not eid and canon:
                for nid, node in self.gb.nodes.items():
                    if node.get("type") != NODE_OBSERVATION:
                        continue
                    np = node.get("properties") or {}
                    if node.get("entity_key") == canon or str(np.get("canonical_key") or "") == canon:
                        eid = nid
                        break
            if eid and canon:
                self._entity_registry[canon] = eid
        if not eid:
            return None
        if not any(
            e["from"] == action_id and e["to"] == eid and e.get("relation") == rel
            for e in self.gb.edges
        ):
            self.gb._edge(action_id, eid, rel)
        return eid

    def _ingest_chain_entry(
        self,
        entry: dict[str, Any],
        step: FusedProcessStep,
    ) -> str | None:
        sid = entry.get("span_id") or step.span_id
        item = TimelineItem(
            block_index=step.block_index,
            kind="text",
            text=step.text,
            scope=step.scope,
            question_index=step.question_index,
            span_id=sid,
        )
        self._begin_item()
        self._ingest_text_span(
            item,
            role=NODE_ACTION,
            label=entry.get("action") or "",
            role_source="semantic",
        )
        action_id = self._item_activity
        if not action_id:
            return None
        graph_ids = {
            "action_id": action_id,
            "uses_ids": [],
            "produces_ids": [],
            "screenshot_ids": [],
        }
        for ent in entry.get("uses") or []:
            eid = self._ingest_chain_entity(item, ent, action_id, "uses")
            if eid and eid not in graph_ids["uses_ids"]:
                graph_ids["uses_ids"].append(eid)
        for ent in entry.get("produces") or []:
            eid = self._ingest_chain_entity(item, ent, action_id, "produces")
            if eid and eid not in graph_ids["produces_ids"]:
                graph_ids["produces_ids"].append(eid)
        for ent in entry.get("screenshot_evidence") or []:
            eid = self._ingest_chain_entity(item, ent, action_id, "screenshot")
            if eid and eid not in graph_ids["screenshot_ids"]:
                graph_ids["screenshot_ids"].append(eid)
        entry["_graph_ids"] = graph_ids
        self._finalize_llm_step_wiring(step, [action_id], item)
        return action_id

    def _ingest_chain_inference(
        self,
        inf: dict[str, Any],
        step: FusedProcessStep,
        chain: list[dict[str, Any]] | None = None,
    ) -> None:
        item = TimelineItem(
            block_index=step.block_index,
            kind="text",
            text=step.text,
            scope=step.scope,
            question_index=step.question_index,
            span_id=inf.get("span_id") or step.span_id,
        )
        self._begin_item()
        before = set(self.gb.nodes.keys())
        self._ingest_text_span(
            item,
            role=NODE_INFERENCE,
            label=inf.get("label") or "",
            role_source="semantic",
            obs_link=None,
        )
        inf_ids = [n for n in self.gb.nodes if n not in before]
        if not inf_ids or not chain:
            return
        inf_id = inf_ids[-1]
        sid = inf.get("span_id") or step.span_id
        support_ids: list[str] = []
        for entry in chain:
            if entry.get("span_id") != sid:
                continue
            gids = entry.get("_graph_ids") or {}
            support_ids.extend(gids.get("produces_ids") or [])
            support_ids.extend(gids.get("screenshot_ids") or [])
        if not support_ids:
            order_hint = next(
                (e.get("order") for e in chain if e.get("span_id") == sid),
                None,
            )
            for entry in chain:
                if order_hint is not None and entry.get("order") != order_hint:
                    continue
                if entry.get("span_id") != sid:
                    continue
                gids = entry.get("_graph_ids") or {}
                support_ids.extend(gids.get("produces_ids") or [])
        for oid in dict.fromkeys(support_ids):
            if oid in self.gb.nodes:
                self.gb._edge(oid, inf_id, REL_SUPPORTS)

    def ingest_whole_process_chain(
        self,
        chain: list[dict[str, Any]],
        inferences: list[dict[str, Any]],
        fused_steps: list[FusedProcessStep],
    ) -> None:
        """按全局顺序 ingest 语义物化的 process_chain（uses/produces 固定算法）。"""
        self._trust_llm_relations = True
        self._entity_registry = {}
        span_map = {s.span_id: s for s in fused_steps}
        default_step = fused_steps[0] if fused_steps else None
        last_action: str | None = None

        for entry in sorted(chain, key=lambda e: e.get("order", 0)):
            step = span_map.get(entry.get("span_id") or "", default_step)
            if not step:
                continue
            cur = self._ingest_chain_entry(entry, step)
            if cur and last_action and cur != last_action and not self._trust_llm_relations:
                item = TimelineItem(
                    block_index=step.block_index,
                    kind="text",
                    text=step.text,
                    scope=step.scope,
                    span_id=step.span_id,
                )
                self._wire_split_action_sequence(last_action, cur, item)
            if cur:
                last_action = cur

        for inf in inferences:
            step = span_map.get(inf.get("span_id") or "", default_step)
            if step:
                self._ingest_chain_inference(inf, step, chain)

        # LLM 已在 produces 中处理截图时，不再额外补 figure 节点
        if not self._trust_llm_relations:
            for step in fused_steps:
                if step.figure and step.figure_caption:
                    if self._figure_produced_in_chain(step.figure, chain):
                        continue
                    step_actions = list(self._block_actions.get(step.block_index, []))
                    self._ingest_figure_caption(step, step_actions)

        self._finalize_implicit_uses()

    def ingest_timeline(self, timeline: list[TimelineItem], *, text_role_mode: str = "llm") -> None:
        self._timeline = timeline
        self._block_actions = {}
        for step in build_fused_steps(timeline):
            self._ingest_fused_step(step, text_role_mode=text_role_mode)
        self._finalize_implicit_uses()


def _node_blob(n: dict[str, Any]) -> str:
    src = n.get("source") or {}
    props = " ".join(f"{k} {v}" for k, v in (n.get("properties") or {}).items())
    return " ".join(
        p
        for p in (
            n.get("label") or "",
            " ".join(n.get("facts") or []),
            props,
            src.get("text_quote") or "",
            src.get("note") or "",
        )
        if p
    )


def _node_matches_answer(n: dict[str, Any], q_index: int, answer: str) -> bool:
    """节点 label/facts 是否承载该题最终答案。"""
    if not answer.strip():
        return False
    blob = _node_blob(n).lower()
    ans = answer.lower().strip()

    if q_index == 4:
        has_passport = bool(re.search(r"passport|护照", blob, re.I))
        has_bathing = bool(re.search(r"bathing|泳装|泳衣", blob, re.I))
        return has_passport and has_bathing

    if q_index in (6, 8):
        md5s = re.findall(r"\b[a-f0-9]{32}\b", ans, re.I)
        if md5s:
            h = md5s[0].lower()
            return h in blob or h[:16] in blob
        return ans in blob

    if q_index in (1, 3):
        emails = re.findall(r"[\w.+-]+@[\w.-]+\.\w+", ans, re.I)
        if emails:
            return emails[0].lower() in blob
        return ans in blob

    if q_index == 5:
        return "secretrendezvous.docx" in blob or ans in blob

    if q_index == 7:
        return bool(
            re.search(r"playa\s+del\s+carmen|卡门|carmen|墨西哥|mexico", blob, re.I)
            or ans in blob
        )

    if q_index == 2:
        return "558r00lz" in blob or ans in blob

    return ans in blob


def _reverse_edge_index(edges: list[dict[str, Any]]) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]]]:
    produces_rev: dict[str, list[str]] = {}
    supports_rev: dict[str, list[str]] = {}
    uses_fwd: dict[str, list[str]] = {}
    for e in edges:
        fr, to, rel = e["from"], e["to"], e.get("relation")
        if rel == REL_PRODUCES:
            produces_rev.setdefault(to, []).append(fr)
        elif rel == REL_SUPPORTS:
            supports_rev.setdefault(to, []).append(fr)
        elif rel == REL_USES:
            uses_fwd.setdefault(fr, []).append(to)
    return produces_rev, supports_rev, uses_fwd


_ACTION_KEYWORDS: dict[int, list[str]] = {
    1: ["mail from", "mail", "过滤", "smtp", "追踪", "发件"],
    2: ["auth", "login", "base64", "解码", "密码", "口令"],
    3: ["rcpt", "收件", "eml", "邮件", "mister", "爱人", "秘密"],
    4: ["跟流", "smtp", "正文", "邮件", "passport", "泳装"],
    5: ["附件", "secretrendezvous", "docx", "filename"],
    6: ["md5", "哈希", "附件", "secretrendezvous"],
    7: ["docx", "地图", "地点", "playa", "carmen", "墨西哥"],
    8: ["md5", "嵌入", "图片", "word/media", "png", "另存", "哈希"],
}


def _node_figure_refs(n: dict[str, Any]) -> set[str]:
    return set((n.get("source") or {}).get("figure_refs") or [])


def _pick_predecessor(
    cur: str,
    preds: list[str],
    nodes: dict[str, dict[str, Any]],
    node_block: dict[str, int],
    q_index: int = 0,
) -> str | None:
    if not preds:
        return None
    cur_bi = node_block.get(cur, 0)
    cur_figs = _node_figure_refs(nodes[cur])
    same_or_earlier = [p for p in preds if node_block.get(p, 0) <= cur_bi]
    pool = same_or_earlier or preds
    kws = _ACTION_KEYWORDS.get(q_index, [])

    def score(p: str) -> tuple[int, int, int]:
        bi = node_block.get(p, 0)
        bonus = 0
        blob = nodes[p].get("label", "").lower()
        if nodes[p]["type"] == NODE_ACTION:
            if cur_figs and _node_figure_refs(nodes[p]) & cur_figs:
                bonus += 300
            if any(kw in blob for kw in kws):
                bonus += 200
            if q_index <= 2 and ("eml" in blob or "邮件客户端" in blob):
                bonus -= 80
            if q_index == 2 and ("地图" in blob or "地点" in blob):
                bonus -= 250
            if q_index == 7 and ("base64" in blob or "auth" in blob):
                bonus -= 120
        elif nodes[p]["type"] == NODE_INFERENCE:
            if q_index == 5 and re.search(r"地点|卡门|playa|墨西哥", blob, re.I):
                bonus -= 400
            if q_index == 7 and re.search(r"secretrendezvous|附件", blob, re.I):
                bonus -= 200
        return (bonus, bi, -abs(cur_bi - bi))

    return max(pool, key=score)


def _chain_step_reachable(
    prev: str,
    curr: str,
    nodes: dict[str, dict[str, Any]],
    edge_set: set[tuple[str, str, str]],
    producers_of,
    edges: list[dict[str, Any]] | None = None,
) -> bool:
    _ = producers_of
    return chain_step_reachable(prev, curr, nodes, edge_set, edges=edges)


def _prune_chain_path(
    path: list[str],
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
) -> list[str]:
    """去掉回溯路径中前后无法衔接的节点，保留答案节点。"""
    if len(path) <= 1:
        return path
    edge_set = {(e["from"], e["to"], e["relation"]) for e in edges}
    kept: list[str] = []
    for nid in path:
        if nid not in nodes:
            continue
        if not kept:
            kept.append(nid)
            continue
        if chain_step_reachable(kept[-1], nid, nodes, edge_set, edges=edges):
            kept.append(nid)
    terminal = path[-1]
    if terminal in nodes and terminal not in kept:
        if kept and chain_step_reachable(kept[-1], terminal, nodes, edge_set, edges=edges):
            kept.append(terminal)
        elif not kept:
            kept = [terminal]
    return kept


def _backtrack_path_to_root(
    terminal_id: str,
    nodes: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    node_block: dict[str, int],
    *,
    q_index: int = 0,
    max_steps: int = 12,
) -> list[str]:
    """从答案节点沿 produces/supports/uses 反向回溯，再按时间正序。"""
    produces_rev, supports_rev, uses_fwd = _reverse_edge_index(edges)
    path_rev: list[str] = []
    cur: str | None = terminal_id
    seen: set[str] = set()
    while cur and cur not in seen and len(path_rev) < max_steps:
        seen.add(cur)
        path_rev.append(cur)
        ntype = nodes[cur]["type"]
        preds = list(produces_rev.get(cur, []))
        if ntype == NODE_INFERENCE:
            preds = list(dict.fromkeys(supports_rev.get(cur, []) + preds))
        elif ntype == NODE_ACTION:
            preds = list(dict.fromkeys(preds + uses_fwd.get(cur, [])))
        cur = _pick_predecessor(cur, preds, nodes, node_block, q_index)

    path = list(reversed(path_rev))
    for e in edges:
        if e.get("relation") == REL_SUPPORTS and e["from"] == terminal_id:
            inf = e["to"]
            if inf in nodes and inf not in path:
                path.append(inf)
                break
    return _prune_chain_path(path, nodes, edges)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


def _merge_path_orders(paths: list[list[str]]) -> list[str]:
    merged: list[str] = []
    for path in paths:
        for nid in path:
            if nid not in merged:
                merged.append(nid)
    return merged


def _merge_paths(paths: list[list[str]], node_block: dict[str, int]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for nid in sorted({n for p in paths for n in p}, key=lambda x: node_block.get(x, 0)):
        if nid not in seen:
            ordered.append(nid)
            seen.add(nid)
    return ordered


def _find_answer_terminals(
    q_index: int,
    answer: str,
    nodes: dict[str, dict[str, Any]],
    node_block: dict[str, int],
) -> list[str]:
    """找承载最终答案的节点（observation / inference）。"""
    if q_index == 4:
        both = [
            nid
            for nid, n in nodes.items()
            if n["type"] in (NODE_OBSERVATION, NODE_INFERENCE)
            and re.search(r"passport|护照", _node_blob(n), re.I)
            and re.search(r"bathing|泳装|泳衣", _node_blob(n), re.I)
        ]
        if both:
            return [max(both, key=lambda x: node_block.get(x, 0))]
        passport = [
            nid
            for nid, n in nodes.items()
            if n["type"] in (NODE_OBSERVATION, NODE_INFERENCE)
            and re.search(r"passport|护照", _node_blob(n), re.I)
        ]
        bathing = [
            nid
            for nid, n in nodes.items()
            if n["type"] in (NODE_OBSERVATION, NODE_INFERENCE)
            and re.search(r"bathing|泳装|泳衣", _node_blob(n), re.I)
        ]
        if passport and bathing:
            return [
                max(passport, key=lambda x: node_block.get(x, 0)),
                max(bathing, key=lambda x: node_block.get(x, 0)),
            ]
        return passport or bathing

    cands = [
        nid
        for nid, n in nodes.items()
        if n["type"] in (NODE_OBSERVATION, NODE_INFERENCE)
        and _node_matches_answer(n, q_index, answer)
    ]
    if q_index in (1, 3) and answer:
        emails = re.findall(r"[\w.+-]+@[\w.-]+\.\w+", answer, re.I)
        if emails:
            want = f"email:{emails[0].lower()}"
            keyed = [c for c in cands if nodes[c].get("entity_key") == want]
            if keyed:
                cands = keyed
            else:
                cands = [c for c in cands if emails[0].lower() in _node_blob(nodes[c]).lower()]
    if q_index == 5 and answer:
        want = "file:secretrendezvous.docx"
        keyed = [c for c in cands if nodes[c].get("entity_key") == want]
        if keyed:
            cands = keyed
        else:
            cands = [c for c in cands if "secretrendezvous.docx" in _node_blob(nodes[c]).lower()]
    if q_index == 8 and answer:
        docx_md5 = "9e423e11db88f01bbff81172839e1923"
        cands = [c for c in cands if docx_md5 not in _node_blob(nodes[c]).lower() or answer.lower() in _node_blob(nodes[c]).lower()]
    if not cands:
        return []

    def _terminal_score(nid: str) -> tuple[int, int]:
        n = nodes[nid]
        src = n.get("source") or {}
        score = 0
        if src.get("kind") == "screenshot":
            score += 1000
        if "=" in str(n.get("label") or ""):
            score += 200
        if (n.get("entity_key") or "").startswith(("file:", "email:", "md5:")):
            score += 100
        return (score, node_block.get(nid, 0))

    best = max(cands, key=_terminal_score)
    return [best]


def _chain_from_span_labels(
    q_index: int,
    text_span_labels: list[dict[str, Any]],
    nodes: dict[str, dict[str, Any]],
    node_block: dict[str, int],
    edges: list[dict[str, Any]],
) -> list[str]:
    """回退：用 LLM related_questions 标注 + 图回溯。"""
    span_ids = {
        lab["span_id"]
        for lab in text_span_labels
        if q_index in (lab.get("related_questions") or []) and lab.get("role") != "skip"
    }
    block_ids = set()
    for sid in span_ids:
        m = re.search(r"t_(\d+)", sid)
        if m:
            block_ids.add(int(m.group(1)))

    cands = [nid for nid, bi in node_block.items() if bi in block_ids and nid in nodes]
    if not cands:
        return []

    cands.sort(key=lambda x: node_block.get(x, 0))
    terminals = [cands[-1]] if cands else []
    if nodes[terminals[0]]["type"] == NODE_ACTION and len(cands) > 1:
        terminals = [c for c in cands if nodes[c]["type"] == NODE_OBSERVATION][-1:] or terminals

    paths = [_backtrack_path_to_root(t, nodes, edges, node_block, q_index=q_index) for t in terminals]
    return _merge_paths(paths, node_block)


def _prepend_open_pcap_if_needed(
    chain: list[str],
    q_index: int,
    nodes: dict[str, dict[str, Any]],
    node_block: dict[str, int],
) -> list[str]:
    if q_index > 3 or not chain:
        return chain
    has_open = any(
        "打开" in nodes[n].get("label", "") or "pcap" in nodes[n].get("label", "").lower()
        for n in chain
        if n in nodes and nodes[n]["type"] == NODE_ACTION
    )
    if has_open:
        return chain
    open_actions = [
        nid
        for nid, n in nodes.items()
        if n["type"] == NODE_ACTION
        and ("打开" in n.get("label", "") or "pcap" in n.get("label", "").lower())
    ]
    if not open_actions:
        return chain
    first = min(open_actions, key=lambda x: node_block.get(x, 0))
    if first in chain:
        return chain
    return [first] + chain


def _simplify_chain(
    ordered: list[str],
    nodes: dict[str, dict[str, Any]],
    node_block: dict[str, int],
    q_index: int,
) -> list[str]:
    """保留少量相关 action + 全部 observation/inference，保持回溯顺序。"""
    if not ordered:
        return ordered
    ordered = _dedupe_preserve_order(ordered)
    actions = [n for n in ordered if nodes[n]["type"] == NODE_ACTION]
    if len(actions) <= 1:
        return ordered

    indices = [ordered.index(a) for a in actions]
    if len(actions) <= 3 and indices == sorted(indices):
        return ordered

    kws = _ACTION_KEYWORDS.get(q_index, [])

    def act_score(a: str) -> float:
        blob = nodes[a].get("label", "").lower()
        s = sum(3.0 for kw in kws if kw in blob)
        return s + node_block.get(a, 0) / 10000.0

    keep_actions: set[str] = set()
    for i, a in enumerate(actions):
        lab = nodes[a].get("label", "").lower()
        if re.search(r"另存|导出|提取", lab, re.I) and re.search(r"图片|png|嵌入|media", lab, re.I):
            keep_actions.add(a)
            if i + 1 < len(actions) and re.search(
                r"md5|哈希", nodes[actions[i + 1]].get("label", ""), re.I
            ):
                keep_actions.add(actions[i + 1])
        elif re.search(r"计算.*md5|md5.*哈希", lab, re.I) and re.search(r"图片|png", lab, re.I):
            keep_actions.add(a)
            if i > 0 and re.search(r"另存|导出|提取", nodes[actions[i - 1]].get("label", ""), re.I):
                keep_actions.add(actions[i - 1])

    if not keep_actions:
        keep_actions.add(max(actions, key=act_score))
    elif len(keep_actions) == 1:
        best = max(actions, key=act_score)
        keep_actions.add(best)

    out: list[str] = []
    for n in ordered:
        if nodes[n]["type"] == NODE_ACTION:
            if n in keep_actions:
                out.append(n)
        else:
            out.append(n)
    return _dedupe_preserve_order(out)


def _build_question_chains(
    timeline: list[TimelineItem],
    nodes: dict[str, dict[str, Any]],
    node_block: dict[str, int],
    node_scopes: dict[str, set[str]],
    questions: list[Any],
    edges: list[dict[str, Any]],
    *,
    text_span_labels: list[dict[str, Any]] | None = None,
    process_chain: list[dict[str, Any]] | None = None,
    process_understanding: dict[str, Any] | None = None,
    global_timeline_chain: dict[str, Any] | None = None,
) -> dict[int, dict[str, Any]]:
    """有答案的题目：从语义过程截取完整链；无答案不生成题链。"""
    _ = timeline, node_scopes  # 保留签名供后续 scope 分段
    span_labels = text_span_labels or []
    per_q: dict[int, dict[str, Any]] = {}

    semantic_steps = (process_understanding or {}).get("semantic_steps") or []
    chain_inferences = (process_understanding or {}).get("inferences") or []
    use_semantic = bool(
        process_chain
        and global_timeline_chain
        and semantic_steps
        and any(e.get("semantic_sync") for e in process_chain)
    )

    for q in questions:
        idx = q.index
        answer = ""
        for qa in (process_understanding or {}).get("question_answers") or []:
            if not isinstance(qa, dict):
                continue
            try:
                if int(qa.get("question") or 0) != idx:
                    continue
            except (TypeError, ValueError):
                continue
            answer = str(qa.get("answer") or qa.get("name") or "").strip()
            if answer:
                break
        if use_semantic and not answer:
            answer = infer_answer_from_semantic(idx, semantic_steps, chain_inferences)
        if not answer:
            continue

        if use_semantic:
            qc = build_question_chain_from_semantic(
                idx,
                answer,
                semantic_steps=semantic_steps,
                inferences=chain_inferences,
                global_timeline_chain=global_timeline_chain or {},
                nodes=nodes,
                edges=edges,
                question_answers=(process_understanding or {}).get("question_answers"),
            )
            if qc and (qc.get("flat_node_ids") or qc.get("segments")):
                per_q[idx] = qc
                continue

        terminals = _find_answer_terminals(idx, answer, nodes, node_block)
        paths: list[list[str]] = []
        if terminals:
            paths = [_backtrack_path_to_root(t, nodes, edges, node_block, q_index=idx) for t in terminals]
        ordered = _merge_path_orders(paths) if paths else []

        if not ordered:
            ordered = _chain_from_span_labels(idx, span_labels, nodes, node_block, edges)

        if not ordered and terminals:
            ordered = list(terminals)

        ordered = _simplify_chain(ordered, nodes, node_block, idx)
        ordered = _prune_chain_path(ordered, nodes, edges)

        answer_node_ids = [t for t in terminals if t in ordered]
        if not answer_node_ids and ordered:
            last = ordered[-1]
            if nodes.get(last, {}).get("type") in (NODE_OBSERVATION, NODE_INFERENCE):
                if not answer or _node_matches_answer(nodes[last], idx, answer):
                    answer_node_ids = [last]

        action_id = next((nid for nid in ordered if nodes[nid]["type"] == NODE_ACTION), None)
        obs_ids = [nid for nid in ordered if nodes[nid]["type"] == NODE_OBSERVATION]
        inf_id = next((nid for nid in ordered if nodes[nid]["type"] == NODE_INFERENCE), None)

        per_q[idx] = {
            "index": idx,
            "answer": answer,
            "answer_node_ids": answer_node_ids,
            "ordered_node_ids": ordered,
            "action_id": action_id,
            "observation_ids": obs_ids,
            "inference_id": inf_id,
        }
    return per_q


def _dedupe_span_labels(flat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, Any]] = []
    for s in flat:
        key = (str(s.get("span_id")), str(s.get("role")), str(s.get("label")))
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _reconcile_process_understanding_answers(
    process_understanding: dict[str, Any],
    questions: list[Any],
    *,
    question_specs: dict[int, dict[str, str]] | None = None,
) -> dict[str, Any]:
    del questions, question_specs
    if not process_understanding:
        return process_understanding
    # A_P output is LLM-authored; no rule-based answer→obtains tag propagation.
    return dict(process_understanding)


def build_process_graph_from_prov(
    blocks: list[DocxBlock],
    transcripts: list[dict[str, Any]],
    *,
    source_file: str = "",
    student_id: str = "",
    student_name: str = "",
    text_span_labels: dict[str, dict[str, Any]] | None = None,
    text_role_mode: str = "llm",
    llm_config: LLMConfig | None = None,
    question_specs: dict[int, dict[str, str]] | None = None,
    guide_spec_path: str | Path | None = None,
) -> dict[str, Any]:
    from .question_spec_utils import discover_question_specs

    if not question_specs:
        question_specs = discover_question_specs(guide_spec_path or "", source_file)

    timeline = build_timeline(blocks, transcripts)

    labels_grouped: dict[str, list[dict[str, Any]]] = {}
    labels_flat: list[dict[str, Any]] = []
    process_chain: list[dict[str, Any]] = []
    chain_inferences: list[dict[str, Any]] = []
    process_understanding: dict[str, Any] = {}
    fused_steps = build_fused_steps(timeline)
    use_whole_chain = False

    if text_span_labels is not None:
        if isinstance(text_span_labels, dict) and text_span_labels:
            first_val = next(iter(text_span_labels.values()))
            if isinstance(first_val, list):
                labels_grouped = text_span_labels
                labels_flat = [x for v in labels_grouped.values() for x in v]
            else:
                for sid, lab in text_span_labels.items():
                    labels_grouped.setdefault(sid, []).append(lab)
                labels_flat = list(text_span_labels.values())
    elif text_role_mode == "llm" and llm_config is not None:
        from .fused_step_extractor import extract_whole_report_with_llm

        if fused_steps:
            process_chain, chain_inferences, labels_grouped, labels_flat, process_understanding = (
                extract_whole_report_with_llm(
                    fused_steps,
                    llm_config,
                    question_specs=question_specs,
                    guide_spec_path=guide_spec_path,
                    search_paths=[p for p in (source_file, guide_spec_path) if p],
                )
            )
            use_whole_chain = bool(process_chain)
    if labels_grouped:
        refine_text_span_labels(
            labels_grouped,
            apply_hardcoded_refinement=(text_role_mode == "rules"),
        )
        labels_flat = _dedupe_span_labels([x for v in labels_grouped.values() for x in v])
        labels_grouped = {}
        for lab in labels_flat:
            sid = str(lab.get("span_id") or "").strip()
            if not sid:
                continue
            labels_grouped.setdefault(sid, []).append(lab)
        if not use_whole_chain:
            apply_text_span_labels(timeline, labels_grouped)

    pgb = ProvGraphBuilder()
    if use_whole_chain and process_chain:
        pgb.ingest_whole_process_chain(process_chain, chain_inferences, fused_steps)
    else:
        pgb.ingest_timeline(timeline, text_role_mode=text_role_mode)

    semantic_deterministic = bool(
        use_whole_chain and process_chain and any(e.get("semantic_sync") for e in process_chain)
    )
    if semantic_deterministic:
        # 语义物化已在入库时按 canonical_key 复用实体，不再做 LLM/启发式合并
        merged_count = 0
    else:
        merged_count = consolidate_graph_entities(
            pgb.gb.nodes,
            pgb.gb.edges,
            node_block=pgb._node_block,
            node_scopes=pgb._node_scopes,
            node_figures=pgb._node_figures,
            global_obs=pgb._global_obs,
            llm_config=llm_config,
        )

    questions = segment_questions(blocks)
    if process_understanding:
        process_understanding = _reconcile_process_understanding_answers(
            process_understanding,
            questions,
            question_specs=question_specs,
        )
    span_to_block = {s.span_id: s.block_index for s in fused_steps}
    global_timeline_chain = build_global_timeline_chain(
        pgb.gb.nodes,
        pgb.gb.edges,
        pgb._node_block,
        process_chain=process_chain if use_whole_chain else None,
        span_to_block=span_to_block,
    )

    per_q = _build_question_chains(
        timeline,
        pgb.gb.nodes,
        pgb._node_block,
        pgb._node_scopes,
        questions,
        pgb.gb.edges,
        text_span_labels=labels_flat,
        process_chain=process_chain if use_whole_chain else None,
        process_understanding=process_understanding,
        global_timeline_chain=global_timeline_chain,
    )

    use_count: dict[str, int] = {}
    for qc in per_q.values():
        for nid in qc.get("ordered_node_ids") or []:
            use_count[nid] = use_count.get(nid, 0) + 1
    shared = sorted(nid for nid, c in use_count.items() if c >= 2)

    validations = {
        str(idx): validate_question_chain(qc, pgb.gb.nodes, pgb.gb.edges, q_index=idx)
        for idx, qc in per_q.items()
    }
    nodes = list(pgb.gb.nodes.values())
    summary = summarize_process_graph(nodes, per_q, validations, shared)
    summary["edge_count"] = len(pgb.gb.edges)
    actions_total = sum(1 for n in nodes if n.get("type") == NODE_ACTION)
    actions_with_operand = sum(
        1
        for n in nodes
        if n.get("type") == NODE_ACTION
        and any(e["from"] == n["id"] and e.get("relation") == REL_USES for e in pgb.gb.edges)
    )
    summary["actions_with_operand"] = actions_with_operand
    summary["actions_total"] = actions_total
    summary["inferred_operand_count"] = len(pgb._inferred_operand_ids)
    summary["merged_entity_count"] = merged_count

    summary["global_timeline_valid"] = bool(
        (global_timeline_chain.get("validation") or {}).get("valid")
    )
    summary["global_timeline_steps"] = len(global_timeline_chain.get("segments") or [])
    audit_warnings: list[str] = []
    for entry in process_chain or []:
        audit_warnings.extend(entry.get("_audit") or [])
    if audit_warnings:
        summary["process_chain_audit"] = audit_warnings[:20]

    return {
        "schema": _SCHEMA,
        "extraction_mode": "prov_dm_semantic_then_deterministic_graph"
        if semantic_deterministic
        else ("prov_dm_llm_semantic_then_graph" if use_whole_chain else "prov_dm_llm_fused"),
        "relation_source": "semantic_materialize" if semantic_deterministic else (
            "llm" if use_whole_chain else "hybrid"
        ),
        "process_understanding": process_understanding,
        "prov_model": "PROV-DM",
        "text_role_mode": text_role_mode,
        "student_id": student_id,
        "student_name": student_name,
        "source_file": source_file,
        "figure_transcripts": transcripts,
        "process_chain": process_chain,
        "global_timeline_chain": global_timeline_chain,
        "fused_steps": [
            {
                "block_index": s.block_index,
                "span_id": s.span_id,
                "text": s.text[:200],
                "figure": s.figure,
                "figures": s.figures,
                "figure_caption": s.figure_caption,
                "fused_narrative": s.fused_narrative[:500],
            }
            for s in build_fused_steps(timeline)
        ],
        "text_span_labels": labels_flat,
        "timeline_summary": [
            {
                "block_index": it.block_index,
                "kind": it.kind,
                "figure": it.figure,
                "scope": it.scope,
                "span_id": it.span_id,
                "text_roles": [s.get("role") for s in it.llm_spans] or None,
                "preview": (it.text or it.transcript.get("visible_summary") or "")[:80],
            }
            for it in timeline
        ],
        "nodes": nodes,
        "edges": pgb.gb.edges,
        "question_chains": {str(k): v for k, v in per_q.items()},
        "shared_node_ids": shared,
        "inferred_operand_ids": sorted(set(pgb._inferred_operand_ids)),
        "validation": validations,
        "summary": summary,
    }


def rebuild_deterministic_graph_from_semantic(graph: dict[str, Any]) -> dict[str, Any]:
    """从已存 process_understanding 确定性重建 PROV 图（无需重跑 LLM 阶段 1）。"""
    from .fused_step_extractor import (
        materialize_inferences_from_semantic,
        materialize_process_chain_from_semantic,
    )

    pu = graph.get("process_understanding") or {}
    sem = pu.get("semantic_steps") or []
    if not sem:
        return graph
    fused_raw = graph.get("fused_steps") or []
    fused = [
        FusedProcessStep(
            block_index=int(fs.get("block_index") or 0),
            span_id=str(fs.get("span_id") or ""),
            text=str(fs.get("text") or ""),
            figure=str(fs.get("figure") or ""),
            figures=fs.get("figures") or [],
            figure_caption=str(fs.get("figure_caption") or ""),
            fused_narrative=str(fs.get("fused_narrative") or ""),
            scope=str(fs.get("scope") or "global"),
            question_index=int(fs.get("question_index") or 0),
        )
        for fs in fused_raw
        if str(fs.get("span_id") or "").startswith("t_")
    ]
    if not fused:
        return graph

    process_chain = materialize_process_chain_from_semantic(pu)
    inferences = materialize_inferences_from_semantic(pu)
    pgb = ProvGraphBuilder()
    pgb.ingest_whole_process_chain(process_chain, inferences, fused)
    span_to_block = {s.span_id: s.block_index for s in fused}
    global_timeline_chain = build_global_timeline_chain(
        pgb.gb.nodes,
        pgb.gb.edges,
        pgb._node_block,
        process_chain=process_chain,
        span_to_block=span_to_block,
    )
    out = dict(graph)
    out["process_chain"] = process_chain
    out["nodes"] = list(pgb.gb.nodes.values())
    out["edges"] = pgb.gb.edges
    out["global_timeline_chain"] = global_timeline_chain
    out["inferred_operand_ids"] = sorted(set(pgb._inferred_operand_ids))
    out["extraction_mode"] = "prov_dm_semantic_then_deterministic_graph"
    out["relation_source"] = "semantic_materialize"
    summary = dict(out.get("summary") or {})
    summary["edge_count"] = len(pgb.gb.edges)
    summary["global_timeline_valid"] = bool(
        (global_timeline_chain.get("validation") or {}).get("valid")
    )
    summary["global_timeline_steps"] = len(global_timeline_chain.get("segments") or [])
    out["summary"] = summary
    return out


def refresh_question_chains_in_graph(
    graph: dict[str, Any],
    *,
    questions: list[Any] | None = None,
    blocks: list[DocxBlock] | None = None,
    rebuild_graph: bool = True,
    question_specs: dict[int, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """用最新确定性构图 + 题链逻辑刷新已有过程图 JSON（无需重跑 LLM 阶段 1）。"""
    if rebuild_graph and (graph.get("process_understanding") or {}).get("semantic_steps"):
        graph = rebuild_deterministic_graph_from_semantic(graph)

    nodes_list = graph.get("nodes") or []
    nodes = {n["id"]: n for n in nodes_list if n.get("id")}
    edges = graph.get("edges") or []
    process_chain = graph.get("process_chain") or []
    process_understanding = graph.get("process_understanding") or {}
    global_timeline_chain = graph.get("global_timeline_chain") or {}

    if questions is None:
        if blocks is None:
            src = graph.get("source_file") or ""
            if src and Path(src).exists():
                blocks = iter_docx_blocks(Path(src))
            else:
                blocks = []
        questions = segment_questions(blocks) if blocks else []

    if process_understanding.get("semantic_steps"):
        graph["process_understanding"] = process_understanding

    per_q = _build_question_chains(
        [],
        nodes,
        {},
        {},
        questions,
        edges,
        process_chain=process_chain,
        process_understanding=process_understanding,
        global_timeline_chain=global_timeline_chain,
    )

    use_count: dict[str, int] = {}
    for qc in per_q.values():
        for nid in qc.get("flat_node_ids") or qc.get("ordered_node_ids") or []:
            use_count[nid] = use_count.get(nid, 0) + 1
    shared = sorted(nid for nid, c in use_count.items() if c >= 2)

    validations = {
        str(idx): validate_question_chain(qc, nodes, edges, q_index=idx)
        for idx, qc in per_q.items()
    }
    summary = dict(graph.get("summary") or {})
    summary.update(
        summarize_process_graph(nodes_list, per_q, validations, shared)
    )
    summary["edge_count"] = len(edges)

    out = dict(graph)
    out["question_chains"] = {str(k): v for k, v in per_q.items()}
    out["shared_node_ids"] = shared
    out["validation"] = validations
    out["summary"] = summary
    return out


def extract_process_graph_prov_from_docx(
    docx_path: str | Path,
    llm_config: LLMConfig,
    *,
    question_specs: dict[int, dict[str, str]] | None = None,
    guide_spec_path: str | Path | None = None,
) -> dict[str, Any]:
    path = Path(docx_path)
    blocks = iter_docx_blocks(path)
    sid, name = _detect_student_meta(blocks)
    if not sid or not name:
        n, s = _name_from_docx_stem(path)
        sid = sid or s
        name = name or n
    transcripts = transcribe_figures_from_blocks(blocks, llm_config)
    return build_process_graph_from_prov(
        blocks,
        transcripts,
        source_file=str(path.resolve()),
        student_id=sid,
        student_name=name,
        text_role_mode="llm",
        llm_config=llm_config,
        question_specs=question_specs,
        guide_spec_path=guide_spec_path,
    )


def extract_process_graph_prov_from_docx_rules(
    docx_path: str | Path,
    llm_config: LLMConfig,
) -> dict[str, Any]:
    """截图仍用 LLM 转写，正文角色用规则（对比/调试）。"""
    path = Path(docx_path)
    blocks = iter_docx_blocks(path)
    sid, name = _detect_student_meta(blocks)
    if not sid or not name:
        n, s = _name_from_docx_stem(path)
        sid = sid or s
        name = name or n
    transcripts = transcribe_figures_from_blocks(blocks, llm_config)
    return build_process_graph_from_prov(
        blocks,
        transcripts,
        source_file=str(path.resolve()),
        student_id=sid,
        student_name=name,
        text_role_mode="rules",
    )


def format_prov_extraction_demo(graph: dict[str, Any]) -> str:
    """展示截图转写 + PROV 构图效果。"""
    lines = [
        f"# PROV-DM 混合抽取演示：{graph.get('student_name') or graph.get('student_id') or '未知'}",
        "",
        f"- 模式：**{graph.get('extraction_mode')}**（LLM 转写截图 + 标注正文角色，算法按 PROV 构图）",
        f"- 正文角色：**{graph.get('text_role_mode', 'llm')}**",
        f"- 截图转写：**{len(graph.get('figure_transcripts') or [])}** 张",
        f"- 过程图节点：**{graph.get('summary', {}).get('node_count', 0)}**",
        f"- 有效链：**{graph.get('summary', {}).get('valid_chains', 0)}** / 8",
        "",
        "## 一、截图字段转写（LLM/OCR）",
        "",
    ]
    for tr in graph.get("figure_transcripts") or []:
        lines.append(f"### {tr.get('figure')} — {tr.get('scene')}")
        if tr.get("visible_summary"):
            lines.append(f"> {tr['visible_summary']}")
        if tr.get("fields"):
            lines.append("")
            lines.append("| 字段 | 值 |")
            lines.append("|------|-----|")
            for f in tr["fields"]:
                lines.append(f"| {f.get('name','')} | {f.get('value','')} |")
        for key, title in (
            ("emails", "邮箱"),
            ("md5", "MD5"),
            ("filenames", "文件"),
            ("smtp_commands", "SMTP"),
        ):
            vals = tr.get(key) or []
            if vals:
                lines.append(f"- **{title}**：{', '.join(vals)}")
        if tr.get("raw_lines"):
            lines.append("- **原文行**：")
            for rl in tr["raw_lines"]:
                lines.append(f"  - `{rl}`")
        lines.append("")

    lines.extend(["", "## 二、正文角色标注（LLM）", ""])
    lines.append("三类节点互斥：**action** 只写操作，**observation** 只写事实，**inference** 只写推断；同一段可拆多条。")
    lines.append("")
    for lab in graph.get("text_span_labels") or []:
        rqs = lab.get("related_questions") or []
        rq = f" → Q{','.join(str(x) for x in rqs)}" if rqs else ""
        lines.append(
            f"- `{lab.get('span_id')}` **[{lab.get('role')}]** {lab.get('label', '')}{rq}"
        )
    if not graph.get("text_span_labels"):
        lines.append("- （未使用 LLM 正文标注，或回退规则）")

    lines.extend(["", "## 三、时间线（正文 + 转写）", ""])
    for row in graph.get("timeline_summary") or []:
        roles = row.get("text_roles")
        role = f" {roles}" if roles else ""
        lines.append(
            f"- `[{row.get('block_index')}]` **{row.get('scope')}** "
            f"{row.get('kind')}{role} {row.get('figure','')}: {row.get('preview','')}"
        )

    lines.extend(
        [
            "",
            "## 四、过程图如何形成（PROV 映射 + 连边）",
            "",
            "1. 按时间线顺序扫描正文与截图转写",
            "2. 每条条目 → 节点（action / observation / inference）",
            "3. **uses**：每个 action 必须 uses 至少一个 observation；报告未写明的操作对象由算法推理（inferred）",
            "4. **produces**：action 在同段/同图内产出的新 observation",
            "5. **supports**：inference 由同段 observation 支撑",
            "6. 同 label 去重 → 共享节点，多题路径可复用",
            "",
            "| PROV | 边 relation | 含义 |",
            "|------|-------------|------|",
            "| used | uses | 操作 → 所用实体 |",
            "| wasGeneratedBy | produces | 操作 → 产出事实 |",
            "| wasDerivedFrom | supports | 事实 → 推断 |",
            "",
            "| PROV | 节点 type | 含义 |",
            "|------|-----------|------|",
            "| Activity | action | 学生操作 |",
            "| Entity | observation | 可核对事实 |",
            "| Agent | inference | 推断/结论 |",
            "",
        ]
    )

    lines.extend(["## 五、过程图节点表", ""])
    lines.append("| 节点 | PROV | 类型 | 标签 |")
    lines.append("|------|------|------|------|")
    prov_map = {"action": PROV_ACTIVITY, "observation": PROV_ENTITY, "inference": PROV_AGENT}
    for n in graph.get("nodes") or []:
        prov = (n.get("source") or {}).get("prov_role") or prov_map.get(n.get("type"), "")
        lines.append(
            f"| `{n.get('id')}` | {prov} | {n.get('type')} | {str(n.get('label',''))[:50]} |"
        )

    lines.extend(["", "## 六、每题有序路径", ""])
    body = format_chain_demo_markdown(graph)
    # 跳过原 md 头部，只追加链部分
    if "## 每题有序路径" in body:
        lines.append(body.split("## 每题有序路径", 1)[1])
    else:
        lines.append(body)
    return "\n".join(lines)
