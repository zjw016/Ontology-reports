"""将应用层事件与传输层元数据序列化为 RDF 三元组。"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from .models import ApplicationLayerEvent, NetworkFlow, NetworkPacket

FTO = Namespace("http://forensic.traffic/ontology#")
BASE = Namespace("http://forensic.traffic/instance/")


def _resolve_base_ontology_path() -> Path:
    """Locate ontology/forensic-traffic.ttl under the active project root."""
    name = Path("ontology") / "forensic-traffic.ttl"
    env_root = os.environ.get("LAB_GRADING_ROOT")
    if env_root:
        candidate = Path(env_root).resolve() / name
        if candidate.is_file():
            return candidate
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / name


def _uri(entity_type: str, entity_id: str) -> URIRef:
    return BASE[f"{entity_type}/{entity_id}"]


# 事件→事件 对象属性（值为对方 event_id）
# 请求↔响应只写一条边 hasHttpResponse；respondsTo 仅作字段回查，不落 RDF
OBJECT_FIELD_PROP_MAP = {
    "hasHttpResponse": FTO.hasHttpResponse,
}

FIELD_PROP_MAP = {
    "httpMethod": FTO.httpMethod,
    "hasURL": FTO.hasURL,
    "hasParam": FTO.hasParam,
    "hasPostData": FTO.hasPostData,
    "hasBody": FTO.hasBody,
    "hasCookie": FTO.hasCookie,
    "hasFileName": FTO.hasFileName,
    "hasHost": FTO.hasHost,
    "hasUserAgent": FTO.hasUserAgent,
    "hasFocusExcerpt": FTO.hasFocusExcerpt,
    "hasStatusCode": FTO.hasStatusCode,
    "hasStatusText": FTO.hasStatusText,
    "hasContentType": FTO.hasContentType,
    "hasBodyMd5": FTO.hasMd5,
    "sizeBytes": FTO.sizeBytes,
    "artifactKind": FTO.artifactKind,
    "dnsQueryDomain": FTO.dnsQueryDomain,
    "dnsQueryType": FTO.dnsQueryType,
    "dnsAnswer": FTO.dnsAnswerIP,
    "ftpCommand": FTO.ftpCommand,
    "ftpArgument": FTO.ftpArgument,
    "ftpUser": FTO.ftpUser,
    "ftpPass": FTO.ftpPass,
    "ftpResponse": FTO.ftpResponse,
    "ftpResponseCode": FTO.ftpResponseCode,
    "ftpFileName": FTO.hasFileName,
    "telnetCommand": FTO.telnetCommand,
    "telnetEcho": FTO.telnetEcho,
    "telnetText": FTO.telnetCommand,
    "mailFrom": FTO.mailFrom,
    "mailTo": FTO.mailTo,
    "mailSubject": FTO.mailSubject,
    "mailBody": FTO.mailBody,
    "smtpCommand": FTO.smtpCommand,
    "smtpResponse": FTO.smtpResponse,
    "smtpResponseCode": FTO.smtpResponseCode,
    "smtpHelo": FTO.smtpHelo,
    "smtpAuth": FTO.smtpAuth,
    "smtpAuthRole": FTO.smtpAuthRole,
    "rawLine": FTO.rawLine,
    "mailHeadersJson": FTO.mailHeadersJson,
    # 兼容旧字段名（若上游仍写入解码后的账号口令）
    "smtpUser": FTO.smtpUser,
    "smtpPass": FTO.smtpPass,
    "ymsgService": FTO.ymsgService,
    "ymsgUsername": FTO.ymsgUsername,
    "ymsgMessage": FTO.ymsgMessage,
    "ymsgRecipient": FTO.ymsgRecipient,
    "ymsgStatusMessage": FTO.ymsgStatusMessage,
    "tlsSni": FTO.hasTlsSni,
}


def _add_flow_stats(g: Graph, flow_uri: URIRef, stats: dict) -> None:
    if not stats:
        return
    mapping = {
        "packet_count": (FTO.hasPacketCount, XSD.nonNegativeInteger),
        "byte_count": (FTO.hasByteCount, XSD.nonNegativeInteger),
        "payload_bytes": (FTO.hasPayloadBytes, XSD.nonNegativeInteger),
        "duration_seconds": (FTO.hasFlowDuration, XSD.decimal),
    }
    for key, (prop, dtype) in mapping.items():
        if key in stats and stats[key] is not None:
            g.add((flow_uri, prop, Literal(stats[key], datatype=dtype)))
    if stats.get("tcp_flags_seen"):
        g.add((flow_uri, FTO.hasTcpFlagsSeen, Literal(",".join(stats["tcp_flags_seen"]))))
    if stats.get("tls_sni"):
        g.add((flow_uri, FTO.hasTlsSni, Literal(stats["tls_sni"])))


def build_rdf_graph(
    packets: list[NetworkPacket],
    flows: dict[str, NetworkFlow],
    events: list[ApplicationLayerEvent],
    *,
    pcap_name: str = "",
    materialize_content_layer: bool = True,
    content_layer: dict | None = None,
) -> Graph:
    g = Graph()
    g.bind("fto", FTO)
    # Load the base forensic-traffic ontology if present.  Two failure modes
    # we explicitly tolerate:
    #   1. Windows path: rdflib's Graph.parse(str) treats "D:\..." as a URL
    #      and chokes on the drive letter.  Read the text and pass via
    #      `data=` so rdflib never touches urllib.
    #   2. Missing file: the extracted version of this project does not
    #      ship ontology/forensic-traffic.ttl.  We log and continue with
    #      an empty graph — flow/event triples are still emitted below.
    _ontology_path = _resolve_base_ontology_path()
    if _ontology_path.exists():
        g.parse(data=_ontology_path.read_text(encoding="utf-8"), format="turtle")
    else:
        logger.warning("base ontology %s not found — continuing with empty schema", _ontology_path)

    for flow in flows.values():
        flow_uri = _uri("flow", flow.flow_id)
        g.add((flow_uri, RDF.type, FTO.NetworkFlow))
        g.add((flow_uri, FTO.hasSourceIP, Literal(flow.src_ip)))
        g.add((flow_uri, FTO.hasDestIP, Literal(flow.dst_ip)))
        g.add((flow_uri, FTO.hasSourcePort, Literal(flow.src_port, datatype=XSD.nonNegativeInteger)))
        g.add((flow_uri, FTO.hasDestPort, Literal(flow.dst_port, datatype=XSD.nonNegativeInteger)))
        g.add((flow_uri, FTO.hasProtocol, Literal(flow.protocol)))
        _add_flow_stats(g, flow_uri, flow.stats)

        # TLS 连接事件（从 ClientHello 提取 SNI，无需解密）
        if flow.stats.get("tls_sni"):
            tls_uri = _uri("event", f"tls_{flow.flow_id}")
            g.add((tls_uri, RDF.type, FTO.TLSConnectionEvent))
            g.add((tls_uri, FTO.hasTlsSni, Literal(flow.stats["tls_sni"])))
            g.add((tls_uri, FTO.hasSourceIP, Literal(flow.src_ip)))
            g.add((tls_uri, FTO.hasDestIP, Literal(flow.dst_ip)))
            g.add((tls_uri, FTO.hasSourcePort, Literal(flow.src_port, datatype=XSD.nonNegativeInteger)))
            g.add((tls_uri, FTO.hasDestPort, Literal(flow.dst_port, datatype=XSD.nonNegativeInteger)))
            g.add((tls_uri, FTO.hasProtocol, Literal("TLS")))
            # No L4↔L2 shortcut (reconstructedFrom): events attach via L3 session only.
            if flow.stats.get("start_time"):
                g.add((tls_uri, FTO.hasTimestamp, Literal(flow.stats["start_time"], datatype=XSD.dateTime)))

    for pkt in packets:
        pkt_uri = _uri("packet", pkt.packet_id)
        g.add((pkt_uri, RDF.type, FTO.NetworkPacket))
        g.add((pkt_uri, FTO.belongsToFlow, _uri("flow", pkt.flow_id)))
        # L2 → L1 reverse link
        g.add((_uri("flow", pkt.flow_id), FTO.hasPacket, pkt_uri))
        g.add((pkt_uri, FTO.hasTimestamp, Literal(pkt.timestamp.isoformat(), datatype=XSD.dateTime)))
        g.add((pkt_uri, FTO.hasSourceIP, Literal(pkt.src_ip)))
        g.add((pkt_uri, FTO.hasDestIP, Literal(pkt.dst_ip)))
        g.add((pkt_uri, FTO.hasSourcePort, Literal(pkt.src_port, datatype=XSD.nonNegativeInteger)))
        g.add((pkt_uri, FTO.hasDestPort, Literal(pkt.dst_port, datatype=XSD.nonNegativeInteger)))
        g.add((pkt_uri, FTO.hasProtocol, Literal(pkt.protocol)))
        g.add((pkt_uri, FTO.hasPacketLength, Literal(pkt.packet_length, datatype=XSD.nonNegativeInteger)))
        g.add((pkt_uri, FTO.hasPayloadLength, Literal(pkt.payload_length, datatype=XSD.nonNegativeInteger)))
        if pkt.src_mac:
            g.add((pkt_uri, FTO.hasSourceMAC, Literal(pkt.src_mac)))
        if pkt.dst_mac:
            g.add((pkt_uri, FTO.hasDestMAC, Literal(pkt.dst_mac)))
        if pkt.ip_ttl:
            g.add((pkt_uri, FTO.hasIpTTL, Literal(pkt.ip_ttl, datatype=XSD.nonNegativeInteger)))
        if pkt.ip_tos:
            g.add((pkt_uri, FTO.hasIpTos, Literal(pkt.ip_tos, datatype=XSD.nonNegativeInteger)))
        if pkt.ip_id:
            g.add((pkt_uri, FTO.hasIpId, Literal(pkt.ip_id, datatype=XSD.nonNegativeInteger)))
        if pkt.ip_flags:
            g.add((pkt_uri, FTO.hasIpFlags, Literal(pkt.ip_flags)))
        if pkt.tcp_flags:
            g.add((pkt_uri, FTO.hasTcpFlags, Literal(pkt.tcp_flags)))
        if pkt.protocol == "TCP" and pkt.tcp_seq:
            g.add((pkt_uri, FTO.hasTcpSeq, Literal(pkt.tcp_seq, datatype=XSD.nonNegativeInteger)))

    for event in events:
        evt_uri = _uri("event", event.event_id)
        event_class = getattr(FTO, event.event_type, FTO.ApplicationLayerEvent)
        g.add((evt_uri, RDF.type, event_class))
        g.add((evt_uri, FTO.hasSourceIP, Literal(event.src_ip)))
        g.add((evt_uri, FTO.hasDestIP, Literal(event.dst_ip)))
        g.add((evt_uri, FTO.hasSourcePort, Literal(event.src_port, datatype=XSD.nonNegativeInteger)))
        g.add((evt_uri, FTO.hasDestPort, Literal(event.dst_port, datatype=XSD.nonNegativeInteger)))
        g.add((evt_uri, FTO.hasProtocol, Literal(event.protocol)))
        g.add((evt_uri, FTO.hasTimestamp, Literal(event.timestamp.isoformat(), datatype=XSD.dateTime)))
        g.add((evt_uri, FTO.hasPlaintext, Literal(event.plaintext)))
        # Adjacent layers only: L4↔L2 shortcuts (reconstructedFrom / hasEvent) are NOT emitted.
        # L4 membership under L3 is finalized in l4_rdf.materialize_sessions (hasProtocolEvent / inSession).

        for key, val in event.fields.items():
            if key.startswith("_") or val is None or val == "":
                continue
            if key in OBJECT_FIELD_PROP_MAP:
                g.add((evt_uri, OBJECT_FIELD_PROP_MAP[key], _uri("event", str(val))))
                continue
            if key in FIELD_PROP_MAP:
                prop = FIELD_PROP_MAP[key]
                if isinstance(val, (list, dict)):
                    continue
                if key in ("hasStatusCode", "sizeBytes"):
                    g.add((evt_uri, prop, Literal(int(val), datatype=XSD.nonNegativeInteger)))
                else:
                    g.add((evt_uri, prop, Literal(str(val))))

    from .l4_rdf import append_l4_from_pipeline

    append_l4_from_pipeline(
        g,
        events=events,
        flows=flows,
        pcap_name=pcap_name,
        materialize_content_layer=materialize_content_layer,
        content_layer=content_layer,
    )

    return g


def export_rdf(
    packets: list,
    flows: dict,
    events: list,
    output_path: str,
    fmt: str = "turtle",
    *,
    pcap_name: str | None = None,
    materialize_content_layer: bool = True,
    content_layer: dict | None = None,
) -> None:
    name = pcap_name or Path(output_path).stem
    g = build_rdf_graph(
        packets,
        flows,
        events,
        pcap_name=name,
        materialize_content_layer=materialize_content_layer,
        content_layer=content_layer,
    )
    g.serialize(destination=output_path, format=fmt)
