#!/usr/bin/env python
"""Fused report -> evidence-flow subpath coverage.

Coverage is decided only by the LLM reading the fused report against the
LLM-generated reference-step checklist. The program performs structural
bookkeeping only (checklist assembly, span range validation, edge painting).
"""
from __future__ import annotations

import json
from typing import Any

from ..agent.config import LLMConfig
from .evidence_flow_llm_align import (
    SYSTEM_REPORT_RAW_CHAIN,
    SYSTEM_REPORT_STEPS,
    build_evidence_chain_view,
    build_raw_chain_checklist,
    parse_covered_edge_judgment,
    parse_student_steps_text,
    resolve_checklist_for_judge,
)
from .forensics_context import FORENSICS_SCENE, prepend_forensics_user_context
from .span_llm_json import chat_json_object


class ReportSpanAligner:
    """Judge fused report coverage against checklist (same code generator as Γ path)."""

    def __init__(
        self,
        llm_config: LLMConfig,
        *,
        temperature: float = 0.0,
        evidence_prompt: str = "steps",
    ) -> None:
        self.llm_config = llm_config
        self.temperature = temperature
        self.evidence_prompt = evidence_prompt if evidence_prompt in {"steps", "raw_chain"} else "steps"
        self._client = None
        self._span_cache: dict[str, dict[str, Any]] = {}

    def _client_or_create(self):
        if self._client is None:
            self.llm_config.require()
            self._client = self.llm_config.create_client()
        return self._client

    def judge_flow_spans_from_report(
        self,
        report_text: str,
        hops: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        flow_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.judge(report_text, hops, edges, flow_meta=flow_meta)

    def judge(
        self,
        report_text: str,
        hops: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        flow_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not edges or not hops or not str(report_text or "").strip():
            return {"student_steps_text": "", "spans": [], "uncovered": []}

        meta = dict(flow_meta or {})
        raw_mode = self.evidence_prompt == "raw_chain"
        if raw_mode:
            checklist = build_raw_chain_checklist(hops, edges, meta)
        else:
            checklist = resolve_checklist_for_judge(
                hops, edges, meta, llm_config=self.llm_config
            )
        if not checklist:
            return {"student_steps_text": "", "spans": [], "uncovered": []}
        by_id = {str(it["edge_id"]): it for it in checklist}

        full_report = str(report_text)
        cache_key = json.dumps(
            {
                "v": 8,
                "mode": "raw_chain" if raw_mode else "steps",
                "q": str(meta.get("question_text") or "")[:160],
                "af": str(meta.get("answer_field") or ""),
                "ans": str(meta.get("answer") or "")[:80],
                "fid": str(meta.get("flow_id") or ""),
                "rp": str(meta.get("reference_procedure") or "")[:300],
                "edges": [
                    {
                        "s": e.get("src_index"),
                        "d": e.get("dst_index"),
                        "r": e.get("relation"),
                    }
                    for e in edges
                ],
                "report": full_report[:2400],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        if cache_key in self._span_cache:
            cached = self._span_cache[cache_key]
            return {
                "student_steps_text": str(cached.get("student_steps_text") or ""),
                "spans": [dict(x) for x in cached.get("spans") or []],
                "uncovered": [dict(x) for x in cached.get("uncovered") or []],
            }

        report = full_report
        if len(report) > 14000:
            report = report[:7000] + "\n…\n" + report[-7000:]
        if raw_mode:
            chain_view = build_raw_chain_checklist(hops, edges, meta)
            sys_prompt = FORENSICS_SCENE + SYSTEM_REPORT_RAW_CHAIN
        else:
            chain_view = build_evidence_chain_view(
                hops, checklist, count_mode=bool(meta.get("count_mode"))
            )
            sys_prompt = FORENSICS_SCENE + SYSTEM_REPORT_STEPS
        payload = {
            "question": str(meta.get("question_text") or "").strip(),
            "evidence_chain": chain_view,
            "student_report": report,
        }
        user = prepend_forensics_user_context(json.dumps(payload, ensure_ascii=False))
        data = chat_json_object(
            self._client_or_create(),
            llm_config=self.llm_config,
            system=sys_prompt,
            user=user,
            temperature=self.temperature,
            label="evidence-flow edge coverage",
        )
        spans, uncovered = self._parse(
            data,
            by_id=by_id,
            edges=edges,
            n_hops=len(hops),
            report_text=full_report,
        )
        student_steps_text = parse_student_steps_text(data)

        if (
            not spans
            and "covered" not in data
            and "judgments" not in data
            and "covered_subchains" not in data
            and "subchains" not in data
        ):
            retry_user = prepend_forensics_user_context(
                "Return JSON only: {\"student_steps\":\"...\",\"covered_subchains\":[{\"start_hop\":0,\"end_hop\":2,\"reason\":\"...\"}],\"uncovered\":[{\"edge_id\":\"e3\",\"reason\":\"...\"}]}\n"
                + json.dumps(payload, ensure_ascii=False)
            )
            data2 = chat_json_object(
                self._client_or_create(),
                llm_config=self.llm_config,
                system=sys_prompt,
                user=retry_user,
                temperature=self.temperature,
                label="evidence-flow edge coverage retry",
            )
            spans2, uncovered2 = self._parse(
                data2,
                by_id=by_id,
                edges=edges,
                n_hops=len(hops),
                report_text=full_report,
            )
            if spans2:
                spans, uncovered = spans2, uncovered2
            elif (
                "covered" in data2
                or "judgments" in data2
                or "covered_subchains" in data2
                or "subchains" in data2
            ):
                spans, uncovered = spans2, uncovered2
            student_steps_text = parse_student_steps_text(data2) or student_steps_text

        out = {
            "student_steps_text": student_steps_text,
            "spans": spans,
            "uncovered": uncovered,
        }
        self._span_cache[cache_key] = {
            "student_steps_text": student_steps_text,
            "spans": [dict(x) for x in spans],
            "uncovered": [dict(x) for x in uncovered],
        }
        return out

    def _parse(
        self,
        data: dict[str, Any],
        *,
        by_id: dict[str, dict[str, Any]],
        edges: list[dict[str, Any]],
        n_hops: int,
        report_text: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        _ = report_text, n_hops
        spans, uncovered = parse_covered_edge_judgment(data, by_id=by_id, edges=edges)
        for sp in spans:
            sp["matched_step"] = 0
        return spans, uncovered
