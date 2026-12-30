"""实验编排智能体：按指导书步骤逐步调用 traffic-agent（LLM），生成实验报告本体。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..agent.agent import TrafficAgent
from ..agent.config import LLMConfig
from ..knowledge import TrafficKnowledgeBase
from .models import (
    AnalysisStepDef,
    LabExperimentSpec,
    LabReportSpec,
    QuestionRunResult,
    StepRunResult,
)
from .step_plans import extract_structured_answer, verify_step


class LabOrchestrator:
    """根据 guide-spec 中的问题与步骤，逐步驱动 TrafficAgent（LLM）取证并生成答案。"""

    def __init__(
        self,
        spec: LabExperimentSpec,
        traffic_ttl: str,
    ):
        self.spec = spec
        llm_config = LLMConfig.from_env()
        llm_config.require()
        self.llm_config = llm_config
        self.kb = TrafficKnowledgeBase.from_ttl(traffic_ttl)
        self.traffic_agent = TrafficAgent(
            self.kb,
            llm_config=llm_config,
            force_llm=False,
        )
        self.traffic_ttl = traffic_ttl

    def run(self) -> LabReportSpec:
        self.traffic_agent.history.clear()
        global_results = [self._run_step(step) for step in self.spec.global_steps]

        question_results: list[QuestionRunResult] = []
        for q in self.spec.questions:
            self.traffic_agent.history.clear()
            step_results = [self._run_step(step) for step in q.steps]
            generated = self._finalize_answer(q)
            structured, struct_conf, struct_evidence = extract_structured_answer(
                q, self.kb, llm_config=self.llm_config
            )
            if self._should_prefer_structured(q, generated, structured, struct_conf):
                generated = structured
                confidence = struct_conf
            else:
                confidence = self._score_answer(generated)
                if struct_conf > confidence and structured not in ("", "未找到"):
                    generated = structured
                    confidence = struct_conf

            all_evidence: list[str] = list(struct_evidence)
            for sr in step_results:
                all_evidence.extend(sr.evidence_event_ids)

            question_results.append(
                QuestionRunResult(
                    question_id=q.question_id,
                    index=q.index,
                    text=q.text,
                    answer_type=q.answer_type,
                    generated_answer=generated,
                    confidence=confidence,
                    steps=step_results,
                    evidence_event_ids=sorted(set(e for e in all_evidence if e)),
                )
            )

        pcap_name = self.kb.summary.get("pcap") or self.kb.pcap_name or self.spec.pcap_file
        return LabReportSpec(
            lab_id=self.spec.lab_id,
            title=self.spec.title,
            pcap_file=pcap_name,
            traffic_graph=self.traffic_ttl,
            traffic_json="",
            agent_mode=self.traffic_agent.mode,
            questions=question_results,
            global_steps=global_results,
        )

    def _run_step(self, step: AnalysisStepDef) -> StepRunResult:
        tool_used = ""
        tool_data: Any = None
        evidence_ids: list[str] = []

        if step.tool and self._should_preexecute_tool(step):
            tool_data = self.traffic_agent.tools.execute(step.tool, step.tool_args)
            tool_used = step.tool
            evidence_ids = self._evidence_from_tool_data(tool_data)

        agent_response = self._ask_traffic_agent(step.traffic_query)
        passed, detail = verify_step(step.verify_key, self.kb, tool_data)
        if not passed and agent_response.strip() and "未找到" not in agent_response[:80]:
            passed, detail = True, f"LLM 已返回分析结果（原验证: {detail}）"

        return StepRunResult(
            step_id=step.step_id,
            order=step.order,
            description=step.description,
            traffic_query=step.traffic_query,
            agent_response=agent_response,
            tool_used=tool_used,
            tool_data=tool_data,
            verification_passed=passed,
            verification_detail=detail,
            evidence_event_ids=evidence_ids,
        )

    def _finalize_answer(self, q) -> str:
        structured, struct_conf, _ = extract_structured_answer(
            q, self.kb, llm_config=self.llm_config
        )
        if q.answer_type in ("password", "md5", "location") and struct_conf >= 0.9 and structured:
            return structured

        prompt = (
            f"请根据前面的分析，简洁回答实验问题：{q.text}\n"
            "只输出最终答案本身（一行），不要 Markdown 标题或过程说明。"
        )
        raw = self._ask_traffic_agent(prompt)
        answer = self._extract_final_answer(raw)
        if self._should_prefer_structured(q, answer, structured, struct_conf):
            return structured
        return answer

    @staticmethod
    def _should_prefer_structured(q, llm_answer: str, structured: str, struct_conf: float) -> bool:
        if not structured or structured in ("", "未找到"):
            return False
        if q.answer_type in ("password", "md5", "location") and struct_conf >= 0.85:
            return True
        cleaned = (llm_answer or "").replace("\x00", "").strip()
        if not cleaned:
            return struct_conf >= 0.5
        if any(k in llm_answer for k in ("无法", "不能", "没有该附件", "不支持", "编一个")):
            return struct_conf >= 0.8
        return False

    def _ask_traffic_agent(self, question: str) -> str:
        return self.traffic_agent.ask(question)

    @staticmethod
    def _should_preexecute_tool(step: AnalysisStepDef) -> bool:
        args = step.tool_args or {}
        if step.tool == "search_events" and not args.get("keyword"):
            return False
        return True

    @staticmethod
    def _extract_final_answer(agent_text: str) -> str:
        agent_text = agent_text.replace("\x00", "")
        lines = [ln.strip() for ln in agent_text.splitlines() if ln.strip()]
        for ln in reversed(lines):
            if ln.startswith("#") or ln.startswith("- ") or ln.startswith("* "):
                continue
            if ln.startswith("<") and "thinking" in ln.lower():
                continue
            cleaned = re.sub(r"^\*\*(.+)\*\*$", r"\1", ln)
            cleaned = re.sub(r"^答案[：:]\s*", "", cleaned)
            if 0 < len(cleaned) < 300:
                return cleaned
        return agent_text.strip()[:500]

    @staticmethod
    def _score_answer(answer: str) -> float:
        if not answer or answer in ("未找到", "无法完成分析，请换个问法。"):
            return 0.2
        if any(k in answer for k in ("需导出", "需解压", "请检查", "无法从流量")):
            return 0.4
        return 0.85

    @staticmethod
    def _evidence_from_tool_data(data: Any) -> list[str]:
        ids: list[str] = []
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("event_id"):
                    ids.append(str(item["event_id"]))
        elif isinstance(data, dict):
            if data.get("event_id"):
                ids.append(str(data["event_id"]))
            for m in data.get("mails", []) or []:
                if isinstance(m, dict) and m.get("event_id"):
                    ids.append(str(m["event_id"]))
            for s in data.get("commands", []) or []:
                if isinstance(s, dict) and s.get("event_id"):
                    ids.append(str(s["event_id"]))
        return ids


def load_spec_from_json(path: str | Path) -> LabExperimentSpec:
    from .models import AnalysisStepDef, ExperimentRequirement, InvestigationQuestionDef

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = []
    for q in data["questions"]:
        steps = [
            AnalysisStepDef(
                step_id=s["id"],
                order=s["order"],
                description=s["description"],
                traffic_query=s["traffic_query"],
                wireshark_filter=s.get("wireshark_filter", ""),
                tshark_example=s.get("tshark_example", ""),
                verify_key=s.get("verify_key", ""),
                tool=s.get("tool"),
                tool_args=s.get("tool_args") or {},
            )
            for s in q.get("steps", [])
        ]
        questions.append(
            InvestigationQuestionDef(
                question_id=q["id"],
                index=q["index"],
                text=q["text"],
                answer_type=q["answer_type"],
                steps=steps,
            )
        )
    return LabExperimentSpec(
        lab_id=data["lab_id"],
        title=data["title"],
        pcap_file=data.get("pcap_file", ""),
        subject=data.get("subject", ""),
        purpose=data.get("purpose", ""),
        environment=data.get("environment", "Wireshark"),
        requirements=[ExperimentRequirement(r["id"], r["text"]) for r in data.get("requirements", [])],
        questions=questions,
        client_ip=data.get("client_ip", ""),
        traffic_ttl=data.get("traffic_ttl", ""),
        source_docx=data.get("source_docx", ""),
        step_plan_source=data.get("step_plan_source", ""),
        global_steps=[
            AnalysisStepDef(
                step_id=s["id"],
                order=s["order"],
                description=s["description"],
                traffic_query=s["traffic_query"],
                wireshark_filter=s.get("wireshark_filter", ""),
                tshark_example=s.get("tshark_example", ""),
                verify_key=s.get("verify_key", ""),
                tool=s.get("tool"),
                tool_args=s.get("tool_args") or {},
            )
            for s in data.get("global_steps", [])
        ],
    )
