"""实验指导书 / 实验报告数据模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExperimentRequirement:
    req_id: str
    text: str


@dataclass
class AnalysisStepDef:
    step_id: str
    order: int
    description: str
    traffic_query: str
    wireshark_filter: str = ""
    tshark_example: str = ""
    verify_key: str = ""
    tool: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)


@dataclass
class InvestigationQuestionDef:
    question_id: str
    index: int
    text: str
    answer_type: str
    steps: list[AnalysisStepDef] = field(default_factory=list)
    extract_hint: str = ""


@dataclass
class LabExperimentSpec:
    lab_id: str
    title: str
    pcap_file: str
    subject: str
    purpose: str
    environment: str
    requirements: list[ExperimentRequirement]
    questions: list[InvestigationQuestionDef]
    analysis_topics: list[str] = field(default_factory=list)
    client_ip: str = ""
    traffic_ttl: str = ""
    source_docx: str = ""
    guide_full_text: str = ""
    global_steps: list[AnalysisStepDef] = field(default_factory=list)
    step_plan_source: str = ""  # "llm"


@dataclass
class StepRunResult:
    step_id: str
    order: int
    description: str
    traffic_query: str
    agent_response: str
    tool_used: str
    tool_data: Any
    verification_passed: bool
    verification_detail: str
    evidence_event_ids: list[str] = field(default_factory=list)


@dataclass
class QuestionRunResult:
    question_id: str
    index: int
    text: str
    answer_type: str
    generated_answer: str
    confidence: float
    steps: list[StepRunResult]
    evidence_event_ids: list[str] = field(default_factory=list)


@dataclass
class LabReportSpec:
    lab_id: str
    title: str
    pcap_file: str
    traffic_graph: str
    traffic_json: str
    agent_mode: str
    questions: list[QuestionRunResult]
    global_steps: list[StepRunResult] = field(default_factory=list)
