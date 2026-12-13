import logging
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional

from ..models import DiseasePrediction, PatientInfo, PhenotypeProfile
from ..prompts import FIELD_VALIDATION_POLICY, RESULT_OUTPUT_POLICY, TOOL_CALLING_POLICY


logger = logging.getLogger(__name__)


DIAGNOSTIC_TRACE_STAGES: List[Dict[str, Any]] = [
    {
        "id": 1,
        "icon": "📋",
        "title": "第1步 · 收集并理解用户输入",
        "start": "收集症状并整理结构化表型",
        "percent": 18,
        "keywords": ["第1步", "收集症状", "结构化表型", "患者信息", "症状表型"],
    },
    {
        "id": 2,
        "icon": "🚨",
        "title": "第2步 · 红旗征筛查",
        "start": "筛查是否存在需急诊处理的危险信号",
        "percent": 42,
        "keywords": ["第2步", "红旗", "红旗征", "危险信号", "急症", "安全分诊"],
    },
    {
        "id": 3,
        "icon": "🔎",
        "title": "第3步 · 推断可能病症方向",
        "start": "推断候选疾病方向",
        "percent": 64,
        "keywords": ["第3步", "候选疾病", "候选病症", "推断", "候选方向"],
    },
    {
        "id": 4,
        "icon": "🏥",
        "title": "第4步 · 生成就医与风险建议",
        "start": "生成临床解释与就医建议",
        "percent": 88,
        "keywords": ["第4步", "临床解释", "就医", "推荐", "生活建议", "危险信号"],
    },
    {
        "id": 5,
        "icon": "🧾",
        "title": "第5步 · 整理最终报告",
        "start": "整理综合结果并生成报告",
        "percent": 96,
        "keywords": ["第5步", "报告", "综合结果"],
    },
]


class DiagnosticTraceBuilder:
    """Builds user-facing diagnostic trace data from agent progress events."""

    STAGES = DIAGNOSTIC_TRACE_STAGES

    @classmethod
    def stage_meta(cls) -> List[Dict[str, Any]]:
        return [dict(stage) for stage in cls.STAGES]

    @classmethod
    def stage_for(cls, step: str, message: str, current_stage: int = 0) -> int:
        text = f"{step or ''} {message or ''}"
        for stage in cls.STAGES:
            if any(keyword in text for keyword in stage["keywords"]):
                return int(stage["id"])
        return current_stage or 1

    @classmethod
    def start_message(cls, stage_id: int) -> str:
        for stage in cls.STAGES:
            if int(stage["id"]) == stage_id:
                return str(stage["start"])
        return "继续分析当前步骤"

    @classmethod
    def percent_for_events(cls, events: List[Dict[str, str]], done: bool = False) -> int:
        if done:
            return 100
        current = 0
        percent = 8
        for item in events:
            current = cls.stage_for(str(item.get("step", "")), str(item.get("msg", "")), current)
            for stage in cls.STAGES:
                if int(stage["id"]) == current:
                    percent = max(percent, int(stage["percent"]))
                    break
        return percent

    @classmethod
    def groups_for_events(cls, events: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        groups: Dict[int, Dict[str, Any]] = {
            int(stage["id"]): {
                "id": int(stage["id"]),
                "icon": stage["icon"],
                "title": stage["title"],
                "lines": [],
                "time": "",
                "started": False,
            }
            for stage in cls.STAGES
        }
        current = 0
        for item in events:
            step = str(item.get("step", "") or "")
            msg = str(item.get("msg", "") or "").strip()
            current = cls.stage_for(step, msg, current)
            group = groups[current]
            group["started"] = True
            if item.get("time"):
                group["time"] = item["time"]
            if not msg:
                continue
            if step.startswith("第") and msg == cls.start_message(current):
                line = "开始：" + msg + "。"
            else:
                line = msg if msg.endswith(("。", "！", "？")) else msg + "。"
            if line not in group["lines"]:
                group["lines"].append(line)
        return [groups[idx] for idx in sorted(groups) if groups[idx]["started"]]


@dataclass
class DiagnosticToolResult:
    tool_name: str
    display_name: str
    summary: str
    payload: Any
    details: List[str] = field(default_factory=list)
    icon: str = "🔧"
    candidate_status: str = ""


class DiagnosticWorkflowTools:
    """Agent-callable tools for the diagnostic workflow.

    These tools wrap existing specialist agents behind stable, named calls so
    the orchestrator and future function-calling agents can invoke the same
    capabilities and expose meaningful trace output to the UI.
    """

    def __init__(
        self,
        *,
        intake_agent: Any,
        phenotype_agent: Any,
        literature_agent: Any,
        clinical_trials_tool: Any,
        inference_agent: Any,
        care_agent: Any,
        lifestyle_agent: Any,
    ):
        self.intake_agent = intake_agent
        self.phenotype_agent = phenotype_agent
        self.literature_agent = literature_agent
        self.clinical_trials_tool = clinical_trials_tool
        self.inference_agent = inference_agent
        self.care_agent = care_agent
        self.lifestyle_agent = lifestyle_agent

    @staticmethod
    def _model_dump(model: Any) -> Dict[str, Any]:
        if hasattr(model, "model_dump"):
            return model.model_dump()
        if hasattr(model, "dict"):
            return model.dict()
        return dict(model)

    @staticmethod
    def _gender_label(value: Any) -> str:
        gender = str(value or "").strip().lower()
        if gender == "male":
            return "男"
        if gender == "female":
            return "女"
        return str(value or "未说明")

    @staticmethod
    def tool_specs() -> List[Dict[str, Any]]:
        return [
            {
                "name": "collect_patient_context",
                "description": "整理患者基础资料、症状、病史、所在地和检查报告附件。",
                "inputs": ["patient"],
            },
            {
                "name": "structure_phenotype",
                "description": "把自由文本症状结构化为主症状、伴随症状、时间线、严重程度、阴性线索和信息缺口。",
                "inputs": ["patient_state", "checkup_images"],
            },
            {
                "name": "search_evidence",
                "description": "按结构化表型检索本地/文献/临床试验线索，供后续推断参考。",
                "inputs": ["phenotype_profile", "location", "top_k"],
            },
            {
                "name": "infer_disease_candidates",
                "description": "根据本次症状、病程和已提供病史生成候选病症方向并排序。",
                "inputs": ["patient_state", "phenotype_payload"],
            },
            {
                "name": "recommend_care",
                "description": "结合城市、候选病症和科室，推荐本地医院/医生/挂号方向。",
                "inputs": ["location", "predictions"],
            },
            {
                "name": "generate_lifestyle_and_warnings",
                "description": "生成生活建议、危险信号和需要急诊/120的提醒。",
                "inputs": ["predictions"],
            },
        ]

    @staticmethod
    def agent_policies() -> Dict[str, str]:
        return {
            "tool_calling": TOOL_CALLING_POLICY,
            "field_validation": FIELD_VALIDATION_POLICY,
            "result_output": RESULT_OUTPUT_POLICY,
        }

    def collect_patient_context(self, patient: PatientInfo) -> DiagnosticToolResult:
        patient_state = self.intake_agent.process(patient)
        symptom_count = len(patient_state.get("symptoms", []))
        history_count = len(patient_state.get("medical_history", []))
        symptom_preview = "；".join(str(item) for item in patient_state.get("symptoms", [])[:2]) or "未读取到症状"
        details = [
            f"读取到用户症状 {symptom_count} 条：{symptom_preview}。",
            (
                f"纳入病史/用药/过敏线索 {history_count} 条。"
                if history_count
                else "未提供既往病史、用药或过敏信息。"
            ),
            f"确认基础资料：{patient_state.get('age')} 岁，{self._gender_label(patient_state.get('gender'))}，所在地 {patient_state.get('location')}"
            + (
                f"，体重{patient.weight_kg}kg" if patient.weight_kg else ""
            )
            + (
                f"，身高{patient.height_cm}cm" if patient.height_cm else ""
            )
            + "。",
        ]
        return DiagnosticToolResult(
            tool_name="collect_patient_context",
            display_name="患者信息整理工具",
            summary="已收集症状、基础资料和病史线索。",
            details=details,
            payload=patient_state,
            icon="📋",
        )

    def structure_phenotype(
        self,
        patient_state: Dict[str, Any],
        checkup_images: Optional[List[bytes]] = None,
    ) -> DiagnosticToolResult:
        phenotype_profile = self.phenotype_agent.extract(
            patient_state,
            checkup_images=checkup_images,
        )
        primary = "、".join(phenotype_profile.primary_symptoms[:4]) or "未抽取到明确主症状"
        gaps = "；".join(phenotype_profile.information_gaps[:3]) or "暂未发现关键缺口"
        details = [
            f"主症状：{primary}。",
            f"病程线索：{'；'.join(phenotype_profile.timeline[:3]) or '未说明'}。",
            f"严重程度：{'；'.join(phenotype_profile.severity[:3]) or '未说明'}。",
            f"信息缺口：{gaps}。",
        ]
        summary = "已把自然语言症状整理成结构化医学线索。"
        if phenotype_profile.extraction_status == "raw_only":
            issue = "症状提取超时" if phenotype_profile.extraction_reason == "timeout" else "症状结构化未完成"
            summary = f"{issue}，将直接依据本次描述原文分析。"
            details = [summary]
        return DiagnosticToolResult(
            tool_name="structure_phenotype",
            display_name="症状表型结构化工具",
            summary=summary,
            details=details,
            payload=phenotype_profile,
            icon="🧩",
        )

    def search_evidence(
        self,
        phenotype_profile: PhenotypeProfile,
        location: str,
        top_k: int = 3,
    ) -> DiagnosticToolResult:
        started = perf_counter()
        literature_references = self.literature_agent.search(phenotype_profile, top_k)
        literature_finished = perf_counter()
        trial_opportunities = self.clinical_trials_tool.search(phenotype_profile, location, top_k)
        logger.info(
            "diagnostic evidence literature_ms=%.0f trials_ms=%.0f",
            (literature_finished - started) * 1000,
            (perf_counter() - literature_finished) * 1000,
        )
        details = [
            f"中文医学参考 {len(literature_references)} 条。",
            f"临床试验/资源线索 {len(trial_opportunities)} 条。",
            "检索依据来自主症状、时间线、身体部位和相关医学表型。",
        ]
        return DiagnosticToolResult(
            tool_name="search_evidence",
            display_name="证据检索工具",
            summary="已按结构化表型完成证据和资源检索。",
            details=details,
            payload={
                "literature_references": literature_references,
                "trial_opportunities": trial_opportunities,
            },
            icon="📚",
        )

    def infer_disease_candidates(
        self,
        patient_state: Dict[str, Any],
        phenotype_payload: Dict[str, Any],
        on_candidates: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> DiagnosticToolResult:
        ranked, status = self.inference_agent.rank_with_status(
            patient_state, phenotype_payload, on_candidates=on_candidates
        )
        names = "、".join(str(item.get("disease_name", "")) for item in ranked[:4] if item.get("disease_name"))
        details = [
            f"候选方向：{names or '本次未生成'}。",
            "排序依据包括症状匹配、病史风险、阴性线索和需要优先排除的风险。",
        ]
        return DiagnosticToolResult(
            tool_name="infer_disease_candidates",
            display_name="候选病症推断工具",
            summary="已完成候选病症方向评估。",
            details=details,
            payload=ranked,
            icon="🔎",
            candidate_status=status.value,
        )

    def recommend_care(
        self,
        location: str,
        predictions: List[DiseasePrediction],
    ) -> DiagnosticToolResult:
        recommendations = self.care_agent.recommend(location, predictions)
        details = [
            f"按地区 {location} 匹配医院/科室资源。",
            f"生成推荐 {len(recommendations)} 条。",
            "医院/医生信息会在结果页提示用户以官方挂号页面核验排班和院区。",
        ]
        return DiagnosticToolResult(
            tool_name="recommend_care",
            display_name="本地就医推荐工具",
            summary="已结合地区生成就医推荐。",
            details=details,
            payload=recommendations,
            icon="📍",
        )

    def generate_lifestyle_and_warnings(
        self,
        predictions: List[DiseasePrediction],
        patient_state: Optional[Dict[str, object]] = None,
    ) -> DiagnosticToolResult:
        life_advice = self.lifestyle_agent.generate(predictions, patient_state=patient_state)
        details = [
            f"围绕 {min(len(predictions), 3)} 个候选方向生成生活建议。",
            f"危险信号 {len(life_advice.warning_signs)} 条。",
            "危险信号会进入结果页的“急诊/120”提示区。",
        ]
        return DiagnosticToolResult(
            tool_name="generate_lifestyle_and_warnings",
            display_name="危险信号与生活建议工具",
            summary="已生成生活建议和急诊危险信号。",
            details=details,
            payload=life_advice,
            icon="⚠️",
        )

    def call_tool(self, name: str, **kwargs: Any) -> DiagnosticToolResult:
        tool_map = {
            "collect_patient_context": self.collect_patient_context,
            "structure_phenotype": self.structure_phenotype,
            "search_evidence": self.search_evidence,
            "infer_disease_candidates": self.infer_disease_candidates,
            "recommend_care": self.recommend_care,
            "generate_lifestyle_and_warnings": self.generate_lifestyle_and_warnings,
        }
        if name not in tool_map:
            raise ValueError(f"Unknown diagnostic tool: {name}")
        started = perf_counter()
        try:
            return tool_map[name](**kwargs)
        finally:
            logger.info("diagnostic tool=%s elapsed_ms=%.0f", name, (perf_counter() - started) * 1000)
