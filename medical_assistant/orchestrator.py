import logging
from hashlib import sha256
from collections import deque
from contextvars import copy_context
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Callable, Deque, Dict, List, Optional
from uuid import uuid4

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
    force=True,
)
#负责编排多agent
from .agents import (
    CareRecommendationAgent,
    ClinicalReasoningAgent,
    DiseaseInferenceAgent,
    LifestyleAdviceAgent,
    PhenotypeExtractionAgent,
    PromptEngineer,
    SafetyGuard,
    TriageIntakeAgent,
    probability_to_confidence,
)
from .agents.chinese_references import ChineseMedicalReferenceAgent
from .clinical_references import clinical_references
from .llm_client import TongyiLLMClient
from .models import (
    DiseasePrediction,
    EvidenceRecord,
    EngineeringMeta,
    LifeAdvice,
    LiteratureReference,
    PatientInfo,
    PhenotypeProfile,
    PredictionOutput,
    TrialOpportunity,
)
from .safety import (
    TRIAGE_EMERGENCY,
    TRIAGE_INSUFFICIENT,
    TriageAssessment,
    assess_text,
    health_context_summary,
    sanitize_health_context,
)
from .runtime_trace import announce_completion, announce_step, log_agent_action, log_detail
from .output_safety import reported_context
from .tools import (
    BaiduWebSearchTool,
    ClinicalTrialsSearchTool,
    DiagnosticToolResult,
    DiagnosticTraceBuilder,
    DiagnosticWorkflowTools,
    SymptomCauseLookupTool,
)
from .tools.symptom_cause import CandidateStatus


logger = logging.getLogger(__name__)

NO_CANDIDATE_GUIDANCE = {
    CandidateStatus.MODEL_UNAVAILABLE: "已整理本次症状。疾病推断服务暂不可用，可以稍后用同一份描述重试。",
    CandidateStatus.NO_RESPONSE: "已整理本次症状。疾病推断服务未返回结果，可以稍后用同一份描述重试。",
    CandidateStatus.INVALID_RESPONSE: "已整理本次症状。系统未能读取推断结果，可以稍后用同一份描述重试。",
    CandidateStatus.NO_CANDIDATES: "已根据本次症状完成分析，暂未找到有足够线索支持的疾病方向。已整理的症状可供就诊参考。",
    CandidateStatus.NO_SUPPORTED_CANDIDATES: "已根据本次症状完成分析，生成的方向缺少与已报告症状相符的支持线索。已整理的症状可供就诊参考。",
}


class MedicalAssistantOrchestrator:
    def __init__(self, memory_size: int = 20):
        self.intake_agent = TriageIntakeAgent()#
        self.llm_client = TongyiLLMClient()
        self.web_search_tool = BaiduWebSearchTool()
        self.phenotype_agent = PhenotypeExtractionAgent(llm_client=self.llm_client)
        self.literature_agent = ChineseMedicalReferenceAgent(self.web_search_tool)
        self.clinical_trials_tool = ClinicalTrialsSearchTool()
        self.symptom_cause_tool = SymptomCauseLookupTool(
            llm_client=self.llm_client,
            web_search_tool=self.web_search_tool,
        )
        self.inference_agent = DiseaseInferenceAgent(
            {},
            symptom_cause_tool=self.symptom_cause_tool,
            web_search_tool=self.web_search_tool,
        )
        self.prompt_engineer = PromptEngineer()
        self.reasoning_agent = ClinicalReasoningAgent(
            self.prompt_engineer,
            self.llm_client,
        )
        self.care_agent = CareRecommendationAgent(
            web_search_tool=self.web_search_tool,
            llm_client=self.llm_client,
        )
        self.lifestyle_agent = LifestyleAdviceAgent(
            {},
            web_search_tool=self.web_search_tool,
            llm_client=self.llm_client,
        )
        self.diagnostic_tools = DiagnosticWorkflowTools(
            intake_agent=self.intake_agent,
            phenotype_agent=self.phenotype_agent,
            literature_agent=self.literature_agent,
            clinical_trials_tool=self.clinical_trials_tool,
            inference_agent=self.inference_agent,
            care_agent=self.care_agent,
            lifestyle_agent=self.lifestyle_agent,
        )
        self.safety_guard = SafetyGuard()
        self._memory_lock = Lock()
        self._memory: Deque[Dict[str, Any]] = deque(maxlen=memory_size)
        self._run_count = 0

    @staticmethod
    def _gender_to_cn(gender: str) -> str:
        if gender == "male":
            return "男"
        if gender == "female":
            return "女"
        return "未说明"

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _emit_tool_progress(
        progress_callback: Callable[[str, str, str], None],
        result: DiagnosticToolResult,
    ) -> None:
        for detail in result.details[:4]:
            progress_callback(result.icon, "过程", detail)

    @staticmethod
    def _snapshot_patient_state(patient_state: Dict[str, object]) -> Dict[str, object]:
        health_context = patient_state.get("health_context")
        health_quality = {}
        if isinstance(health_context, dict):
            quality = health_context.get("quality")
            if isinstance(quality, dict):
                health_quality = dict(quality)
        return {
            "gender": patient_state.get("gender"),
            "age": patient_state.get("age"),
            "symptoms": list(patient_state.get("symptoms", [])),
            "raw_symptoms": list(patient_state.get("raw_symptoms", [])),
            "medical_history": list(patient_state.get("medical_history", [])),
            "location": patient_state.get("location"),
            "health_data_quality": health_quality,
        }

    @staticmethod
    def _model_dump(model: PhenotypeProfile) -> Dict[str, object]:
        if hasattr(model, "model_dump"):
            return model.model_dump()
        return model.dict()

    def _remember(self, entry: Dict[str, Any]) -> int:
        with self._memory_lock:
            self._run_count += 1
            entry["turn"] = self._run_count
            self._memory.appendleft(entry)
            return self._run_count

    def get_memory_state(self, limit: int = 20) -> Dict[str, Any]:
        safe_limit = max(1, min(limit, self._memory.maxlen or limit))
        with self._memory_lock:
            recent_runs = list(self._memory)[:safe_limit]
            return {
                "total_runs": self._run_count,
                "memory_size": len(self._memory),
                "max_memory_size": self._memory.maxlen,
                "recent_runs": recent_runs,
            }

    def _patient_summary(
        self,
        patient_state: Dict[str, object],
        phenotype_profile: PhenotypeProfile,
    ) -> str:
        timeline_text = "；".join(phenotype_profile.timeline[:2]) if phenotype_profile.timeline else "病程未说明"
        phenotype_text = "、".join((phenotype_profile.primary_symptoms or phenotype_profile.associated_symptoms)[:3])
        if phenotype_profile.extraction_status == "raw_only":
            phenotype_text = "结构化未完成，已直接使用本次描述原文"
        negatives = "、".join(phenotype_profile.negative_findings[:3])
        negative_summary = f"已报告{negatives}；" if negatives else ""
        summary = (
            f"患者信息：{patient_state['age']} 岁，{self._gender_to_cn(str(patient_state['gender']))}；"
            f"主要表型：{phenotype_text or '症状待补充'}；"
            f"病程线索：{timeline_text}；"
            f"{negative_summary}"
            f"既往病史：{('、'.join(patient_state['medical_history']) if patient_state['medical_history'] else '未提供')}；"
            f"所在地：{patient_state['location']}。"
        )
        return summary

    # ── 急症危险信号列表（触发安全分诊）──
    RED_FLAG_TOKENS = (
        "胸痛", "呼吸困难", "气短", "口唇发紫", "意识", "昏迷", "抽搐",
        "剧烈头痛", "雷击样", "突发最严重", "高热不退", "持续高热",
        "咳血", "吐血", "黑便", "便血", "颈部僵硬", "喷射性呕吐",
        "肢体瘫痪", "偏瘫", "失语", "视物成双", "突然失明",
        "严重外伤", "大出血", "烧伤", "中毒", "过敏休克",
    )

    def _check_red_flags(self, symptoms: List[str]) -> List[str]:
        # Kept as a compatibility helper for callers that used the old method;
        # the implementation now understands Chinese negation (e.g. “无胸痛”).
        return list(assess_text(symptoms).matched_flags)

    @staticmethod
    def _safe_triage_output(
        patient: PatientInfo,
        assessment: TriageAssessment,
        health_context: Dict[str, object],
        request_id: str,
    ) -> PredictionOutput:
        """Build a no-diagnosis response for emergency/insufficient input."""

        flags = list(assessment.matched_flags)
        if assessment.is_emergency:
            summary = "；".join(flags[:5]) or "规则化危险信号"
            patient_summary = f"安全分诊识别到以下可能的危险信号：{summary}。"
            workflow = ["确定性安全分诊", "停止疾病推断、文献检索和普通生活建议"]
        else:
            patient_summary = "当前症状信息不足，系统未生成疾病方向。"
            workflow = ["确定性安全分诊", "要求补充关键症状信息"]
        quality = health_context.get("quality", {}) if isinstance(health_context, dict) else {}
        limitations = list(health_context.get("limitations", [])) if isinstance(health_context, dict) else []
        limitations.append("本次安全分支未使用运动数据推断疾病，也未用其排除急症。")
        return PredictionOutput(
            patient_summary=patient_summary,
            predicted_diseases=[],
            doctor_recommendations=[],
            lifestyle_advice=LifeAdvice(
                daily_habits=[],
                disease_specific_advice=[],
                warning_signs=[assessment.action],
            ),
            engineering_meta=EngineeringMeta(
                workflow=workflow,
                prompt_template="deterministic-safety-gate-v1",
                rag_hits=0,
                request_id=request_id,
                llm_enabled=False,
                web_search_enabled=False,
                data_sources=[str(health_context.get("source") or "")]
                if isinstance(health_context, dict) and health_context.get("source")
                else [],
            ),
            disclaimer="",
            triage_level=assessment.level,
            safety_flags=flags,
            health_data_quality=dict(quality) if isinstance(quality, dict) else {},
            data_limitations=list(dict.fromkeys(limitations)),
        )

    def run(
        self,
        patient: PatientInfo,
        progress_callback: Optional[Callable[[str, str, str], None]] = None,
        stream_callback: Optional[Callable[[str, str, str], None]] = None,
    ) -> PredictionOutput:
        request_id = uuid4().hex[:12]
        started_at = self._now_iso()
        patient_state: Dict[str, object] = {}
        phenotype_profile = PhenotypeProfile()
        literature_references: List[LiteratureReference] = []
        trial_opportunities: List[TrialOpportunity] = []
        ranked: List[Dict[str, object]] = []
        predictions: List[DiseasePrediction] = []
        rag_hits = 0
        _progress = progress_callback or (lambda icon, step, msg: None)

        logger.info("request_id=%s medical workflow started", request_id)

        # ── 确定性安全分诊：先于任何 LLM、网页搜索和疾病排序 ──
        health_context = sanitize_health_context(patient.health_context)
        triage = assess_text(
            list(patient.symptoms) + list(patient.medical_history),
            age=patient.age,
            gender=patient.gender,
        )
        if triage.level in {TRIAGE_EMERGENCY, TRIAGE_INSUFFICIENT}:
            _progress("🚨" if triage.is_emergency else "📝", "安全分诊", triage.action)
            log_agent_action(
                "SafetyTriage",
                triage.level,
                "、".join(triage.matched_flags) or triage.explanation,
            )
            self._remember(
                {
                    "request_id": request_id,
                    "status": "safe_stop",
                    "started_at": started_at,
                    "finished_at": self._now_iso(),
                    "patient_state": {
                        "age": patient.age,
                        "gender": patient.gender,
                        "health_data_quality": health_context.get("quality", {}),
                    },
                    "triage_level": triage.level,
                    "safety_flags": list(triage.matched_flags),
                    "llm_enabled": False,
                    "web_search_enabled": False,
                }
            )
            return self.safety_guard.attach_disclaimer(
                self._safe_triage_output(patient, triage, health_context, request_id)
            )
        log_agent_action("Orchestrator", "start_journey", f"request_id={request_id}")
        log_detail(
            f"网页搜索: {'已启用（用于医生/社区等下游资源）' if self.web_search_tool.enabled else '未启用'}"
        )

        try:
            announce_step(1, "收集症状并整理结构化表型...", "📋")
            _progress("📋", "第1步", DiagnosticTraceBuilder.start_message(1))
            context_result = self.diagnostic_tools.call_tool(
                "collect_patient_context",
                patient=patient,
            )
            self._emit_tool_progress(_progress, context_result)
            patient_state = context_result.payload
            # Keep wearable data as a separate, sanitised background object;
            # do not mix numeric activity totals into symptoms or medical history.
            patient_state["health_context"] = health_context
            if health_context.get("metrics"):
                log_detail(health_context_summary(health_context))
                _progress(
                    "⌚",
                    "运动背景",
                    f"已接入 {len(health_context.get('metrics', {}))} 项已授权活动指标；仅作为趋势背景",
                )

            _progress("🧩", "第1步", "正在从本次描述中提取症状并核对原文")
            phenotype_result = self.diagnostic_tools.call_tool(
                "structure_phenotype",
                patient_state=patient_state,
                checkup_images=list(patient.checkup_images) if patient.checkup_images else None,
            )
            self._emit_tool_progress(_progress, phenotype_result)
            phenotype_profile = phenotype_result.payload
            phenotype_payload = self._model_dump(phenotype_profile)
            patient_state["phenotype_profile"] = phenotype_payload

            logger.info(
                "request_id=%s intake completed gender=%s age=%s symptom_count=%s history_count=%s phenotype_primary=%s",
                request_id,
                patient_state["gender"],
                patient_state["age"],
                len(patient_state["symptoms"]),
                len(patient_state["medical_history"]),
                phenotype_profile.primary_symptoms,
            )
            log_agent_action(
                "PhenotypeExtractionAgent",
                "extract",
                f"主症状 {len(phenotype_profile.primary_symptoms)} 项 | 时间线 {len(phenotype_profile.timeline)} 项",
            )
            if phenotype_profile.primary_symptoms:
                log_detail(f"结构化主症状: {'、'.join(phenotype_profile.primary_symptoms)}")
            if phenotype_profile.timeline:
                log_detail(f"病程线索: {'；'.join(phenotype_profile.timeline[:3])}")
            if phenotype_profile.information_gaps:
                log_detail(f"信息缺口: {'；'.join(phenotype_profile.information_gaps[:2])}")

            _progress("📋", "第2步", "已完成本次输入的安全分诊")

            # A slot first receives a matched title, then its complete, checked
            # explanation. An empty title and text retract an obsolete slot.
            previewed: List[tuple[str, str]] = []

            def update_preview(rows: List[tuple[str, str]]) -> None:
                if stream_callback is None:
                    return
                for index in range(max(len(previewed), len(rows))):
                    old = previewed[index] if index < len(previewed) else None
                    new = rows[index] if index < len(rows) else None
                    if old == new:
                        continue
                    key = f"candidate-{index}"
                    if old and (not new or old[0] != new[0] or old[1]):
                        stream_callback(key, "", "")
                    if new:
                        stream_callback(key, *new)
                previewed[:] = rows

            def preview_candidates(items: List[Dict[str, object]]) -> None:
                update_preview([
                    (str(item["disease_name"]), self.reasoning_agent.reviewed_candidate_rationale(
                        patient_state, str(item["disease_name"]), item["matched_symptoms"],
                        str(item.get("tool_rationale") or ""),
                    ))
                    for item in items
                ])

            inference_options = {"on_candidates": preview_candidates} if stream_callback else {}
            raw_only = phenotype_profile.extraction_status == "raw_only"
            with ThreadPoolExecutor(max_workers=1) as executor:
                evidence_future: Optional[Future[DiagnosticToolResult]] = None
                if not raw_only:
                    announce_step(2, "检索中文医学参考与临床试验机会...", "📚")
                    evidence_future = executor.submit(
                        copy_context().run,
                        self.diagnostic_tools.call_tool,
                        "search_evidence",
                        phenotype_profile=phenotype_profile,
                        location=str(patient_state["location"]),
                        top_k=3,
                    )

                announce_step(3, "推断候选疾病方向...", "🔎")
                message = "依据本次描述原文推断候选疾病方向" if raw_only else DiagnosticTraceBuilder.start_message(3)
                _progress("🔎", "第3步", message)
                log_agent_action("DiseaseInferenceAgent", "rank", "按本次症状核对并排序候选方向")
                ranked_result = self.diagnostic_tools.call_tool(
                    "infer_disease_candidates",
                    patient_state=patient_state,
                    phenotype_payload=phenotype_payload,
                    **inference_options,
                )
                self._emit_tool_progress(_progress, ranked_result)
                ranked = ranked_result.payload

                if evidence_future is not None:
                    evidence_result = evidence_future.result()
                    self._emit_tool_progress(_progress, evidence_result)
                    literature_references = evidence_result.payload["literature_references"]
                    trial_opportunities = evidence_result.payload["trial_opportunities"]

            rag_hits = len(literature_references)
            logger.info(
                "request_id=%s extraction=%s literature=%s trials=%s candidates=%s",
                request_id, phenotype_profile.extraction_status, rag_hits, len(trial_opportunities), len(ranked),
            )
            if literature_references:
                log_detail(f"表型文献: {'、'.join(item.title for item in literature_references[:2])}")
            if trial_opportunities:
                log_detail(f"试验机会: {'、'.join(item.title for item in trial_opportunities[:2])}")
            if ranked:
                log_detail(f"候选疾病: {'、'.join(str(item['disease_name']) for item in ranked)}")
                _progress("🧬", "候选疾病", f"本次症状相关方向：{'、'.join(str(item['disease_name']) for item in ranked[:3])}")
            else:
                candidate_status = ranked_result.candidate_status or CandidateStatus.NO_CANDIDATES.value
                logger.info("request_id=%s disease ranking stopped candidate_status=%s", request_id, candidate_status)
                assessment = TriageAssessment(
                    level=TRIAGE_INSUFFICIENT,
                    action=NO_CANDIDATE_GUIDANCE[candidate_status],
                    explanation="无可靠候选时停止推断，不生成占位疾病或匹配分数。",
                )
                _progress("📝", "未生成疾病方向", assessment.action)
                self._remember({
                    "request_id": request_id, "status": "insufficient_evidence",
                    "started_at": started_at, "finished_at": self._now_iso(),
                    "prediction_count": 0,
                    "candidate_status": candidate_status,
                })
                stopped = self._safe_triage_output(patient, assessment, health_context, request_id)
                stopped.patient_summary = self._patient_summary(patient_state, phenotype_profile)
                stopped.phenotype_profile = phenotype_profile
                stopped.engineering_meta.llm_enabled = self.llm_client.enabled
                stopped.engineering_meta.web_search_enabled = self.web_search_tool.enabled
                stopped.engineering_meta.candidate_status = candidate_status
                stopped.engineering_meta.workflow = [
                    "直接使用本次描述原文" if raw_only else "表型整理与证据检索",
                    "无可靠候选，停止推断",
                ]
                return self.safety_guard.attach_disclaimer(stopped)
            announce_step(4, "生成临床解释与就医建议...", "🏥")
            _progress("🏥", "第4步", DiagnosticTraceBuilder.start_message(4))
            # Reuse checked drafts. Only missing or rejected explanations need a model call.
            def _build_prediction(item: Dict[str, object]) -> DiseasePrediction:
                disease_name = str(item["disease_name"])
                # Model text and search snippets are not patient evidence.
                rationale = self.reasoning_agent.generate(
                    patient_state={**patient_state, "personal_context": ""},
                    disease_name=disease_name,
                    matched_symptoms=item["matched_symptoms"],
                    matched_history=item["matched_history"],
                    evidence=item["matched_symptoms"],
                    phenotype_summary=phenotype_profile.structured_summary,
                    candidate_rationale=str(item.get("tool_rationale") or ""),
                )
                records = [
                    EvidenceRecord(
                        id=sha256(f"user_reported:current_input:{text}".encode("utf-8")).hexdigest()[:16],
                        kind="user_reported", text=str(text), source="current_input",
                    )
                    for text in patient_state.get("raw_symptoms", []) if text
                ]
                return DiseasePrediction(
                    disease_name=disease_name,
                    probability=item["probability"],
                    confidence=probability_to_confidence(item["probability"]),
                    rationale=rationale,
                    matched_symptoms=item["matched_symptoms"],
                    matched_history=item["matched_history"],
                    supporting_evidence=[],
                    evidence_records=records,
                    references=clinical_references(patient_state, disease_name) if rationale else [],
                    department=str(item.get("department", "")),
                    diagnostic_tests=[
                        str(t).strip()
                        for t in item.get("diagnostic_tests", [])
                        if str(t).strip()
                    ],
                    source=str(item.get("source", "symptom_cause_tool")),
                )

            with ThreadPoolExecutor(max_workers=min(len(ranked), 3)) as executor:
                reasoning_futures = {
                    executor.submit(copy_context().run, _build_prediction, item): idx
                    for idx, item in enumerate(ranked)
                }
                predictions_by_idx: Dict[int, DiseasePrediction] = {}
                for future in as_completed(reasoning_futures):
                    idx = reasoning_futures[future]
                    try:
                        predictions_by_idx[idx] = future.result()
                    except Exception as exc:
                        logger.warning(
                            "Reasoning agent failed for candidate index=%s: %s", idx, exc
                        )
                        # Build a fallback prediction without LLM rationale
                        item = ranked[idx]
                        predictions_by_idx[idx] = DiseasePrediction(
                            disease_name=str(item["disease_name"]),
                            probability=item["probability"],
                            confidence=probability_to_confidence(item["probability"]),
                            rationale="",
                            matched_symptoms=item["matched_symptoms"],
                            matched_history=item.get("matched_history", []),
                            supporting_evidence=[],
                            evidence_sources=[],
                            references=[],
                            department=str(item.get("department", "")),
                            diagnostic_tests=[
                                str(t).strip()
                                for t in item.get("diagnostic_tests", [])
                                if str(t).strip()
                            ],
                            source=str(item.get("source", "symptom_cause_tool")),
                        )

            predictions = [
                predictions_by_idx[idx]
                for idx in sorted(predictions_by_idx)
            ]
            update_preview([(item.disease_name, item.rationale) for item in predictions])

            # ── Phase B: parallelise care recommend + lifestyle advice ──
            log_agent_action("CareRecommendationAgent", "recommend", f"城市: {patient_state['location']}")
            _progress("📍", "就医推荐", f"正在匹配 {patient_state['location']} 本地专家与医院资源")
            log_agent_action(
                "LifestyleAdviceAgent",
                "generate",
                f"围绕 {min(len(predictions), 2)} 个候选疾病生成建议",
            )
            _progress("💊", "生活建议", "生成生活方式指导与危险信号提醒")

            with ThreadPoolExecutor(max_workers=2) as executor:
                care_future = executor.submit(
                    copy_context().run,
                    self.diagnostic_tools.call_tool,
                    "recommend_care",
                    location=str(patient_state["location"]),
                    predictions=predictions,
                )
                life_future = executor.submit(
                    copy_context().run,
                    self.diagnostic_tools.call_tool,
                    "generate_lifestyle_and_warnings",
                    predictions=predictions,
                    patient_state=patient_state,
                )

                for future in as_completed((care_future, life_future)):
                    self._emit_tool_progress(_progress, future.result())

            recommendations = care_future.result().payload
            log_detail(f"推荐医院: {len(recommendations)} 家")
            life_advice = life_future.result().payload

            announce_step(5, "整理综合结果...", "🧾")
            _progress("🧾", "第5步", DiagnosticTraceBuilder.start_message(5))
            patient_summary = self._patient_summary(patient_state, phenotype_profile)

            memory_turn = self._remember(
                {
                    "request_id": request_id,
                    "status": "success",
                    "started_at": started_at,
                    "finished_at": self._now_iso(),
                    "patient_state": self._snapshot_patient_state(patient_state),
                    "phenotype_primary": list(phenotype_profile.primary_symptoms),
                    "ranked_diseases": [item["disease_name"] for item in ranked],
                    "prediction_count": len(predictions),
                    "recommendation_count": len(recommendations),
                    "literature_count": len(literature_references),
                    "trial_count": len(trial_opportunities),
                    "rag_hits": rag_hits,
                    "llm_enabled": self.llm_client.enabled,
                    "web_search_enabled": self.web_search_tool.enabled,
                    "prompt_template": self.prompt_engineer.template_name,
                }
            )

            result = PredictionOutput(
                patient_summary=patient_summary,
                phenotype_profile=phenotype_profile,
                literature_references=literature_references,
                trial_opportunities=trial_opportunities,
                predicted_diseases=predictions,
                doctor_recommendations=recommendations,
                lifestyle_advice=life_advice,
                engineering_meta=EngineeringMeta(
                    workflow=[
                        "接诊预处理 Agent",
                        *(["结构化未完成，直接使用本次描述原文"] if raw_only else [
                            "表型结构化提取 Agent",
                            "中文医学参考检索 Agent",
                            "临床试验检索 Tool（ClinicalTrials.gov）",
                        ]),
                        "症状原因查询 Tool",
                        "疾病推理 Agent",
                        "临床解释 Agent",
                        "就医推荐 Agent（下游网页搜索）",
                        "生活建议 Agent",
                    ],
                    prompt_template=self.prompt_engineer.template_name,
                    rag_hits=rag_hits,
                    request_id=request_id,
                    memory_turn=memory_turn,
                    llm_enabled=self.llm_client.enabled,
                    web_search_enabled=self.web_search_tool.enabled,
                    candidate_status=ranked_result.candidate_status,
                    data_sources=(
                        [str(health_context.get("source") or "")]
                        if health_context.get("metrics") and health_context.get("source")
                        else []
                    ),
                ),
                disclaimer="",
                triage_level=triage.level,
                safety_flags=list(triage.matched_flags),
                health_data_quality=dict(health_context.get("quality", {})),
                data_limitations=list(health_context.get("limitations", [])),
            )

            logger.info(
                "request_id=%s medical workflow completed memory_turn=%s predictions=%s recommendations=%s literature=%s trials=%s",
                request_id,
                memory_turn,
                len(predictions),
                len(recommendations),
                len(literature_references),
                len(trial_opportunities),
            )
            log_agent_action("SafetyGuard", "review_output", "复核生成内容并附加安全提示")
            log_agent_action(
                "Orchestrator",
                "complete",
                f"request_id={request_id} | 候选 {len(predictions)} 项 | 文献 {len(literature_references)} 条 | 试验 {len(trial_opportunities)} 项",
            )
            announce_completion(f"综合诊断流程完成（Request ID: {request_id}）")
            return self.safety_guard.attach_disclaimer(result, patient_context=reported_context(patient_state))
        except Exception as exc:
            self._remember(
                {
                    "request_id": request_id,
                    "status": "failed",
                    "started_at": started_at,
                    "finished_at": self._now_iso(),
                    "patient_state": self._snapshot_patient_state(patient_state) if patient_state else {},
                    "phenotype_primary": list(phenotype_profile.primary_symptoms),
                    "ranked_diseases": [item["disease_name"] for item in ranked],
                    "prediction_count": len(predictions),
                    "literature_count": len(literature_references),
                    "trial_count": len(trial_opportunities),
                    "rag_hits": rag_hits,
                    "llm_enabled": self.llm_client.enabled,
                    "web_search_enabled": self.web_search_tool.enabled,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            log_agent_action("Orchestrator", "failed", f"request_id={request_id} | {type(exc).__name__}")
            log_detail(str(exc), prefix="错误")
            logger.exception("request_id=%s medical workflow failed", request_id)
            raise
