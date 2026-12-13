"""Diagnostic flow — wraps MedicalAssistantOrchestrator for conversational use.

Symptom descriptions go directly to the full 5-step multi-agent diagnostic pipeline.
Post-diagnosis results are cached in conversation memory for follow-up reference.
"""

import logging
from typing import Any, Dict, List, Optional

from ..agents.intake import TriageIntakeAgent
from ..agents.phenotype import PhenotypeExtractionAgent
from ..llm_client import TongyiLLMClient
from ..models import PatientInfo
from ..orchestrator import MedicalAssistantOrchestrator
from ..qa_models import IntentType, QAResponse
from ..text_utils import normalize_text
from ..unified import UnifiedDiagnosticEngine
from .chat_memory import ConversationMemory

logger = logging.getLogger(__name__)


class DiagnosticFlow:
    """Conversational diagnostic flow built on top of MedicalAssistantOrchestrator.

    Usage:
        flow = DiagnosticFlow()
        response = flow.process("我头痛乏力三天了", location="石家庄", memory=memory)
        # Always runs the full 5-step multi-agent pipeline and caches result in memory.
    """

    def __init__(
        self,
        orchestrator: Optional[MedicalAssistantOrchestrator] = None,
        llm_client: Optional[TongyiLLMClient] = None,
    ):
        self.orchestrator = orchestrator or MedicalAssistantOrchestrator(memory_size=20)
        self.unified_engine = UnifiedDiagnosticEngine(self.orchestrator)
        self.llm_client = llm_client or self.orchestrator.llm_client
        self.intake_agent = TriageIntakeAgent()
        self.phenotype_agent = PhenotypeExtractionAgent(llm_client=self.llm_client)

    @staticmethod
    def _extract_symptoms_from_text(text: str) -> List[str]:
        """Extract symptom-like phrases from free text using keyword detection.

        This is a lightweight pre-check before running the full phenotype extraction.
        """
        from ..agents.phenotype import PhenotypeExtractionAgent as PEA

        symptoms = PEA._detect_symptoms([text])
        return symptoms if symptoms else [text[:50]]

    @staticmethod
    def _extract_age_from_text(text: str) -> Optional[int]:
        """Try to extract age from text."""
        import re
        # Pattern: "X岁" or "X 岁"
        match = re.search(r"(\d{1,3})\s*岁", text)
        if match:
            age = int(match.group(1))
            if 0 <= age <= 120:
                return age
        return None

    @staticmethod
    def _extract_gender_from_text(text: str) -> Optional[str]:
        """Try to extract gender from text."""
        normalized = normalize_text(text)
        if any(w in normalized for w in ["男", "男性", "male", "我是男"]):
            return "male"
        if any(w in normalized for w in ["女", "女性", "female", "我是女"]):
            return "female"
        return None

    def _build_patient_info(
        self,
        text: str,
        location: str = "未提供地区",
        memory: Optional[ConversationMemory] = None,
        images: Optional[List[bytes]] = None,
        health_context: Optional[Dict[str, Any]] = None,
    ) -> PatientInfo:
        """Build a PatientInfo model from text + memory context."""
        # Collect symptoms from text and recent memory
        all_symptoms: List[str] = [text]
        if memory:
            all_symptoms.extend(memory.get_recent_symptoms())

        # Extract demographics
        age = self._extract_age_from_text(text)
        if age is None and memory:
            age = memory.patient_info.get("age", 30)
        if age is None:
            age = 30

        gender = self._extract_gender_from_text(text)
        if gender is None and memory:
            gender = memory.patient_info.get("gender", "unknown")
        if gender is None:
            gender = "unknown"

        # Collect medical history from memory
        medical_history: List[str] = []
        if memory:
            medical_history = memory.patient_info.get("medical_history", [])
            local_context = str(memory.patient_info.get("local_knowledge_context", "") or "").strip()
            if local_context:
                medical_history = list(medical_history) + [f"本地知识库上下文：{local_context[:800]}"]

        return PatientInfo(
            gender=gender,
            age=age,
            medical_history=medical_history,
            symptoms=all_symptoms,
            location=location,
            checkup_images=images or [],
            health_context=health_context or {},
        )

    def process(
        self,
        user_input: str,
        location: str = "未提供地区",
        memory: Optional[ConversationMemory] = None,
        images: Optional[List[bytes]] = None,
        health_context: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[Any] = None,
    ) -> QAResponse:
        """Process a symptom description through the full diagnostic flow.

        始终走完整的 5 步多 Agent 诊断流程，不再做信息评分前置拦截。

        Args:
            user_input: The user's symptom description text.
            location: User's location for doctor/hospital recommendations.
            memory: Conversation memory for context.
            images: Optional uploaded image bytes for multimodal analysis.

        Returns:
            QAResponse with diagnostic results.
        """
        # Build PatientInfo and run the full diagnostic pipeline
        try:
            if progress_callback:
                progress_callback("🧭", "对话诊断", "收到症状描述，准备构建患者信息")
            patient = self._build_patient_info(
                user_input,
                location,
                memory,
                images=images,
                health_context=health_context,
            )
            if progress_callback:
                progress_callback("📋", "患者信息", "已合并当前问题、对话记忆和本地知识库上下文")

            # Update memory with extracted info
            if memory:
                memory.update_patient_info(
                    age=patient.age,
                    gender=patient.gender,
                    location=patient.location,
                )

            # Run the unified diagnostic pipeline shared by inquiry and chat.
            public_result = self.unified_engine.run_patient(patient, progress_callback=progress_callback)
            diseases = public_result["potential_diagnoses"]
            uncertain_names = {"症状待进一步评估", "待进一步评估", "暂无明确病症方向"}
            confident_diseases = [
                disease
                for disease in diseases
                if str(disease.get("name") or disease.get("disease_name") or "").strip() not in uncertain_names
            ]
            uncertain_result = bool(diseases) and not confident_diseases

            # Cache the result in memory for follow-up
            if memory:
                memory.diagnosis_cache = {
                    "summary": public_result["patient_summary"],
                    "diseases": confident_diseases[:3],
                    "doctors": [] if uncertain_result else public_result["doctor_recommendations"],
                    "lifestyle": public_result["lifestyle_advice"],
                    "next_steps": public_result["next_steps"],
                    "questions_for_doctor": public_result["questions_for_doctor"],
                }

            # Build response
            top_disease = confident_diseases[0] if confident_diseases else None

            triage_level = str(public_result.get("triage_level") or "routine")
            if triage_level == "emergency":
                warnings = public_result.get("lifestyle_advice", {}).get("warning_signs", [])
                content = (
                    "## 🚨 安全分诊\n\n"
                    "系统检测到可能的急症危险信号，已停止疾病推断。\n\n"
                    + "\n".join(f"- {item}" for item in warnings[:2])
                    + "\n\n请立即拨打 120 或前往最近的急诊，不要等待 AI 继续分析。"
                )
            elif triage_level == "insufficient":
                guidance = public_result.get("lifestyle_advice", {}).get("warning_signs") or []
                gaps = public_result.get("phenotype_profile", {}).get("information_gaps") or []
                candidate_status = (public_result.get("engineering_meta") or {}).get("candidate_status")
                lines = ["## 📝 本次未生成疾病方向", public_result["patient_summary"]]
                lines.extend(guidance[:1] or ["请补充症状部位、持续时间和严重程度。"])
                if gaps and candidate_status in (None, "", "no_candidates", "no_supported_candidates"):
                    lines.append("如有这些信息，可补充用于后续评估。\n\n" + "\n".join(f"- {gap}" for gap in gaps[:2]))
                content = "\n\n".join(lines)
            elif top_disease:
                content_parts = [
                    f"## 📊 综合分析\n\n{public_result['patient_summary']}\n",
                    "### 🔍 主要分析方向\n",
                ]
                for i, disease in enumerate(confident_diseases[:3], 1):
                    content_parts.append(
                        f"**{i}. {disease['name']}**\n\n"
                        f"{disease['rationale']}\n"
                    )

                if public_result["doctor_recommendations"]:
                    content_parts.append("\n### 🏥 就医建议\n")
                    for rec in public_result["doctor_recommendations"][:2]:
                        meta = "；".join(
                            item
                            for item in [
                                f"公众号：{rec['public_account']}" if rec.get("public_account") else "",
                                f"电话：{rec['phone']}" if rec.get("phone") else "",
                                f"官网：{rec['official_website']}" if rec.get("official_website") else "",
                            ]
                            if item
                        )
                        content_parts.append(
                            f"- **{rec['hospital']}** — {rec['department']} "
                            f"（{rec['name']}, {rec['title']}）"
                            + (f"\n  {meta}" if meta else "")
                            + "\n"
                        )

                warnings = public_result["lifestyle_advice"].get("warning_signs", [])
                if warnings:
                    content_parts.append("\n### ⚠️ 注意事项\n")
                    for w in warnings[:2]:
                        content_parts.append(f"- {w}\n")

                content = "\n".join(content_parts)
            else:
                content = (
                    f"根据您的描述（{public_result['patient_summary']}），"
                    "当前还没有形成可靠的疾病匹配。建议先补充：症状具体部位、起病方式、持续时间、"
                    "体温、呕吐/腹泻次数、饮水和尿量变化，以及是否有胸痛气短、意识改变、肢体麻木无力、血便黑便等危险信号。"
                    "补充后我可以重新帮你判断更具体的方向；如果症状正在明显加重，请优先线下就医。"
                )

            return QAResponse(
                content=content,
                intent_type=IntentType.SYMPTOM_DESCRIPTION,
                sources=[
                    ref.get("title", "")
                    for disease in confident_diseases[:2]
                    for ref in disease.get("references", [])
                    if ref.get("title")
                ],
                diagnostic_result=memory.diagnosis_cache if memory else None,
                suggestions=[
                    "需要做什么检查？",
                    "日常需要注意什么？",
                    "什么时候需要立即就医？",
                ],
            )

        except Exception as exc:
            logger.exception("Diagnostic flow failed")
            return QAResponse(
                content=(
                    f"诊断分析过程中出现了技术问题（{type(exc).__name__}）。"
                    "请稍后重试，或直接咨询专业医生。"
                ),
                intent_type=IntentType.SYMPTOM_DESCRIPTION,
            )
