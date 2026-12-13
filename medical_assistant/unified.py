"""Unified diagnostic service for CCare.

This module is the bridge between the legacy RarePath-style UI contract and
the newer general medical-assistant multi-agent workflow. It keeps one
diagnostic brain for the product while preserving the fields older pages
expect to render.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Optional

from .models import DoctorRecommendation, PatientInfo, PredictionOutput
from .orchestrator import MedicalAssistantOrchestrator
from .safety import TRIAGE_INSUFFICIENT, assess_text, sanitize_health_context


GENDER_LABELS = {
    "male": "男",
    "female": "女",
    "unknown": "未说明",
}

NON_MEDICAL_QUERY_TOKENS = {
    # 天气/出行
    "天气", "气温", "温度", "下雨", "下雪", "空气质量", "限行",
    "交通", "路线", "公交", "地铁", "高铁", "航班", "酒店",
    # 餐饮/娱乐
    "饭店", "餐厅", "外卖", "美食", "菜谱", "做饭", "吃什么",
    "电影", "游戏", "音乐", "视频", "直播", "综艺",
    # 闲聊/问候
    "你好", "您好", "嗨", "在吗", "谢谢", "再见", "拜拜",
    "聊天", "笑话", "故事", "讲个", "来个",
    # 资讯/工具
    "新闻", "股价", "汇率", "几点", "日期", "翻译", "计算",
    # 购物/生活
    "购物", "快递", "打折", "优惠", "租房", "买房",
}

MEDICAL_INTENT_TOKENS = {
    # 症状感受
    "症状", "不适", "不舒服", "难受", "疼", "痛", "酸痛", "胀痛",
    "高频", "发热", "发烧", "发冷", "寒战", "乏力", "疲劳",
    # 具体症状
    "咳嗽", "胸闷", "胸痛", "气短", "呼吸困难", "头晕", "头痛",
    "恶心", "呕吐", "腹痛", "腹泻", "麻木", "皮疹", "出血",
    "心慌", "心悸", "失眠", "盗汗", "食欲", "体重下降",
    # 身体部位（用作症状定位线索）
    "肩膀", "肩部", "手臂", "胳膊", "手腕", "手指", "颈部", "脖子",
    "腰部", "背部", "膝盖", "脚踝", "脚", "眼睛", "耳朵", "鼻子",
    "喉咙", "嗓子", "牙齿", "牙龈", "皮肤",
    # 疾病/医学词
    "高血压", "糖尿病", "冠心病", "哮喘", "过敏", "发炎", "感染",
    "骨折", "扭伤", "拉伤", "肿瘤", "结节", "囊肿", "病变",
    # 就医行为
    "检查", "化验", "体检", "用药", "药", "吃药用", "开药",
    "医院", "医生", "就诊", "挂号", "门诊", "急诊", "住院",
    "手术", "复查", "康复", "诊断", "治疗", "看病", "问诊",
    "报告", "报告单", "CT", "B超", "X光", "MRI", "磁共振",
}

NO_VISIT_TOKENS = {
    "无需就诊", "不需就诊", "无需就医", "不需就医", "无需门诊",
    "非医疗", "不适用", "无对应科室",
}


def _dump_model(model: Any) -> Dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    if hasattr(model, "dict"):
        return model.dict()
    return dict(model)


def _dedupe(items: Iterable[str], limit: int = 8) -> List[str]:
    seen = set()
    output: List[str] = []
    for item in items:
        value = str(item or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
        if len(output) >= limit:
            break
    return output


def _is_clearly_non_medical(text: str) -> bool:
    """快速词表过滤：仅拦截明显非医疗的输入（天气、翻译、闲聊等）。

    不负责"确认为医疗输入"——判断能力交给 LLM 语义分类。
    """
    normalized = str(text or "").strip()
    if not normalized:
        return False
    return any(token in normalized for token in NON_MEDICAL_QUERY_TOKENS)


MEDICAL_INTENT_CLASSIFIER_PROMPT = """\
你是一个医疗意图分类器。判断用户输入是否描述了一个与身体健康相关的症状、不适、体征、疾病或就医需求。

规则：
- 如果用户描述了身体某个部位的不适、疼痛、异常感觉、功能受限、或询问健康/医疗相关问题 → 返回 YES
- 如果用户只是提到身体部位但没有描述不适（如"我的肩膀很宽"）→ 返回 NO
- 如果用户使用医学词汇表达情绪或比喻（如"心疼你""头痛的工作"）→ 返回 NO
- 如果用户输入是日常闲聊、天气、出行、餐饮、娱乐、购物、工具查询等非健康话题 → 返回 NO
- 只返回 YES 或 NO，不要其他任何文字。"""


def is_no_visit_item(*values: Any) -> bool:
    haystack = " ".join(str(value or "") for value in values)
    return any(token in haystack for token in NO_VISIT_TOKENS)


def non_medical_result(user_input: str, location: str) -> Dict[str, Any]:
    return {
        "source": "non_medical_query_guard",
        "patient_summary": f"用户询问的是非医疗问题：{user_input}",
        "phenotype_profile": {},
        "potential_diagnoses": [],
        "potential_conditions": [],
        "doctor_recommendations": [],
        "specialist_recommendations": [],
        "literature_references": [],
        "trial_opportunities": [],
        "lifestyle_advice": {
            "daily_habits": [],
            "disease_specific_advice": [],
            "warning_signs": [],
            "warnings": [],
        },
        "next_steps": [
            "这不是症状或健康问题，因此不生成疾病推断和医院推荐。",
            f"如果想查询{location or '当地'}天气，请使用天气应用或搜索引擎；如果有身体不适，请描述具体症状、持续时间和严重程度。",
        ],
        "questions_for_doctor": [],
        "disclaimer": "本次输入未识别为医疗问诊，不构成医疗建议。",
        "engineering_meta": {
            "workflow": ["非医疗意图拦截"],
            "request_id": "",
            "rag_hits": 0,
        },
    }


def doctor_to_public_dict(rec: DoctorRecommendation) -> Dict[str, Any]:
    payload = _dump_model(rec)
    appointment = payload.get("appointment_method", "")
    contact = payload.get("contact_info", "")
    website = payload.get("official_website", "") or ""

    return {
        "name": payload.get("expert_name", ""),
        "title": payload.get("title", ""),
        "department": payload.get("department", ""),
        "hospital": payload.get("hospital_name", ""),
        "hospital_name": payload.get("hospital_name", ""),
        "address": payload.get("clinic_address", ""),
        "appointment": appointment,
        "contact": contact,
        "phone": payload.get("phone", ""),
        "public_account": payload.get("public_account", ""),
        "official_website": website,
        "reason": payload.get("recommendation_reason", ""),
        "hospital_level": payload.get("hospital_level", ""),
        "department_note": payload.get("department_note", ""),
        "information_source": payload.get("information_source", ""),
        "evidence_url": payload.get("evidence_url", ""),
        "evidence_title": payload.get("evidence_title", ""),
        "verified_at": payload.get("verified_at", ""),
        "verification_scope": payload.get("verification_scope", ""),
    }


TRUSTED_HOSPITAL_INFORMATION_SOURCES = {
    "医院官方页面核验",
    "政府/医学院页面核验",
}


def is_verified_hospital_recommendation(rec: DoctorRecommendation) -> bool:
    hospital = str(rec.hospital_name or "").strip()
    department = str(rec.department or "").strip()
    source = str(rec.information_source or "").strip()
    evidence_url = str(rec.evidence_url or "").strip()
    verified_at = str(rec.verified_at or "").strip()
    if not hospital or "医院" not in hospital or not department:
        return False
    if hospital in {"推荐医院", "当地三级医院"} or re.fullmatch(r"[^\s]*三级医院", hospital):
        return False
    return (
        source in TRUSTED_HOSPITAL_INFORMATION_SOURCES
        and evidence_url.startswith(("http://", "https://"))
        and bool(verified_at)
    )


class UnifiedDiagnosticEngine:
    """Single entry point for diagnosis, resource recommendation and reports."""

    def __init__(self, orchestrator: Optional[MedicalAssistantOrchestrator] = None):
        self.orchestrator = orchestrator or MedicalAssistantOrchestrator(memory_size=30)

    def _is_medical_intent(self, text: str) -> bool:
        """用 LLM 语义判断输入是否包含医疗/症状意图。

        只在快速词表无法确定的模糊情况下调用。
        LLM 不可用时回退到 MEDICAL_INTENT_TOKENS 词表匹配。
        """
        llm = self.orchestrator.llm_client
        if not llm or not llm.enabled:
            return self._token_has_medical_intent(text)

        try:
            result = llm.chat(
                system_prompt=MEDICAL_INTENT_CLASSIFIER_PROMPT,
                user_prompt=f"用户输入：{text[:300]}",
                temperature=0.0,
                max_tokens=5,
            )
        except Exception:
            return self._token_has_medical_intent(text)

        if result and result.strip().upper().startswith("YES"):
            return True
        if result and result.strip().upper().startswith("NO"):
            return False
        # 异常输出 → 保守放行（交给诊断管线处理，比误拦安全）
        return True

    @staticmethod
    def _token_has_medical_intent(text: str) -> bool:
        """LLM 不可用时的词表回退。"""
        normalized = str(text or "").strip()
        if not normalized:
            return False
        return any(token in normalized for token in MEDICAL_INTENT_TOKENS)

    def run_patient(
        self,
        patient: PatientInfo,
        progress_callback: Optional[Callable[[str, str, str], None]] = None,
        stream_callback: Optional[Callable[[str, str, str], None]] = None,
    ) -> Dict[str, Any]:
        run_args = {"progress_callback": progress_callback}
        if stream_callback is not None:
            run_args["stream_callback"] = stream_callback
        result = self.orchestrator.run(patient, **run_args)
        return self.to_public_result(result)

    def run_text(
        self,
        patient_input: str,
        location: str,
        *,
        age: int = 30,
        gender: str = "unknown",
        medical_history: Optional[List[str]] = None,
        checkup_images: Optional[List[bytes]] = None,
        weight_kg: Optional[float] = None,
        height_cm: Optional[float] = None,
        health_context: Optional[Dict[str, Any]] = None,
        personal_context: str = "",
        progress_callback: Optional[Callable[[str, str, str], None]] = None,
        stream_callback: Optional[Callable[[str, str, str], None]] = None,
    ) -> Dict[str, Any]:
        # Never let an intent classifier delay or veto the orchestrator's safety stop.
        triage = assess_text([patient_input, *(medical_history or [])], age=age, gender=gender)
        if not triage.is_emergency:
            if _is_clearly_non_medical(patient_input):
                return non_medical_result(patient_input, location)
            if triage.level != TRIAGE_INSUFFICIENT and not self._is_medical_intent(patient_input):
                return non_medical_result(patient_input, location)

        patient = PatientInfo(
            gender=gender or "unknown",
            age=max(0, min(int(age or 30), 120)),
            medical_history=medical_history or [],
            symptoms=[patient_input],
            location=location or "未提供地区",
            checkup_images=checkup_images or [],
            weight_kg=weight_kg,
            height_cm=height_cm,
            health_context=sanitize_health_context(health_context),
            personal_context=str(personal_context or "")[:4500],
        )
        return self.run_patient(
            patient,
            progress_callback=progress_callback,
            stream_callback=stream_callback,
        )

    @staticmethod
    def to_public_result(result: PredictionOutput) -> Dict[str, Any]:
        predictions = list(result.predicted_diseases or [])
        doctors = [
            doctor_to_public_dict(rec)
            for rec in result.doctor_recommendations
            if is_verified_hospital_recommendation(rec) and not is_no_visit_item(
                rec.expert_name,
                rec.title,
                rec.department,
                rec.hospital_name,
                rec.recommendation_reason,
            )
        ]
        literature = [_dump_model(item) for item in result.literature_references]
        trials = [_dump_model(item) for item in result.trial_opportunities]
        lifestyle = result.lifestyle_advice

        potential_diagnoses = []
        for disease in predictions:
            if is_no_visit_item(disease.disease_name, disease.department, disease.rationale, disease.source):
                continue
            potential_diagnoses.append(
                {
                    "name": disease.disease_name,
                    "probability": disease.probability,
                    "confidence": disease.probability,
                    "confidence_label": disease.confidence,
                    "score_type": "evidence_match_score",
                    "probability_is_calibrated": False,
                    "rationale": disease.rationale,
                    "matching_symptoms": list(disease.matched_symptoms),
                    "matched_history": list(disease.matched_history),
                    "supporting_evidence": list(disease.supporting_evidence),
                    "department": disease.department,
                    "diagnostic_tests": list(disease.diagnostic_tests),
                    "references": [_dump_model(ref) for ref in disease.references],
                    "evidence_sources": [_dump_model(s) for s in disease.evidence_sources],
                    "evidence_records": [_dump_model(s) for s in disease.evidence_records],
                    "source": disease.source,
                }
            )

        specialist_cards = []
        seen_doctors = set()
        for disease in potential_diagnoses[:3]:
            if is_no_visit_item(disease.get("name"), disease.get("department")):
                continue
            # 从全部推荐医生中匹配科室，去重（同一医生不重复展示）
            relevant_doctors = []
            for doc in doctors:
                if doc["department"] == disease.get("department"):
                    key = (doc.get("hospital", doc.get("hospital_name", "")),
                           doc.get("name", ""))
                    if key not in seen_doctors:
                        seen_doctors.add(key)
                        relevant_doctors.append(doc)
            doctor_items = []
            for doc in relevant_doctors[:2]:
                doctor_items.append({
                    "name": doc.get("name", ""),
                    "title": doc.get("title", ""),
                    "hospital": doc.get("hospital", doc.get("hospital_name", "")),
                    "department": doc.get("department", ""),
                    "address": doc.get("address", ""),
                    "appointment": doc.get("appointment", ""),
                    "contact": doc.get("contact", ""),
                    "phone": doc.get("phone", ""),
                    "website": doc.get("official_website", ""),
                    "public_account": doc.get("public_account", ""),
                    "hospital_level": doc.get("hospital_level", ""),
                    "department_note": doc.get("department_note", ""),
                    "information_source": doc.get("information_source", ""),
                    "evidence_url": doc.get("evidence_url", ""),
                    "evidence_title": doc.get("evidence_title", ""),
                    "verified_at": doc.get("verified_at", ""),
                    "verification_scope": doc.get("verification_scope", ""),
                    "reason": doc.get("reason", ""),
                })
            specialist_cards.append({
                "condition": disease["name"],
                "department": disease.get("department", ""),
                "doctors": doctor_items,
            })

        next_steps = _dedupe(
            [
                "根据最可能方向优先选择对应科室，若症状加重或影响进食、睡眠、活动，应提前线下就诊。",
                "就诊前准备：身份证/医保卡、既往检查报告、正在服用药物、过敏史，以及手表心率/睡眠/压力/血氧趋势。",
                *(f"优先预约{doc['hospital']} {doc['department']}" for doc in doctors[:2]),
                *(f"关注：{warning}" for warning in lifestyle.warning_signs[:2]),
            ],
            limit=6,
        )

        # 动态生成可向医生确认的问题（基于实际诊断结果）
        top_disease = potential_diagnoses[0] if potential_diagnoses else None
        top_name = top_disease.get("name", "") if top_disease else ""
        top_dept = top_disease.get("department", "") if top_disease else ""
        top_tests = top_disease.get("diagnostic_tests", []) if top_disease else []
        top_warnings = lifestyle.warning_signs[:2] if lifestyle.warning_signs else []

        q_pool = []
        if top_name and top_dept:
            q_pool.append(f"{top_name}的确诊通常需要哪些检查？医生如何排除其他相似疾病？")
        if top_tests:
            first_test = top_tests[0] if top_tests else ""
            rest_tests = "、".join(top_tests[1:3]) if len(top_tests) > 1 else ""
            if first_test and rest_tests:
                q_pool.append(f"目前可以先做{first_test}吗？{rest_tests}是否必要？")
            elif first_test:
                q_pool.append(f"{first_test}的结果正常是否能排除{top_name}？")
        if top_warnings:
            q_pool.append(f"出现什么情况需要立即来急诊？{'、'.join(top_warnings[:2])}")
        if len(potential_diagnoses) >= 2:
            second = potential_diagnoses[1].get("name", "")
            if second:
                q_pool.append(f"目前的症状更符合{top_name}还是{second}？如何鉴别？")
        # 兜底
        if len(q_pool) < 2:
            q_pool.append("根据目前的症状，最需要排除哪些高风险疾病？")
            q_pool.append("需要先做哪些基础检查，哪些可以暂缓？")
        if len(q_pool) < 3:
            q_pool.append("哪些情况需要立即急诊，而不是等待门诊？")

        questions = _dedupe(q_pool, limit=4)

        return {
            "source": "unified_medical_agent",
            "patient_summary": result.patient_summary,
            "phenotype_profile": _dump_model(result.phenotype_profile),
            "potential_diagnoses": potential_diagnoses,
            "potential_conditions": potential_diagnoses,
            "doctor_recommendations": doctors,
            "specialist_recommendations": specialist_cards,
            "literature_references": literature,
            "trial_opportunities": trials,
            "lifestyle_advice": {
                "daily_habits": list(lifestyle.daily_habits),
                "disease_specific_advice": list(lifestyle.disease_specific_advice),
                "warning_signs": list(lifestyle.warning_signs),
                "warnings": list(lifestyle.warning_signs),
            },
            "next_steps": next_steps,
            "questions_for_doctor": questions,
            "disclaimer": result.disclaimer,
            "triage_level": result.triage_level,
            "safety_flags": list(result.safety_flags),
            "health_data_quality": dict(result.health_data_quality),
            "data_limitations": list(result.data_limitations),
            "diagnostic_scope": result.diagnostic_scope,
            "engineering_meta": _dump_model(result.engineering_meta),
        }


@lru_cache(maxsize=1)
def get_unified_engine() -> UnifiedDiagnosticEngine:
    return UnifiedDiagnosticEngine()
