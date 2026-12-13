from ..models import PredictionOutput
from ..output_safety import SAFE_RESPONSE, review_output

class SafetyGuard:
    DISCLAIMER = (
        "CCare 提供症状线索整理、风险分层和就医准备建议。候选方向仅供参考，"
        "不能替代医生面诊、查体、检查或处方。"
    )
    EMERGENCY_DISCLAIMER = (
        "系统检测到可能的急症危险信号，已停止疾病推断和普通生活建议。"
        "请立即拨打 120 或前往最近的急诊；不要等待 AI 继续分析，也不要自行开药。"
    )

    def attach_disclaimer(self, result: PredictionOutput, *, patient_context: str = "") -> PredictionOutput:
        """Review final generated fields as well as adding the boundary notice."""
        urls = [ref.link for ref in result.literature_references]
        urls.extend(ref.link for item in result.predicted_diseases for ref in item.references)
        urls.extend(item.evidence_url for item in result.doctor_recommendations)

        def checked(text: str, stage: str) -> str:
            review = review_output(text, patient_context=patient_context, allowed_urls=urls)
            if review.allowed:
                return text
            result.safety_flags = list(dict.fromkeys(
                [*result.safety_flags, *(f"output:{stage}:{flag}" for flag in review.flags)]
            ))
            return SAFE_RESPONSE

        for item in result.predicted_diseases:
            item.rationale = checked(item.rationale, "reasoning")
            item.supporting_evidence = [checked(text, "evidence") for text in item.supporting_evidence]
        advice = result.lifestyle_advice
        for field in ("daily_habits", "disease_specific_advice", "warning_signs"):
            setattr(advice, field, list(dict.fromkeys(checked(text, field) for text in getattr(advice, field))))
        result.disclaimer = self.EMERGENCY_DISCLAIMER if result.triage_level == "emergency" else self.DISCLAIMER
        return result
