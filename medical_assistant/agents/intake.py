from typing import Dict, List

from ..models import PatientInfo
from ..text_utils import (
    GENDER_CANONICAL_MAP,
    HISTORY_CANONICAL_MAP,
    SYMPTOM_CANONICAL_MAP,
    gender_display,
    normalize_list,
    normalize_text,
)

#解析用户的年龄、性别、症状描述、病史、用药等信息，整理成统一格式
class TriageIntakeAgent:
    @staticmethod
    def _clean_items(items: List[str]) -> List[str]:
        return [str(item).strip() for item in items if str(item or "").strip()]

    def process(self, patient: PatientInfo) -> Dict[str, object]:
        raw_symptoms = self._clean_items(patient.symptoms)
        raw_history = self._clean_items(patient.medical_history)

        normalized_gender = GENDER_CANONICAL_MAP.get(normalize_text(patient.gender), "unknown")
        normalized_symptoms = normalize_list(raw_symptoms, SYMPTOM_CANONICAL_MAP)
        normalized_history = normalize_list(raw_history, HISTORY_CANONICAL_MAP)
        location = patient.location.strip() or "未提供地区"

        return {
            "gender": normalized_gender,
            "gender_label": gender_display(normalized_gender),
            "age": patient.age,
            "symptoms": normalized_symptoms,
            "raw_symptoms": raw_symptoms,
            "medical_history": normalized_history,
            "raw_medical_history": raw_history,
            "location": location,
            "weight_kg": patient.weight_kg,
            "height_cm": patient.height_cm,
            "health_context": dict(patient.health_context or {}),
            "personal_context": patient.personal_context,
        }
