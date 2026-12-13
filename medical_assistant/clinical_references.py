"""Short clinical background notes, separate from patient findings and search snippets."""

import re
from typing import List, Mapping

from .models import LiteratureReference
from .symptom_evidence import current_clauses, original_symptoms, supports_symptom


_UPPER_AIRWAY = ("普通感冒", "感冒", "急性上呼吸道感染", "上呼吸道感染", "急性鼻咽炎", "病毒性上呼吸道感染")
_RESPIRATORY_TOPICS = {"咳嗽", "咽干", "咽痛", "鼻塞", "流涕"}

# A topic selects background reading for the prompt. Only an explicitly covered
# diagnosis can carry its link. Neither step creates a candidate or changes its score.
_CLINICAL_NOTES = (
    (
        _RESPIRATORY_TOPICS,
        (*_UPPER_AIRWAY, "流感", "流行性感冒", "过敏性鼻炎", "变应性鼻炎", "急性支气管炎", "急性气管-支气管炎"),
        LiteratureReference(
            title="中国咳嗽基层诊疗与管理指南（2024年）· 第四部分 急性咳嗽",
            source="中华全科医师杂志", year="2024",
            link="https://medphy.yiigle.com/uploads/guide_html/6583.html",
            excerpt="普通感冒多以鼻咽局部不适为主，流感常起病急、全身症状突出。"
                    "若接触过敏原后反复鼻痒、连打喷嚏和流清涕，应考虑过敏性鼻炎。"
                    "急性支气管炎早期也可干咳，随后可能逐渐出现咳痰。",
        ),
    ),
    (
        {"咳嗽"}, _UPPER_AIRWAY,
        LiteratureReference(
            title="病毒性上呼吸道感染对咳嗽反射敏感性的影响（英文原文）",
            source="Journal of Thoracic Disease", year="2014",
            link="https://pmc.ncbi.nlm.nih.gov/articles/PMC4222932/",
            excerpt="病毒性上呼吸道感染可使咳嗽反射暂时变得敏感，较轻的刺激也可能诱发咳嗽。",
        ),
    ),
    (
        {"头痛"}, ("偏头痛", "紧张型头痛", "紧张性头痛"),
        LiteratureReference(
            title="头痛的病因学特征", source="默沙东诊疗手册专业版", year="",
            link="https://www.msdmanuals.cn/professional/multimedia/table/some-characteristics-of-headache-disorders-by-cause",
            excerpt="偏头痛常呈搏动性，活动可使疼痛加重，可伴恶心、怕光或怕声。"
                    "紧张型头痛更常表现为双侧持续的紧箍感。",
        ),
    ),
)


def _names(disease_name: str) -> set[str]:
    return {part.strip() for part in re.split(r"[（()）]", disease_name) if part.strip()}


def clinical_references(state: Mapping[str, object], disease_name: str = "") -> List[LiteratureReference]:
    clauses = current_clauses(original_symptoms(state))
    names = _names(disease_name)
    return [
        note.model_copy() for relevant, diagnoses, note in _CLINICAL_NOTES
        if (not disease_name or names.intersection(diagnoses))
        and any(supports_symptom(clauses, topic) for topic in relevant)
    ]


def clinical_background(state: Mapping[str, object], disease_name: str = "") -> str:
    notes = clinical_references(state, disease_name)
    if not notes:
        return ""
    return "\n医学背景（仅用于解释已独立判断的方向，不得据此增加症状或候选）：\n" + "\n".join(
        note.excerpt for note in notes
    )


def record_symptoms(disease: Mapping[str, object]) -> List[str]:
    """Use the saved visit, never infer findings from a model's recap."""
    observations = [
        str(item["text"]) for item in disease.get("evidence_records") or []
        if isinstance(item, dict) and item.get("kind") == "user_reported"
        and item.get("source") == "current_input" and item.get("text")
    ]
    symptoms = observations or disease.get("matching_symptoms") or disease.get("matched_symptoms") or []
    return [symptoms] if isinstance(symptoms, str) else [str(item) for item in symptoms]


def clinical_explanation_for_record(disease: Mapping[str, object]) -> str:
    names = _names(str(disease.get("name") or disease.get("disease_name") or ""))
    symptoms = record_symptoms(disease)
    clauses = current_clauses(symptoms)
    if names.intersection(_UPPER_AIRWAY):
        # The oldest records may have only a disease name and a free-text recap.
        general = not symptoms and bool(disease.get("rationale"))
        lines = []
        if supports_symptom(clauses, "咽干") or general:
            lines.append("普通感冒初期，鼻咽部黏膜受到刺激，常会先感到嗓子干涩。")
        elif supports_symptom(clauses, "咽痛"):
            lines.append("普通感冒时，咽部黏膜的炎症会刺激局部感觉神经，引起咽痛。")
        if supports_symptom(clauses, "咳嗽") or general:
            dry = supports_symptom(clauses, "干咳") or any(re.search(r"无痰|没(?:有)?痰", c) for c in clauses)
            lines.append("病毒感染可使咳嗽反射暂时变得敏感，" + (
                "即使没有痰，轻微的气道刺激也能诱发干咳。" if dry else "轻微的气道刺激也能引起咳嗽。"
            ))
        if supports_symptom(clauses, "鼻塞") or supports_symptom(clauses, "流涕"):
            lines.append("感冒时鼻黏膜肿胀会使鼻腔变窄，分泌物增多则会引起流涕。")
        return "".join(lines[:2])
    if names.intersection(("偏头痛", "紧张型头痛", "紧张性头痛")) and supports_symptom(clauses, "头痛"):
        if "偏头痛" in names and any(supports_symptom(clauses, t) for t in ("恶心", "搏动", "怕光", "活动后加重")):
            return "偏头痛发作时，日常活动常会加重疼痛。头痛呈搏动性或伴恶心、怕光时，更符合这种发作特点。"
        if "偏头痛" not in names and any(supports_symptom(clauses, t) for t in ("紧箍", "压迫感", "发紧")):
            return "紧张型头痛常表现为持续的压迫感，像头部被带子箍紧，疼痛常分布在两侧。"
    return ""
