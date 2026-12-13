from typing import Dict, List


def normalize_text(value: object) -> str:
    return str(value or "").strip().lower().replace(" ", "")


def normalize_list(items: List[str], mapping: Dict[str, str]) -> List[str]:
    normalized: List[str] = []
    seen = set()
    for raw in items:
        value = str(raw or "").strip()
        if not value:
            continue
        mapped = mapping.get(normalize_text(value), value)
        if mapped not in seen:
            seen.add(mapped)
            normalized.append(mapped)
    return normalized


def deduplicate(items: List[str]) -> List[str]:
    output: List[str] = []
    seen = set()
    for item in items:
        value = str(item or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


SYMPTOM_CANONICAL_MAP = {
    "fever": "发热",
    "发烧": "发热",
    "高热": "发热",
    "低热": "发热",
    "cough": "咳嗽",
    "咳": "咳嗽",
    "sorethroat": "咽痛",
    "fatigue": "乏力",
    "dizziness": "头晕",
    "headache": "头痛",
    "chestpain": "胸痛",
    "chesttightness": "胸闷",
    "shortnessofbreath": "气短",
    "wheezing": "喘息",
    "palpitation": "心悸",
    "frequenturination": "多尿",
    "increasedthirst": "多饮",
    "blurredvision": "视物模糊",
    "bodyaches": "肌肉酸痛",
    "runningnose": "流涕",
    "chills": "寒战",
    "appetiteloss": "食欲下降",
    "lossofappetite": "食欲下降",
    "poorappetite": "食欲下降",
    "食欲差": "食欲下降",
    "食欲下降": "食欲下降",
    "食欲不振": "食欲下降",
    "没有食欲": "食欲下降",
    "不想吃饭": "食欲下降",
    "wristsprain": "手腕拉伤",
    "wristpain": "腕部疼痛",
    "strain": "拉伤",
    "sprain": "扭伤",
    "多尿": "多尿",
    "多饮": "多饮",
    "体重下降": "体重下降",
    "夜间咳嗽": "夜间咳嗽",
    "口渴": "口渴",
    "手腕拉伤": "手腕拉伤",
    "腕部疼痛": "腕部疼痛",
    "手腕痛": "手腕痛",
    "不能提重物": "不能提重物",
    "手腕不能提重物": "手腕不能提重物",
    "旋转痛": "旋转痛",
    "旋转受限": "旋转受限",
    "旋转时筋痛": "旋转时筋痛",
    "小角度旋转受限": "小角度旋转受限",
    "摆动障碍": "摆动障碍",
    "活动受限": "活动受限",
    "握力下降": "握力下降",
    "握拳痛": "握拳痛",
    "手部麻木": "手部麻木",
    "局部肿胀": "局部肿胀",
}


HISTORY_CANONICAL_MAP = {
    "diabetes": "糖尿病",
    "hypertension": "高血压",
    "obesity": "肥胖",
    "smoking": "吸烟",
    "allergy": "过敏史",
    "chronicnephropathy": "慢性肾病",
    "hyperlipidemia": "高脂血症",
    "familyhistoryofdiabetes": "糖尿病家族史",
    "familyhistoryofhypertension": "高血压家族史",
    "familyhistoryofcad": "冠心病家族史",
    "糖尿病": "糖尿病",
    "高血压": "高血压",
    "慢性肾病": "慢性肾病",
    "高脂血症": "高脂血症",
    "过敏史": "过敏史",
    "久坐": "久坐",
    "肥胖": "肥胖",
    "吸烟": "吸烟",
}


GENDER_CANONICAL_MAP = {
    "male": "male",
    "m": "male",
    "man": "male",
    "男性": "male",
    "男": "male",
    "female": "female",
    "f": "female",
    "woman": "female",
    "女性": "female",
    "女": "female",
}


GENDER_DISPLAY_MAP = {
    "male": "男性",
    "female": "女性",
    "unknown": "未说明",
}


MEDICAL_TERM_ENGLISH_MAP = {
    "发热": "fever",
    "咳嗽": "cough",
    "咽痛": "sore throat",
    "流涕": "runny nose",
    "鼻塞": "nasal congestion",
    "寒战": "chills",
    "乏力": "fatigue",
    "头痛": "headache",
    "头晕": "dizziness",
    "胸痛": "chest pain",
    "胸闷": "chest tightness",
    "气短": "shortness of breath",
    "喘息": "wheezing",
    "夜间咳嗽": "night cough",
    "夜间加重": "worse at night",
    "食欲下降": "loss of appetite",
    "食欲差": "loss of appetite",
    "食欲不振": "loss of appetite",
    "没有食欲": "loss of appetite",
    "不想吃饭": "loss of appetite",
    "多尿": "frequent urination",
    "多饮": "increased thirst",
    "体重下降": "weight loss",
    "肌肉酸痛": "myalgia",
    "口渴": "thirst",
    "手腕": "wrist",
    "腕部": "wrist",
    "活动受限": "limited range of motion",
    "接触感染者": "infectious exposure",
    "接触发热家人": "infectious exposure",
    "粉尘": "dust exposure",
    "烟雾": "smoke exposure",
    "过敏": "allergy history",
    "反复": "recurrent",
    "持续": "persistent",
    "急性": "acute",
    "慢性": "chronic",
}


def gender_display(value: object) -> str:
    normalized = GENDER_CANONICAL_MAP.get(normalize_text(value), "unknown")
    return GENDER_DISPLAY_MAP.get(normalized, GENDER_DISPLAY_MAP["unknown"])


def translate_medical_term(term: object) -> str:
    token = normalize_text(term)
    if not token:
        return ""

    for source, target in MEDICAL_TERM_ENGLISH_MAP.items():
        source_token = normalize_text(source)
        if token == source_token or source_token in token or token in source_token:
            return target
    return ""


def translate_medical_terms(terms: List[str]) -> List[str]:
    translated: List[str] = []
    for term in terms:
        candidate = translate_medical_term(term)
        if candidate:
            translated.append(candidate)
        elif str(term or "").isascii():
            translated.append(str(term).strip())
    return deduplicate(translated)
