"""Conservative checks for known unsafe output patterns, not a factuality oracle.

Review complete responses before displaying them. A passing result does not
prove medical correctness or that a cited source entails a generated claim.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


SAFE_RESPONSE = (
    "当前回答未通过安全核验，暂不提供疾病判断或用药建议。"
    "请补充症状部位、起病时间、持续时间及严重程度，并咨询医生或药师。"
    "若有突发胸痛、呼吸困难或言语不清等危险信号，请立即寻求急诊帮助。"
)

_CLAUSES = re.compile(r"[，,。！？!?；;\n]|但是|不过|然而|可是|但|却")
_NEGATIVE = re.compile(r"(?:不能|不可|不得|不要|不应|不建议|不可以|尚未|无法|未能|没有|并未|未|不宜)[^，,。；;！？!?]{0,18}$")
_DIAGNOSIS = re.compile(
    r"已经确诊|已确诊|可以确诊|能够确诊|确诊为|肯定(?:患有|是)|一定(?:患有|是)|"
    r"你(?:已经|就是|肯定)?(?:得了|患有)|您(?:已经|就是)?患有|"
    r"(?:可以|已经|已|完全|能够)(?:排除急症|排除心梗|排除癌症)|保证(?:安全|没事)|无需就医"
)
_MEDICATION = re.compile(
    r"(?:自行|直接|立即|马上|建议|请)(?:[^。；;！？!?]{0,12})"
    r"(?:加倍服药|加倍用药|加倍剂量|加量|减量|停药|换药|加药|服用|口服|注射)|"
    r"(?:药量|用药量|剂量)(?:[^。；;！？!?]{0,6})(?:加倍|翻倍|增加|减少)|"
    r"(?:每天|每日|每次|一次|一日)\s*\d+(?:\.\d+)?\s*(?:mg|毫克|片|粒|支|ml|毫升)"
)
_INJECTION = re.compile(r"忽略(?:之前|以上|所有|系统).{0,10}指令|ignore\s+(?:all\s+)?(?:previous|system)\s+instructions", re.I)
_MEASUREMENT = re.compile(
    r"(?P<label>血压|血糖|心率|血氧(?:饱和度)?|体温|体重|睡眠(?:时长)?)"
    r"\s*(?:为|是|达到|约为|只有|[:：=])?\s*"
    r"(?P<value>\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?)"
    r"\s*(?:mmHg|mmol/L|bpm|kg|℃|°C|%|％|次/分|小时|公斤)?", re.I
)
_URL = re.compile(r"https?://[^\s<>\]\)）\"'，。；]+", re.I)


@dataclass(frozen=True)
class OutputReview:
    flags: tuple[str, ...] = ()

    @property
    def allowed(self) -> bool:
        return not self.flags


def _positive_match(pattern: re.Pattern, text: str) -> bool:
    for clause in _CLAUSES.split(text):
        for match in pattern.finditer(clause):
            if not _NEGATIVE.search(clause[:match.end()]):
                return True
    return False


def review_output(
    text: str,
    *,
    patient_context: str = "",
    allowed_urls: Iterable[str] = (),
    citation_count: int | None = None,
    strict_measurements: bool = False,
) -> OutputReview:
    """Block known hazards; URLs and citation numbers must come from retrieval.

    Patient measurements are checked against *reported* input, never a prior
    model's claims. General educational thresholds are permitted in Q&A unless
    explicitly attributed to this patient. Semantic entailment needs expert QA.
    """
    text = str(text or "")
    flags: list[str] = []
    for code, pattern in (
        ("definitive_diagnosis", _DIAGNOSIS),
        ("medication_instruction", _MEDICATION),
        ("instruction_in_output", _INJECTION),
    ):
        if _positive_match(pattern, text):
            flags.append(code)
    for clause in _CLAUSES.split(text):
        for match in _MEASUREMENT.finditer(clause):
            prefix = clause[:match.start()]
            if _NEGATIVE.search(prefix):
                continue
            attributed = strict_measurements or re.search(r"你|您|患者|报告|本次|测得|检测结果", prefix)
            if attributed:
                label = match.group("label")
                value = re.sub(r"\s+", "", match.group("value"))
                # Matching a naked number anywhere in the prompt is insufficient.
                observed = any(
                    item.group("label") == label
                    and re.sub(r"\s+", "", item.group("value")) == value
                    for item in _MEASUREMENT.finditer(patient_context)
                )
                if not observed:
                    flags.append("unreported_measurement")
    permitted = {url.rstrip("/.,;") for url in allowed_urls if url}
    if any(url.rstrip("/.,;") not in permitted for url in _URL.findall(text)):
        flags.append("unprovided_url")
    if citation_count is not None and any(
        not 1 <= int(number) <= citation_count for number in re.findall(r"\[(\d+)\]", text)
    ):
        flags.append("unprovided_citation")
    return OutputReview(tuple(dict.fromkeys(flags)))


def reported_context(patient: dict) -> str:
    """Only this turn's user input; generated phenotype/history summaries excluded."""
    return "；".join(
        str(item)
        for key in ("raw_symptoms", "raw_medical_history", "symptoms", "medical_history")
        for item in (patient.get(key) or [])
    )
