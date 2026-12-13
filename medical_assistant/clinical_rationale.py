"""Clinical explanations for both live results and previously saved reports."""

import json
import re
from typing import Mapping

from .clinical_references import clinical_explanation_for_record, record_symptoms
from .output_safety import review_output


# Drop whole statements, never just the negation in e.g. “不能确诊为…”.
_NON_EXPLANATION = re.compile(
    r"(?:尚|仍|暂时?|还|目前|现阶段)?(?:不能|无法|难以|未能|未可|不足以|不易)"
    r".{0,12}(?:确认|确诊|确定|诊断|判断|明确|证实|排除|区分|鉴别|证明|定论)|"
    r"尚不明确|有待.{0,6}(?:确认|核实|明确)|缺乏|缺少|未(?:提供|说明|提及|描述|报告|完善|明确|确认)|"
    r"(?:资料|信息|依据|证据|线索).{0,4}(?:有限|不足|不全|不充分)|"
    r"(?:需要?|建议)(?:进一步)?(?:结合|检查|查体|完善|面诊|核实|确认|补充|评估|核对|明确|排除)|"
    r"(?:匹配等级|匹配强度|匹配分数|患病概率)|(?:与|和)(?:既往|以往).{0,10}(?:相似|类似|相符)"
)
_CLINICAL_LINK = re.compile(
    r"导致|引起|诱发|引发|触发|刺激|(?:可|会|能)使|造成|源于|反射|"
    r"炎症|充血|水肿|痉挛|压迫|受损|敏感|收缩|扩张|增加|增多|减弱|"
    r"定位于|累及|演变|发作特点|病程特点|发作时长|发作时间范围|诊断标准|诊断条件|诊断要点|"
    r"典型的?.{1,8}(?:过程|规律|病程|顺序|节律)"
)


def has_clinical_link(text: str) -> bool:
    return bool(_CLINICAL_LINK.search(text))


def is_explanatory_statement(text: str) -> bool:
    return bool(text.strip()) and not _NON_EXPLANATION.search(text)


def _positive_statements(text: str) -> str:
    parts = re.split(r"(?<=[。！？；;])|[，,](?=但|然而|不过|目前|尚|仍需|还需|暂时|未提供|需结合|无法)", text)
    kept = [part.strip() for part in parts if is_explanatory_statement(part)]
    return "".join(p if p.endswith(("。", "！", "？")) else p.rstrip("；;") + "。" for p in kept)


def rationale_text(value: object) -> str:
    """Read either a candidate's nested object or the explanation-only model reply."""
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("{"):
            try:
                value = json.loads(value)
            except ValueError:
                return ""
        else:
            # Some providers still produce plain prose. It undergoes the same review.
            return value
    if not isinstance(value, dict):
        return ""
    basis = value.get("basis")
    differential = value.get("differential") or ""
    if not isinstance(basis, str) or not basis.strip() or not isinstance(differential, str):
        return ""
    return "\n\n".join(" ".join(part.split()) for part in (basis, differential) if part.strip())


def rationale_parts(text: str) -> tuple[str, str]:
    basis, separator, differential = text.partition("\n\n")
    if not separator:
        # Plain prose often uses a second sentence to explain the mechanism.
        parts = re.split(r"(?<=[。；！？])\s*(?=若|如果|假如|如有|一旦)", text, maxsplit=1)
        if len(parts) == 2:
            basis, differential = parts
    return _positive_statements(" ".join(basis.split())), _positive_statements(" ".join(differential.split()))


def report_explanation(disease: Mapping[str, object]) -> tuple[str, str]:
    """Render saved text without altering patient records or resubmitting them to a model."""
    raw = rationale_text(disease.get("rationale"))
    basis, differential = rationale_parts(raw)
    if has_clinical_link(basis) and review_output(
        raw, patient_context="；".join(record_symptoms(disease)), citation_count=0, strict_measurements=True,
    ).allowed:
        return basis, differential
    return clinical_explanation_for_record(disease), ""
