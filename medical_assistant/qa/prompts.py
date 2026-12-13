"""Compatibility exports for medical Q&A and diagnostic flow prompts."""

from ..qa_models import IntentType
from ..prompts import (
    CLARIFICATION_PROMPT,
    DIAGNOSTIC_FLOW_SYSTEM_PROMPT,
    INTENT_CLASSIFIER_PROMPT,
    QA_SYSTEM_PROMPT,
)

DIAGNOSTIC_SYSTEM_PROMPT = DIAGNOSTIC_FLOW_SYSTEM_PROMPT

__all__ = [
    "CLARIFICATION_PROMPT",
    "DIAGNOSTIC_FLOW_SYSTEM_PROMPT",
    "DIAGNOSTIC_SYSTEM_PROMPT",
    "INTENT_CLASSIFIER_PROMPT",
    "QA_SYSTEM_PROMPT",
    "QUICK_REPLIES",
]

# Quick reply suggestion templates
QUICK_REPLIES = {
    IntentType.GREETING: [
        "我最近有些不适，想咨询一下",
        "帮我看看我的症状可能是什么问题",
        "我想了解一些健康知识",
    ],
    IntentType.GENERAL_MEDICAL: [
        "这个病日常需要注意什么？",
        "有什么预防建议吗？",
        "应该去哪个科室看？",
    ],
    IntentType.SYMPTOM_DESCRIPTION: [
        "需要做什么检查？",
        "可能是哪些疾病？",
        "附近有哪些医院可以看？",
    ],
}
