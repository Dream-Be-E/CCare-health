"""Intent classification router for medical Q&A.

Two-pass classification:
1. Keyword heuristics — fast, no LLM cost, covers ~80% of cases
2. LLM-based classification — fallback for ambiguous inputs

Routes to:
- DiagnosticFlow for symptom descriptions
- MedicalQAAgent for general medical questions
- Greeting handler for simple hellos
"""

import re
from typing import Optional

from ..llm_client import TongyiLLMClient
from ..qa_models import IntentType
from ..text_utils import normalize_text
from .chat_memory import ConversationMemory
from .prompts import INTENT_CLASSIFIER_PROMPT


class SmartRouter:
    """Classifies user message intent and routes to the appropriate handler."""

    # Symptom-related keywords (Chinese + English)
    SYMPTOM_KEYWORDS: set = {
        # Chinese symptom descriptors
        "症状", "难受", "疼", "痛", "发烧", "咳嗽", "头晕", "胸闷",
        "不适", "不舒服", "恶心", "呕吐", "腹泻", "便秘", "失眠",
        "乏力", "疲劳", "没精神", "胃口不好", "没食欲", "瘦了",
        "胖了", "肿胀", "麻木", "刺痛", "痒", "皮疹", "红斑",
        "出血", "淤青", "呼吸困难", "喘不上气", "心跳快", "心慌",
        "拉伤", "扭伤", "关节", "肌肉", "腰痛", "背痛", "脖子",
        # Action verbs indicating symptom reporting
        "得了", "是不是", "可能是什么", "帮我分析", "帮我看看",
        "我最近", "我这两天", "我这两周", "我这几天", "我老是",
        "我一直", "我经常", "我总是", "我开始", "我出现了",
        # English symptom keywords
        "symptom", "pain", "hurt", "feel", "diagnose", "ache",
    }

    # General medical question keywords
    MEDICAL_QUESTION_KEYWORDS: set = {
        "是什么", "为什么", "怎么办", "怎么治疗", "注意事项",
        "饮食", "忌口", "能不能吃", "可以吃", "不能吃",
        "是什么病", "什么意思", "解释", "科普", "定义",
        "药物", "用药", "副作用", "剂量", "怎么吃",
        "检查", "化验", "指标", "偏高", "偏低", "正常值",
        "预防", "保健", "养生", "锻炼", "运动建议",
        "会传染吗", "遗传吗", "能治愈吗", "严重吗",
        "疫苗", "筛查", "体检",
    }

    # Greeting patterns
    GREETING_PATTERNS = [
        r"^(你好|您好|hi|hello|嗨|在吗|在不在)[\s!！。.]*$",
        r"^(早上好|下午好|晚上好|早|晚安)[\s!！。.]*$",
        r"^(谢谢|感谢|多谢|谢了)[\s!！。.]*$",
    ]

    # Minimum length for symptom classification (to avoid false positives)
    MIN_SYMPTOM_LENGTH = 10

    def __init__(self, llm_client: Optional[TongyiLLMClient] = None):
        self.llm_client = llm_client

    def classify(
        self,
        user_input: str,
        memory: Optional[ConversationMemory] = None,
    ) -> IntentType:
        """Classify the user message intent.

        Args:
            user_input: The raw user message text.
            memory: Optional conversation memory for context.

        Returns:
            The classified IntentType.
        """
        text = user_input.strip()
        if not text:
            return IntentType.UNKNOWN

        normalized = normalize_text(text)
        text_length = len(text)

        # Pass 1: Greeting check (short messages with greeting patterns)
        if text_length < 15:
            for pattern in self.GREETING_PATTERNS:
                if re.match(pattern, text, re.IGNORECASE):
                    return IntentType.GREETING

        # Pass 1: Symptom description check
        symptom_score = self._keyword_score(normalized, self.SYMPTOM_KEYWORDS)
        if symptom_score >= 3 and text_length >= self.MIN_SYMPTOM_LENGTH:
            return IntentType.SYMPTOM_DESCRIPTION

        # Pass 1: General medical question check
        question_score = self._keyword_score(normalized, self.MEDICAL_QUESTION_KEYWORDS)
        if question_score >= 1:
            return IntentType.GENERAL_MEDICAL

        # Pass 1: Follow-up detection (references to previous conversation)
        if memory and self._is_follow_up(normalized, memory):
            return IntentType.FOLLOW_UP

        # Pass 2: If still ambiguous, use heuristics based on length and content
        if text_length >= 20:
            # Longer descriptions with some keyword hits → likely symptoms
            if symptom_score >= 1:
                return IntentType.SYMPTOM_DESCRIPTION
            # Long text without clear keywords → treat as symptom description
            if text_length >= 40 and "?" not in text and "？" not in text:
                return IntentType.SYMPTOM_DESCRIPTION

        # Pass 2: LLM-based classification for ambiguous cases (optional)
        if self.llm_client and self.llm_client.enabled and text_length >= 10:
            llm_intent = self._llm_classify(text)
            if llm_intent:
                return llm_intent

        # Default: treat as general medical question
        if "?" in text or "？" in text or "什么" in normalized:
            return IntentType.GENERAL_MEDICAL

        return IntentType.GENERAL_MEDICAL

    @staticmethod
    def _keyword_score(normalized_text: str, keyword_set: set) -> int:
        """Count how many keywords from the set appear in the text."""
        score = 0
        for keyword in keyword_set:
            if normalize_text(keyword) in normalized_text:
                score += 1
        return score

    @staticmethod
    def _is_follow_up(normalized_text: str, memory: ConversationMemory) -> bool:
        """Check if the message is a follow-up to a previous interaction."""
        follow_up_indicators = {
            "那", "然后", "还有", "另外", "再问", "追问",
            "刚才", "前面", "你说的", "上面", "上一个",
            "这个病", "那个药", "怎么办",
        }
        if any(indicator in normalized_text for indicator in follow_up_indicators):
            return memory.message_count >= 2
        return False

    def _llm_classify(self, text: str) -> Optional[IntentType]:
        """Use LLM for intent classification of ambiguous messages."""
        try:
            result = self.llm_client.chat(
                system_prompt=INTENT_CLASSIFIER_PROMPT,
                user_prompt=f"用户消息: {text}\n\n请分类:",
                temperature=0.0,
                max_tokens=30,
            )
            if result:
                result = result.strip().lower()
                for intent in IntentType:
                    if intent.value in result:
                        return intent
        except Exception:
            pass
        return None
