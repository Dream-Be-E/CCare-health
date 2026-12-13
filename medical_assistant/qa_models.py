"""Chat and Q&A data models for the medical consultation feature."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class IntentType(str, Enum):
    """Classification of user message intent."""

    SYMPTOM_DESCRIPTION = "symptom_description"  # → trigger diagnostic pipeline
    GENERAL_MEDICAL = "general_medical"  # → Q&A with KB RAG
    GREETING = "greeting"  # → simple hello/welcome
    FOLLOW_UP = "follow_up"  # → context-aware follow-up
    UNKNOWN = "unknown"  # → fallback to general Q&A


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ChatMessage(BaseModel):
    """A single message in a chat conversation."""

    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    intent_type: Optional[IntentType] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ChatSession(BaseModel):
    """A complete chat session with message history."""

    session_id: str
    messages: List[ChatMessage] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    patient_context: Dict[str, Any] = Field(default_factory=dict)
    last_diagnosis_id: Optional[str] = None  # reference to last PredictionOutput

    @property
    def message_count(self) -> int:
        return len(self.messages)

    @property
    def last_user_message(self) -> Optional[ChatMessage]:
        for msg in reversed(self.messages):
            if msg.role == MessageRole.USER:
                return msg
        return None

    @property
    def last_assistant_message(self) -> Optional[ChatMessage]:
        for msg in reversed(self.messages):
            if msg.role == MessageRole.ASSISTANT:
                return msg
        return None


class QAResponse(BaseModel):
    """Response from the medical Q&A system."""

    content: str
    intent_type: IntentType
    disclaimer: str = (
        "以上信息仅供参考，不能替代专业医疗建议。"
        "如有健康问题，请咨询执业医师。"
    )
    sources: List[str] = Field(default_factory=list)
    # For SYMPTOM_DESCRIPTION intent, may include diagnostic results
    diagnostic_result: Optional[Dict[str, Any]] = None
    suggestions: List[str] = Field(default_factory=list)

    @property
    def full_response(self) -> str:
        """Return the full response with disclaimer appended."""
        parts = [self.content]
        sources = [source for source in self.sources if source not in self.content]
        if sources:
            parts.append("\n\n📚 参考来源：")
            for src in sources[:3]:
                parts.append(f"- {src}")
        parts.append(f"\n\n⚠️ {self.disclaimer}")
        return "\n".join(parts)
