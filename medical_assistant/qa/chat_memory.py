"""Conversation memory with sliding window for multi-turn chat.

Uses Streamlit session_state for persistence across reruns.
Maintains a size-capped message history with format conversion for LLM context.
"""

import logging
import math
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional

from ..qa_models import ChatMessage, IntentType, MessageRole

logger = logging.getLogger(__name__)

# Default max turns to keep in memory
DEFAULT_MAX_TURNS = 20
# Default context window size for LLM prompts
DEFAULT_CONTEXT_WINDOW = 10


def _copy_json(value: Any, *, allow_tuples: bool = False) -> Any:
    """Copy plain JSON data without encoding bytes or arbitrary Python objects."""
    ancestors = set()

    def clone(item: Any) -> Any:
        if item is None or type(item) in (str, bool, int):
            return item
        if type(item) is float and math.isfinite(item):
            return item
        is_array = type(item) is list or (allow_tuples and type(item) is tuple)
        is_object = type(item) is dict and all(type(key) is str for key in item)
        if not (is_array or is_object):
            raise ValueError("Conversation snapshots only support finite, plain JSON values")
        identity = id(item)
        if identity in ancestors:
            raise ValueError("Conversation snapshots cannot contain circular references")
        ancestors.add(identity)
        try:
            return [clone(child) for child in item] if is_array else {
                key: clone(child) for key, child in item.items()
            }
        finally:
            ancestors.remove(identity)

    try:
        return clone(value)
    except RecursionError as exc:
        raise ValueError("Conversation snapshot nesting is too deep") from exc


def _valid_timestamp(value: Any) -> bool:
    if type(value) is not str or not value:
        return False
    try:
        datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        return False
    return True


class ConversationMemory:
    """Sliding-window conversation memory backed by Streamlit session_state.

    Usage:
        memory = ConversationMemory(st.session_state)
        memory.add_user_message("我头痛")
        memory.add_assistant_message("请问您的头痛持续多久了？")
        context = memory.get_context_window(5)
    """

    # session_state key
    STATE_KEY = "qa_conversation_memory"

    def __init__(
        self,
        session_state: object,
        max_turns: int = DEFAULT_MAX_TURNS,
        session_id: str = "",
    ):
        self._state = session_state
        self._max_turns = max_turns
        self._init_state(session_id)

    def _init_state(self, session_id: str) -> None:
        """Initialize or restore memory from session state."""
        if not hasattr(self._state, self.STATE_KEY):
            setattr(self._state, self.STATE_KEY, {
                "session_id": session_id or self._generate_session_id(),
                "messages": deque(maxlen=self._max_turns),
                "created_at": datetime.utcnow().isoformat(),
                "diagnosis_cache": None,  # last PredictionOutput dict
                "patient_info": {},  # accumulated patient info
            })

    def _get_data(self) -> Dict[str, Any]:
        """Get the underlying session state data dict."""
        if not hasattr(self._state, self.STATE_KEY):
            self._init_state("")
        return getattr(self._state, self.STATE_KEY)

    @staticmethod
    def _generate_session_id() -> str:
        from uuid import uuid4
        return f"qa_{uuid4().hex[:8]}"

    @property
    def session_id(self) -> str:
        return self._get_data()["session_id"]

    @property
    def messages(self) -> List[ChatMessage]:
        """All messages currently in memory (as a list)."""
        return list(self._get_data()["messages"])

    @property
    def message_count(self) -> int:
        return len(self._get_data()["messages"])

    @property
    def diagnosis_cache(self) -> Optional[Dict[str, Any]]:
        """Cached result from the last diagnostic run."""
        return self._get_data().get("diagnosis_cache")

    @diagnosis_cache.setter
    def diagnosis_cache(self, value: Optional[Dict[str, Any]]) -> None:
        self._get_data()["diagnosis_cache"] = value

    @property
    def patient_info(self) -> Dict[str, Any]:
        """Accumulated patient demographic/context info."""
        return self._get_data().get("patient_info", {})

    def update_patient_info(self, **kwargs: Any) -> None:
        """Update accumulated patient info."""
        info = self._get_data().get("patient_info", {})
        info.update(kwargs)
        self._get_data()["patient_info"] = info

    def export_state(self) -> Dict[str, Any]:
        """Return an independent JSON snapshot; attachment bodies belong elsewhere.

        Only the bounded message window is exported. This does not establish an
        account owner: callers must isolate storage and authorize restoration.
        """
        data = self._get_data()
        messages = []
        for message in data["messages"]:
            # Pydantic v2 and v1 both support a Python dump. Validate JSON values
            # ourselves so model encoders cannot silently turn bytes into text.
            payload = message.model_dump() if hasattr(message, "model_dump") else message.dict()
            payload["role"] = message.role.value
            payload["timestamp"] = message.timestamp.isoformat()
            payload["intent_type"] = message.intent_type.value if message.intent_type else None
            messages.append(payload)
        return _copy_json({
            "session_id": data["session_id"],
            "messages": messages,
            "created_at": data["created_at"],
            "updated_at": data.get("updated_at", data["created_at"]),
            "patient_info": data.get("patient_info", {}),
            "diagnosis_cache": data.get("diagnosis_cache"),
        }, allow_tuples=True)

    def restore_state(self, snapshot: Dict[str, Any]) -> None:
        """Atomically restore a validated snapshot, skipping invalid messages.

        The receiving memory's size limit applies even when a snapshot contains
        more messages. Invalid top-level data raises ValueError without changing
        current memory. Snapshot ownership must be checked by the caller.
        """
        required = {
            "session_id", "messages", "created_at", "updated_at",
            "patient_info", "diagnosis_cache",
        }
        if type(snapshot) is not dict or not required.issubset(snapshot):
            raise ValueError("Invalid conversation snapshot structure")
        if (
            type(snapshot["session_id"]) is not str or not snapshot["session_id"].strip()
            or type(snapshot["messages"]) is not list
            or not _valid_timestamp(snapshot["created_at"])
            or not _valid_timestamp(snapshot["updated_at"])
            or type(snapshot["patient_info"]) is not dict
            or (snapshot["diagnosis_cache"] is not None and type(snapshot["diagnosis_cache"]) is not dict)
        ):
            raise ValueError("Invalid conversation snapshot fields")

        restored = _copy_json({key: snapshot[key] for key in required if key != "messages"})
        messages = deque(maxlen=self._max_turns)
        for raw_message in snapshot["messages"]:
            try:
                payload = _copy_json(raw_message)
                if (
                    type(payload) is not dict
                    or type(payload.get("role")) is not str
                    or type(payload.get("content")) is not str
                    or not _valid_timestamp(payload.get("timestamp"))
                    or type(payload.get("metadata", {})) is not dict
                    or (payload.get("intent_type") is not None and type(payload["intent_type"]) is not str)
                ):
                    raise ValueError("Invalid message fields")
                message = (
                    ChatMessage.model_validate(payload)
                    if hasattr(ChatMessage, "model_validate")
                    else ChatMessage.parse_obj(payload)
                )
            except (ValueError, TypeError):
                logger.warning("Skipping invalid message in conversation snapshot")
                continue
            messages.append(message)
        restored["messages"] = messages
        setattr(self._state, self.STATE_KEY, restored)

    def add_user_message(
        self,
        content: str,
        intent_type: Optional[IntentType] = None,
        **metadata: Any,
    ) -> None:
        """Add a user message to memory."""
        data = self._get_data()
        msg = ChatMessage(
            role=MessageRole.USER,
            content=content,
            intent_type=intent_type,
            metadata=metadata,
        )
        data["messages"].append(msg)
        data["updated_at"] = datetime.utcnow().isoformat()

    def add_assistant_message(
        self,
        content: str,
        intent_type: Optional[IntentType] = None,
        **metadata: Any,
    ) -> None:
        """Add an assistant message to memory."""
        data = self._get_data()
        msg = ChatMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            intent_type=intent_type,
            metadata=metadata,
        )
        data["messages"].append(msg)
        data["updated_at"] = datetime.utcnow().isoformat()

    def get_context_window(
        self,
        turns: int = DEFAULT_CONTEXT_WINDOW,
    ) -> List[ChatMessage]:
        """Get the last N message turns for LLM context."""
        messages = self.messages
        return messages[-turns:] if len(messages) > turns else messages

    def to_prompt_format(self, turns: int = DEFAULT_CONTEXT_WINDOW) -> str:
        """Format recent conversation as a role-labeled text block for LLM prompt.

        Returns:
            A string like:
            User: 我头痛
            Assistant: 请问您头痛持续多久了？
            User: 三天了
        """
        context = self.get_context_window(turns)
        lines: List[str] = []
        for msg in context:
            if msg.role == MessageRole.USER:
                lines.append(f"用户: {msg.content}")
            elif msg.role == MessageRole.ASSISTANT:
                lines.append(f"助手: {msg.content}")
        return "\n".join(lines)

    def get_recent_symptoms(self) -> List[str]:
        """Extract recent symptom descriptions from user messages.

        Scans the last 5 user messages for potential symptom keywords.
        Returns a list of sentences/phrases that might describe symptoms.
        """
        symptoms: List[str] = []
        user_msgs = [
            m for m in self.messages
            if m.role == MessageRole.USER
        ][-5:]

        for msg in user_msgs:
            if msg.intent_type in (IntentType.SYMPTOM_DESCRIPTION, None):
                # Take the message content as symptom text
                text = msg.content.strip()
                if len(text) > 8:  # skip very short messages
                    symptoms.append(text)

        return symptoms

    def get_last_intent(self) -> Optional[IntentType]:
        """Return the intent type of the most recent user message."""
        for msg in reversed(list(self._get_data()["messages"])):
            if msg.role == MessageRole.USER:
                return msg.intent_type
        return None

    def clear(self) -> None:
        """Reset all memory state."""
        data = self._get_data()
        data["messages"] = deque(maxlen=self._max_turns)
        data["diagnosis_cache"] = None
        data["patient_info"] = {}
        data["updated_at"] = datetime.utcnow().isoformat()

    def clear_messages(self) -> None:
        """Clear only messages, preserving patient info and cache."""
        data = self._get_data()
        data["messages"] = deque(maxlen=self._max_turns)
        data["updated_at"] = datetime.utcnow().isoformat()
