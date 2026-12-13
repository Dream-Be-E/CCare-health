import copy
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from medical_assistant.qa.chat_memory import ConversationMemory
from medical_assistant.qa_models import ChatMessage, IntentType, MessageRole


def make_memory(max_turns=40, session_id="test-chat"):
    return ConversationMemory(SimpleNamespace(), max_turns=max_turns, session_id=session_id)


def populated_memory():
    memory = make_memory()
    memory.update_patient_info(age=42, medical_history=["青霉素过敏"], context={"city": "上海"})
    memory.diagnosis_cache = {"diseases": [{"name": "偏头痛", "probability": 0.7}]}
    memory.add_user_message(
        "头痛持续三天", intent_type=IntentType.SYMPTOM_DESCRIPTION,
        images=[("report.png", "...")], attachment_refs=[{"id": "attachment-1"}],
    )
    memory.add_assistant_message("建议补充症状", suggestions=["有发热吗？"])
    memory.messages[0].timestamp = datetime(2026, 10, 27, 6, 5, 4, 123456, tzinfo=timezone.utc)
    return memory


def test_snapshot_round_trip_preserves_complete_messages_and_context():
    original = populated_memory()
    snapshot = original.export_state()
    # This is the same encoding boundary used by ordinary JSON file stores.
    encoded = json.dumps(snapshot, ensure_ascii=False, allow_nan=False)
    restored = make_memory(session_id="temporary")
    restored.restore_state(json.loads(encoded))

    assert restored.export_state() == snapshot
    assert restored.session_id == "test-chat"
    assert isinstance(restored.messages[0], ChatMessage)
    assert restored.messages[0].role is MessageRole.USER
    assert restored.messages[0].intent_type is IntentType.SYMPTOM_DESCRIPTION
    assert restored.messages[0].timestamp == original.messages[0].timestamp
    assert restored.messages[0].metadata["images"] == [["report.png", "..."]]
    assert restored.patient_info["medical_history"] == ["青霉素过敏"]
    assert restored.diagnosis_cache["diseases"][0]["name"] == "偏头痛"


def test_both_export_and_restore_obey_receiving_message_limit():
    original = make_memory(max_turns=4)
    for index in range(7):
        original.add_user_message(str(index))
    snapshot = original.export_state()
    assert [message["content"] for message in snapshot["messages"]] == ["3", "4", "5", "6"]

    restored = make_memory(max_turns=2)
    restored.restore_state(snapshot)
    assert [message.content for message in restored.messages] == ["5", "6"]
    restored.add_assistant_message("new")
    assert [message.content for message in restored.messages] == ["6", "new"]


def test_restore_skips_bad_messages_but_keeps_valid_neighbors():
    snapshot = populated_memory().export_state()
    good = snapshot["messages"][0]
    bad_messages = [
        None,
        "message",
        {**good, "role": "intruder"},
        {**good, "timestamp": "not-a-date"},
        {**good, "content": 7},
        {**good, "intent_type": "not-an-intent"},
        {**good, "metadata": ["not", "a", "dict"]},
        {**good, "metadata": {"bytes": b"not-json"}},
        {**good, "metadata": {"score": float("nan")}},
        {"role": "user", "content": "missing timestamp"},
    ]
    snapshot["messages"][1:1] = bad_messages
    restored = make_memory()
    restored.restore_state(snapshot)
    assert [message.content for message in restored.messages] == ["头痛持续三天", "建议补充症状"]


@pytest.mark.parametrize("replacement", [
    None,
    [],
    {},
    {"session_id": ""},
    {"session_id": 1},
    {"messages": {}},
    {"created_at": "not-a-date"},
    {"updated_at": None},
    {"patient_info": []},
    {"patient_info": {"binary": b"private"}},
    {"patient_info": {1: "non-string key"}},
    {"patient_info": {"number": float("inf")}},
    {"diagnosis_cache": []},
    {"diagnosis_cache": {"object": object()}},
])
def test_invalid_top_level_state_is_rejected_without_changing_memory(replacement):
    memory = populated_memory()
    before = memory.export_state()
    if type(replacement) is dict and replacement:
        candidate = {**before, **replacement}
    else:
        candidate = replacement
    with pytest.raises(ValueError):
        memory.restore_state(candidate)
    assert memory.export_state() == before


def test_snapshots_and_separate_memory_instances_do_not_share_mutable_values():
    original = populated_memory()
    snapshot = original.export_state()
    pristine = copy.deepcopy(snapshot)
    first = make_memory()
    second = make_memory()
    first.restore_state(snapshot)
    second.restore_state(snapshot)

    snapshot["patient_info"]["medical_history"].append("snapshot change")
    snapshot["messages"][0]["metadata"]["attachment_refs"][0]["id"] = "changed"
    snapshot["diagnosis_cache"]["diseases"][0]["name"] = "snapshot change"
    first.patient_info["context"]["city"] = "first change"
    first.messages[0].metadata["attachment_refs"].append({"id": "first-only"})
    first.diagnosis_cache["diseases"][0]["name"] = "first change"

    assert original.export_state() == pristine
    assert second.export_state() == pristine


def test_initial_state_and_existing_clear_semantics_survive_round_trip():
    empty = make_memory()
    empty_snapshot = empty.export_state()
    assert empty_snapshot["updated_at"] == empty_snapshot["created_at"]
    restored = make_memory()
    restored.restore_state(empty_snapshot)
    assert restored.export_state() == empty_snapshot

    memory = populated_memory()
    identity = (memory.session_id, memory.export_state()["created_at"])
    memory.clear_messages()
    assert memory.messages == []
    assert memory.patient_info["age"] == 42
    assert memory.diagnosis_cache is not None
    memory.clear()
    snapshot = memory.export_state()
    assert snapshot["messages"] == []
    assert snapshot["patient_info"] == {}
    assert snapshot["diagnosis_cache"] is None
    assert (snapshot["session_id"], snapshot["created_at"]) == identity


@pytest.mark.parametrize("unsafe", [b"binary attachment", object(), float("nan")])
def test_export_never_implicitly_serializes_non_json_metadata(unsafe):
    memory = make_memory()
    memory.add_user_message("test", unsafe=unsafe)
    with pytest.raises(ValueError):
        memory.export_state()


def test_restore_rejects_circular_profile_without_replacing_current_state():
    memory = populated_memory()
    before = memory.export_state()
    snapshot = copy.deepcopy(before)
    profile = snapshot["patient_info"]
    profile["cycle"] = profile
    with pytest.raises(ValueError, match="circular"):
        memory.restore_state(snapshot)
    assert memory.export_state() == before
