"""Exercise the application's real account-memory helpers without running its UI.

Only function definitions and literal constants are compiled from app.py. This
keeps page rendering, environment loading and remote services out of these tests.
"""

import ast
import base64
from copy import deepcopy
from datetime import date, datetime, timedelta
import hashlib
import hmac
import html
import json
import math
import os
from pathlib import Path
import random
import re
import threading
import time
from types import SimpleNamespace

import pytest

from backend.email_auth import normalize_email
from backend.health_record_store import HealthState, HealthStoreConflict, HealthStoreError
from backend.upload_validation import UploadValidationError, validate_image_uploads
from medical_assistant.account_memory import (
    FORM_KEYS,
    archive_images,
    clean_diagnosis_form,
    referenced_attachments,
    restore_images,
    snapshot_digest,
)
from medical_assistant.qa.chat_memory import ConversationMemory
from medical_assistant.qa_models import IntentType, MessageRole, QAResponse


ROOT = Path(__file__).resolve().parents[1]


class FakeState(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    def __setattr__(self, key, value):
        self[key] = value


class FakeStreamlit:
    def __init__(self):
        self.session_state = FakeState()
        self.query_params = {}
        self.notices = []

    def __getattr__(self, kind):
        if kind in {"error", "warning", "info", "success", "caption"}:
            return lambda message, **_kwargs: self.notices.append((kind, message))
        raise AttributeError(kind)


class FakeStore:
    """A detached, revisioned database shared across fresh client instances."""

    def __init__(self, rows=None):
        self.rows = rows if rows is not None else {}
        self.loads = []
        self.saves = []
        self.fail_load = False
        self.fail_save = False

    def load(self, *, email):
        self.loads.append(email)
        if self.fail_load:
            raise HealthStoreError("测试：读取暂时失败")
        state, revision = self.rows.get(email, ({}, 0))
        return HealthState(state=deepcopy(state), revision=revision)

    def save(self, *, email, state, expected_revision):
        self.saves.append((email, deepcopy(state), expected_revision))
        if self.fail_save:
            raise HealthStoreError("测试：保存暂时失败")
        revision = self.rows.get(email, ({}, 0))[1]
        if expected_revision != revision:
            raise HealthStoreConflict(revision)
        # A JSON round trip rejects accidental Python-only values and mirrors
        # the serialization boundary of the database transport.
        persisted = json.loads(json.dumps(state, ensure_ascii=False, allow_nan=False))
        self.rows[email] = (persisted, revision + 1)
        return revision + 1


def app_helpers(store=None, email="alice@example.com"):
    """Load real app logic without executing any top-level app statements."""
    tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    definitions = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    constants = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.decorator_list = []
            definitions.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = value
    st = FakeStreamlit()
    namespace = {
        **constants,
        "st": st,
        "deepcopy": deepcopy,
        "SimpleNamespace": SimpleNamespace,
        "base64": base64,
        "date": date,
        "datetime": datetime,
        "timedelta": timedelta,
        "hashlib": hashlib,
        "hmac": hmac,
        "html": html,
        "json": json,
        "math": math,
        "os": os,
        "Path": Path,
        "random": random,
        "re": re,
        "threading": threading,
        "time": time,
        "normalize_email": normalize_email,
        "ConversationMemory": ConversationMemory,
        "HealthState": HealthState,
        "HealthStoreError": HealthStoreError,
        "HealthStoreConflict": HealthStoreConflict,
        "UploadValidationError": UploadValidationError,
        "validate_image_uploads": validate_image_uploads,
        "FORM_KEYS": FORM_KEYS,
        "archive_images": archive_images,
        "clean_diagnosis_form": clean_diagnosis_form,
        "referenced_attachments": referenced_attachments,
        "restore_images": restore_images,
        "snapshot_digest": snapshot_digest,
        "IntentType": IntentType,
        "MessageRole": MessageRole,
        "QAResponse": QAResponse,
        # These account-storage tests omit desktop integrations. The real
        # Obsidian UI and account boundary are exercised in their own tests.
        "clear_obsidian_session": lambda: None,
        "obsidian_personal_enabled": lambda _account: False,
        "sync_personal_if_enabled": lambda *_args, **_kwargs: None,
        "HEALTH_FOCUS_ORDER": ["步数"],
        "_BACKGROUND_JOB_LOCK": threading.RLock(),
    }
    module = ast.fix_missing_locations(ast.Module(body=definitions, type_ignores=[]))
    exec(compile(module, str(ROOT / "app.py"), "exec"), namespace)
    client = store if store is not None else FakeStore()
    namespace["get_health_record_store"] = lambda: client
    namespace["init_state"]()
    st.session_state.authenticated = True
    st.session_state.auth_email = email
    st.session_state.auth_user_key = hashlib.sha256(email.encode()).hexdigest()[:20]
    return SimpleNamespace(state=st.session_state, st=st, store=client, functions=namespace)


def call(app, function, *args, **kwargs):
    return app.functions[function](*args, **kwargs)


def populate(app):
    call(app, "update_patient_knowledge", age=42, location="上海", medical_history=["高血压"])
    record = {
        "id": "diagnosis-alice",
        "time": "2026-10-27 10:00",
        "symptoms": "头痛两天",
        "result": {"patient_summary": "头痛两天", "potential_diagnoses": [{"name": "待排查"}]},
        "profile": {"age": 42, "location": "上海", "medical_history": ["高血压"]},
        "type": "diagnosis",
    }
    call(app, "_append_local_record", record)
    app.state.diagnosis_result = deepcopy(record["result"])
    app.state.account_diagnosis_form = {"diag_age": 42, "diag_symptom_text": "头痛两天"}
    memory = ConversationMemory(app.state, max_turns=40, session_id="alice-conversation")
    memory.update_patient_info(age=42, medical_history=["高血压"])
    memory.add_user_message("我头痛两天")
    memory.add_assistant_message("请补充有无发热")
    memory.diagnosis_cache = {"summary": "头痛两天"}
    return record, memory.export_state()


def test_saved_account_restores_in_fresh_session_and_store_instance():
    first = app_helpers(email=" ALICE@example.com ")
    assert call(first, "_restore_account_memory") is True
    record, conversation = populate(first)
    assert call(first, "_save_account_memory") is True

    # Closing the browser or restarting the app creates new session/client
    # objects. Only the database rows survive this boundary.
    restarted_store = FakeStore(first.store.rows)
    restored = app_helpers(restarted_store)
    assert call(restored, "_restore_account_memory") is True
    assert restored.state.account_memory_owner == "alice@example.com"
    assert restored.state.diagnosis_records == [record]
    assert restored.state.diagnosis_result["patient_summary"] == "头痛两天"
    assert restored.state.local_knowledge["patient_profile"]["medical_history"] == ["高血压"]
    assert restored.state.account_diagnosis_form["diag_symptom_text"] == "头痛两天"
    assert ConversationMemory(restored.state, max_turns=40).export_state() == conversation
    assert restarted_store.loads == ["alice@example.com"]


def test_referenced_checkup_images_restore_and_unreferenced_images_are_removed():
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    populate(app)
    image = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a5WQAAAAASUVORK5CYII="
    )
    app.state.account_attachments = {}
    references = archive_images(app.state.account_attachments, [image], ["检查.png"])
    app.state.account_diagnosis_form["attachment_ids"] = references
    app.state.account_attachments["unreferenced"] = {"name": "旧图片", "data_base64": "unused"}
    assert call(app, "_save_account_memory") is True
    saved = app.store.rows["alice@example.com"][0]
    assert set(saved["attachments"]) == set(references)
    assert saved["diagnosis_form"]["attachment_ids"] == references

    restored = app_helpers(FakeStore(app.store.rows))
    assert call(restored, "_restore_account_memory") is True
    assert restore_images(restored.state.account_attachments, references) == ([image], ["检查.png"])


def test_form_draft_survives_widget_cleanup_and_a_fresh_session():
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    app.state.diag_age = 53
    app.state.diag_symptom_text = "间歇咳嗽三天"
    app.state.diag_checkup = "检查结果待补充"
    call(app, "_capture_diagnosis_form")
    assert call(app, "_save_account_memory") is True

    for key in list(app.state):
        if key.startswith("diag_"):
            app.state.pop(key)
    call(app, "_restore_diagnosis_form")
    assert app.state.diag_symptom_text == "间歇咳嗽三天"

    restored = app_helpers(FakeStore(app.store.rows))
    assert call(restored, "_restore_account_memory") is True
    call(restored, "_restore_diagnosis_form")
    assert restored.state.diag_age == 53
    assert restored.state.diag_symptom_text == "间歇咳嗽三天"
    assert restored.state.diag_checkup == "检查结果待补充"


def test_repeated_page_reruns_do_not_read_or_write_unchanged_account_state():
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    populate(app)
    assert call(app, "_save_account_memory") is True
    revision = app.state.account_memory_revision
    for _ in range(3):
        assert call(app, "_restore_account_memory") is True
        assert call(app, "_save_account_memory") is True
    assert app.store.loads == ["alice@example.com"]
    assert len(app.store.saves) == 1
    assert app.state.account_memory_revision == revision


def test_invalid_conversation_cannot_partially_replace_local_account_data():
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    populate(app)
    assert call(app, "_save_account_memory") is True
    app.store.rows["alice@example.com"][0]["conversation"]["created_at"] = "invalid date"
    restored = app_helpers(FakeStore(app.store.rows))
    restored.state.local_knowledge = {"patient_profile": {"age": 99}, "inquiry_records": []}

    assert call(restored, "_restore_account_memory") is False
    assert restored.state.account_memory_loaded is False
    assert restored.state.local_knowledge["patient_profile"] == {"age": 99}
    assert restored.state.diagnosis_records == []
    assert call(restored, "_save_account_memory") is False
    assert restored.store.saves == []


def test_switching_accounts_clears_private_memory_and_form_values():
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    populate(app)
    app.state.diag_symptom_text = "Alice 私人症状"
    app.state.diag_unsubmitted_private_field = "Alice 草稿"
    app.state.delete_account_health_confirm = True
    assert call(app, "_save_account_memory") is True

    app.state.auth_email = "bob@example.com"
    app.state.auth_user_key = "b" * 20
    assert call(app, "_restore_account_memory") is True
    assert app.state.account_memory_owner == "bob@example.com"
    assert app.state.diagnosis_records == []
    assert app.state.diagnosis_result is None
    assert app.state.get("local_knowledge", {}).get("patient_profile", {}) == {}
    assert app.state.get("account_diagnosis_form", {}).get("diag_symptom_text", "") == ""
    assert "diag_unsubmitted_private_field" not in app.state
    assert app.state.get("diag_symptom_text", "") != "Alice 私人症状"
    assert not app.state.get("delete_account_health_confirm", False)
    assert ConversationMemory(app.state, max_turns=40).messages == []

    assert call(app, "_save_account_memory") is True
    alice = app_helpers(FakeStore(app.store.rows))
    assert call(alice, "_restore_account_memory") is True
    assert alice.state.diagnosis_records[0]["id"] == "diagnosis-alice"


def test_logout_removes_session_state_without_saving_an_empty_database():
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    populate(app)
    assert call(app, "_save_account_memory") is True
    before = deepcopy(app.store.rows)
    writes = len(app.store.saves)

    call(app, "_logout_current_user")
    assert app.state.authenticated is False
    assert not app.state.get("qa_conversation_memory")
    assert not app.state.get("account_memory_owner")
    assert app.state.diagnosis_records == []
    assert call(app, "_save_account_memory") is False
    assert len(app.store.saves) == writes
    assert app.store.rows == before


def test_clear_records_is_persisted_and_does_not_restore_deleted_reports():
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    populate(app)
    assert call(app, "_save_account_memory") is True
    assert call(app, "_clear_session_records") is True

    restored = app_helpers(FakeStore(app.store.rows))
    assert call(restored, "_restore_account_memory") is True
    assert restored.state.diagnosis_records == []
    assert restored.state.local_knowledge.get("inquiry_records", []) == []
    assert restored.state.diagnosis_result is None
    assert restored.state.local_knowledge["patient_profile"]["age"] == 42


def test_failed_save_preserves_unsaved_changes_and_retries_same_revision():
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    populate(app)
    assert call(app, "_save_account_memory") is True
    revision = app.state.account_memory_revision
    digest = app.state.account_memory_digest
    app.state.local_knowledge["patient_profile"]["age"] = 43
    app.store.fail_save = True

    assert call(app, "_save_account_memory") is False
    assert app.state.account_memory_revision == revision
    assert app.state.account_memory_digest == digest
    assert app.state.account_memory_error
    assert app.state.local_knowledge["patient_profile"]["age"] == 43
    assert app.store.rows["alice@example.com"][0]["patient_profile"]["age"] == 42

    app.store.fail_save = False
    assert call(app, "_save_account_memory") is True
    assert app.state.account_memory_revision == revision + 1
    assert app.state.account_memory_digest != digest
    assert not app.state.account_memory_error
    assert app.store.rows["alice@example.com"][0]["patient_profile"]["age"] == 43


def test_failed_logout_preserves_unsaved_data_until_explicit_forced_logout():
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    populate(app)
    assert call(app, "_save_account_memory") is True
    persisted = deepcopy(app.store.rows)
    app.state.local_knowledge["patient_profile"]["age"] = 43
    app.store.fail_save = True
    before = call(app, "_account_memory_snapshot")

    call(app, "_logout_current_user")
    assert app.state.authenticated is True
    assert app.state.account_logout_pending is True
    assert app.state.account_memory_error
    assert call(app, "_account_memory_snapshot") == before
    assert app.store.rows == persisted

    call(app, "_logout_current_user", force=True)
    assert app.state.authenticated is False
    assert not app.state.get("account_logout_pending", False)
    assert not app.state.get("qa_conversation_memory")
    assert app.state.get("local_knowledge", {}).get("patient_profile", {}) == {}
    assert app.state.diagnosis_records == []
    assert app.store.rows == persisted


def test_reverting_failed_changes_to_saved_baseline_clears_the_error_without_a_write():
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    populate(app)
    assert call(app, "_save_account_memory") is True
    baseline_digest = app.state.account_memory_digest
    revision = app.state.account_memory_revision
    app.state.local_knowledge["patient_profile"]["age"] = 43
    app.store.fail_save = True
    assert call(app, "_save_account_memory") is False
    assert app.state.account_memory_error
    writes = len(app.store.saves)

    app.state.local_knowledge["patient_profile"]["age"] = 42
    assert call(app, "_save_account_memory") is True
    assert app.state.account_memory_error == ""
    assert app.state.account_memory_digest == baseline_digest
    assert app.state.account_memory_revision == revision
    assert len(app.store.saves) == writes


def test_first_empty_remote_load_does_not_mark_existing_local_data_as_saved():
    app = app_helpers()
    record, conversation = populate(app)
    assert app.store.rows == {}
    assert call(app, "_restore_account_memory") is True
    assert app.state.diagnosis_records == [record]
    assert ConversationMemory(app.state, max_turns=40).export_state() == conversation

    assert call(app, "_save_account_memory") is True
    assert len(app.store.saves) == 1
    saved, revision = app.store.rows["alice@example.com"]
    assert revision == 1
    assert saved["patient_profile"]["age"] == 42
    assert saved["diagnosis_records"] == [record]
    assert saved["conversation"] == conversation


def test_failed_restore_never_saves_temporary_state_over_existing_history():
    seeded = app_helpers()
    assert call(seeded, "_restore_account_memory") is True
    populate(seeded)
    assert call(seeded, "_save_account_memory") is True
    store = FakeStore(seeded.store.rows)
    store.fail_load = True
    app = app_helpers(store)
    before = deepcopy(store.rows)

    assert call(app, "_restore_account_memory") is False
    assert not app.state.account_memory_loaded
    assert app.state.account_memory_error
    call(app, "update_patient_knowledge", age=99)
    assert call(app, "_save_account_memory") is False
    assert store.saves == []
    assert store.rows == before

    store.fail_load = False
    app.state.account_memory_load_attempted = False  # The page's explicit retry action.
    assert call(app, "_restore_account_memory") is True
    assert app.state.local_knowledge["patient_profile"]["age"] == 42
    assert app.state.diagnosis_records[0]["id"] == "diagnosis-alice"


def test_concurrent_session_conflict_saves_current_page_without_reloading():
    store = FakeStore()
    first = app_helpers(store)
    second = app_helpers(FakeStore(store.rows))
    assert call(first, "_restore_account_memory") is True
    assert call(second, "_restore_account_memory") is True
    populate(first)
    assert call(first, "_save_account_memory") is True
    populate(second)
    call(second, "update_patient_knowledge", age=99)
    second.state.account_diagnosis_form.update(diag_age=99, diag_symptom_text="本页最新填写的症状")
    current = call(second, "_account_memory_snapshot")
    assert call(second, "_save_account_memory") is True
    assert second.state.account_memory_conflict is False
    assert second.state.account_memory_error == ""
    assert second.state.account_memory_revision == 2
    assert store.rows["alice@example.com"] == (current, 2)
    assert call(second, "_account_memory_snapshot") == current
    assert second.store.loads == ["alice@example.com"]

    # Unchanged reruns in either page must not undo the latest saved inputs.
    writes = len(second.store.saves)
    assert call(second, "_save_account_memory") is True
    assert call(first, "_save_account_memory") is True
    assert len(second.store.saves) == writes
    assert store.rows["alice@example.com"] == (current, 2)

    reopened = app_helpers(FakeStore(store.rows))
    assert call(reopened, "_restore_account_memory") is True
    assert call(reopened, "_account_memory_snapshot") == current


def test_save_retries_multiple_version_races_with_the_same_current_contents(monkeypatch):
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    populate(app)
    current = call(app, "_account_memory_snapshot")
    save = app.store.save
    races_remaining = 2

    def racing_save(**kwargs):
        nonlocal races_remaining
        if races_remaining:
            state, revision = app.store.rows.get(kwargs["email"], ({}, 0))
            app.store.rows[kwargs["email"]] = (state, revision + 1)
            races_remaining -= 1
        return save(**kwargs)

    monkeypatch.setattr(app.store, "save", racing_save)
    assert call(app, "_save_account_memory") is True
    assert app.store.rows["alice@example.com"] == (current, 3)
    assert call(app, "_account_memory_snapshot") == current
    assert app.store.loads == ["alice@example.com"]
    assert not app.state.account_memory_error


def test_persistent_version_races_preserve_current_inputs_and_allow_retry(monkeypatch):
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    populate(app)
    assert call(app, "_save_account_memory") is True
    revision = app.state.account_memory_revision
    digest = app.state.account_memory_digest
    app.state.account_diagnosis_form["diag_symptom_text"] = "冲突期间保留的当前输入"
    current = call(app, "_account_memory_snapshot")
    save = app.store.save

    def racing_save(**kwargs):
        state, remote_revision = app.store.rows[kwargs["email"]]
        app.store.rows[kwargs["email"]] = (state, remote_revision + 1)
        return save(**kwargs)

    monkeypatch.setattr(app.store, "save", racing_save)
    writes = len(app.store.saves)
    assert call(app, "_save_account_memory") is False
    assert len(app.store.saves) - writes == 3
    assert call(app, "_account_memory_snapshot") == current
    assert app.state.account_memory_revision == revision
    assert app.state.account_memory_digest == digest
    assert "当前填写已保留" in app.state.account_memory_error

    monkeypatch.setattr(app.store, "save", save)
    assert call(app, "_save_account_memory") is True
    assert app.store.rows["alice@example.com"][0] == current
    assert app.state.account_memory_conflict is False
    assert app.state.account_memory_error == ""


def test_failed_conflict_retry_preserves_unsaved_inputs_and_saved_revision(monkeypatch):
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    populate(app)
    assert call(app, "_save_account_memory") is True
    revision = app.state.account_memory_revision
    digest = app.state.account_memory_digest
    state, remote_revision = app.store.rows["alice@example.com"]
    app.store.rows["alice@example.com"] = (state, remote_revision + 1)
    app.state.account_diagnosis_form["diag_symptom_text"] = "保存失败也保留本页输入"
    current = call(app, "_account_memory_snapshot")
    save = app.store.save

    def unavailable_on_retry(**kwargs):
        if kwargs["expected_revision"] == app.store.rows[kwargs["email"]][1]:
            raise HealthStoreError("测试：保存暂时失败")
        return save(**kwargs)

    monkeypatch.setattr(app.store, "save", unavailable_on_retry)
    assert call(app, "_save_account_memory") is False
    assert call(app, "_account_memory_snapshot") == current
    assert app.state.account_memory_revision == revision
    assert app.state.account_memory_digest == digest
    assert app.state.account_memory_error

    monkeypatch.setattr(app.store, "save", save)
    assert call(app, "_save_account_memory") is True
    assert app.store.rows["alice@example.com"][0] == current
    assert app.state.account_memory_error == ""


def test_previous_conflict_flag_does_not_block_saving_the_current_page():
    app = app_helpers()
    assert call(app, "_restore_account_memory") is True
    populate(app)
    assert call(app, "_save_account_memory") is True
    current = call(app, "_account_memory_snapshot")
    app.store.rows["alice@example.com"] = ({"schema_version": 1}, 2)
    app.state.account_memory_conflict = True
    app.state.account_memory_error = "之前的版本冲突"

    assert call(app, "_save_account_memory") is True
    assert app.store.rows["alice@example.com"] == (current, 3)
    assert app.state.account_memory_conflict is False
    assert app.state.account_memory_error == ""


def test_explicit_account_deletion_retries_a_concurrent_update():
    store = FakeStore()
    first = app_helpers(store)
    second = app_helpers(FakeStore(store.rows))
    assert call(first, "_restore_account_memory") is True
    assert call(second, "_restore_account_memory") is True
    populate(first)
    assert call(first, "_save_account_memory") is True

    assert call(second, "_delete_account_health_data") is True
    assert store.rows["alice@example.com"][1] == 2
    assert store.rows["alice@example.com"][0]["patient_profile"] == {}
    assert store.rows["alice@example.com"][0]["diagnosis_records"] == []
    assert store.rows["alice@example.com"][0]["conversation"] is None
    assert not second.state.account_memory_error


@pytest.mark.parametrize("kind", ["diagnosis", "chat"])
def test_completed_old_account_jobs_cannot_modify_new_account(kind):
    app = app_helpers(email="bob@example.com")
    assert call(app, "_restore_account_memory") is True
    memory = ConversationMemory(app.state, max_turns=40)
    before = call(app, "_account_memory_snapshot")
    app.state[f"{kind}_job"] = {
        "id": "old-alice-job",
        "kind": kind,
        "owner_email": "alice@example.com",
        "status": "done",
        "persisted": False,
        "payload": {"symptom_text": "Alice 私人症状", "prompt": "Alice 私人追问"},
        "result": {"patient_summary": "Alice 私人报告"} if kind == "diagnosis"
        else QAResponse(content="Alice 私人回答", intent_type=IntentType.GENERAL_MEDICAL),
    }
    if kind == "diagnosis":
        call(app, "_persist_diagnosis_job")
    else:
        call(app, "_persist_chat_job", memory, "上海")

    assert call(app, "_account_memory_snapshot") == before
    assert memory.messages == []
    assert app.store.saves == []
