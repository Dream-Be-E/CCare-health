"""Browser-session and navigation regressions for the saved health archive."""

import base64
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from backend.health_record_store import HealthState, HealthStoreConflict, HealthStoreError
from medical_assistant.account_memory import archive_images
from medical_assistant.qa.chat_memory import ConversationMemory


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def account_store(monkeypatch):
    """Share only database rows across AppTests; every other session is fresh."""
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("ENABLE_WEB_SEARCH", "0")
    monkeypatch.setattr("medical_assistant.config.TONGYI_API_KEY", "")
    monkeypatch.setattr("medical_assistant.config.ENABLE_WEB_SEARCH", False)

    class Store:
        def __init__(self):
            self.rows = {}

        def load(self, *, email):
            state, revision = self.rows.get(email, ({}, 0))
            return HealthState(state=deepcopy(state), revision=revision)

        def save(self, *, email, state, expected_revision):
            revision = self.rows.get(email, ({}, 0))[1]
            if revision != expected_revision:
                raise HealthStoreConflict(revision)
            self.rows[email] = (deepcopy(state), revision + 1)
            return revision + 1

    store = Store()
    monkeypatch.setattr("backend.health_record_store.SupabaseHealthRecordStore", lambda: store)
    return store


def signed_in(module, email="alice@example.com"):
    app = AppTest.from_file(str(ROOT / "app.py"))
    app.session_state["authenticated"] = True
    app.session_state["auth_email"] = email
    app.session_state["auth_user_key"] = ("a" if email == "alice@example.com" else "b") * 20
    app.session_state["active_module"] = module
    app.session_state["medical_ai_consent"] = True
    return app.run(timeout=30)


def button(app, label):
    return next(item for item in app.button if item.label == label)


def markdown(app):
    return "\n".join(str(item.value) for item in app.markdown)


def test_chat_web_sources_survive_streaming_and_reopening(account_store, monkeypatch):
    from medical_assistant.qa.qa_agent import MedicalQAAgent
    from medical_assistant.tools.web_search import WebSearchResult

    source_url = "https://www.nhs.uk/conditions/headaches/"

    class Search:
        enabled = True
        calls = 0

        def search(self, *_args, **_kwargs):
            self.calls += 1
            return [WebSearchResult("头痛评估资料", source_url, "用于验证的公开网页摘要")]

    search = Search()
    agent = MedicalQAAgent(llm_client=SimpleNamespace(enabled=False), kb={}, web_search_tool=search)

    def forbidden_second_answer(*_args, **_kwargs):
        raise AssertionError("A nonempty stream must not start another retrieval")

    monkeypatch.setattr(agent, "answer", forbidden_second_answer)
    app = signed_in("交互对话")
    app.session_state["main_chat_agent"] = agent
    app.chat_input[0].set_value("现在头比较疼").run(timeout=30)
    job = app.session_state["chat_job"]
    if job and job.get("thread"):
        job["thread"].join(timeout=5)
    app.run(timeout=30)

    assert not list(app.exception)
    assert search.calls == 1
    assert source_url in markdown(app)
    assert "用于验证的公开网页摘要" in markdown(app)
    message = app.session_state[ConversationMemory.STATE_KEY]["messages"][-1]
    assert any(source_url in source for source in message.metadata["sources"])

    reopened = signed_in("交互对话")
    assert not list(reopened.exception)
    assert source_url in markdown(reopened)
    saved_message = reopened.session_state[ConversationMemory.STATE_KEY]["messages"][-1]
    assert saved_message.metadata["sources"] == message.metadata["sources"]


def test_diagnosis_draft_survives_navigation_reopening_and_account_isolation(account_store):
    app = signed_in("病情诊断")
    assert not list(app.exception)
    app.number_input(key="diag_age").set_value(47)
    app.number_input(key="diag_weight").set_value(68.5)
    app.number_input(key="diag_height").set_value(172.5)
    app.toggle(key="diag_show_analysis_progress").set_value(False)
    app.selectbox(key="diag_gender").select("女")
    app.text_area(key="diag_symptom_text").set_value("头部持续胀痛两天，程度中等")
    app.selectbox(key="diag_hist").select("高血压")
    app.run(timeout=30)
    assert not list(app.exception)

    button(app, "手表数据分析").click().run(timeout=30)
    assert not list(app.exception)
    assert app.session_state["active_module"] == "手表数据分析"
    button(app, "病情诊断").click().run(timeout=30)
    assert not list(app.exception)
    assert not any("Session State API" in item.value for item in app.warning)
    assert app.number_input(key="diag_age").value == 47
    assert app.selectbox(key="diag_gender").value == "女"
    assert app.text_area(key="diag_symptom_text").value == "头部持续胀痛两天，程度中等"
    assert app.selectbox(key="diag_hist").value == "高血压"

    reopened = signed_in("病情诊断")
    assert not list(reopened.exception)
    assert not any("Session State API" in item.value for item in reopened.warning)
    assert reopened.number_input(key="diag_age").value == 47
    assert reopened.number_input(key="diag_weight").value == 68.5
    assert reopened.number_input(key="diag_height").value == 172.5
    assert reopened.toggle(key="diag_show_analysis_progress").value is False
    assert reopened.selectbox(key="diag_gender").value == "女"
    assert reopened.text_area(key="diag_symptom_text").value == "头部持续胀痛两天，程度中等"
    assert reopened.selectbox(key="diag_hist").value == "高血压"
    assert "已恢复保存的表单" in "\n".join(item.value for item in reopened.caption)

    other_account = signed_in("病情诊断", email="bob@example.com")
    assert not list(other_account.exception)
    assert other_account.number_input(key="diag_age").value == 30
    assert other_account.number_input(key="diag_weight").value == 65.0
    assert other_account.number_input(key="diag_height").value == 170.0
    assert other_account.toggle(key="diag_show_analysis_progress").value is True
    assert other_account.selectbox(key="diag_gender").value == "男"
    assert other_account.text_area(key="diag_symptom_text").value == ""
    assert other_account.selectbox(key="diag_hist").value == "无"
    assert other_account.session_state["diagnosis_records"] == []
    assert account_store.rows["alice@example.com"][0]["diagnosis_form"]["diag_age"] == 47


@pytest.mark.parametrize("non_medical", [False, True])
def test_completed_diagnosis_survives_a_failed_save(account_store, monkeypatch, non_medical):
    app = signed_in("病情诊断")
    failed_saves = []

    class UnavailableStore:
        def save(self, **kwargs):
            failed_saves.append(kwargs)
            raise HealthStoreError("无法连接健康资料数据库")

    monkeypatch.setattr("backend.health_record_store.SupabaseHealthRecordStore", UnavailableStore)
    app.session_state["diagnosis_job"] = {
        "id": "test-diagnosis",
        "owner_email": "alice@example.com",
        "status": "done",
        "payload": {"symptom_text": "测试输入"},
        "result": {"source": "non_medical_query_guard"} if non_medical else {
            "triage_level": "insufficient", "patient_summary": "测试诊断结果",
        },
    }
    app.run(timeout=30)

    assert not list(app.exception)
    assert len(failed_saves) == 1
    assert len(app.session_state["diagnosis_records"]) == 1
    assert "资料尚未确认保存" in "\n".join(item.value for item in app.warning)
    if non_medical:
        assert any("未识别为医疗健康问题" in item.value for item in app.info)
    else:
        assert "测试诊断结果" in markdown(app)

    monkeypatch.setattr("backend.health_record_store.SupabaseHealthRecordStore", lambda: account_store)
    button(app, "重试恢复或保存资料").click().run(timeout=30)
    assert not list(app.exception)
    assert not list(app.warning)
    saved = account_store.rows["alice@example.com"][0]
    assert [record["id"] for record in saved["diagnosis_records"]] == ["test-diagnosis"]
    assert saved["diagnosis_result"] == app.session_state["diagnosis_result"]


@pytest.mark.parametrize("previous_conflict", [False, True])
def test_concurrent_form_edits_use_current_inputs_without_conflict_choices(account_store, previous_conflict):
    first = signed_in("病情诊断")
    second = signed_in("病情诊断")
    assert not list(first.exception)
    assert not list(second.exception)

    first.number_input(key="diag_age").set_value(47)
    first.text_area(key="diag_symptom_text").set_value("另一个页面的症状")
    first.run(timeout=30)
    assert not list(first.exception)

    if previous_conflict:
        second.session_state["account_memory_conflict"] = True
        second.session_state["account_memory_error"] = "之前的版本冲突"
    second.number_input(key="diag_age").set_value(55)
    second.text_area(key="diag_symptom_text").set_value("以当前页面填写的症状为准")
    second.run(timeout=30)
    assert not list(second.exception)
    assert second.number_input(key="diag_age").value == 55
    assert second.text_area(key="diag_symptom_text").value == "以当前页面填写的症状为准"
    assert second.session_state["account_memory_error"] == ""
    assert not list(second.warning)
    assert not any(item.proto.label == "导出本页未保存的资料" for item in second.get("download_button"))
    assert not any(item.label == "放弃本页修改并重新加载账号资料" for item in second.button)
    assert account_store.rows["alice@example.com"][0]["diagnosis_form"]["diag_age"] == 55

    reopened = signed_in("病情诊断")
    assert not list(reopened.exception)
    assert reopened.number_input(key="diag_age").value == 55
    assert reopened.text_area(key="diag_symptom_text").value == "以当前页面填写的症状为准"


def test_restored_chat_and_report_attachments_and_complete_archive_deletion(account_store):
    image = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a5WQAAAAASUVORK5CYII="
    )
    attachments = {}
    references = archive_images(attachments, [image], ["复查检查.png"])
    memory = ConversationMemory(SimpleNamespace(), max_turns=40, session_id="saved-alice-chat")
    memory.add_user_message("请解释上次的头痛报告", attachment_ids=references)
    memory.add_assistant_message("请核对报告日期，并补充目前症状是否变化。")
    report = {
        "id": "saved-report-alice",
        "type": "diagnosis",
        "time": "2026-10-27 10:00",
        "city": "上海",
        "symptoms": "头痛两天",
        "result": {"patient_summary": "已保存的头痛复查报告", "potential_diagnoses": []},
        "attachment_ids": references,
    }
    account_store.rows["alice@example.com"] = ({
        "schema_version": 1,
        "patient_profile": {"age": 47, "gender": "女", "location": "上海", "medical_history": ["高血压"]},
        "diagnosis_records": [report],
        "diagnosis_result": report["result"],
        "conversation": memory.export_state(),
        "diagnosis_form": {"diag_age": 47, "diag_gender": "女", "attachment_ids": references},
        "attachments": attachments,
    }, 1)

    app = signed_in("交互对话")
    assert not list(app.exception)
    assert "请解释上次的头痛报告" in markdown(app)
    assert "请核对报告日期" in markdown(app)
    assert any(item.proto.label == "下载附件：复查检查.png" for item in app.get("download_button"))
    assert len(app.chat_message) == 2

    button(app, "询问记录").click().run(timeout=30)
    assert not list(app.exception)
    assert "已保存的头痛复查报告" in markdown(app)
    assert "年龄：47" in markdown(app)
    assert any(item.proto.label == "下载附件：复查检查.png" for item in app.get("download_button"))
    assert button(app, "删除我的账号健康资料").disabled is True
    app.checkbox(key="delete_account_health_confirm").check().run(timeout=30)
    button(app, "删除我的账号健康资料").click().run(timeout=30)
    assert not list(app.exception)

    reopened = signed_in("询问记录")
    assert not list(reopened.exception)
    assert reopened.session_state["diagnosis_records"] == []
    assert reopened.session_state["diagnosis_result"] is None
    assert reopened.session_state["local_knowledge"]["patient_profile"] == {}
    assert reopened.session_state["account_attachments"] == {}
    assert "已保存的头痛复查报告" not in markdown(reopened)
    assert not any(item.proto.label == "下载附件：复查检查.png" for item in reopened.get("download_button"))
    assert account_store.rows["alice@example.com"][0]["conversation"] is None
    assert account_store.rows["alice@example.com"][0]["attachments"] == {}

    button(reopened, "交互对话").click().run(timeout=30)
    assert not list(reopened.exception)
    assert "请解释上次的头痛报告" not in markdown(reopened)
    assert "请核对报告日期" not in markdown(reopened)
    assert len(reopened.chat_message) == 0
