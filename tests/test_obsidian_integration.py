import base64
import json
import re
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from medical_assistant.agents.inference import DiseaseInferenceAgent
from medical_assistant.agents.reasoning import PromptEngineer
from medical_assistant.obsidian_knowledge import ObsidianKnowledgeBase, parse_medical_note, render_medical_note
from medical_assistant.obsidian_memory import read_personal_context, save_personal_summary
from medical_assistant.tools.obsidian import ObsidianConfig, ObsidianError, ObsidianVaultTool


PROFILE = {
    "department": "测试科室", "symptoms": ["测试症状"], "risk_factors": [],
    "age_range": (0, 120), "gender_risk": [], "diagnostic_tests": ["测试检查"],
    "evidence_pool": ["这是用于测试的参考片段"], "lifestyle_advice": ["测试提醒"],
    "warning_signs": ["测试提示"], "references": [
        {"title": "测试来源", "source": "测试", "year": "2026", "link": "https://example.org/", "excerpt": "测试摘要"},
    ],
}


@pytest.fixture
def vault(monkeypatch):
    notes = {}
    calls = []

    def run(args, **kwargs):
        assert kwargs["shell"] is False
        assert args[1] == "vault=Test Vault"
        calls.append(args)
        command = args[2]
        params = dict(arg.split("=", 1) for arg in args[3:] if "=" in arg)
        if command == "eval":
            encoded = re.search(r"Buffer.from\('([A-Za-z0-9+/=]+)'", params["code"]).group(1)
            data = json.loads(base64.b64decode(encoded))
            status = "exists" if data["path"] in notes and not data["overwrite"] else "saved"
            if status == "saved":
                notes[data["path"]] = data["content"]
            output = "=> " + json.dumps({"status": status, "path": data["path"]})
        elif command == "files":
            output = "\n".join(p for p in notes if p.startswith(params["folder"] + "/"))
        elif command == "read":
            output = notes.get(params["path"], "Error: File not found")
        elif command == "search":
            output = json.dumps([p for p in notes if p.startswith(params["path"] + "/")])
        elif command == "vault":
            output = "Test Vault"
        else:
            raise AssertionError(command)
        return SimpleNamespace(returncode=0, stdout=output, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    tool = ObsidianVaultTool(ObsidianConfig(enabled=True, vault="Test Vault", executable="Obsidian.com", cache_seconds=0))
    return tool, notes, calls


def test_roundtrip_uses_obsidian_without_note_exports_and_preserves_content(vault):
    tool, notes, calls = vault
    content = '中文、引号 "、反引号 `、$(secret) 和路径 C:\\notes\\new\n第二行'
    path = tool.path("个人/测试.md")
    assert tool.write_note(path, content) == "saved"
    assert tool.read_note(path) == content
    assert notes[path] == content
    assert tool.write_note(path, "不能覆盖") == "exists"
    assert notes[path] == content
    assert tool.write_note(path, "明确更新", overwrite=True) == "saved"
    assert notes[path] == "明确更新"
    assert {call[2] for call in calls} == {"read", "eval"}


@pytest.mark.parametrize("path", ["../secret.md", "CCare/../secret.md", "/outside.md", "D:/outside.md", "CCare\\secret.md", "CCare2/a.md", "CCare/a\n.md"])
def test_paths_cannot_escape_ccare_subtree(vault, path):
    tool, _, calls = vault
    with pytest.raises(ObsidianError):
        tool.read_note(path)
    assert not calls


def test_cli_error_with_success_exit_code_is_not_treated_as_a_saved_note(vault, monkeypatch):
    tool, _, _ = vault
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: SimpleNamespace(returncode=0, stdout="Error: failed", stderr=""))
    with pytest.raises(ObsidianError):
        tool.write_note(tool.path("失败.md"), "private patient data")


def test_timeout_does_not_expose_command_or_private_content(vault, monkeypatch):
    tool, _, _ = vault

    def timeout(args, **_kwargs):
        raise subprocess.TimeoutExpired(args, 15)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(ObsidianError) as exc:
        tool.write_note(tool.path("记录.md"), "private patient data")
    assert "private patient data" not in str(exc.value)
    assert "Buffer" not in str(exc.value)


def test_disabled_integration_never_launches_cli(monkeypatch):
    def unexpected(*_a, **_k):
        raise AssertionError("disabled integration launched a process")

    monkeypatch.setattr(subprocess, "run", unexpected)
    tool = ObsidianVaultTool(ObsidianConfig(enabled=False))
    assert not tool.status()["connected"]
    assert ObsidianKnowledgeBase(tool).refresh() == {}


def test_medical_notes_roundtrip_and_edits_are_used_by_existing_agents(vault):
    tool, notes, _ = vault
    path = tool.path("医学知识/测试条目.md")
    notes[path] = render_medical_note("测试条目", PROFILE)
    kb = ObsidianKnowledgeBase(tool)
    parsed = kb["测试条目"]
    for key, value in PROFILE.items():
        assert parsed[key] == value
    assert parsed["note_path"] == path
    notes[path] = notes[path].replace("- 测试症状", "- 新症状")
    assert kb["测试条目"]["symptoms"] == ["新症状"]
    candidates = DiseaseInferenceAgent(kb).rank({
        "symptoms": ["新症状"], "medical_history": [], "age": 30, "gender": "unknown",
    })
    assert candidates[0]["disease_name"] == "测试条目"


def test_personal_or_invalid_notes_do_not_become_medical_evidence(vault):
    tool, notes, _ = vault
    notes[tool.path("医学知识/个人笔记.md")] = "---\nccare_kind: personal\n---\n# 不是医学知识"
    notes[tool.path("医学知识/损坏.md")] = "not a structured note"
    kb = ObsidianKnowledgeBase(tool)
    assert kb.refresh() == {}
    assert kb.last_error


def test_connection_failure_clears_old_knowledge_instead_of_silent_stale_fallback(vault, monkeypatch):
    tool, notes, _ = vault
    notes[tool.path("医学知识/测试条目.md")] = render_medical_note("测试条目", PROFILE)
    kb = ObsidianKnowledgeBase(tool)
    assert "测试条目" in kb
    monkeypatch.setattr(tool, "list_notes", lambda *_a: (_ for _ in ()).throw(ObsidianError("连接失败")))
    assert kb.refresh(force=True) == {}
    assert kb.last_error == "连接失败"
    assert DiseaseInferenceAgent({}).rank({
        "symptoms": ["未识别症状"], "medical_history": [], "age": 30, "gender": "unknown",
    }) == []


def test_personal_records_are_scoped_to_authenticated_account_and_separate_from_medical_kb(vault):
    tool, notes, _ = vault
    save_personal_summary("alice@example.org", {"age": 36}, [
        {"id": "one", "symptoms": "alice symptom", "result": {"potential_diagnoses": [{"name": "AI 推测"}]}},
    ], tool=tool)
    assert "alice symptom" in read_personal_context("alice@example.org", tool)
    assert read_personal_context("bob@example.org", tool) == ""
    assert all("alice@example.org" not in path for path in notes)
    assert not any("/医学知识/" in path for path in notes)
    assert "AI 推测" in "\n".join(notes.values())
    assert "未经临床确认" in "\n".join(notes.values())
    with pytest.raises(ObsidianError):
        read_personal_context("", tool)


def test_search_checks_account_scope_even_if_cli_returns_another_accounts_path(vault, monkeypatch):
    tool, notes, _ = vault
    other = tool.account_folder("bob@example.org") + "/网页健康摘要.md"
    notes[other] = "bob secret"
    monkeypatch.setattr(tool, "_run", lambda *_args: json.dumps([other]))
    assert tool.search_notes("anything path:elsewhere", tool.account_folder("alice@example.org")) == []


def test_personal_history_is_not_appended_to_current_symptoms():
    prompt = PromptEngineer().render({
        "symptoms": ["本次手腕不适"], "medical_history": [], "personal_context": "历史 AI 猜测心脏问题",
    }, "测试方向", [], "本次表型")
    assert "历史 AI 猜测心脏问题" in prompt
    assert "不得把历史症状当作本次新症状" in prompt


def test_emergency_workflow_stops_before_obsidian_or_other_retrieval(vault):
    from medical_assistant.models import PatientInfo
    from medical_assistant.orchestrator import MedicalAssistantOrchestrator

    _, _, calls = vault
    orchestrator = MedicalAssistantOrchestrator()
    result = orchestrator.run(PatientInfo(
        age=40, gender="unknown", symptoms=["突发胸痛，伴呼吸困难和冷汗"], location="未提供地区",
    ))
    assert result.triage_level == "emergency"
    assert not result.predicted_diseases
    assert not calls


def test_default_medical_qa_does_not_read_obsidian_notes(vault, monkeypatch):
    from medical_assistant.knowledge import DISEASE_KB
    from medical_assistant.qa.qa_agent import MedicalQAAgent

    class FakeLLM:
        enabled = True

        def chat_stream(self, **kwargs):
            assert "Obsidian 来源笔记" not in kwargs["user_prompt"]
            assert "这是用于测试的参考片段" not in kwargs["user_prompt"]
            yield "根据本次问题给出解释。"

    tool, notes, calls = vault
    notes[tool.path("医学知识/测试条目.md")] = render_medical_note("测试条目", PROFILE)
    monkeypatch.setattr(DISEASE_KB, "_tool", tool)
    agent = MedicalQAAgent(llm_client=FakeLLM(), web_search_tool=SimpleNamespace(enabled=False))
    events = list(agent.answer_stream("测试条目是什么"))
    assert any(isinstance(item, dict) and item.get("text") == "根据本次问题给出解释。" for item in events)
    assert not calls


@pytest.mark.parametrize("model_has_candidate", [True, False])
def test_diagnosis_uses_current_symptoms_without_reading_obsidian(vault, monkeypatch, model_has_candidate):
    from medical_assistant.knowledge import DISEASE_KB
    from medical_assistant.orchestrator import MedicalAssistantOrchestrator
    from medical_assistant.unified import UnifiedDiagnosticEngine

    tool, _, calls = vault
    monkeypatch.setattr(DISEASE_KB, "_tool", tool)
    backend = MedicalAssistantOrchestrator()
    monkeypatch.setattr(backend.llm_client, "enabled", True)
    monkeypatch.setattr(backend.web_search_tool, "config", replace(backend.web_search_tool.config, enabled_flag=False))
    monkeypatch.setattr(backend.literature_agent, "search", lambda *_a: [])
    monkeypatch.setattr(backend.clinical_trials_tool, "search", lambda *_a: [])
    monkeypatch.setattr(backend.care_agent, "recommend", lambda *_a: [])

    def offline_search(*_args):
        raise OSError("search unavailable")

    monkeypatch.setattr(backend.symptom_cause_tool, "_query_web_results", offline_search)

    def answer_model(*, system_prompt, user_prompt, **kwargs):
        if "当前承担症状鉴别诊断推理角色" not in system_prompt:
            return None
        assert "发热、咳嗽" in user_prompt and "2天" in user_prompt
        if not model_has_candidate:
            return None
        return json.dumps({"candidates": [{
            "name": "流行性感冒", "matched_symptoms": ["发热", "咳嗽"],
            "rationale": {
                "basis": "发热和咳嗽可能由呼吸道病毒引起的全身炎症反应和局部气道刺激所致，但这两点不能确定病毒种类。",
                "differential": "若起病突然且全身肌痛突出，比起普通感冒更支持流感。",
            },
            "evidence": ["未经核验的模型文献声明"],
        }]}, ensure_ascii=False)

    monkeypatch.setattr(backend.llm_client, "chat", answer_model)
    report = UnifiedDiagnosticEngine(backend).run_text("发热、咳嗽，2天", "石家庄", age=24, gender="male")
    assert "病程线索：2天" in report["patient_summary"]
    # The fake model returns no extraction. Only the candidate model sees the raw complaint.
    assert report["phenotype_profile"]["extraction_status"] == "raw_only"
    assert report["phenotype_profile"]["primary_symptoms"] == []
    assert "结构化未完成" in report["patient_summary"]
    assert not calls
    if model_has_candidate:
        assert report["triage_level"] == "routine"
        candidate, = report["potential_diagnoses"]
        assert candidate["name"] == "流行性感冒"
        assert candidate["matching_symptoms"] == ["发热", "咳嗽"]
        assert "发热和咳嗽" in candidate["rationale"]
        assert not candidate["supporting_evidence"]
        assert {record["kind"] for record in candidate["evidence_records"]} == {"user_reported"}
    else:
        assert report["triage_level"] == "insufficient"
        assert report["potential_diagnoses"] == []
        assert report["phenotype_profile"]["information_gaps"]


def test_web_controls_do_not_archive_personal_data_until_enabled(vault, monkeypatch):
    from medical_assistant.knowledge import DISEASE_KB

    tool, notes, _ = vault
    notes[tool.path("医学知识/测试条目.md")] = render_medical_note("测试条目", PROFILE)
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    monkeypatch.setattr("medical_assistant.obsidian_ui.get_obsidian_tool", lambda: tool)
    monkeypatch.setattr("medical_assistant.obsidian_memory.get_obsidian_tool", lambda: tool)
    monkeypatch.setattr(DISEASE_KB, "_tool", tool)
    app = AppTest.from_file("app.py")
    app.session_state["authenticated"] = True
    app.session_state["auth_email"] = "alice@example.org"
    app.session_state["auth_user_key"] = "test-alice"
    app.session_state["medical_ai_consent"] = True
    app.session_state["active_module"] = "病情诊断"
    app.session_state["local_knowledge"] = {
        "patient_profile": {"age": 36}, "inquiry_records": [], "watch_snapshot": {},
    }
    app.run(timeout=30)
    assert not list(app.exception)
    assert not any("/个人/" in path for path in notes)
    app.button(key="obsidian_refresh").click().run(timeout=30)
    assert not list(app.exception)
    assert any("1 个医学知识条目" in str(item.value) for item in app.success)
    app.checkbox(key="obsidian_personal_choice").set_value(True).run(timeout=30)
    assert not list(app.exception)
    assert tool.account_folder("alice@example.org") + "/网页健康摘要.md" in notes
