"""Offline regression cases for extraction, timeouts and current-visit evidence."""

import json
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from medical_assistant.agents.inference import DiseaseInferenceAgent
from medical_assistant.agents.phenotype import PhenotypeExtractionAgent
from medical_assistant.llm_client import TongyiLLMClient
from medical_assistant.models import LifeAdvice
from medical_assistant.orchestrator import MedicalAssistantOrchestrator
from medical_assistant.tools.symptom_cause import CandidateStatus, SymptomCauseLookupTool
from medical_assistant.unified import UnifiedDiagnosticEngine


def model(payload):
    return SimpleNamespace(enabled=True, chat=Mock(return_value=json.dumps(payload, ensure_ascii=False)))


@pytest.mark.parametrize("raw, valid, rejected", [
    ("今天体温36.5℃，没有发烧，只是喉咙痛", "咽痛", "发热"),
    ("这两天总是想吐，但没有呕吐", "想吐", "呕吐"),
    ("饭后想吐，但没有吐过", "恶心", "呕吐"),
    ("家人发烧了，我只是咳嗽", "咳嗽", "发烧"),
    ("我妈妈有发热、头疼，我没有发烧，只有干咳", "咳嗽", "头痛"),
    ("既往头痛，现在右耳一直嗡嗡响", "右耳一直嗡嗡响", "头痛"),
    ("以前我有过头疼，这次膝盖疼了两周", "膝盖疼", "头痛"),
    ("没有咳嗽、咽痛，这次右耳一直嗡嗡响", "右耳一直嗡嗡响", "咽痛"),
    ("头痛3天，今天已经不头痛了，但开始恶心", "恶心", "头痛"),
    ("左膝上下楼疼了两周，昨天才开始头疼", "左膝上下楼疼", "发热"),
    ("膝盖疼了两周，没有发烧", "膝盖疼", "发热"),
])
def test_extraction_and_ranking_require_patient_evidence(raw, valid, rejected):
    state = {"raw_symptoms": [raw], "symptoms": [rejected], "medical_history": [rejected],
             "age": 30, "gender": "unknown"}
    llm = model(dict(primary_symptoms=[rejected, valid], associated_symptoms=[rejected],
                     structured_summary="虚构摘要", severity=["血压180/120"]))
    profile = PhenotypeExtractionAgent(llm).extract(state)
    assert profile.extraction_status == "validated"
    assert profile.primary_symptoms == [valid]
    assert profile.associated_symptoms == []
    assert "虚构摘要" not in profile.structured_summary and "180/120" not in profile.structured_summary
    prompt = llm.chat.call_args.kwargs["user_prompt"]
    assert raw in prompt and "规则抽取" not in prompt

    # Even a contaminated cached profile must not pass the candidate evidence checks.
    state["phenotype_profile"] = dict(primary_symptoms=[rejected], severity=[rejected])
    candidate_llm = model({"candidates": [
        {"name": "方向甲", "matched_symptoms": [rejected]},
        {"name": "方向乙", "matched_symptoms": [valid, rejected], "rationale": f"{rejected}支持方向乙"},
    ]})
    tool = SymptomCauseLookupTool(candidate_llm)
    ranker = DiseaseInferenceAgent({}, symptom_cause_tool=tool)
    rows, status = ranker.rank_with_status(state, state["phenotype_profile"])
    assert status == CandidateStatus.MATCHED and len(rows) == 1
    assert rows[0]["disease_name"] == "方向乙" and rows[0]["matched_symptoms"] == [valid]
    assert rows[0]["tool_rationale"] == ""


def test_ai_order_is_preserved_without_adding_dictionary_hits_or_image_findings():
    raw = "咳嗽3天，左膝疼，伴右耳嗡嗡响，体温36.5℃，没有发热"
    llm = model(dict(primary_symptoms=["右耳嗡嗡响", "左膝疼", "发热", "影像异常"],
                     associated_symptoms=["左膝疼"], timeline=["三个月"], body_regions=["右耳", "肩膀"]))
    llm.chat_multimodal = llm.chat
    profile = PhenotypeExtractionAgent(llm).extract({"symptoms": [raw]}, checkup_images=[b"mock"])
    assert profile.primary_symptoms == ["右耳嗡嗡响", "左膝疼"]
    assert profile.associated_symptoms == []
    assert profile.timeline == ["3天"] and profile.severity == ["体温 36.5℃"]
    assert profile.body_regions == ["右耳"] and profile.negative_findings == ["没有发热"]
    assert "咳嗽" not in profile.structured_summary and "cough" not in profile.trial_query_terms
    assert any("图片" in line for line in profile.information_gaps)


def test_only_verified_current_topics_go_to_external_search():
    state = {
        "raw_symptoms": ["家人发烧，我咳嗽两天，没有头痛，联系 example@example.org"],
        "phenotype_profile": {"primary_symptoms": ["发热", "头痛", "咳嗽", "example@example.org"]},
    }
    assert SymptomCauseLookupTool()._build_search_query(state) == "咳嗽 鉴别诊断 临床特征"
    draft = model(state["phenotype_profile"])
    profile = PhenotypeExtractionAgent(draft).extract(state)
    assert profile.primary_symptoms == ["咳嗽"]
    assert "cough" in profile.trial_query_terms
    assert "example@example.org" not in profile.trial_query_terms


@pytest.mark.parametrize("reply, reason", [
    (None, "invalid_response"), ("not JSON", "invalid_response"),
    ('{"primary_symptoms": "发热"}', "invalid_response"),
    ('{"primary_symptoms":["发热"]}', "no_supported_symptoms"),
])
def test_no_confirmed_symptoms_never_get_dictionary_backfill(reply, reason):
    llm = SimpleNamespace(enabled=True, chat=Mock(return_value=reply))
    result = PhenotypeExtractionAgent(llm).extract({"symptoms": ["12月1日开始咳嗽两周，体温36.5℃，没有发热"]})
    assert result.extraction_status == "raw_only" and result.extraction_reason == reason
    assert not result.primary_symptoms and not result.associated_symptoms
    assert not result.trial_query_terms and not result.literature_query_terms
    assert result.timeline == ["12月1日", "两周"] and result.severity == ["体温 36.5℃"]
    assert result.negative_findings == ["没有发热"]
    assert llm.chat.call_count == 1


@pytest.mark.parametrize("images", [None, [b"example"]])
def test_single_attempt_uses_separate_transport_timeout(monkeypatch, images):
    client = TongyiLLMClient(api_key="mock")
    defaults = client.timeout_seconds, client.max_retries
    transport = Mock(side_effect=TimeoutError("read timed out"))
    monkeypatch.setattr("medical_assistant.llm_client.urlopen", transport)
    agent = PhenotypeExtractionAgent(client, timeout_seconds=0.5)
    result = agent.extract({"symptoms": ["家人发烧，我干咳三天"]}, checkup_images=images)
    assert result.extraction_status == "raw_only" and result.extraction_reason == "timeout"
    assert result.primary_symptoms == [] and result.timeline == ["三天"]
    assert transport.call_count == 1 and transport.call_args.kwargs["timeout"] == 0.5
    assert "single_attempt_timeout" not in json.loads(transport.call_args.args[0].data)
    assert (client.timeout_seconds, client.max_retries) == defaults
    assert any("图片" in line for line in result.information_gaps) == bool(images)


def test_late_extraction_never_blocks_or_overwrites_raw_inference(monkeypatch):
    backend = MedicalAssistantOrchestrator()
    engine = UnifiedDiagnosticEngine(backend)
    raw = "家人发烧，我右耳一直嗡嗡响两周了，没有发烧"
    release, started, finished = Event(), Event(), Event()
    calls, events, previews = [], [], []

    def chat(**kwargs):
        if kwargs["system_prompt"] == backend.phenotype_agent.SYSTEM_PROMPT:
            started.set()
            release.wait(5)
            finished.set()
            return '{"primary_symptoms":["发热"]}'
        return "YES"

    def chunks(**kwargs):
        calls.append(kwargs["user_prompt"])
        yield '{"candidates":[{"name":"错误方向","matched_symptoms":["发热"]},'
        yield '{"name":"耳部症状方向","matched_symptoms":["右耳一直嗡嗡响"],'
        yield '"rationale":"右耳一直嗡嗡响需要进一步核对发作时间。"}]}'

    monkeypatch.setattr(backend.phenotype_agent, "timeout_seconds", 0.15)
    monkeypatch.setattr(backend.llm_client, "enabled", True)
    monkeypatch.setattr(backend.llm_client, "chat", chat)
    monkeypatch.setattr(backend.llm_client, "chat_stream", chunks)
    blocked = Mock(side_effect=AssertionError("no lookup using an incomplete extraction"))
    monkeypatch.setattr(backend.literature_agent, "search", blocked)
    monkeypatch.setattr(backend.clinical_trials_tool, "search", blocked)
    monkeypatch.setattr(backend.symptom_cause_tool, "_query_web_results", blocked)
    monkeypatch.setattr(backend.care_agent, "recommend", lambda *_: [])
    monkeypatch.setattr(backend.lifestyle_agent, "generate", lambda *args, **kwargs: LifeAdvice(
        daily_habits=[], disease_specific_advice=[], warning_signs=[]))
    try:
        start = monotonic()
        report = engine.run_text(raw, "测试", stream_callback=lambda *p: previews.append(p),
                                 progress_callback=lambda *p: events.append(p))
        assert monotonic() - start < 2 and started.is_set() and not finished.is_set()
    finally:
        release.set()
    assert finished.wait(2)
    assert len(calls) == 1 and raw in calls[0] and "结构化未完成" in calls[0]
    assert any("提取超时" in msg for _, _, msg in events)
    assert report["phenotype_profile"]["extraction_status"] == "raw_only"
    assert not report["phenotype_profile"]["primary_symptoms"]
    assert report["potential_diagnoses"][0]["matching_symptoms"] == ["右耳一直嗡嗡响"]
    assert previews and all("错误方向" not in title for _, title, _ in previews)
    blocked.assert_not_called()


def test_emergency_gate_precedes_intent_and_extraction(monkeypatch):
    engine = UnifiedDiagnosticEngine()
    llm = engine.orchestrator.llm_client
    chat = Mock(side_effect=AssertionError("no model calls before the safety stop"))
    monkeypatch.setattr(llm, "enabled", True)
    monkeypatch.setattr(llm, "chat", chat)
    result = engine.run_text("你好，我现在突然胸痛并且呼吸困难", "测试")
    assert result["triage_level"] == "emergency" and not result["potential_diagnoses"]
    chat.assert_not_called()
