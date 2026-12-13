import json
from contextlib import nullcontext
from io import BytesIO

import pytest

from medical_assistant.agents.reasoning import ClinicalReasoningAgent, PromptEngineer
from medical_assistant.llm_client import TongyiLLMClient
from medical_assistant.models import LifeAdvice
from medical_assistant.orchestrator import MedicalAssistantOrchestrator
from medical_assistant.unified import UnifiedDiagnosticEngine


MIGRAINE = {
    "basis": "头痛持续两天在偏头痛单次发作时间范围内，持续数小时至数天是它的发作特点之一。",
    "differential": "若疼痛随走动加重且伴恶心，比起紧张型头痛更支持偏头痛。",
}
TENSION = {
    "basis": "紧张型头痛常有持续的压迫感，这种疼痛可延续数天，与本次头痛的时长一致。",
    "differential": "若两侧都有紧箍感，走路时没有加重，则更倾向于紧张型头痛。",
}
COLD = {
    "basis": "咽痛伴流涕提示鼻咽部同时受累，普通感冒时局部黏膜炎症可引起疼痛并增加鼻腔分泌物。",
    "differential": "若接触花粉后反复鼻痒、连续喷嚏，则更支持过敏性鼻炎。",
}


class FakeStreamingLLM:
    enabled = True

    def __init__(self) -> None:
        self.chat_calls = 0
        self.stream_calls = 0

    def chat(self, **_kwargs) -> str:
        self.chat_calls += 1
        return json.dumps(MIGRAINE)

    def chat_stream(self, **_kwargs):
        self.stream_calls += 1
        yield MIGRAINE["basis"] + "\n\n"
        yield MIGRAINE["differential"]


class FakeDisabledLLM:
    enabled = False


def _generate(agent: ClinicalReasoningAgent, token_callback=None) -> str:
    return agent.generate(
        patient_state={
            "gender_label": "女",
            "age": 30,
            "symptoms": ["头痛两天"],
            "medical_history": [],
        },
        disease_name="偏头痛",
        matched_symptoms=["头痛"],
        matched_history=[],
        evidence=["头痛"],
        phenotype_summary="头痛两天",
        token_callback=token_callback,
    )


def test_reasoning_uses_real_token_stream_when_callback_is_provided() -> None:
    llm = FakeStreamingLLM()
    chunks = []

    result = _generate(
        ClinicalReasoningAgent(PromptEngineer(), llm),
        token_callback=chunks.append,
    )

    assert llm.stream_calls == 1
    assert llm.chat_calls == 0
    assert chunks == [MIGRAINE["basis"] + "\n\n", MIGRAINE["differential"]]
    assert result == "".join(chunks)


def test_reasoning_keeps_legacy_non_streaming_path_without_callback() -> None:
    llm = FakeStreamingLLM()

    result = _generate(ClinicalReasoningAgent(PromptEngineer(), llm))

    assert llm.chat_calls == 1
    assert llm.stream_calls == 0
    assert result == "\n\n".join(MIGRAINE.values())


def test_disabled_model_omits_unavailable_explanation() -> None:
    chunks = []

    result = _generate(
        ClinicalReasoningAgent(PromptEngineer(), FakeDisabledLLM()),
        token_callback=chunks.append,
    )

    assert chunks == []
    assert result == ""


@pytest.fixture
def diagnosis(monkeypatch):
    backend = MedicalAssistantOrchestrator()
    monkeypatch.setattr(backend.llm_client, "enabled", True)
    monkeypatch.setattr(backend.llm_client, "api_key", "synthetic-test-key")
    monkeypatch.setattr(backend.llm_client, "chat", lambda **kwargs: None)
    monkeypatch.setattr(backend.symptom_cause_tool, "_query_web_results", lambda *_: [])
    monkeypatch.setattr(backend.literature_agent, "search", lambda *_: [])
    monkeypatch.setattr(backend.clinical_trials_tool, "search", lambda *_: [])
    monkeypatch.setattr(backend.care_agent, "recommend", lambda *_: [])
    monkeypatch.setattr(backend.lifestyle_agent, "generate", lambda *a, **kw: LifeAdvice(
        daily_habits=[], disease_specific_advice=[], warning_signs=[],
    ))
    return UnifiedDiagnosticEngine(backend)


def test_live_diagnosis_shows_checked_fields_before_next_candidate(monkeypatch, diagnosis):
    events, checkpoints, requests = [], [], []
    first = "\n\n".join(MIGRAINE.values())
    second = "\n\n".join(TENSION.values())

    def sse(chunk):
        data = {"choices": [{"delta": {"content": chunk}}]}
        return ("data: " + json.dumps(data) + "\n\n").encode()

    def response():
        yield sse('{"candidates":[{"name":"偏头痛","likelihood":0.7,"matched_symptoms":["头痛"],')
        checkpoints.append(list(events))
        yield sse('"rationale":{"basis":"' + MIGRAINE["basis"] + '","differential":"')
        checkpoints.append(list(events))
        yield sse(MIGRAINE["differential"] + '"},"evidence":["含有 }, 以及 \\"转义\\" 的内容"]},')
        checkpoints.append(list(events))
        for char in json.dumps(dict(name="紧张型头痛", matched_symptoms=["头痛"], rationale=TENSION)):
            yield sse(char)
        checkpoints.append(list(events))
        yield sse(']}')
        yield b"data: [DONE]\n\n"

    def open_response(request, **kwargs):
        requests.append(json.loads(request.data))
        return nullcontext(response())

    monkeypatch.setattr("medical_assistant.llm_client.urlopen", open_response)
    result = diagnosis.run_text("头痛两天", "石家庄", stream_callback=lambda *event: events.append(event))

    assert len(requests) == 1 and requests[0]["stream"] is True
    assert "max_tokens" not in requests[0]
    assert checkpoints[0] == checkpoints[1] == [("candidate-0", "偏头痛", "")]
    assert checkpoints[2][-1] == ("candidate-0", "偏头痛", first)
    assert checkpoints[3] == events
    assert [text for _, _, text in events if text] == [first, second]
    assert [item["rationale"] for item in result["potential_diagnoses"]] == [first, second]
    assert result["potential_diagnoses"][0]["references"][0]["title"] == "头痛的病因学特征"


def test_live_diagnosis_rejects_late_unsafe_fields_and_unsupported_candidates(monkeypatch, diagnosis):
    events = []

    def chunks(**kwargs):
        yield '{"candidates":[{"name":"鼻炎","matched_symptoms":["鼻塞"],"rationale":"鼻炎"},'
        yield '{"name":"偏头痛","matched_symptoms":["头痛"],'
        yield '"rationale":{"basis":"' + MIGRAINE["basis"] + '","differential":"' + MIGRAINE["differential"]
        yield '患者血压为180/120。"}}]}'

    monkeypatch.setattr(diagnosis.orchestrator.llm_client, "chat_stream", chunks)
    result = diagnosis.run_text("头痛两天", "北京", stream_callback=lambda *event: events.append(event))
    assert all(name == "偏头痛" for _, name, _ in events)
    shown = "".join(text for _, _, text in events)
    assert "180/120" not in shown and MIGRAINE["basis"] not in shown
    assert shown == ""
    assert shown == result["potential_diagnoses"][0]["rationale"]


@pytest.mark.parametrize("draft", ["", "普通感冒", "咽痛支持普通感冒，患者血压为180/120。"])
@pytest.mark.parametrize("reply", [json.dumps(COLD), "咽痛伴流涕常见于普通感冒。", "咽痛支持普通感冒，已经确诊。", None])
def test_only_repair_missing_or_rejected_explanation_once(monkeypatch, diagnosis, draft, reply):
    from medical_assistant.prompts import CLINICAL_REASONING_SYSTEM_PROMPT

    client = diagnosis.orchestrator.llm_client
    events, repairs = [], []
    name = "急性上呼吸道感染（普通感冒）伴急性咽炎"
    payload = {"candidates": [{
        "name": name, "matched_symptoms": ["咽痛", "流涕", "发热"], "rationale": draft,
        "evidence": ["未经核实的网页摘要"], "department": "全科门诊", "diagnostic_tests": ["咽部检查"],
    }]}

    def chat(*, system_prompt, user_prompt, **kwargs):
        if system_prompt == CLINICAL_REASONING_SYSTEM_PROMPT:
            repairs.append(user_prompt)
            return reply
        return None

    monkeypatch.setattr(client, "chat", chat)
    monkeypatch.setattr(client, "chat_stream", lambda **kwargs: iter([json.dumps(payload, ensure_ascii=False)]))
    result = diagnosis.run_text("咽痛、流涕两天，没有发热", "北京", stream_callback=lambda *args: events.append(args))
    assert len(repairs) == 1
    assert name in repairs[0] and "匹配症状: ['咽痛', '流涕']" in repairs[0]
    assert "未经核实的网页摘要" not in repairs[0] and "180/120" not in repairs[0]
    candidate, = result["potential_diagnoses"]
    expected = "\n\n".join(COLD.values()) if reply == json.dumps(COLD) else ""
    assert candidate["rationale"] == expected == "".join(text for _, _, text in events)
    assert candidate["department"] == "全科门诊" and candidate["diagnostic_tests"] == ["咽部检查"]
    assert result["disclaimer"]


def test_symptom_recap_is_replaced_by_clinical_basis_before_preview(monkeypatch, diagnosis):
    from medical_assistant.prompts import CLINICAL_REASONING_SYSTEM_PROMPT

    client = diagnosis.orchestrator.llm_client
    events, repairs = [], []
    name = "急性上呼吸道感染（普通感冒）"
    recap = (
        "急性上呼吸道感染（普通感冒）可解释先嗓子干后咳嗽、病程2天且不发热、没有痰的急性干咳表现，"
        "患者自述感冒且与以往类似发作相符；但目前缺乏咽部查体和血常规等客观依据，尚不能排除其他原因。"
    )
    clinical = {
        "basis": "先嗓子干，随后两天内开始咳嗽，提示不适可能起于上呼吸道。"
                 "感冒病毒可使咳嗽反射暂时变得敏感，轻微刺激也能引起干咳。",
        "differential": "",
    }

    def stream(**kwargs):
        assert "咳嗽反射" in kwargs["user_prompt"]
        assert "自猜病名" in kwargs["system_prompt"]
        yield json.dumps({"candidates": [{
            "name": name, "matched_symptoms": ["嗓子干", "咳嗽"], "rationale": recap,
            "evidence": ["模型自拟资料"], "references": [{"link": "https://fabricated.invalid/"}],
        }]}, ensure_ascii=False)

    def chat(*, system_prompt, user_prompt, **kwargs):
        if system_prompt == CLINICAL_REASONING_SYSTEM_PROMPT:
            assert events == [("candidate-0", name, "")]
            repairs.append(user_prompt)
            return json.dumps(clinical, ensure_ascii=False)
        return None

    monkeypatch.setattr(client, "chat_stream", stream)
    monkeypatch.setattr(client, "chat", chat)
    result = diagnosis.run_text("先嗓子干后咳嗽，2天，不发热，没有痰，我觉得是感冒", "北京",
                                stream_callback=lambda *event: events.append(event))
    assert len(repairs) == 1 and "咳嗽反射" in repairs[0]
    assert "血常规" not in repairs[0] and "模型自拟" not in repairs[0]
    candidate, = result["potential_diagnoses"]
    assert candidate["rationale"] == clinical["basis"]
    assert [text for _, _, text in events if text] == [candidate["rationale"]]
    assert [ref["link"] for ref in candidate["references"]] == [
        "https://medphy.yiigle.com/uploads/guide_html/6583.html",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC4222932/",
    ]
    assert not candidate["supporting_evidence"]
    assert candidate["matching_symptoms"] == ["嗓子干", "咳嗽"]


@pytest.mark.parametrize("interrupted", [True, False])
def test_incomplete_candidate_stream_clears_preview_before_retry(monkeypatch, diagnosis, interrupted):
    events, calls = [], []

    def chunks(**kwargs):
        calls.append(list(events))
        if len(calls) == 1:
            yield '{"candidates":[{"name":"偏头痛","matched_symptoms":["头痛"],'
            if interrupted:
                raise OSError("connection lost")
        else:
            yield '{"candidates":[]}'

    monkeypatch.setattr(diagnosis.orchestrator.llm_client, "chat_stream", chunks)
    result = diagnosis.run_text("头痛两天", "北京", stream_callback=lambda *event: events.append(event))
    assert events == [("candidate-0", "偏头痛", ""), ("candidate-0", "", "")]
    assert calls == ([[]] if interrupted else [[], events])
    assert result["potential_diagnoses"] == []


def test_json_completion_returned_to_stream_request_is_reused(monkeypatch):
    response = BytesIO(b'{"choices":[{"message":{"content":"test"}}]}')
    response.headers = {"Content-Type": "application/json; charset=utf-8"}
    monkeypatch.setattr("medical_assistant.llm_client.urlopen", lambda *a, **kw: response)
    client = TongyiLLMClient(api_key="synthetic-test-key")
    monkeypatch.setattr(client, "_send_request", lambda *_: pytest.fail("duplicate request"))
    assert list(client.chat_stream("system", "user", max_tokens=None)) == ["test"]


def test_interrupted_sse_does_not_append_a_second_completion(monkeypatch):
    def broken_response():
        yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
        raise OSError("connection lost")

    client = TongyiLLMClient(api_key="synthetic-test-key")
    client.initial_retry_delay = 0
    monkeypatch.setattr("medical_assistant.llm_client.urlopen", lambda *a, **kw: nullcontext(broken_response()))
    stream = client.chat_stream("system", "user")
    assert next(stream) == "partial"
    with pytest.raises(OSError, match="connection lost"):
        next(stream)
