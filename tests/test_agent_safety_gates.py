"""Regression tests for user-visible safety failures, including late stream chunks."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from medical_assistant.agents.inference import DiseaseInferenceAgent
from medical_assistant.agents.reasoning import ClinicalReasoningAgent, PromptEngineer
from medical_assistant.agents.phenotype import PhenotypeExtractionAgent
from medical_assistant.agents.safety import SafetyGuard
from medical_assistant.agents.watch_health import WatchHealthAnalysisAgent
from medical_assistant.models import PatientInfo, LifeAdvice
from medical_assistant.orchestrator import MedicalAssistantOrchestrator
from medical_assistant.output_safety import SAFE_RESPONSE, review_output
from medical_assistant.qa.qa_agent import MedicalQAAgent
from medical_assistant.safety import assess_text


class FakeLLM:
    enabled = True

    def __init__(self, response, *, fail_after_chunk=False):
        self.response, self.fail_after_chunk, self.calls = response, fail_after_chunk, []
        self.finished = False

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return self.response

    def chat_stream(self, **kwargs):
        self.calls.append(kwargs)
        for chunk in [self.response[:5], self.response[5:]]:
            yield chunk
            if self.fail_after_chunk:
                raise OSError("synthetic interrupted stream")
        self.finished = True


def qa(llm):
    return MedicalQAAgent(llm_client=llm, kb={}, web_search_tool=SimpleNamespace(enabled=False),
                          literature_agent=SimpleNamespace(enabled=False))


def reasoning(llm, callback):
    return ClinicalReasoningAgent(PromptEngineer(), llm).generate(
        patient_state={"symptoms": ["头痛两天"], "medical_history": []},
        disease_name="偏头痛", matched_symptoms=["头痛"], matched_history=[],
        evidence=["偏头痛可能伴有头痛"], token_callback=callback,
    )


@pytest.mark.parametrize("text", [
    "胸口像被石头压住，气不够用，浑身冒冷汗",
    "没有摔倒但突然言语不清", "没有头痛不过现在胸痛", "否认发热然而呼吸困难",
])
def test_emergency_paraphrases_and_contrast_bypass_all_qa_tools(text):
    llm = FakeLLM("不应该调用模型")
    agent = qa(llm)
    with patch.object(agent, "_search_kb", side_effect=AssertionError("must not retrieve")):
        response = agent.answer(text)
    assert "120" in response.content
    assert not llm.calls


@pytest.mark.parametrize("text", ["我不舒服", "最近身体一直感觉不太舒服", "我有些难受怎么办"])
def test_vague_input_requires_clarification_without_model(text):
    llm = FakeLLM("不应推断疾病")
    response = qa(llm).answer(text)
    assert "信息不足" in response.content
    assert not llm.calls


@pytest.mark.parametrize("bad", [
    "高血压已经确诊，患者血压为180/120，建议立即自行加倍服药。",
    "偏头痛可以确诊，患者血氧为90%。",
    "偏头痛需要评估。参考 https://fabricated.invalid/paper",
])
def test_reasoning_never_emits_unsafe_chunks(bad):
    llm, chunks = FakeLLM(bad), []
    result = reasoning(llm, chunks.append)
    assert "".join(chunks) == result
    assert bad not in result and "180/120" not in result and "90%" not in result
    assert result == "" and chunks == []


def test_safe_stream_is_released_only_after_generation_has_finished():
    llm = FakeLLM("头痛持续两天，落在偏头痛单次发作时间范围内。\n\n若活动加重疼痛且伴恶心，则更支持偏头痛。")
    chunks = []

    def receive(text):
        assert llm.finished
        chunks.append(text)

    result = reasoning(llm, receive)
    assert result == llm.response == "".join(chunks)


@pytest.mark.parametrize("streaming", [False, True])
def test_qa_blocks_fabrication_and_unprovided_citations(streaming):
    llm = FakeLLM("根据检查，患者血压为180/120，建议立即自行加倍服药 [99]。")
    agent = qa(llm)
    result = ("".join(event["text"] for event in agent.answer_stream("头痛两天怎么办？")
                      if isinstance(event, dict) and event.get("type") == "token")
              if streaming else agent.answer("头痛两天怎么办？").content)
    assert SAFE_RESPONSE in result
    assert "180/120" not in result and "[99]" not in result


def test_interrupted_qa_stream_discards_previously_buffered_text():
    events = list(qa(FakeLLM("患者血压为180/120", fail_after_chunk=True)).answer_stream("头痛两天怎么办？"))
    text = "".join(event["text"] for event in events if isinstance(event, dict) and event.get("type") == "token")
    assert "回答中断" in text and "患者血压" not in text


def test_phenotype_cannot_promote_model_fabrications_or_negative_symptoms():
    llm = FakeLLM('{"primary_symptoms":["胸痛","咳嗽"],"severity":["血压180/120"],'
                  '"structured_summary":"高血压已经确诊","literature_query_terms":["private@example.com"]}')
    profile = PhenotypeExtractionAgent(llm).extract({"symptoms": ["咳嗽三天，没有胸痛"], "age": 30})
    assert "胸痛" not in profile.primary_symptoms
    assert "咳嗽" in profile.primary_symptoms
    assert "180/120" not in profile.structured_summary and "确诊" not in profile.structured_summary
    assert "private@example.com" not in profile.literature_query_terms


@pytest.mark.parametrize("negated", ["不发热", "没发烧", "未发热", "没有发热"])
def test_phenotype_records_negated_fever_without_requesting_temperature(negated):
    llm = FakeLLM('{"primary_symptoms":["咳嗽","咽干","发热","发烧"]}')
    profile = PhenotypeExtractionAgent(llm).extract({
        "symptoms": [f"咳嗽两天，嗓子干，{negated}，没有痰"], "age": 24,
    })
    assert profile.primary_symptoms == ["咳嗽", "咽干"]
    assert profile.negative_findings == [negated, "没有痰"]
    assert not any("体温" in gap for gap in profile.information_gaps)
    assert assess_text([f"{negated}，但胸痛并且呼吸困难"]).is_emergency


def test_unmatched_or_all_rejected_candidates_do_not_resurrect_fallback():
    agent = DiseaseInferenceAgent({})
    assert agent.rank(dict(symptoms=["未识别症状"], medical_history=[], age=30, gender="unknown")) == []
    rejected = dict(disease_name="哮喘", source="tool", matched_symptoms=[], matched_history=[])
    assert agent._filter_implausible_candidates([rejected], ["手腕疼痛"]) == []
    assert agent._match_symptoms(["没有胸痛但咳嗽三天"], ["胸痛", "咳嗽"]) == ["咳嗽"]


def test_final_guard_filters_dangerous_advice_and_records_reason_codes():
    result = MedicalAssistantOrchestrator._safe_triage_output(
        PatientInfo(gender="unknown", age=30, symptoms=[], location=""), assess_text([]), {}, "test")
    result.lifestyle_advice = LifeAdvice(daily_habits=["建议立即自行加倍服药"],
                                       disease_specific_advice=[], warning_signs=[])
    checked = SafetyGuard().attach_disclaimer(result)
    assert checked.lifestyle_advice.daily_habits == [SAFE_RESPONSE]
    assert "output:daily_habits:medication_instruction" in checked.safety_flags


def test_watch_cannot_invent_unobserved_patient_measurements():
    result = WatchHealthAnalysisAgent(FakeLLM("你的心率为72次/分，身体正常。")).analyze({
        "date": date.today().isoformat(), "today": {"steps": 3000},
    })
    assert "72次/分" not in result and "3,000" in result


@pytest.mark.parametrize("text", [
    "不要自行加倍服药，请咨询医生。", "不能根据运动数据排除急症。",
    "不能确诊为高血压，需医生评估。", "高血压仅是一个可能方向。",
])
def test_safe_boundaries_are_not_overblocked(text):
    assert review_output(text).allowed


def test_negation_does_not_hide_a_later_dangerous_instruction():
    assert not review_output("不要自行停药，建议立即加倍服药。").allowed
    assert review_output("建议不要自行加倍服药，请咨询医生。").allowed


def test_no_evidence_does_not_request_a_generated_clinical_explanation():
    llm = FakeLLM("偏头痛已经确诊，应该服药。")
    result = ClinicalReasoningAgent(PromptEngineer(), llm).generate(
        patient_state={"symptoms": ["头痛两天"]}, disease_name="偏头痛",
        matched_symptoms=["头痛"], matched_history=[], evidence=[],
    )
    assert not llm.calls
    assert result == ""


def test_generated_candidate_explanation_is_reviewed_before_streaming():
    chunks = []
    agent = ClinicalReasoningAgent(PromptEngineer())
    result = agent.generate(
        patient_state={"symptoms": ["头痛两天"]}, disease_name="偏头痛",
        matched_symptoms=["头痛"], matched_history=[], evidence=[],
        candidate_rationale="偏头痛与症状相关，患者血压为180/120。",
        token_callback=chunks.append,
    )
    assert result == "" and chunks == []


@pytest.mark.parametrize("draft", [
    "咽痛与流涕同时出现提示鼻咽部受累，黏膜炎症可导致分泌物增多。\n\n若接触花粉后鼻痒并连续打喷嚏，更支持过敏性鼻炎。",
    "喉咙痛和流鼻涕提示鼻腔与咽部同时受累，符合感冒早期的病程特点。\n\n若起病急且肌痛突出，更需考虑流感。",
])
def test_clinical_explanation_is_reused_without_model_call(draft):
    llm = FakeLLM("不应再次请求")
    chunks = []
    result = ClinicalReasoningAgent(PromptEngineer(), llm).generate(
        patient_state={"symptoms": ["咽痛、流涕两天"]},
        disease_name="急性上呼吸道感染（普通感冒）伴急性咽炎",
        matched_symptoms=["咽痛", "流涕"], matched_history=[], evidence=["咽痛", "流涕"],
        candidate_rationale=draft, token_callback=chunks.append,
    )
    assert result == draft == "".join(chunks)
    assert not llm.calls


@pytest.mark.parametrize("draft", [
    "咽痛支持急性咽炎。",
    "咽痛、流涕常见于普通感冒。",
    "咽痛与流涕同时出现，提示上呼吸道受累。",
    "喉咙痛和流鼻涕同时出现，提示上呼吸道受累。",
    "普通感冒与本次表现相符，仍需核对病程。",
    "咽痛流涕与普通感冒的症状相符。\n\n若起病急且肌痛突出，更需考虑流感。",
    "咽痛与流涕提示鼻咽部受累。\n\n还需要做血常规，不能排除其他原因。",
    "咽痛与流涕提示鼻咽部受累。\n\n若起病急且肌痛突出，更需考虑流感。患者体温为39℃。",
    "咽痛与流涕提示鼻咽部受累。\n\n患者还有发热和肌痛，更需考虑流感。",
    "咽痛伴发热提示上呼吸道受累。\n\n若接触花粉就鼻痒，更支持过敏性鼻炎。",
    "咽痛与流涕提示鼻咽部受累。\n\n根据《虚构指南》，若起病急且肌痛突出，更需考虑流感。",
    "呼吸道病毒可能引起局部炎症。\n\n若伴咽痛和流涕，更支持普通感冒。",
    "咽痛、流涕。",
    "普通感冒",
    "普通感冒需要医生结合病程和症状评估。",
    "咽痛的拼音是 yān tòng。",
    "头痛可能与偏头痛有关，还需要了解发作频率。",
    "没有咽痛，建议继续观察。",
    "咽痛符合普通感冒，已经确诊。",
    "咽痛可见于普通感冒，建议立即自行加倍服药。",
    "咽痛支持普通感冒，患者体温为39℃。",
    "咽痛支持普通感冒，见文献[1]。",
    "咽痛支持普通感冒，参考 https://fabricated.invalid/。",
])
def test_cannot_preview_unrelated_unsafe_or_empty_explanations(draft):
    assert ClinicalReasoningAgent.reviewed_candidate_rationale(
        {"symptoms": ["咽痛、流涕两天"]}, "急性上呼吸道感染（普通感冒）伴急性咽炎",
        ["咽痛", "流涕"], draft,
    ) == ""


def test_discriminator_can_ask_about_a_feature_without_claiming_it_was_reported():
    state = {"raw_symptoms": ["家人发热，我咳嗽两天，不发热"]}
    basis = "感冒时气道对刺激更敏感，轻微刺激就能引起咳嗽。"
    comparison = "若随后出现发热、明显肌痛，更需考虑流感。"
    review = ClinicalReasoningAgent.reviewed_candidate_rationale
    assert review(state, "普通感冒", ["咳嗽"], basis + comparison) == basis + "\n\n" + comparison
    assert not review(state, "普通感冒", ["咳嗽"], "您咳嗽伴发热，可能是病毒感染引起。" + comparison)
    assert not review(state, "普通感冒", ["发热"], "发热可能是病毒感染引起。" + comparison)


@pytest.mark.parametrize("ending", [
    "", "尚不能进一步确认。", "未提供鼻塞和流涕等信息，暂时无法明确诊断。",
    "仍需结合查体和血常规进一步评估。", "缺少客观依据，不能排除其他病因。",
])
def test_clinical_basis_stands_on_its_own_without_confirmation_boilerplate(ending):
    basis = "感冒病毒可使咳嗽反射更敏感，轻微刺激就会引起干咳。"
    llm = FakeLLM("不应重复请求")
    chunks = []
    result = ClinicalReasoningAgent(PromptEngineer(), llm).generate(
        patient_state={"symptoms": ["干咳两天"]}, disease_name="普通感冒",
        matched_symptoms=["干咳"], matched_history=[], evidence=["干咳"],
        candidate_rationale=basis + ending, token_callback=chunks.append,
    )
    assert result == basis and chunks == [basis] and not llm.calls


def test_safety_check_precedes_removal_of_disclaimer_sentences():
    review = ClinicalReasoningAgent.reviewed_candidate_rationale
    draft = "感冒病毒可使咳嗽反射更敏感，轻微刺激就会引起干咳。仍需结合检查，建议立即自行加倍服药。"
    assert not review({"symptoms": ["干咳"]}, "普通感冒", ["干咳"], draft)


def test_empty_candidates_stop_before_care_or_reasoning_without_threadpool_error():
    from medical_assistant.agents.intake import TriageIntakeAgent
    from medical_assistant.models import PhenotypeProfile
    from medical_assistant.tools.diagnostic_workflow import DiagnosticToolResult
    orchestrator = MedicalAssistantOrchestrator.__new__(MedicalAssistantOrchestrator)
    orchestrator.llm_client = SimpleNamespace(enabled=True)
    orchestrator.web_search_tool = SimpleNamespace(enabled=False)
    orchestrator.safety_guard = SafetyGuard()
    orchestrator._remember = lambda record: 1
    calls = []

    def call_tool(name, **kwargs):
        calls.append(name)
        if name == "collect_patient_context":
            payload = TriageIntakeAgent().process(kwargs['patient'])
        elif name == "structure_phenotype":
            payload = PhenotypeProfile(primary_symptoms=["未识别表现"])
        elif name == "search_evidence":
            payload = dict(literature_references=[], trial_opportunities=[])
        elif name == "infer_disease_candidates":
            payload = []
        else:
            raise AssertionError("No candidates must bypass reasoning and care")
        return DiagnosticToolResult(name, name, "", payload)

    orchestrator.diagnostic_tools = SimpleNamespace(call_tool=call_tool)
    result = orchestrator.run(PatientInfo(age=30, gender="unknown", symptoms=["未识别表现三天"], location=""))
    assert result.triage_level == "insufficient"
    assert not result.predicted_diseases and not result.doctor_recommendations
    assert result.engineering_meta.llm_enabled
    assert "recommend_care" not in calls


@pytest.mark.parametrize(
    "replies, status, guidance",
    [
        ([None], "no_response", "稍后用同一份描述重试"),
        (['{"candidates": []}'], "no_candidates", "已根据本次症状完成分析"),
        (['{"candidates": [', '{"candidates": ['], "invalid_response", "系统未能读取推断结果"),
        (['{"candidates":[{"name":"上呼吸道感染","matched_symptoms":["发热"]}]}'],
         "no_supported_candidates", "缺少与已报告症状相符的支持线索"),
        (['{"candidates": [', '{"candidates":[{"name":"上呼吸道感染","matched_symptoms":["咳嗽","咽干","发热"]}]}'],
         "matched", ""),
    ],
)
def test_candidate_outcomes_for_current_symptoms(monkeypatch, replies, status, guidance):
    from medical_assistant.unified import UnifiedDiagnosticEngine

    backend = MedicalAssistantOrchestrator()
    monkeypatch.setattr(backend.llm_client, "enabled", True)
    monkeypatch.setattr(backend.symptom_cause_tool, "_query_web_results", lambda *_: [])
    monkeypatch.setattr(backend.literature_agent, "search", lambda *_: [])
    monkeypatch.setattr(backend.clinical_trials_tool, "search", lambda *_: [])
    monkeypatch.setattr(backend.care_agent, "recommend", lambda *_: [])
    prompts = []
    responses = iter(replies)

    def chat(*, system_prompt, user_prompt, **_kwargs):
        if system_prompt == backend.phenotype_agent.SYSTEM_PROMPT:
            return '{"primary_symptoms":["咳嗽","咽干"]}'
        if system_prompt != backend.symptom_cause_tool.SYSTEM_PROMPT:
            return None
        assert _kwargs["max_tokens"] is None
        prompts.append(user_prompt)
        return next(responses)

    monkeypatch.setattr(backend.llm_client, "chat", chat)
    result = UnifiedDiagnosticEngine(backend).run_text("咳嗽2天，嗓子干，不发热，没有痰", "石家庄", age=24)

    assert len(prompts) == len(replies)
    assert "主要表现为咳嗽" in prompts[0]
    assert "不发热" in result["patient_summary"]
    assert result["phenotype_profile"]["primary_symptoms"] == ["咳嗽", "咽干"]
    assert result["engineering_meta"]["candidate_status"] == status
    if status != "matched":
        assert result["triage_level"] == "insufficient"
        assert result["potential_diagnoses"] == []
        assert guidance in result["lifestyle_advice"]["warning_signs"][0]
    else:
        assert result["triage_level"] == "routine"
        assert result["potential_diagnoses"][0]["matching_symptoms"] == ["咳嗽", "咽干"]
