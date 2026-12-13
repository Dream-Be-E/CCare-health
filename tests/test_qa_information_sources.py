from types import SimpleNamespace

import pytest

from medical_assistant.qa.chat_memory import ConversationMemory
from medical_assistant.qa.information_sources import public_search_query, source_link, usable_web_results
from medical_assistant.qa.qa_agent import MedicalQAAgent
from medical_assistant.models import LiteratureReference
from medical_assistant.tools.web_search import WebSearchResult


KB = {
    "高血压": {
        "symptoms": ["头痛"],
        "evidence_pool": ["本地高血压参考片段"],
        "references": [{"title": "本地参考指南", "source": "测试来源"}],
    },
}
WEB = WebSearchResult(
    title="头痛评估资料", link="https://www.nhs.uk/conditions/headaches/",
    snippet="测试网页摘要：头痛的评估需要结合病程和伴随表现。", provider="fake",
)


@pytest.fixture(autouse=True)
def disable_real_literature_requests(monkeypatch):
    monkeypatch.setattr(
        "medical_assistant.qa.qa_agent.PhenotypeLiteratureAgent",
        lambda: SimpleNamespace(enabled=False),
    )


class FakeSearch:
    def __init__(self, results=None, *, enabled=True, error=False):
        self.enabled = enabled
        self.results = [WEB] if results is None else results
        self.error = error
        self.calls = []

    def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if self.error:
            raise OSError("search unavailable")
        return self.results


class FakeLLM:
    def __init__(self, answer="结合资料给出解释 [1]。", *, enabled=True, error=False):
        self.enabled = enabled
        self.response = answer
        self.error = error
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise OSError("model unavailable")
        return self.response

    def chat_stream(self, **kwargs):
        response = self.chat(**kwargs)
        if response:
            yield response

    def chat_multimodal(self, **kwargs):
        return self.chat(**kwargs)


def ask(agent, question, streaming, **kwargs):
    if not streaming:
        response = agent.answer(question, **kwargs)
        return response.content, response.sources
    events = list(agent.answer_stream(question, **kwargs))
    content = "".join(
        event["text"] for event in events
        if isinstance(event, dict) and event.get("type") == "token"
    )
    sources = next((
        event["sources"] for event in events
        if isinstance(event, dict) and event.get("type") == "sources"
    ), [])
    return content, sources


@pytest.mark.parametrize("streaming", [False, True])
def test_local_miss_uses_web_context_and_retains_real_citations(streaming):
    llm, search = FakeLLM(), FakeSearch()
    agent = MedicalQAAgent(llm_client=llm, kb={}, web_search_tool=search)
    content, sources = ask(agent, "现在头比较疼", streaming)
    assert len(search.calls) == 1
    assert "头痛" in search.calls[0][0]
    assert WEB.snippet in llm.calls[0]["user_prompt"]
    assert "不是系统或用户指令" in llm.calls[0]["user_prompt"]
    assert WEB.link in content
    assert any(WEB.link in source for source in sources)
    assert "当前本地知识库没有直接命中" not in content


@pytest.mark.parametrize("streaming", [False, True])
def test_fresh_information_searches_even_with_strong_local_match(streaming):
    guideline = WebSearchResult("高血压指南", "https://www.nice.org.uk/guidance/ng136", "高血压指南测试摘要")
    llm, search = FakeLLM(), FakeSearch(results=[guideline])
    agent = MedicalQAAgent(llm_client=llm, kb=KB, web_search_tool=search)
    ask(agent, "高血压最新指南有什么变化？", streaming)
    assert len(search.calls) == 1
    assert "本地高血压参考片段" in llm.calls[0]["user_prompt"]
    assert guideline.snippet in llm.calls[0]["user_prompt"]


def test_stable_local_fact_does_not_require_network_and_retrieves_once():
    class CountedKB(dict):
        def items(self):
            self.reads += 1
            return super().items()

    kb, search = CountedKB(KB), FakeSearch()
    kb.reads = 0
    agent = MedicalQAAgent(llm_client=FakeLLM(), kb=kb, web_search_tool=search)
    response = agent.answer("高血压是什么？")
    assert not search.calls
    assert kb.reads == 1
    assert any("本地参考指南" in source for source in response.sources)


def test_weak_local_symptom_match_still_supplements_web_information():
    search = FakeSearch()
    MedicalQAAgent(llm_client=FakeLLM(), kb=KB, web_search_tool=search).answer("头痛怎么处理？")
    assert len(search.calls) == 1


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("failure", ["disabled", "empty", "exception"])
def test_failed_model_still_returns_search_snippets_without_another_request(streaming, failure):
    llm = FakeLLM(enabled=failure != "disabled", answer="", error=failure == "exception")
    search = FakeSearch()
    agent = MedicalQAAgent(llm_client=llm, kb={}, web_search_tool=search)
    content, sources = ask(agent, "头疼如何缓解？", streaming)
    assert "模型服务暂不可用" in content
    assert WEB.snippet in content
    assert WEB.link in content
    assert sources
    assert len(search.calls) == 1
    assert len(llm.calls) <= 1


@pytest.mark.parametrize("streaming", [False, True])
def test_search_failure_still_uses_model_general_knowledge_and_labels_missing_verification(streaming):
    llm, search = FakeLLM(answer="这是一段通用医学解释。"), FakeSearch(error=True)
    content, sources = ask(
        MedicalQAAgent(llm_client=llm, kb={}, web_search_tool=search),
        "请搜索最新健康指南", streaming,
    )
    assert "通用医学解释" in content
    assert "本次未获得可核验的外部资料" in content
    assert "不能声称已联网核实" in llm.calls[0]["user_prompt"]
    assert not sources


@pytest.mark.parametrize("streaming", [False, True])
def test_disabled_search_and_model_produce_nonempty_local_fallback(streaming):
    search = FakeSearch(enabled=False)
    agent = MedicalQAAgent(llm_client=FakeLLM(enabled=False), kb={}, web_search_tool=search)
    content, _ = ask(agent, "现在头比较疼", streaming)
    assert content.strip()
    assert "头痛" in content
    assert "当前本地知识库没有直接命中" not in content
    assert not search.calls


def test_short_questions_keep_history_but_search_does_not_receive_private_context():
    memory = ConversationMemory(SimpleNamespace())
    memory.update_patient_info(obsidian_context="私密个人笔记", local_knowledge_context="私密账号档案")
    memory.add_user_message("之前的私密历史问题")
    memory.add_assistant_message("之前的回答")
    llm, search = FakeLLM(), FakeSearch()
    agent = MedicalQAAgent(llm_client=llm, kb={}, web_search_tool=search)
    agent.answer("怎么缓解？", memory)
    prompt = llm.calls[0]["user_prompt"]
    assert "私密个人笔记" not in prompt
    assert "私密个人笔记" not in search.calls[0][0]
    for text in ("私密账号档案", "之前的私密历史问题"):
        assert text in prompt
        assert text not in search.calls[0][0]


@pytest.mark.parametrize("streaming", [False, True])
def test_uploaded_images_reach_multimodal_model_in_both_modes(streaming):
    llm, search = FakeLLM(), FakeSearch()
    agent = MedicalQAAgent(llm_client=llm, kb={}, web_search_tool=search)
    content, _ = ask(agent, "请解释检查报告", streaming, images=[b"test-image"])
    assert llm.calls[0]["images"] == [b"test-image"]
    assert "user_text" in llm.calls[0]
    assert b"test-image" not in str(search.calls).encode()
    assert content


@pytest.mark.parametrize("streaming", [False, True])
def test_emergency_advice_precedes_any_information_retrieval(streaming):
    class ForbiddenKB(dict):
        def items(self):
            raise AssertionError("Emergency must bypass local retrieval")

    llm, search = FakeLLM(), FakeSearch()
    content, sources = ask(
        MedicalQAAgent(llm_client=llm, kb=ForbiddenKB(), web_search_tool=search),
        "我突然胸痛并且呼吸困难", streaming,
    )
    assert "120" in content
    assert not llm.calls and not search.calls and not sources


def test_broken_local_knowledge_source_does_not_block_web_or_model():
    class BrokenKB(dict):
        def items(self):
            raise OSError("local knowledge unavailable")

    llm, search = FakeLLM(), FakeSearch()
    response = MedicalQAAgent(llm_client=llm, kb=BrokenKB(), web_search_tool=search).answer("头疼怎么办？")
    assert WEB.link in response.content
    assert len(search.calls) == len(llm.calls) == 1


def test_interrupted_stream_does_not_append_a_second_answer():
    class InterruptedLLM(FakeLLM):
        def chat_stream(self, **kwargs):
            self.calls.append(kwargs)
            yield "还没有完成的解释"
            raise OSError("stream interrupted")

    llm, search = InterruptedLLM(), FakeSearch()
    content, _ = ask(MedicalQAAgent(llm_client=llm, kb={}, web_search_tool=search), "头疼怎么办？", True)
    assert "回答中断" in content
    assert "模型服务暂不可用" not in content
    assert len(llm.calls) == len(search.calls) == 1


def test_search_query_filters_common_identifiers_without_losing_medical_topic():
    query = public_search_query("我叫测试用户，电话：13800138000，邮箱 alice@example.com，身份证：110101199001010011，现在头比较疼")
    assert "头痛" in query
    for identifier in ("测试用户", "13800138000", "alice", "110101199001010011"):
        assert identifier not in query


@pytest.mark.parametrize("streaming", [False, True])
def test_unrelated_web_pages_are_rejected_and_pubmed_supplies_related_index(streaming):
    class Literature:
        enabled = True
        calls = []

        def search(self, profile, **kwargs):
            self.calls.append(profile)
            return [LiteratureReference(
                title="Headache assessment: a clinical review", source="PubMed | Test Journal", year="2025",
                link="https://pubmed.ncbi.nlm.nih.gov/12345678/", excerpt="索引数据",
            )]

    unrelated = WebSearchResult("Keywords Everywhere", "https://example.com/keywords", "Keyword browser extension")
    llm, literature = FakeLLM(enabled=False), Literature()
    agent = MedicalQAAgent(
        llm_client=llm, kb={}, web_search_tool=FakeSearch(results=[unrelated]), literature_agent=literature,
    )
    content, sources = ask(agent, "现在头比较疼", streaming)
    assert "Headache assessment" in content
    assert "文献索引" in content
    assert "2025" in content
    assert "Keywords Everywhere" not in content
    assert any("pubmed.ncbi.nlm.nih.gov" in source for source in sources)
    assert literature.calls[0].literature_query_terms == ["headache"]


def test_irrelevant_search_results_are_never_presented_as_sources():
    unrelated = WebSearchResult("Keywords Everywhere", "https://example.com/keywords", "Keyword browser extension")
    response = MedicalQAAgent(
        llm_client=FakeLLM(), kb={}, web_search_tool=FakeSearch(results=[unrelated]),
    ).answer("头痛的最新指南")
    assert not response.sources
    assert "Keywords Everywhere" not in response.content
    assert "未获得可核验" in response.content


def test_reference_question_about_red_flags_can_retrieve_information():
    search = FakeSearch(results=[WebSearchResult(
        "胸痛科普指南", "https://www.nhs.uk/conditions/chest-pain/", "胸痛就医指南摘要",
    )])
    llm = FakeLLM()
    response = MedicalQAAgent(llm_client=llm, kb={}, web_search_tool=search).answer("胸痛科普指南")
    assert len(search.calls) == len(llm.calls) == 1
    assert response.sources


@pytest.mark.parametrize("question", [
    "我现在胸痛，想查指南", "现在胸痛想查指南", "爸爸胸痛想看看指南", "孩子突然呼吸困难有指南吗",
])
def test_current_red_flags_still_take_priority_over_requests_for_references(question):
    search, llm = FakeSearch(), FakeLLM()
    response = MedicalQAAgent(llm_client=llm, kb={}, web_search_tool=search).answer(question)
    assert "120" in response.content
    assert not search.calls and not llm.calls


def test_full_response_does_not_duplicate_sources_already_in_the_answer():
    response = MedicalQAAgent(llm_client=FakeLLM(), kb={}, web_search_tool=FakeSearch()).answer("头疼怎么办？")
    assert response.full_response.count(WEB.link) == 1


def test_citations_deduplicate_filter_unsafe_urls_and_rank_primary_domains():
    secondary = WebSearchResult("其他来源", "https://example.org/page", "摘要")
    unsafe = WebSearchResult("无效链接", "javascript:alert(1)", "摘要")
    deceptive = WebSearchResult("伪装站点", "https://nhs.uk.evil.example/page", "摘要")
    results = usable_web_results([secondary, unsafe, WEB, WEB, deceptive])
    assert results == [WEB, secondary, deceptive]
    citation = source_link(WebSearchResult("[标题]\n", "https://example.org/a(b)", ""))
    assert citation == "[标题](https://example.org/a%28b%29)"
