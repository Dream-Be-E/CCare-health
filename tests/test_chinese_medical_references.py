from types import SimpleNamespace

from medical_assistant.agents import chinese_references
from medical_assistant.agents.chinese_references import ChineseMedicalReferenceAgent
from medical_assistant.clinical_rationale import report_explanation
from medical_assistant.clinical_references import clinical_references
from medical_assistant.models import PhenotypeProfile
from medical_assistant.tools import web_search


def test_clinical_background_needs_both_current_findings_and_a_covered_condition():
    state = {"raw_symptoms": ["家人头痛，我嗓子干，没有咳嗽"]}
    assert not clinical_references(state, "偏头痛")
    assert not clinical_references(state, "胃食管反流病")
    assert not clinical_references(state, "感冒后咳嗽")
    cold, = clinical_references(state, "急性上呼吸道感染（普通感冒）")
    assert "急性咳嗽" in cold.title
    assert not clinical_references({"symptoms": ["咳嗽已经好了"]}, "感冒")
    assert len(clinical_references({"symptoms": ["干咳"]}, "流行性感冒")) == 1


def test_saved_report_preserves_mechanisms_and_uses_only_its_own_observations():
    record = {
        "name": "普通感冒", "matching_symptoms": ["干咳", "咽痛"],
        "rationale": "尚不能进一步确认。",
        "evidence_records": [{"kind": "user_reported", "source": "current_input",
                              "text": "家人干咳，我只有咽痛，没有咳嗽"}],
    }
    basis, differential = report_explanation(record)
    assert "感觉神经" in basis and "咳嗽" not in basis and not differential
    original = "咽部黏膜的炎症刺激感觉神经，引起咽痛。"
    record["rationale"] = original + "\n\n暂无法确认，仍需结合检查。"
    assert report_explanation(record) == (original, "")
    record.update(name="偏头痛", rationale="未提供病程，无法确认。")
    assert report_explanation(record) == ("", "")


def test_cough_report_uses_chinese_references_without_network(monkeypatch):
    monkeypatch.setenv("ENABLE_ONLINE_LITERATURE_SEARCH", "1")
    agent = ChineseMedicalReferenceAgent(web_search.BaiduWebSearchTool())
    profile = PhenotypeProfile(primary_symptoms=["干咳", "咽干"])

    def unexpected_search(*args, **kwargs):
        raise AssertionError("Local cough references should satisfy this request")

    monkeypatch.setattr(agent.web_search_tool, "search", unexpected_search)
    refs = agent.search(profile)

    assert len(refs) == 3
    assert refs[0].source == "中华全科医师杂志"
    assert "咳嗽变异性哮喘" in refs[1].title
    assert "上气道咳嗽综合征" in refs[2].excerpt
    assert len({ref.link for ref in refs}) == 3
    assert all("pubmed" not in ref.link for ref in refs)


def test_online_search_falls_through_to_relevant_chinese_publisher(monkeypatch):
    monkeypatch.setenv("ENABLE_ONLINE_LITERATURE_SEARCH", "1")
    agent = ChineseMedicalReferenceAgent(web_search.BaiduWebSearchTool(
        config=web_search.get_baidu_search_config(enabled=True),
    ))
    queries = []

    def first_provider(query, *_args):
        queries.append(query)
        return [
            {"title": "Nausea and vomiting", "url": "https://www.nhc.gov.cn/test/article"},
            {"title": "恶心和呕吐", "url": "https://www.nhc.gov.cn.example.com/article"},
            {"title": "儿童视力筛查", "url": "https://www.nhc.gov.cn/test/other"},
        ]

    def second_provider(query, *_args):
        queries.append(query)
        return [
            {"title": "恶心呕吐的医学评估", "url": "https://www.nhc.gov.cn/test/assessment"},
        ]

    monkeypatch.setattr(web_search, "_provider_chain", lambda _settings: ["duckduckgo", "bing"])
    monkeypatch.setattr(web_search, "_search_duckduckgo", first_provider)
    monkeypatch.setattr(web_search, "_search_bing", second_provider)
    monkeypatch.setattr(chinese_references, "_dashscope_sources", lambda _topics: [])
    monkeypatch.setattr(chinese_references, "_source_opens", lambda _link: True)
    profile = PhenotypeProfile(primary_symptoms=["恶心", "姓名李某某"])

    refs = agent.search(profile)

    assert queries == ["恶心 医学 指南"] * 2
    assert [ref.title for ref in refs] == ["恶心呕吐的医学评估"]
    assert refs[0].source == "国家卫生健康委员会"


def test_bailian_fallback_uses_search_metadata_and_recognizes_free_text(monkeypatch):
    monkeypatch.setenv("ENABLE_ONLINE_LITERATURE_SEARCH", "1")
    tool = SimpleNamespace(enabled=True, search=lambda *_args, **_kwargs: [])
    config = SimpleNamespace(
        api_url="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        api_key="fake-test-key",
    )
    monkeypatch.setattr(chinese_references, "get_tongyi_config", lambda: config)
    monkeypatch.setattr(chinese_references, "_source_opens", lambda _link: True)

    def post(url, **kwargs):
        assert url.startswith("https://dashscope.aliyuncs.com/api/")
        assert kwargs["allow_redirects"] is False
        message = kwargs["json"]["input"]["messages"][0]["content"]
        assert "失眠" in message
        assert "李某" not in message
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"output": {
                "choices": [{"message": {"content": "失眠虚构指南"}}],
                "search_info": {"search_results": [
                    {"title": "失眠指南", "url": "https://cmab.yiigle.com/uploads/guide_html/insomnia.html"},
                    {"title": "失眠文章", "url": "https://journal.ceshi.yiigle.com/paper/test"},
                    {"title": "便秘指南", "url": "https://cs.medjournals.cn/article/doi/full/test"},
                ]},
            }},
        )

    monkeypatch.setattr(chinese_references.requests, "post", post)
    refs = ChineseMedicalReferenceAgent(tool).search(
        PhenotypeProfile(primary_symptoms=["李某失眠一周"]),
    )

    assert [(ref.title, ref.source) for ref in refs] == [("失眠指南", "中华医学期刊全文数据库")]


def test_source_check_rejects_publisher_error_and_accepts_open_pdf(monkeypatch):
    class Response:
        ok = True
        is_redirect = False
        encoding = "utf-8"

        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def iter_content(self, **_kwargs):
            yield self.data

    def get(url, **_kwargs):
        if url.endswith(".pdf"):
            return Response(b"%PDF-1.4")
        return Response("<title>Err Page -- 中华医学期刊网</title>".encode("utf-8"))

    monkeypatch.setattr(chinese_references.requests, "get", get)

    assert not chinese_references._source_opens("https://cs.medjournals.cn/article/error")
    assert chinese_references._source_opens("https://io.ctdm.org.cn/upload/guide.pdf")
