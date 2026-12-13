from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from medical_assistant.agents.care import CareRecommendationAgent
from medical_assistant.hospital_db import HospitalDB
from medical_assistant.models import DiseasePrediction, DoctorRecommendation
from medical_assistant.prompts.diagnostic_agent import DIAGNOSTIC_AGENT_SYSTEM_PROMPT
from medical_assistant.unified import (
    doctor_to_public_dict,
    is_verified_hospital_recommendation,
)
from streamlit.testing.v1 import AppTest


class FakeWebSearch:
    enabled = True

    def search(self, query, top_k=3, site_restrict=""):
        from medical_assistant.tools.web_search import WebSearchResult

        return [WebSearchResult(
            title="杭州市测试医院 神经内科 专家介绍",
            snippet="杭州市测试医院神经内科官方介绍与门诊信息。",
            link="https://www.testhospital.cn/departments/neurology",
            query=query,
        )]


class FakeExtractionLLM:
    enabled = True

    def chat(self, **_kwargs):
        return '{"doctors":[{"name":"李明","title":"主任医师"}]}'


class EmptyHospitalDB:
    def lookup(self, *_args, **_kwargs):
        return []

    def cache_search_result(self, *_args, **_kwargs):
        return None


DB_PATH = Path(__file__).parents[1] / "medical_assistant" / "data" / "hospital_db.json"


def test_local_hospital_match_is_not_presented_as_a_fake_doctor() -> None:
    recommendations = HospitalDB(DB_PATH).lookup("石家庄市", "神经内科")

    assert recommendations
    first = recommendations[0]
    assert first.hospital_name == "河北医科大学第二医院"
    assert first.expert_name == ""
    assert first.title == ""
    assert first.hospital_level == "三级甲等"
    assert first.information_source == "预置数据"


def test_public_recommendation_keeps_hospital_and_department_evidence() -> None:
    recommendation = HospitalDB(DB_PATH).lookup("石家庄", "神经内科")[2]

    public = doctor_to_public_dict(recommendation)

    assert public["name"] == ""
    assert public["title"] == ""
    assert public["hospital_level"] == "三级甲等"
    assert public["department_note"] == "河北省神经医学中心，以脑病诊疗为特色"
    assert "本地预置数据库" in public["reason"]


def test_unmatched_department_does_not_create_a_generic_tertiary_hospital() -> None:
    recommendations = HospitalDB(DB_PATH).lookup("石家庄", "心血管内科")

    assert recommendations == []


def test_missing_department_does_not_trigger_a_hospital_fallback() -> None:
    prediction = DiseasePrediction(
        disease_name="待评估",
        probability=0.5,
        confidence="低",
        rationale="信息不足",
        matched_symptoms=[],
        matched_history=[],
        supporting_evidence=[],
        department="",
    )

    assert CareRecommendationAgent().recommend("石家庄", [prediction]) == []


def test_different_departments_search_concurrently(monkeypatch) -> None:
    agent = CareRecommendationAgent()
    agent.hospital_db = EmptyHospitalDB()
    departments = ["呼吸内科", "耳鼻咽喉科", "全科医学科"]
    started = Barrier(len(departments), timeout=4)
    searched = []

    def search(_city, department, _disease):
        searched.append(department)
        started.wait()
        return "", False

    monkeypatch.setattr(agent, "_search_snippets", search)
    predictions = [
        DiseasePrediction(disease_name=department, department=department, probability=0.5,
                          confidence="中", rationale="", matched_symptoms=["咳嗽"],
                          matched_history=[], supporting_evidence=[])
        for department in departments
    ]

    assert agent.recommend("石家庄", predictions) == []
    assert sorted(searched) == sorted(departments)


def test_unverified_doctor_is_omitted_instead_of_downgraded() -> None:
    rec = DoctorRecommendation(
        expert_name="未核验医生",
        title="主任医师",
        department="心血管内科",
        hospital_name="测试医院",
        clinic_address="",
        appointment_method="",
        contact_info="",
        recommendation_reason="搜索摘要提及",
    )
    agent = CareRecommendationAgent()

    assert agent._enforce_official_doctor_verification([rec], "") == []
    assert not hasattr(agent, "_rule_extract_from_snippets")


def test_only_explicitly_trusted_sources_enter_public_recommendations() -> None:
    base = dict(
        expert_name="",
        title="",
        department="神经内科",
        hospital_name="测试医院",
        clinic_address="",
        appointment_method="",
        contact_info="",
        recommendation_reason="",
    )

    assert is_verified_hospital_recommendation(DoctorRecommendation(
        **base,
        information_source="医院官方页面核验",
        evidence_url="https://hospital.example/dept",
        verified_at="2026-09-06T00:00:00+00:00",
    ))
    assert not is_verified_hospital_recommendation(
        DoctorRecommendation(**base, information_source="预置数据")
    )
    assert not is_verified_hospital_recommendation(
        DoctorRecommendation(**base, information_source="网页搜索(规则提取)")
    )


def test_recommendation_is_built_from_fetched_official_page_and_keeps_evidence() -> None:
    prediction = DiseasePrediction(
        disease_name="偏头痛待评估",
        probability=0.7,
        confidence="中",
        rationale="症状匹配",
        matched_symptoms=["头痛"],
        matched_history=[],
        supporting_evidence=[],
        department="神经内科",
    )
    page = (
        "<html><title>杭州市测试医院</title><body>"
        "杭州市测试医院位于杭州市。神经内科专家李明，主任医师。"
        "</body></html>"
    )
    agent = CareRecommendationAgent(FakeWebSearch(), FakeExtractionLLM())
    agent.hospital_db = EmptyHospitalDB()
    agent._fetch_url_text = lambda *_args, **_kwargs: page

    recommendations = agent.recommend("杭州", [prediction])

    assert recommendations
    first = recommendations[0]
    assert first.hospital_name == "杭州市测试医院"
    assert first.department == "神经内科"
    assert first.expert_name == "李明"
    assert first.title == "主任医师"
    assert first.information_source == "医院官方页面核验"
    assert first.evidence_url == "https://www.testhospital.cn/departments/neurology"
    assert first.verified_at
    assert first.verification_scope == "hospital_department_doctor"


def test_search_snippet_without_matching_page_body_is_never_recommended() -> None:
    prediction = DiseasePrediction(
        disease_name="偏头痛待评估",
        probability=0.7,
        confidence="中",
        rationale="症状匹配",
        matched_symptoms=["头痛"],
        matched_history=[],
        supporting_evidence=[],
        department="神经内科",
    )
    agent = CareRecommendationAgent(FakeWebSearch(), FakeExtractionLLM())
    agent.hospital_db = EmptyHospitalDB()
    agent._fetch_url_text = lambda *_args, **_kwargs: "<html><body>无关网页</body></html>"

    assert agent.recommend("杭州", [prediction]) == []


def test_agent_prompt_forbids_hospital_fallback_content() -> None:
    assert "无法验证时直接省略" in DIAGNOSTIC_AGENT_SYSTEM_PROMPT
    assert "门诊接诊团队" not in DIAGNOSTIC_AGENT_SYSTEM_PROMPT


class FakeRecommendationEngine:
    def __init__(self, result):
        self.result = result

    def run_text(self, *_args, progress_callback=None, stream_callback=None, **_kwargs):
        progress_callback("📍", "就医推荐", "匹配本地医院资源")
        return self.result


def _base_result(doctors):
    return {
        "source": "unified_engine",
        "patient_summary": "根据当前信息建议线下评估。",
        "potential_diagnoses": [{
            "name": "高血压待评估",
            "probability": 0.72,
            "confidence": 0.72,
            "rationale": "血压记录偏高",
            "matching_symptoms": ["血压偏高"],
            "supporting_evidence": [],
            "department": "心血管内科",
            "diagnostic_tests": ["动态血压监测"],
        }],
        "doctor_recommendations": doctors,
        "specialist_recommendations": [{
            "condition": "高血压待评估",
            "department": "心血管内科",
            "doctors": doctors,
        }],
        "lifestyle_advice": {
            "daily_habits": [],
            "disease_specific_advice": [],
            "warning_signs": [],
        },
        "next_steps": [],
        "questions_for_doctor": [],
        "disclaimer": "仅供参考。",
        "triage_level": "routine",
    }


def _render_result(result, monkeypatch):
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    with patch(
        "medical_assistant.unified.get_unified_engine",
        return_value=FakeRecommendationEngine(result),
    ):
        app = AppTest.from_file("app.py")
        app.session_state["authenticated"] = True
        app.session_state["auth_email"] = "user@example.com"
        app.session_state["auth_user_key"] = "recommendation-test"
        app.session_state["active_module"] = "病情诊断"
        app.session_state["medical_ai_consent"] = True
        app.run(timeout=30)
        app.text_area(key="diag_symptom_text").set_value("最近多次测量血压偏高")
        next(
            button for button in app.button
            if button.label == "开始 AI 综合诊断分析"
        ).click().run(timeout=30)
    assert not list(app.exception)
    return "\n".join([str(item.value) for item in app.markdown] + [item.proto.body for item in app.get("html")])


def test_condition_cards_only_show_available_explanations(monkeypatch) -> None:
    result = _base_result([])
    first = result["potential_diagnoses"][0]
    result["potential_diagnoses"].append(dict(first, name="另一候选方向", rationale=""))
    result["potential_diagnoses"].append({"name": "未返回理由的候选方向"})
    rendered = _render_result(result, monkeypatch)
    assert "原报告说明" not in rendered
    assert "医学依据</strong>" not in rendered
    assert "另一候选方向" in rendered and "未返回理由的候选方向" in rendered
    assert "建议优先挂 心血管内科" in rendered and "动态血压监测" in rendered


def test_condition_card_separates_basis_from_differential_and_links_reading(monkeypatch):
    result = _base_result([])
    result["potential_diagnoses"][0].update(
        name="普通感冒",
        rationale="病毒感染可能使咳嗽反射更敏感。\n\n若接触花粉后反复鼻痒，更支持过敏性鼻炎。",
        references=[{"title": "咳嗽指南", "link": "https://medphy.yiigle.com/uploads/guide_html/6583.html"}],
    )
    rendered = _render_result(result, monkeypatch)
    assert "医学依据</strong>　病毒感染可能使咳嗽反射更敏感。" in rendered
    assert "鉴别要点</strong>　若接触花粉后反复鼻痒，更支持过敏性鼻炎。" in rendered
    assert "相关医学资料" in rendered and "咳嗽指南</a>" in rendered
    assert "为什么考虑：" not in rendered


def test_saved_report_shows_mechanism_instead_of_scores_and_old_recaps(monkeypatch):
    result = _base_result([])
    old = ("急性上呼吸道感染（普通感冒）可解释先咽干后咳嗽、病程2天、不发热且无痰的干咳表现，"
           "且患者自述与以往类似发作相符；但未提供鼻塞、流涕、乏力等伴随症状及咽部体征信息，尚不能进一步确认。")
    result["potential_diagnoses"][0].update(
        name="急性上呼吸道感染（普通感冒）", probability=0.65, confidence_label="中",
        rationale=old, supporting_evidence=[old], matching_symptoms=["咽干", "干咳"],
        department="全科医学科", diagnostic_tests=[],
    )
    rendered = _render_result(result, monkeypatch)
    assert "医学依据</strong>" in rendered and "黏膜" in rendered and "咳嗽反射" in rendered
    assert "诱发干咳" in rendered and "就诊建议" in rendered
    for term in ("原报告说明", "未提供鼻塞", "尚不能进一步确认", "与以往类似", "匹配等级", "匹配强度",
                 "证据匹配", "不是患病概率", "mini-meter", "65%（"):
        assert term not in rendered
    assert result["potential_diagnoses"][0]["rationale"] == old


def test_ui_does_not_render_generic_tertiary_hospital_fallback(monkeypatch) -> None:
    legacy_fallback = [{
        "hospital": "石家庄三级医院",
        "department": "心血管内科",
        "information_source": "legacy fallback",
    }]
    rendered = _render_result(_base_result(legacy_fallback), monkeypatch)

    assert "石家庄三级医院" not in rendered
    assert "按病症方向匹配就诊资源" not in rendered
    assert "暂未找到" not in rendered


def test_ui_replaces_team_placeholder_with_hospital_details(monkeypatch) -> None:
    doctors = [{
        "name": "门诊接诊团队",
        "title": "门诊专家",
        "hospital": "测试医院",
        "department": "心血管内科",
        "hospital_level": "三级甲等",
        "department_note": "设有高血压专病门诊",
        "reason": "城市与科室精确匹配。",
        "information_source": "医院官方页面核验",
        "evidence_url": "https://hospital.example/dept",
        "evidence_title": "医院神经内科官方页面",
        "verified_at": "2026-09-06T00:00:00+00:00",
    }]

    rendered = _render_result(_base_result(doctors), monkeypatch)

    assert "门诊接诊团队" not in rendered
    assert "测试医院" in rendered
    assert "三级甲等；设有高血压专病门诊" in rendered
    assert "推荐依据：城市与科室精确匹配。" in rendered
    assert "医院神经内科官方页面" in rendered


def test_city_hospitals_follow_the_diagnosis_form_before_analysis(monkeypatch) -> None:
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    monkeypatch.setenv("CCARE_AMAP_WEB_KEY", "")
    app = AppTest.from_file("app.py")
    app.session_state["authenticated"] = True
    app.session_state["auth_email"] = "user@example.com"
    app.session_state["auth_user_key"] = "city-hospital-test"
    app.session_state["active_module"] = "病情诊断"
    app.session_state["medical_ai_consent"] = True
    app.run(timeout=30)

    app.selectbox(key="diag_city_choice").set_value("北京").run(timeout=30)
    rendered = "\n".join(str(item.value) for item in app.markdown)
    assert "北京协和医院" in rendered
    assert "河北医科大学第二医院" not in rendered

    app.selectbox(key="diag_city_choice").set_value("其他/手动输入").run(timeout=30)
    app.text_input(key="diag_city_custom").set_value("南京市").run(timeout=30)
    rendered = "\n".join(str(item.value) for item in app.markdown)
    assert "南京鼓楼医院" in rendered
    assert "北京协和医院" not in rendered
    assert app.session_state["diagnosis_result"] is None

    app.text_input(key="diag_city_custom").set_value("佛山市").run(timeout=30)
    rendered = "\n".join(str(item.value) for item in app.markdown)
    assert "在高德地图查找佛山的医院" in rendered
    assert "南京鼓楼医院" not in rendered
    assert not list(app.exception)


def test_map_lookup_filters_out_of_city_places_and_non_hospitals() -> None:
    from medical_assistant.tools.city_hospitals import search_city_hospitals

    hospital = {
        "name": "佛山市第一人民医院",
        "address": "岭南大道北81号",
        "cityname": "佛山市",
        "typecode": "090101",
    }
    with patch("medical_assistant.tools.city_hospitals.requests.get") as get:
        get.return_value.json.return_value = {
            "status": "1",
            "pois": [
                {**hospital, "name": "广州市第一人民医院", "cityname": "广州市"},
                {**hospital, "name": "医院停车场", "typecode": "150904"},
                hospital,
                hospital,
            ],
        }
        results = search_city_hospitals("佛山", "test-key")

    assert get.call_args.kwargs["params"]["citylimit"] == "true"
    assert [item["name"] for item in results] == ["佛山市第一人民医院"]
