import pytest
from streamlit.testing.v1 import AppTest

from medical_assistant.agents.watch_symptom import WatchSymptomCorrelationAgent


def test_correlates_only_observed_activity_with_reported_symptoms():
    context = {
        "source": "CCare Watch",
        "updatedAt": 1791000000000,
        "metrics": {"steps": 3000, "distanceMeters": 2200},
        "history": [
            {"date": "2026-09-29", "steps": 8000},
            {"date": "2026-09-30", "steps": 9000},
            {"date": "2026-10-01", "steps": 8500},
            {"date": "2026-10-02", "steps": 3000},
        ],
    }

    analysis = WatchSymptomCorrelationAgent().analyze(
        "走路时头晕", context, {"potential_diagnoses": [{"name": "待评估方向"}]}
    )

    assert analysis["symptoms"] == "走路时头晕"
    assert any("3000 步" in item for item in analysis["observations"])
    assert any("此前 3 个同步日" in item for item in analysis["observations"])
    assert "无法判断两者是否相关" in analysis["interpretation"]
    assert "活动中出现" in analysis["follow_up"]
    assert any("不能验证" in item for item in analysis["limitations"])
    assert "心率" not in " ".join(analysis["observations"])


def test_missing_watch_data_is_explicit_and_has_no_fabricated_metrics():
    analysis = WatchSymptomCorrelationAgent().analyze("持续头痛", {})

    assert analysis["observations"] == []
    assert "尚无可用" in analysis["interpretation"]


def test_invalid_and_unapproved_metrics_are_never_reported():
    analysis = WatchSymptomCorrelationAgent().analyze(
        "疲劳", {"metrics": {"steps": -1, "heartRate": 120, "calories": 100}}
    )

    assert any("活动热量 100 千卡" in item for item in analysis["observations"])
    assert not any("步数" in item or "heartRate" in item for item in analysis["observations"])
    assert "可比较的历史步数不足" in analysis["interpretation"]


@pytest.mark.parametrize("page", ["病情诊断", "询问记录"])
def test_web_report_omits_watch_symptom_analysis(monkeypatch, page):
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    app = AppTest.from_file("app.py")
    app.session_state["authenticated"] = True
    app.session_state["auth_email"] = "user@example.com"
    app.session_state["auth_user_key"] = "test-user"
    app.session_state["active_module"] = page
    app.session_state["medical_ai_consent"] = True
    result = {
        "triage_level": "routine",
        "patient_summary": "头晕待评估",
        "potential_diagnoses": [],
        "watch_symptom_analysis": WatchSymptomCorrelationAgent().analyze("走路时头晕", {}),
    }
    app.session_state["diagnosis_result"] = result
    app.session_state["diagnosis_records"] = [{"type": "diagnosis", "result": result}]

    app.run(timeout=30)

    assert not list(app.exception)
    rendered = "\n".join(
        [str(item.value) for item in app.markdown] + [item.proto.body for item in app.get("html")]
    )
    assert "头晕待评估" in rendered
    assert "手表数据 × 症状关联分析" not in rendered
    assert "走路时头晕" not in rendered
    assert "尚无可用的手表运动数据" not in rendered
