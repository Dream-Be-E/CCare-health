from datetime import datetime, timedelta, timezone

from medical_assistant.safety import (
    TRIAGE_EMERGENCY,
    TRIAGE_INSUFFICIENT,
    assess_text,
    health_context_summary,
    sanitize_health_context,
)


def test_negated_red_flag_is_not_marked_as_emergency():
    assessment = assess_text(["没有胸痛，也没有呼吸困难"])

    assert assessment.level != TRIAGE_EMERGENCY
    assert assessment.matched_flags == ()


def test_emergency_symptoms_stop_diagnostic_inference():
    assessment = assess_text(["突发胸痛，伴随呼吸困难和冷汗"])

    assert assessment.level == TRIAGE_EMERGENCY
    assert assessment.matched_flags
    assert "120" in assessment.action
    assert "停止" in assessment.explanation


def test_short_symptom_description_requires_more_information():
    assessment = assess_text(["头痛"])

    assert assessment.level == TRIAGE_INSUFFICIENT


def test_health_context_is_allowlisted_range_checked_and_marked_stale():
    stale_time = datetime.now(timezone.utc) - timedelta(days=3)
    context = sanitize_health_context(
        {
            "source": "CCare Watch",
            "updatedAt": int(stale_time.timestamp() * 1000),
            "metrics": {
                "steps": 6400,
                "calories": 520.5,
                "heartRate": 220,
                "distanceMeters": -2,
                "activeHours": True,
            },
        }
    )

    assert context["metrics"] == {"steps": 6400.0, "calories": 520.5}
    assert context["quality"]["status"] == "partial"
    assert any("heartRate" in issue for issue in context["quality"]["issues"])
    assert any("distanceMeters" in issue for issue in context["quality"]["issues"])
    assert "经过授权的运动指标" in " ".join(context["limitations"])


def test_health_context_summary_labels_activity_as_non_diagnostic():
    context = sanitize_health_context(
        {
            "metrics": {"steps": 8000},
            "updatedAt": datetime.now(timezone.utc).isoformat(),
        }
    )

    summary = health_context_summary(context)

    assert "不能作为诊断证据" in summary
    assert "不能用于确诊" in summary
