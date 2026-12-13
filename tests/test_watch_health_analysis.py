import json
from datetime import date

import pytest

from medical_assistant.agents import WatchHealthAnalysisAgent


TODAY = date(2026, 10, 17)


def summarize(payload, days=7):
    return WatchHealthAnalysisAgent.summarize(payload, days, reference_date=TODAY)


def test_daily_snapshots_replace_instead_of_accumulate_and_are_sorted():
    report = summarize({
        "date": "2026-10-17", "today": {"steps": 6000},
        "history": [
            {"date": "2026-10-16", "steps": 4000},
            {"date": "2026-10-15", "steps": 2000},
            {"date": "2026-10-17", "steps": 1000},
            {"date": "2026-10-16", "steps": 4000},
        ],
    })
    assert [row["steps"] for row in report["history"]] == [2000, 4000, 6000]
    assert report["statistics"]["steps"]["average"] == 4000
    assert report["statistics"]["steps"]["baseline"] == 3000
    assert report["statistics"]["steps"]["change_percent"] == 100


def test_calendar_window_keeps_missing_days_and_missing_metrics_out_of_averages():
    payload = {"date": "2026-10-17", "today": {"steps": 8000}, "history": [
        {"date": "2026-10-10", "steps": 100000},
        {"date": "2026-10-11", "steps": 4000, "calories": 200},
        {"date": "2026-10-12", "calories": 400},
    ]}
    report = summarize(payload)
    assert report["start_date"] == "2026-10-11"
    assert report["statistics"]["steps"]["average"] == 6000
    assert report["statistics"]["steps"]["days"] == 2
    assert report["statistics"]["calories"]["average"] == 300
    assert report["quality"]["recorded_days"] == 3
    assert report["quality"]["missing_days"] == 4
    assert "个别指标" in " ".join(report["quality"]["issues"])
    assert summarize(payload, 14)["statistics"]["steps"]["days"] == 3


@pytest.mark.parametrize("baseline", [0, 1000])
def test_zero_baseline_and_small_samples_do_not_produce_percentages(baseline):
    report = summarize({"date": "2026-10-17", "today": {"steps": 2000}, "history": [
        {"date": "2026-10-15", "steps": baseline},
        {"date": "2026-10-16", "steps": baseline},
    ]})
    if baseline == 0:
        assert report["statistics"]["steps"]["change_percent"] is None
    small = summarize({"date": "2026-10-17", "today": {"steps": 2000}, "history": [
        {"date": "2026-10-16", "steps": baseline},
    ]})
    assert small["statistics"]["steps"]["change_percent"] is None


def test_invalid_numbers_and_unknown_measurements_are_not_invented():
    report = summarize({"date": "2026-10-17", "today": {
        "steps": True, "calories": float("nan"), "distanceMeters": float("inf"),
        "dailyActivityMinutes": -1, "activeHours": 25, "heartRate": 90, "altitudeMeters": -20,
    }})
    assert report["latest_metrics"] == {"altitudeMeters": -20}
    assert "steps" not in report["statistics"]
    assert "步数 0" not in WatchHealthAnalysisAgent.local_analysis(report)
    json.dumps(report, allow_nan=False)


def test_stale_and_invalid_dates_do_not_look_like_current_data():
    report = summarize({"date": "2026-09-01", "today": {"steps": 2000}, "history": [
        {"date": "not-a-date", "steps": 2000},
        {"date": "2026-10-18", "steps": 3000},
    ]})
    assert report["history"] == []
    issues = " ".join(report["quality"]["issues"])
    assert "不能代表今天" in issues
    assert "日期无效" in issues
    assert report["quality"]["recorded_days"] == 0


def test_future_snapshot_and_missing_timestamp_are_excluded_from_trends():
    for day in ("2026-10-18", ""):
        report = summarize({"date": day, "today": {"steps": 2000}})
        assert report["history"] == []
        assert report["statistics"] == {}


class RecordingLLM:
    enabled = True

    def __init__(self, response="模型解读", fails=False):
        self.calls = []
        self.response = response
        self.fails = fails

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if self.fails:
            raise RuntimeError("offline")
        return self.response


def test_model_receives_only_allowed_fields_and_precomputed_facts():
    llm = RecordingLLM()
    agent = WatchHealthAnalysisAgent(llm)
    result = agent.analyze({
        "date": date.today().isoformat(), "today": {"steps": 3000, "heartRate": 90},
        "email": "private@example.com", "token": "secret-token", "latitude": 123,
        "workouts": [{"name": "步行", "durationMinutes": 20, "coordinates": [1, 2]}],
    })
    assert result == "模型解读"
    assert len(llm.calls) == 1
    prompt = llm.calls[0]["user_prompt"]
    for excluded in ("private@example.com", "secret-token", "latitude", "coordinates", "heartRate"):
        assert excluded not in prompt
    assert '"statistics"' in prompt
    assert "不得推断心率、睡眠" in llm.calls[0]["system_prompt"]


@pytest.mark.parametrize("response,fails", [(None, False), ("", False), (None, True)])
def test_empty_and_failed_model_calls_keep_local_analysis(response, fails):
    result = WatchHealthAnalysisAgent(RecordingLLM(response, fails)).analyze({
        "date": date.today().isoformat(), "today": {"steps": 5000},
    })
    assert "5,000 步" in result
    assert "当前只有 1 个同步日" in result
    assert "不构成医疗诊断" in result


def test_empty_data_never_calls_remote_model():
    llm = RecordingLLM()
    result = WatchHealthAnalysisAgent(llm).analyze({})
    assert llm.calls == []
    assert "尚无有效" in result
