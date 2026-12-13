from datetime import date, datetime, timedelta
from unittest.mock import patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest


class FakeWatchReceiver:
    def __init__(self, snapshot=None, history=None):
        self.snapshot = snapshot or {}
        self.history = history or []

    def latest_paired_snapshot(self, _owner):
        return self.snapshot

    def paired_snapshot_history(self, _owner):
        return self.history

    def receiver_status(self, _owner):
        return {"realtimeConnections": 0}

    def delete_user_data(self, *_args):
        pass

    def issue_pairing_code(self, *_args):
        return "test-pairing-code"

    def rotate_pairing_code(self, *_args):
        pass

    def has_custom_pairing_code(self, *_args):
        return False

    def set_custom_pairing_code(self, *_args):
        pass

    def record_user_audit(self, *_args, **_kwargs):
        pass


def signed_in(module="仪表盘"):
    app = AppTest.from_file("app.py")
    app.session_state["authenticated"] = True
    app.session_state["auth_email"] = "watch-test@example.com"
    app.session_state["auth_user_key"] = "c" * 20
    app.session_state["active_module"] = module
    return app


def text(app):
    return "\n".join([str(item.value) for item in app.markdown]
                     + [item.proto.body for item in app.get("html")])


def button(app, label):
    return next(item for item in app.button if item.label == label)


def sample_data():
    snapshot = {"updatedAt": int(datetime.now().timestamp() * 1000),
                "metrics": {"steps": 6000, "distanceMeters": 4200, "calories": 180,
                            "dailyActivityMinutes": 40}, "workouts": []}
    history = [{"date": (date.today() - timedelta(days=offset)).isoformat(),
                "updatedAt": snapshot["updatedAt"] - offset * 86400000,
                "metrics": {"steps": 2000, "calories": 100}}
               for offset in (9, 3, 1)]
    return snapshot, history


def test_navigation_and_empty_state_do_not_trigger_ai(monkeypatch):
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    app = signed_in().run(timeout=30)
    assert not any("feature-chips" in item.proto.body for item in app.get("html"))
    app.sidebar.button(key="sidebar_health_module").click().run(timeout=30)
    assert not list(app.exception)
    assert app.session_state["active_module"] == "个人实时信息"
    assert all(item.label != "查看手表数据分析" for item in app.button)
    assert "等待 CCare Watch 实时连接" in text(app)
    assert "请先在 CCare Watch 完成 HUAWEI Health 授权，再到「设置」连接手表。" not in text(app)
    app.sidebar.button(key="sidebar_手表数据分析_module").click().run(timeout=30)
    assert not list(app.exception)
    assert app.session_state["active_module"] == "手表数据分析"
    assert "配对同步设备" in text(app)
    assert app.session_state["exercise_analysis_job"] is None
    button(app, "前往连接手表").click().run(timeout=30)
    assert app.session_state["active_module"] == "设置"
    button(app, "手表数据分析").click().run(timeout=30)
    assert app.session_state["active_module"] == "手表数据分析"


def test_sidebar_opens_analysis_page(monkeypatch):
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    app = signed_in().run(timeout=30)
    button(app, "手表数据分析").click().run(timeout=30)
    assert not list(app.exception)
    assert app.session_state["active_module"] == "手表数据分析"


@pytest.mark.parametrize("health_view", ["overview", "history"])
def test_connect_watch_opens_settings_without_resetting_health_view(monkeypatch, health_view):
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    app = signed_in("手表数据分析")
    app.session_state["health_view"] = health_view
    app.run(timeout=30)

    button(app, "前往连接手表").click().run(timeout=30)

    assert not list(app.exception)
    assert app.session_state["active_module"] == "设置"
    assert app.session_state["health_view"] == health_view
    assert any("当前环境未启用手表同步服务" in item.value for item in app.info)
    assert not any(item.key == "sync_custom_pairing_input" for item in app.text_input)


def test_synced_data_period_selection_and_consent_are_connected(monkeypatch):
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "1")
    snapshot, history = sample_data()
    receiver = FakeWatchReceiver(snapshot, history)

    class RunningThread:
        def is_alive(self):
            return True

    st.cache_resource.clear()
    try:
        with patch("backend.mobile_sync_server.load_or_create_pairing_code", return_value="test-only"), patch(
            "backend.mobile_sync_server.ensure_background_server", return_value=(receiver, RunningThread())
        ), patch("medical_assistant.agents.watch_health.WatchHealthAnalysisAgent.analyze",
                 return_value="专用 Agent 测试分析") as analyze:
            app = signed_in("手表数据分析").run(timeout=30)
            assert not list(app.exception)
            assert "数据完整度" in text(app)
            assert len(app.get("plotly_chart")) == 1
            assert analyze.call_count == 0
            assert button(app, "同意并开始 AI 分析").disabled
            app.radio(key="watch_analysis_period").set_value(14).run(timeout=30)
            assert app.radio(key="watch_analysis_period").value == 14
            app.checkbox(key="exercise_ai_consent_checked").check().run(timeout=30)
            button(app, "同意并开始 AI 分析").click().run(timeout=30)
            assert app.session_state["exercise_ai_consent"] is True
            job = app.session_state["exercise_analysis_job"]
            job["thread"].join(timeout=2)
            assert analyze.call_count == 1
            assert analyze.call_args[0][0]["periodDays"] == 14

            # AppTest retains removed widgets after st.rerun in Streamlit 1.50.
            # Resume the same analysis state in a fresh tree, as in the login tests.
            resumed = signed_in("手表数据分析")
            for key in ("exercise_ai_consent", "exercise_analysis_job", "exercise_analysis_result",
                        "exercise_analysis_fingerprint", "watch_analysis_period"):
                resumed.session_state[key] = app.session_state[key]
            resumed.run(timeout=30)
            assert not list(resumed.exception)
            assert "专用 Agent 测试分析" in text(resumed)
            resumed.radio(key="watch_analysis_period").set_value(7).run(timeout=30)
            assert any("数据或分析时段已变化" in item.value for item in resumed.info)
            assert analyze.call_count == 1
            button(resumed, "退出登录").click().run(timeout=30)
            assert resumed.session_state["exercise_analysis_result"] == ""
            assert resumed.session_state["exercise_ai_consent"] is False
    finally:
        st.cache_resource.clear()
