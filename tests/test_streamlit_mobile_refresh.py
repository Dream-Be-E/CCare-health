"""Regressions for mobile connection state and timed dashboard refreshes."""

from datetime import datetime
import re
from unittest.mock import patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.local_script_runner import LocalScriptRunner


class MutableWatchReceiver:
    def __init__(self):
        self.snapshot = {}
        self.history = []
        self.connections = 0
        self.devices = []

    def latest_paired_snapshot(self, _owner):
        return self.snapshot

    def paired_snapshot_history(self, _owner):
        return self.history

    def receiver_status(self, _owner, *, include_devices=False):
        status = {"realtimeConnections": self.connections}
        if include_devices:
            status["connectedDevices"] = self.devices
        return status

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


class RunningThread:
    def is_alive(self):
        return True


@pytest.fixture
def live_receiver(monkeypatch):
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "1")
    receiver = MutableWatchReceiver()
    st.cache_resource.clear()
    try:
        with patch("backend.mobile_sync_server.load_or_create_pairing_code", return_value="test-only"), patch(
            "backend.mobile_sync_server.ensure_background_server", return_value=(receiver, RunningThread())
        ):
            yield receiver
    finally:
        st.cache_resource.clear()


def signed_in():
    app = AppTest.from_file("app.py")
    app.session_state["authenticated"] = True
    app.session_state["auth_email"] = "refresh-test@example.com"
    app.session_state["auth_user_key"] = "d" * 20
    app.session_state["active_module"] = "仪表盘"
    return app


def dashboard_html(app):
    return next(item.proto.body for item in app.get("html") if '<div class="dashboard-shell">' in item.proto.body)


def sidebar_summary(app):
    return next(item.value for item in app.sidebar.markdown if '<div class="sidebar-vital-grid">' in item.value)


def values(markup):
    return re.findall(r'<div class="value">(.*?)</div>', markup)


def sync_history_row(markup):
    return next(row for row in markup.split('<div class="dashboard-history-row">')[1:]
                if "运动数据同步" in row).split('</div>\n</div>', 1)[0]


def test_dashboard_and_sidebar_follow_connection_and_snapshot_changes(live_receiver):
    app = signed_in().run(timeout=30)
    assert not list(app.exception)
    markup = dashboard_html(app)
    assert "等待连接" in markup
    assert "连接设备后生成今日活力参考。" not in markup
    assert ">待连接</span>" in sync_history_row(markup)
    assert values(markup) == ["--"] * 4
    assert values(sidebar_summary(app)) == ["--"] * 3

    # A socket is a connection even before the first Health Kit payload arrives.
    live_receiver.connections = 1
    app.run(timeout=30)
    assert not list(app.exception)
    markup = dashboard_html(app)
    assert "已连接 · 等待运动数据" in markup
    assert ">已连接</span>" in sync_history_row(markup)
    assert "等待连接" not in markup
    assert "手机已连接，请在移动端首页同步 HUAWEI Health 运动数据。" in markup
    assert values(markup) == ["--"] * 4
    assert values(sidebar_summary(app)) == ["--"] * 3

    live_receiver.snapshot = {
        "updatedAt": int(datetime.now().timestamp() * 1000),
        "metrics": {"steps": 8765, "distanceMeters": 5432, "calories": 321,
                    "dailyActivityMinutes": 47},
        "workouts": [],
    }
    live_receiver.history = [live_receiver.snapshot]
    app.run(timeout=30)
    assert not list(app.exception)
    markup = dashboard_html(app)
    assert "实时连接" in markup
    assert "等待运动数据" not in markup
    assert "根据今日步数与活动时长计算，不作为医疗评估。" in markup
    assert ">已连接</span>" in sync_history_row(markup)
    assert values(markup) == ["8765 步", "47 分钟", "321 kcal", "5.43 km"]
    assert values(sidebar_summary(app)) == ["8765 步", "5.43 km", "321 kcal"]

    # Preserve actual synced values after disconnecting; do not call them live.
    live_receiver.connections = 0
    app.run(timeout=30)
    assert not list(app.exception)
    markup = dashboard_html(app)
    assert "最近同步" in markup
    assert "实时连接" not in markup
    assert ">已同步</span>" in sync_history_row(markup)
    assert values(markup) == ["8765 步", "47 分钟", "321 kcal", "5.43 km"]
    assert values(sidebar_summary(app)) == ["8765 步", "5.43 km", "321 kcal"]


def test_dashboard_and_sidebar_send_separate_three_second_refresh_timers(live_receiver, monkeypatch):
    runners = []

    class CapturingRunner(LocalScriptRunner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            runners.append(self)

    # AppTest does not run a browser timer. Inspect the actual messages sent to
    # the frontend, including the fragment IDs owning the rendered elements.
    monkeypatch.setattr("streamlit.testing.v1.app_test.LocalScriptRunner", CapturingRunner)
    app = signed_in().run(timeout=30)
    assert not list(app.exception)
    messages = runners[-1].forward_msgs()
    timers = {msg.auto_rerun.fragment_id: msg.auto_rerun.interval
              for msg in messages if msg.HasField("auto_rerun")}
    dashboard = next(msg for msg in messages if msg.HasField("delta")
                     and msg.delta.new_element.HasField("html")
                     and '<div class="dashboard-shell">' in msg.delta.new_element.html.body)
    sidebar = next(msg for msg in messages if msg.HasField("delta")
                   and msg.delta.new_element.HasField("markdown")
                   and '<div class="sidebar-vital-grid">' in msg.delta.new_element.markdown.body)

    assert dashboard.delta.fragment_id
    assert sidebar.delta.fragment_id
    assert dashboard.delta.fragment_id != sidebar.delta.fragment_id
    assert timers[dashboard.delta.fragment_id] == pytest.approx(3.0)
    assert timers[sidebar.delta.fragment_id] == pytest.approx(3.0)
    assert dashboard.metadata.delta_path[0] == 0  # main body
    assert sidebar.metadata.delta_path[0] == 1  # sidebar

    assert {"查看实时信息", "开始病情诊断", "进入交互对话", "查看询问记录", "查看手表数据分析"}.isdisjoint(
        item.label for item in app.button
    )

    # Sidebar navigation must still trigger an app rerun outside either timed fragment.
    navigation = next(msg for msg in messages if msg.HasField("delta")
                      and msg.delta.new_element.HasField("button")
                      and msg.delta.new_element.button.label == "个人实时信息")
    assert not navigation.delta.fragment_id
    app.sidebar.button(key="sidebar_health_module").click().run(timeout=30)
    assert not list(app.exception)
    assert app.session_state["active_module"] == "个人实时信息"
    assert not any(item.value == "连接手表" for item in app.subheader)
    assert not any(item.key == "sync_custom_pairing_input" for item in app.text_input)

    next(item for item in app.sidebar.button if item.label == "设置").click().run(timeout=30)
    assert not list(app.exception)
    assert app.session_state["active_module"] == "设置"
    assert {"连接手表", "设备与同步状态", "我的同步数据权利"} <= {item.value for item in app.subheader}
    assert not any(item.label == "连接手表" for item in app.expander)
    assert app.text_input(key="sync_custom_pairing_input")
    assert not any(item.value == "**已连接设备**" for item in app.markdown)
    removed_caption_prefixes = ("暂无在线设备。", "连接采用 WebSocket 心跳与自动重连。")
    assert not any(item.value.startswith(removed_caption_prefixes) for item in app.caption)

    refresh = app.button(key="refresh_ccare_watch_snapshot")
    assert refresh.label == "刷新连接状态和数据"
    messages = runners[-1].forward_msgs()
    refresh_delta = next(msg.delta for msg in messages if msg.HasField("delta")
                         and msg.delta.new_element.HasField("button")
                         and msg.delta.new_element.button.label == refresh.label)
    assert any(msg.HasField("auto_rerun") and msg.auto_rerun.fragment_id == refresh_delta.fragment_id
               and msg.auto_rerun.interval == pytest.approx(3.0) for msg in messages)

    live_receiver.connections = 1
    live_receiver.devices = [{"model": "测试设备"}]
    refresh.click().run(timeout=30)
    assert not list(app.exception)
    assert app.session_state["active_module"] == "设置"
    assert any("1 台设备在线" in item.value for item in app.success)
    assert any(item.value == "**已连接设备**" for item in app.markdown)
    assert any('class="sync-device-name">测试设备' in item.value for item in app.markdown)
    assert not any(item.value.startswith(removed_caption_prefixes) for item in app.caption)
