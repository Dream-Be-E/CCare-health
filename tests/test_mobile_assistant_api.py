import base64
import json
import threading
import time
from copy import deepcopy
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from backend.email_auth import account_owner_key
from backend.health_record_store import HealthState, HealthStoreConflict
from backend.mobile_sync_server import create_server
from medical_assistant.qa_models import IntentType, QAResponse


class MemoryRecords:
    def __init__(self):
        self.rows = {}

    def load(self, *, email):
        return deepcopy(self.rows.get(email, HealthState({}, 0)))

    def save(self, *, email, state, expected_revision):
        latest = self.load(email=email)
        if latest.revision != expected_revision:
            raise HealthStoreConflict(latest.revision)
        self.rows[email] = HealthState(deepcopy(state), expected_revision + 1)
        return expected_revision + 1


@pytest.fixture
def assistant(tmp_path, monkeypatch):
    server = create_server(
        "127.0.0.1", 0, "native-assistant-test",
        audit_path=tmp_path / "audit.json", generation_path=tmp_path / "generations.json",
    )
    audit = []
    monkeypatch.setattr(server, "record_user_audit", lambda *args, **kwargs: audit.append(args))
    server.assistant.auth = SimpleNamespace(
        request_code=lambda email: SimpleNamespace(challenge_id=email, retry_after_seconds=60),
        verify_code=lambda challenge, email, code: SimpleNamespace(
            ok=challenge == email and code == "123456", message="验证码错误",
        ),
    )
    server.assistant.records = MemoryRecords()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def post(path, body=None, token=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(
            f"http://127.0.0.1:{server.server_port}/v1/assistant/{path}",
            data=json.dumps(body if body is not None else {}).encode(), headers=headers,
        )
        try:
            response = urlopen(request, timeout=10)
        except HTTPError as error:
            response = error
        with response:
            payload = response.read().decode()
            if response.headers.get_content_type() == "application/x-ndjson":
                return response.status, [json.loads(row) for row in payload.splitlines()]
            return response.status, json.loads(payload)

    try:
        yield server, post, audit
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def login(post, email):
    delivery = post("send-code", {"email": email})[1]
    status, result = post("verify", {
        "email": email, "challenge_id": delivery["challenge_id"], "code": "123456", "accepted": True,
    })
    assert status == 200
    return result["token"]


def test_assistant_auth_and_consent_are_scoped(assistant):
    server, post, audit = assistant
    email = "alice@example.com"
    assert post("state")[0] == 401
    assert post("state", token=server.issue_pairing_code(account_owner_key(email)))[0] == 401
    token = login(post, email)
    assert post("chat", {"prompt": "你好"}, token)[0] == 403
    assert post("watch", {"ai": True}, token)[0] == 403
    assert post("consent", {"kind": "exercise", "accepted": False}, token)[0] == 400
    assert post("consent", {"kind": "medical", "accepted": True}, token)[0] == 200
    assert [event for _, event in audit] == ["privacy_consent_accepted", "medical_ai_consent_granted"]
    assert post("logout", token=token)[0] == 200
    assert post("state", token=token)[0] == 401


def test_streaming_turn_record_and_upload_remain_account_scoped(assistant, monkeypatch):
    server, post, _ = assistant
    token = login(post, "alice@example.com")
    assert post("consent", {"kind": "medical", "accepted": True}, token)[0] == 200
    mocked_calls = []

    def respond(prompt, city, memory, images, health, send):
        mocked_calls.append(prompt)
        assert images and images[0].startswith(b"\x89PNG")
        send("progress", text="正在整理资料")
        send("token", text="测试回答")
        return QAResponse(content="测试回答", intent_type=IntentType.GENERAL_MEDICAL, sources=["https://example.com"])

    monkeypatch.setattr(server.assistant, "_chat", respond)
    image = {"name": "检查.png", "data_base64": base64.b64encode(b"\x89PNG\r\n\x1a\nTest").decode()}
    request = {"prompt": "帮我解释检查结果", "request_id": "chat-1", "images": [image]}
    status, events = post("chat", request, token)
    assert status == 200
    assert [item["type"] for item in events] == ["progress", "token", "result"]
    messages = events[-1]["messages"]
    attachment = messages[0]["attachments"][0]
    assert messages[-1]["sources"] == ["https://example.com"]
    assert post("attachment", {"id": attachment["id"]}, token)[1] == image
    assert post("chat", request, token)[1][-1]["messages"] == messages
    assert mocked_calls == [request["prompt"]]

    def diagnose(*args, **kwargs):
        assert kwargs["checkup_images"]
        kwargs["progress_callback"]("", "核对紧急信号", "")
        return {"triage_level": "emergency", "next_steps": ["合成测试结果"]}

    monkeypatch.setattr("backend.mobile_assistant_api.get_unified_engine", lambda: SimpleNamespace(run_text=diagnose))
    status, events = post("diagnosis", {**request, "request_id": "report-1"}, token)
    assert status == 200
    report = events[-1]["record"]
    assert report["attachments"] == [attachment]
    assert post("record", {"id": "report-1"}, token)[1] == report
    assert len(post("export", token=token)[1]["records"]) == 1

    other = login(post, "bob@example.com")
    assert post("state", token=other)[1] == {"messages": [], "records": []}
    assert post("record", {"id": "report-1"}, other)[0] == 404
    assert post("attachment", {"id": attachment["id"]}, other)[0] == 404


def test_watch_summary_reads_the_signed_in_accounts_synced_activity(assistant, monkeypatch):
    server, post, _ = assistant
    alice = "alice@example.com"
    token = login(post, alice)
    server.accept_paired_snapshot(account_owner_key(alice), {
        "schemaVersion": 1, "source": "test", "updatedAt": int(time.time() * 1000),
        "metrics": {"steps": 3210},
    })
    assert "3,210" in post("watch", {"days": 7}, token)[1]["content"]
    other = login(post, "bob@example.com")
    assert "3,210" not in post("watch", {"days": 7}, other)[1]["content"]
    assert post("consent", {"kind": "exercise", "accepted": True}, token)[0] == 200
    monkeypatch.setattr("backend.mobile_assistant_api.WatchHealthAnalysisAgent.analyze", lambda self, payload: "运动 AI 测试")
    assert post("watch", {"days": 14, "ai": True}, token)[1]["content"] == "运动 AI 测试"
