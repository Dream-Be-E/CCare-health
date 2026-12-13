import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from backend.mobile_sync_server import create_server
from backend.obsidian_bridge import BridgeError, ObsidianBridge
from medical_assistant.obsidian_desktop import DesktopConnector, validate_config
from medical_assistant.obsidian_knowledge import ObsidianKnowledgeBase, render_medical_note
from medical_assistant.obsidian_memory import read_personal_context, save_personal_summary
from medical_assistant.tools.obsidian import ObsidianConfig, ObsidianError, ObsidianVaultTool, get_obsidian_tool
from medical_assistant.tools.obsidian_remote import RemoteObsidianTool, use_obsidian_tool


OWNER = "a" * 20
OTHER = "b" * 20
ACCOUNT = "alice@example.org"
SECRET = "test-only-desktop-bridge-secret-0123456789"


class FakeVault(ObsidianVaultTool):
    def __init__(self):
        super().__init__(ObsidianConfig(enabled=True, vault="Test", root="CCare"))
        self.notes = {}

    def status(self):
        return {"enabled": True, "connected": True, "vault": "Test", "root": "CCare"}

    def list_notes(self, folder):
        return sorted(p for p in self.notes if p.startswith(folder + "/"))

    def read_note(self, path):
        return self.notes[path]

    def write_note(self, path, content, *, overwrite=False):
        if path in self.notes and not overwrite:
            return "exists"
        self.notes[path] = content
        return "saved"


@pytest.fixture
def relay(tmp_path):
    server = create_server("127.0.0.1", 0, SECRET,
                           audit_path=tmp_path / "audit.json", generation_path=tmp_path / "mobile.json")
    server.obsidian_bridge.request_timeout = 1
    poll = server.obsidian_bridge.poll
    server.obsidian_bridge.poll = lambda *a, **kw: poll(*a, timeout=.05)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


@pytest.fixture
def connected(relay):
    server, url = relay
    key = ObsidianVaultTool.account_key(ACCOUNT)
    token = server.obsidian_bridge.issue(OWNER, key)
    vault = FakeVault()
    vault.notes["CCare/医学知识/测试条目.md"] = render_medical_note("测试条目", {
        "department": "测试科室", "symptoms": ["头痛"], "risk_factors": [],
        "age_range": [0, 120], "gender_risk": [], "evidence_pool": ["测试知识依据"],
        "diagnostic_tests": [], "references": [], "lifestyle_advice": ["测试生活提示"], "warning_signs": [],
    })
    connector = DesktopConnector({"server": url, "token": token, "account_key": key}, vault)
    errors = []

    def loop():
        while not connector.stop.is_set():
            try:
                connector.run_once()
            except Exception as exc:
                errors.append(type(exc).__name__)
                return

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    deadline = time.monotonic() + 2
    while not server.obsidian_bridge.connection(OWNER)["online"] and time.monotonic() < deadline:
        time.sleep(.01)
    assert server.obsidian_bridge.connection(OWNER)["online"]
    yield server, connector, vault, errors
    connector.stop.set()
    thread.join(timeout=2)


def test_real_http_relay_reads_knowledge_and_writes_only_bound_account(connected):
    server, connector, vault, errors = connected
    tool = RemoteObsidianTool(server.obsidian_bridge, OWNER, ACCOUNT)
    assert tool.status()["connected"]
    assert ObsidianKnowledgeBase(tool)["测试条目"]["evidence_pool"] == ["测试知识依据"]
    save_personal_summary(ACCOUNT, {"age": 36}, [
        {"id": "record-one", "symptoms": "这是虚构测试", "result": {"next_steps": ["测试建议"]}},
    ], tool=tool)
    assert "这是虚构测试" in read_personal_context(ACCOUNT, tool)
    assert any("/个人/" in p for p in vault.notes)
    with pytest.raises(ObsidianError):
        tool.read_note(vault.account_folder("bob@example.org") + "/网页健康摘要.md")
    assert not errors


def test_other_account_and_missing_account_cannot_use_connected_desktop(connected):
    server, _, _, _ = connected
    assert not RemoteObsidianTool(server.obsidian_bridge, OTHER, "bob@example.org").status()["connected"]
    assert not RemoteObsidianTool(server.obsidian_bridge, "", "").enabled
    with pytest.raises(ObsidianError):
        RemoteObsidianTool(server.obsidian_bridge, OWNER, ACCOUNT)._run("eval", "code=anything")


@pytest.mark.parametrize("op,args", [
    ("eval", {"code": "arbitrary command"}),
    ("read_note", {"path": "CCare/../secret.md"}),
    ("read_note", {"path": "OtherVault/private.md"}),
    ("read_note", {"path": "CCare/个人/" + "b" * 24 + "/网页健康摘要.md"}),
    ("write_note", {"path": "CCare/医学知识/伪造.md", "content": "伪造"}),
    ("write_note", {"path": "CCare/个人/" + ObsidianVaultTool.account_key(ACCOUNT) + "/自建笔记.md", "content": "overwrite"}),
])
def test_desktop_rejects_remote_commands_and_unauthorized_paths(connected, op, args):
    _, connector, vault, _ = connected
    before = dict(vault.notes)
    assert connector.execute({"operation": op, "arguments": args})["ok"] is False
    assert vault.notes == before


def test_mobile_pairing_code_cannot_authenticate_desktop_relay(relay):
    server, url = relay
    token = server.issue_pairing_code(OWNER)
    request = Request(url + "/v1/obsidian/poll", data=b'{"client_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}',
                      headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
    with pytest.raises(HTTPError) as exc:
        urlopen(request, timeout=2)
    assert exc.value.code == 401


def test_revocation_is_persisted_and_domain_separated_from_phone_tokens(tmp_path):
    key = ObsidianVaultTool.account_key(ACCOUNT)
    state = tmp_path / "desktop.json"
    broker = ObsidianBridge(SECRET, state)
    token = broker.issue(OWNER, key)
    assert broker.verify(token) == (OWNER, key)
    broker.revoke(OWNER)
    assert broker.verify(token) is None
    restarted = ObsidianBridge(SECRET, state)
    assert restarted.verify(token) is None
    assert token not in state.read_text()
    assert ACCOUNT not in state.read_text()
    assert restarted.verify(restarted.issue(OWNER, key)) == (OWNER, key)


def test_timeout_cleans_pending_request_and_rejects_late_result(tmp_path):
    broker = ObsidianBridge(SECRET, tmp_path / "state.json", request_timeout=.03)
    token = broker.issue(OWNER, ObsidianVaultTool.account_key(ACCOUNT))
    client = "c" * 32
    broker.poll(token, client, timeout=0)
    with pytest.raises(BridgeError, match="desktop_timeout"):
        broker.call(OWNER, "status", {})
    assert not broker._pending
    assert not broker.complete(token, client, "d" * 32, {"ok": True, "result": "late"})


def test_result_is_bound_to_request_owner_and_connector(tmp_path):
    broker = ObsidianBridge(SECRET, tmp_path / "state.json", request_timeout=1)
    token = broker.issue(OWNER, ObsidianVaultTool.account_key(ACCOUNT))
    token_b = broker.issue(OTHER, ObsidianVaultTool.account_key("bob@example.org"))
    client = "c" * 32
    broker.poll(token, client, timeout=0)
    with ThreadPoolExecutor() as executor:
        future = executor.submit(broker.call, OWNER, "status", {})
        message = broker.poll(token, client, timeout=.5)
        request = message["request"]
        assert not broker.complete(token_b, client, request["id"], {"ok": True, "result": "wrong"})
        assert not broker.complete(token, "d" * 32, request["id"], {"ok": True, "result": "wrong"})
        assert broker.complete(token, client, request["id"], {"ok": True, "result": "ok"})
        assert future.result() == "ok"
        assert not broker.complete(token, client, request["id"], {"ok": True, "result": "replay"})


def test_request_context_is_propagated_to_worker_without_other_account_fallback(connected, monkeypatch):
    server, _, _, _ = connected
    monkeypatch.setenv("CCARE_OBSIDIAN_TRANSPORT", "bridge")
    with use_obsidian_tool(RemoteObsidianTool(server.obsidian_bridge, OWNER, ACCOUNT)):
        with ThreadPoolExecutor() as executor:
            result = executor.submit(copy_context().run, lambda: ObsidianKnowledgeBase().refresh()).result()
        assert "测试条目" in result
    assert not get_obsidian_tool().enabled


def test_long_poll_does_not_allow_second_active_connector(tmp_path):
    broker = ObsidianBridge(SECRET, tmp_path / "state.json")
    token = broker.issue(OWNER, ObsidianVaultTool.account_key(ACCOUNT))
    broker.poll(token, "c" * 32, timeout=0)
    with pytest.raises(BridgeError, match="connector_already_online"):
        broker.poll(token, "d" * 32, timeout=0)


def test_connector_requires_https_and_matching_account():
    token = "ob1." + OWNER + "." + "a" * 24 + ".1." + "b" * 43
    for config in (
        {"server": "http://public.example.org", "token": token, "account_key": "a" * 24},
        {"server": "https://user:pass@example.org", "token": token, "account_key": "a" * 24},
        {"server": "https://example.org", "token": token, "account_key": "b" * 24},
    ):
        with pytest.raises(ValueError):
            validate_config(config)


def test_shared_knowledge_cache_never_crosses_desktop_account_boundaries(connected):
    server, _, _, _ = connected
    kb = ObsidianKnowledgeBase()
    with use_obsidian_tool(RemoteObsidianTool(server.obsidian_bridge, OWNER, ACCOUNT)):
        assert "测试条目" in kb.refresh(force=True)
    with use_obsidian_tool(RemoteObsidianTool(server.obsidian_bridge, OTHER, "bob@example.org")):
        assert kb.refresh() == {}
    with use_obsidian_tool(RemoteObsidianTool(server.obsidian_bridge, OWNER, ACCOUNT)):
        assert "测试条目" in kb.refresh()


def test_remote_configuration_controls_bind_only_current_signed_in_account(relay, monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    from backend.health_record_store import HealthState

    server, url = relay
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    monkeypatch.setenv("CCARE_OBSIDIAN_TRANSPORT", "bridge")
    monkeypatch.setenv("CCARE_SYNC_PUBLIC_URL", "https://ccare.example.org")

    class MemoryStore:
        def load(self, **kwargs):
            return HealthState({}, 0)

        def save(self, **kwargs):
            return kwargs["expected_revision"] + 1

    monkeypatch.setattr("backend.health_record_store.SupabaseHealthRecordStore", MemoryStore)
    st.cache_resource.clear()
    try:
        app = AppTest.from_file("app.py")
        app.session_state["authenticated"] = True
        app.session_state["auth_email"] = ACCOUNT
        app.session_state["auth_user_key"] = OWNER
        app.session_state["medical_ai_consent"] = True
        app.session_state["active_module"] = "病情诊断"
        # Test the real rendering helper with a relay instance, without opening
        # another globally cached receiver or using a real account database.
        monkeypatch.setattr("medical_assistant.obsidian_ui.remote_enabled", lambda: False)
        app.run(timeout=30)
        assert not list(app.exception)
        # A separate minimal Streamlit app can exercise configuration controls
        # without bypassing the authenticated production UI.
        monkeypatch.setattr("medical_assistant.obsidian_ui.remote_enabled", lambda: True)
        script = '''
import streamlit as st
from medical_assistant.obsidian_ui import render_obsidian_controls
render_obsidian_controls("alice@example.org", {}, [], {}, broker=st.session_state.test_broker,
                         owner="aaaaaaaaaaaaaaaaaaaa", server_url="https://ccare.example.org")
'''
        page = tmp_path / "obsidian_bridge_controls.py"
        page.write_text(script, encoding="utf-8")
        widget = AppTest.from_file(str(page))
        widget.session_state["test_broker"] = server.obsidian_bridge
        widget.run(timeout=15)
        widget.button(key="obsidian_pair").click().run(timeout=15)
        assert not list(widget.exception)
        config = json.loads(widget.session_state["obsidian_download_config"])
        assert server.obsidian_bridge.verify(config["token"]) == (OWNER, ObsidianVaultTool.account_key(ACCOUNT))
        assert config["server"] == "https://ccare.example.org"
        widget.button(key="obsidian_revoke").click().run(timeout=15)
        assert server.obsidian_bridge.verify(config["token"]) is None
    finally:
        st.cache_resource.clear()
