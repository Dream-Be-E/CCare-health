import json
import socket
from pathlib import Path

import httpx
import pytest

from backend.health_record_store import (
    HealthState,
    HealthStoreConflict,
    HealthStoreError,
    SupabaseHealthRecordStore,
)


URL = "https://project.supabase.co"
EMAIL = "account@example.com"
KEY = "sb_secret_private-test-key"


def response(url, body, status=200):
    return httpx.Response(status, json=body, request=httpx.Request("POST", url))


def store(**kwargs):
    return SupabaseHealthRecordStore(url=URL, service_role_key=KEY, **kwargs)


@pytest.mark.parametrize("key", [KEY, "legacy-service-role-jwt"])
def test_account_scoping_normalization_cas_and_key_formats(monkeypatch, key):
    snapshots = {}
    calls = []

    def post(url, **kwargs):
        headers = kwargs["headers"]
        assert headers["apikey"] == key
        if key.startswith("sb_secret_"):
            assert "Authorization" not in headers
        else:
            assert headers["Authorization"] == f"Bearer {key}"
        payload = kwargs["json"]
        email = payload["p_email"]
        assert email == email.lower().strip()
        calls.append((url, payload))
        state, revision = snapshots.get(email, ({}, 0))
        if url.endswith("load_health_state"):
            assert set(payload) == {"p_email"}
            return response(url, [{"state": state, "revision": revision}])
        assert url.endswith("save_health_state")
        assert set(payload) == {"p_email", "p_state", "p_expected_revision"}
        if payload["p_expected_revision"] != revision:
            return response(url, [{"status": "conflict", "revision": revision}])
        snapshots[email] = (payload["p_state"], revision + 1)
        return response(url, [{"status": "saved", "revision": revision + 1}])

    monkeypatch.setattr("backend.health_record_store.httpx.post", post)
    client = SupabaseHealthRecordStore(url=URL, service_role_key=key)
    assert client.load(email=" ACCOUNT@EXAMPLE.COM ") == HealthState({}, 0)
    state = {"patient_profile": {"age": 43}, "diagnosis_records": [{"id": "first"}]}
    assert client.save(email=EMAIL, state=state, expected_revision=0) == 1
    assert client.load(email=EMAIL) == HealthState(state, 1)
    assert client.load(email="other@example.com") == HealthState({}, 0)
    with pytest.raises(HealthStoreConflict) as conflict:
        client.save(email=EMAIL, state={"stale": True}, expected_revision=0)
    assert conflict.value.revision == 1
    assert client.load(email=EMAIL).state == state
    assert len(calls) == 6


def test_credentials_are_read_from_existing_server_environment(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", URL + "/")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", KEY)
    client = SupabaseHealthRecordStore()
    assert client.url == URL
    assert client._headers == {"apikey": KEY, "Content-Type": "application/json"}


@pytest.mark.parametrize(
    "url,key",
    [
        ("http://project.supabase.co", KEY),
        ("https://project...supabase.co", KEY),
        ("https://private@example.com", KEY),
        (URL + "?key=sensitive", KEY),
        (URL + "/unexpected", KEY),
        (URL, ""),
        (URL, "sb_publishable_public-key"),
    ],
)
def test_invalid_configuration_is_rejected(url, key):
    with pytest.raises(HealthStoreError, match="尚未正确配置"):
        SupabaseHealthRecordStore(url=url, service_role_key=key)


@pytest.mark.parametrize("method", ["load", "save"])
def test_invalid_account_is_rejected_before_network(monkeypatch, method):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid identity must never reach the datastore")

    monkeypatch.setattr("backend.health_record_store.httpx.post", unexpected)
    with pytest.raises(HealthStoreError, match="重新登录"):
        if method == "load":
            store().load(email="untrusted filter,other@example.com")
        else:
            store().save(email="", state={}, expected_revision=0)


@pytest.mark.parametrize("state", [[], None, {"value": float("nan")}, {"file": b"raw"}])
def test_non_json_states_are_not_sent(monkeypatch, state):
    monkeypatch.setattr("backend.health_record_store.httpx.post", lambda *_a, **_k: pytest.fail("invalid payload sent"))
    with pytest.raises(HealthStoreError, match="格式无效"):
        store().save(email=EMAIL, state=state, expected_revision=0)


def test_payload_cap_counts_utf8_and_prevents_the_request(monkeypatch):
    state = {"text": "中文资料"}
    size = len(json.dumps(state, ensure_ascii=False).encode("utf-8"))
    monkeypatch.setattr("backend.health_record_store.MAX_HEALTH_STATE_BYTES", size - 1)
    monkeypatch.setattr("backend.health_record_store.httpx.post", lambda *_a, **_k: pytest.fail("oversized payload sent"))
    with pytest.raises(HealthStoreError, match="总量超过保存上限"):
        store().save(email=EMAIL, state=state, expected_revision=0)


@pytest.mark.parametrize("revision", [-1, 1.0, "1", True, None, 1 << 63])
def test_invalid_expected_revision_is_rejected(monkeypatch, revision):
    monkeypatch.setattr("backend.health_record_store.httpx.post", lambda *_a, **_k: pytest.fail("invalid revision sent"))
    with pytest.raises(HealthStoreError):
        store().save(email=EMAIL, state={}, expected_revision=revision)


@pytest.mark.parametrize(
    "body",
    [[], {}, [{}, {}], [None], [{"state": [], "revision": 1}],
     [{"state": {}, "revision": "0"}], [{"state": {}, "revision": True}],
     [{"state": {"cannot_exist": True}, "revision": 0}]],
)
def test_malformed_load_never_becomes_an_empty_account(monkeypatch, body):
    monkeypatch.setattr("backend.health_record_store.httpx.post", lambda url, **kw: response(url, body))
    with pytest.raises(HealthStoreError):
        store().load(email=EMAIL)


@pytest.mark.parametrize(
    "body",
    [[{"status": "saved", "revision": 0}], [{"status": "saved", "revision": 2}],
     [{"status": "unknown", "revision": 1}], [{"status": "conflict", "revision": -1}]],
)
def test_invalid_save_confirmation_is_not_accepted(monkeypatch, body):
    monkeypatch.setattr("backend.health_record_store.httpx.post", lambda url, **kw: response(url, body))
    with pytest.raises(HealthStoreError, match="无效结果"):
        store().save(email=EMAIL, state={}, expected_revision=0)


@pytest.mark.parametrize("failure", [httpx.ConnectError, httpx.ReadTimeout])
def test_save_retries_only_failed_connection_establishment(monkeypatch, failure):
    monkeypatch.setenv("SUPABASE_TRUST_ENV", "0")
    delays = []
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise failure("interrupted request")
        return response(url, [{"status": "saved", "revision": 1}])

    monkeypatch.setattr("backend.health_record_store.httpx.post", post)
    monkeypatch.setattr("backend.health_record_store.time.sleep", delays.append)
    client = store()
    if failure is httpx.ConnectError:
        assert client.save(email=EMAIL, state={}, expected_revision=0) == 1
        assert len(calls) == 2
        assert calls[0] == calls[1]
        assert delays == [0.25]
    else:
        with pytest.raises(HealthStoreError, match="连接超时"):
            client.save(email=EMAIL, state={}, expected_revision=0)
        assert len(calls) == 1
        assert not delays
    assert calls[0]["trust_env"] is False


@pytest.mark.parametrize(
    "status,code,message",
    [(401, "42501", "密钥和权限"), (403, "42501", "密钥和权限"),
     (404, "PGRST202", "数据库迁移"), (404, "42P01", "数据库迁移"),
     (400, "P0002", "已验证账号"), (413, None, "保存上限"),
     (400, "22001", "保存上限"), (503, None, "暂不可用")],
)
def test_request_errors_are_safe_and_actionable(monkeypatch, caplog, status, code, message):
    private_state = "private-health-details"

    def post(url, **kwargs):
        return response(url, {"code": code, "message": f"{KEY} {EMAIL} {private_state}"}, status)

    monkeypatch.setattr("backend.health_record_store.httpx.post", post)
    with pytest.raises(HealthStoreError, match=message) as caught:
        store().save(email=EMAIL, state={"note": private_state}, expected_revision=0)
    output = str(caught.value) + caplog.text
    assert all(secret not in output for secret in (KEY, EMAIL, private_state))
    assert caught.value.__suppress_context__
    assert "operation=save_health_state" in caplog.text


@pytest.mark.parametrize("error_kind, message", [("timeout", "连接超时"), ("dns", "地址无法解析"), ("connect", "无法连接")])
def test_transport_failure_is_never_silently_an_empty_state(monkeypatch, caplog, error_kind, message):
    def post(*args, **kwargs):
        detail = f"{KEY} {EMAIL} private-health-details"
        if error_kind == "timeout":
            raise httpx.ReadTimeout(detail)
        if error_kind == "dns":
            raise httpx.ConnectError(detail) from socket.gaierror(11001, detail)
        raise httpx.ConnectError(detail)

    monkeypatch.setattr("backend.health_record_store.httpx.post", post)
    with pytest.raises(HealthStoreError, match=message) as caught:
        store().load(email=EMAIL)
    output = str(caught.value) + caplog.text
    assert all(secret not in output for secret in (KEY, EMAIL, "private-health-details"))


def test_invalid_json_response_is_safe(monkeypatch):
    def post(url, **kwargs):
        return httpx.Response(200, text=f"{EMAIL} private-health-details", request=httpx.Request("POST", url))

    monkeypatch.setattr("backend.health_record_store.httpx.post", post)
    with pytest.raises(HealthStoreError, match="无效结果"):
        store().load(email=EMAIL)


def test_health_migration_restricts_access_and_uses_stable_verified_account():
    migration = Path(__file__).absolute().parents[1] / "supabase/migrations/20261027000000_add_health_state.sql"
    sql = migration.read_text(encoding="utf-8").lower()
    assert "references public.users(id) on delete cascade" in sql
    assert "enable row level security" in sql
    assert "from public, anon, authenticated, service_role" in sql
    assert "grant execute on function public.load_health_state(text) to service_role" in sql
    assert "grant execute on function public.save_health_state(text, jsonb, bigint) to service_role" in sql
    assert "set search_path = ''" in sql
    assert "where u.email = v_email" in sql
    assert "for update" in sql
    assert "v_revision <> p_expected_revision" in sql
    assert "insert into public.users" not in sql
    assert "jsonb_typeof(state) = 'object'" in sql
    assert "67108864" in sql
