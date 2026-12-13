import socket
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from backend.supabase_auth_store import AuthStoreError, SupabaseAuthStore


ISSUE_ARGUMENTS = {
    "email": "user@example.com",
    "challenge_id": "challenge",
    "code_digest": "a" * 64,
    "expires_in_seconds": 300,
    "resend_cooldown_seconds": 60,
    "max_sends_per_hour": 5,
    "max_verify_attempts": 5,
}


def test_store_rejects_placeholder_url() -> None:
    with pytest.raises(AuthStoreError, match="尚未正确配置"):
        SupabaseAuthStore(
            url="https://project...supabase.co",
            service_role_key="server-secret",
        )


def test_issue_maps_supabase_rpc_response(monkeypatch) -> None:
    monkeypatch.setenv("SUPABASE_TRUST_ENV", "0")

    def fake_post(*_args, **kwargs):
        assert kwargs["trust_env"] is False
        return httpx.Response(
            200,
            json=[{"status": "cooldown", "retry_after_seconds": 42}],
            request=httpx.Request("POST", "https://project.supabase.co/rest/v1/rpc/issue_verification_code"),
        )

    monkeypatch.setattr("backend.supabase_auth_store.httpx.post", fake_post)
    store = SupabaseAuthStore(
        url="https://project.supabase.co",
        service_role_key="server-secret",
    )

    result = store.issue(
        email="user@example.com",
        challenge_id="challenge",
        code_digest="a" * 64,
        expires_in_seconds=300,
        resend_cooldown_seconds=60,
        max_sends_per_hour=5,
        max_verify_attempts=5,
    )

    assert result.status == "cooldown"
    assert result.retry_after_seconds == 42


def test_hourly_limit_reports_when_the_oldest_counted_request_expires(monkeypatch) -> None:
    def fake_post(url, **_kwargs):
        return httpx.Response(200, json=[{"status": "hourly_limit", "retry_after_seconds": 0}],
                              request=httpx.Request("POST", url))

    def fake_get(url, **kwargs):
        assert kwargs["params"]["select"] == "created_at"
        assert kwargs["params"]["offset"] == ISSUE_ARGUMENTS["max_sends_per_hour"] - 1
        assert kwargs["params"]["email"] == "eq.user@example.com"
        created = datetime.now(timezone.utc) - timedelta(minutes=58)
        return httpx.Response(200, json=[{"created_at": created.isoformat()}],
                              request=httpx.Request("GET", url))

    monkeypatch.setattr("backend.supabase_auth_store.httpx.post", fake_post)
    monkeypatch.setattr("backend.supabase_auth_store.httpx.get", fake_get)
    store = SupabaseAuthStore(url="https://project.supabase.co", service_role_key="server-secret")

    result = store.issue(**ISSUE_ARGUMENTS)

    assert result.status == "hourly_limit"
    assert 119 <= result.retry_after_seconds <= 120


def test_latest_challenge_id_reads_only_an_active_record(monkeypatch) -> None:
    def fake_get(*_args, **kwargs):
        assert kwargs["params"]["consumed_at"] == "is.null"
        assert kwargs["params"]["expires_at"].startswith("gt.")
        return httpx.Response(
            200,
            json=[{"challenge_id": "active-challenge"}],
            request=httpx.Request("GET", "https://project.supabase.co/rest/v1/verification_codes"),
        )

    monkeypatch.setattr("backend.supabase_auth_store.httpx.get", fake_get)
    store = SupabaseAuthStore(
        url="https://project.supabase.co",
        service_role_key="server-secret",
    )

    assert store.latest_challenge_id(email="user@example.com") == "active-challenge"


def test_latest_challenge_id_recovers_after_transient_connection_failures(monkeypatch) -> None:
    failures = iter([httpx.ConnectError("connection reset"), httpx.ConnectTimeout("connection timed out")])
    delays = []

    def get(url, **_kwargs):
        failure = next(failures, None)
        if failure is not None:
            raise failure
        return httpx.Response(200, json=[{"challenge_id": "active-challenge"}],
                              request=httpx.Request("GET", url))

    monkeypatch.setattr("backend.supabase_auth_store.httpx.get", get)
    monkeypatch.setattr("backend.supabase_auth_store.time.sleep", delays.append)
    store = SupabaseAuthStore(url="https://project.supabase.co", service_role_key="server-secret")

    assert store.latest_challenge_id(email="user@example.com") == "active-challenge"
    assert delays == [0.25, 0.75]


@pytest.mark.parametrize("key", ["sb_secret_test-only", "legacy-service-role-jwt"])
def test_new_and_legacy_keys_authenticate_all_database_requests(monkeypatch, key) -> None:
    calls = []

    def respond(url, **kwargs):
        headers = kwargs["headers"]
        assert headers["apikey"] == key
        if key.startswith("sb_secret_"):
            assert "Authorization" not in headers
        else:
            assert headers["Authorization"] == f"Bearer {key}"
        calls.append(url)
        if url.endswith("issue_verification_code"):
            body = [{"status": "ok", "retry_after_seconds": 0}]
        elif url.endswith("consume_verification_code"):
            body = [{"status": "verified", "attempts_remaining": 0}]
        else:
            body = [{"challenge_id": "challenge"}]
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    for method in ("post", "get", "delete"):
        monkeypatch.setattr(f"backend.supabase_auth_store.httpx.{method}", respond)
    store = SupabaseAuthStore(url="https://project.supabase.co", service_role_key=key)

    assert store.issue(**ISSUE_ARGUMENTS).status == "ok"
    assert store.consume(challenge_id="challenge", email="user@example.com", code_digest="a" * 64).status == "verified"
    assert store.latest_challenge_id(email="user@example.com") == "challenge"
    store.delete_challenge(challenge_id="challenge")
    assert len(calls) == 4


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (401, None, "服务端密钥和权限"),
        (403, "42501", "服务端密钥和权限"),
        (404, "PGRST202", "数据库迁移"),
        (404, "PGRST205", "数据库迁移"),
        (404, "42P01", "数据库迁移"),
        (404, "42883", "数据库迁移"),
        (503, None, "暂不可用"),
    ],
)
def test_database_errors_are_actionable_and_do_not_leak_secrets(
    monkeypatch, caplog, status, code, message
) -> None:
    key = "sb_secret_sensitive-test-key"

    def fail(url, **_kwargs):
        return httpx.Response(
            status,
            json={"code": code, "message": f"{key} user@example.com"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr("backend.supabase_auth_store.httpx.post", fail)
    store = SupabaseAuthStore(url="https://project.supabase.co", service_role_key=key)

    with pytest.raises(AuthStoreError, match=message) as error:
        store.issue(**ISSUE_ARGUMENTS)

    output = str(error.value) + caplog.text
    assert key not in output
    assert "user@example.com" not in output
    assert "operation=issue_verification_code" in caplog.text
    assert f"status={status}" in caplog.text


@pytest.mark.parametrize("method", ["post", "get", "delete"])
def test_dns_failure_identifies_project_address_or_state(monkeypatch, method) -> None:
    def fail(*_args, **_kwargs):
        raise httpx.ConnectError("connection failed") from socket.gaierror(11001, "not found")

    monkeypatch.setattr(f"backend.supabase_auth_store.httpx.{method}", fail)
    monkeypatch.setattr("backend.supabase_auth_store.time.sleep", lambda _delay: None)
    store = SupabaseAuthStore(
        url="https://project.supabase.co", service_role_key="sb_secret_test-only"
    )

    with pytest.raises(AuthStoreError, match="项目地址和运行状态"):
        if method == "post":
            store.issue(**ISSUE_ARGUMENTS)
        elif method == "get":
            store.latest_challenge_id(email="user@example.com")
        else:
            store.delete_challenge(challenge_id="challenge")


def test_database_timeout_is_reported_separately(monkeypatch) -> None:
    attempts = 0

    def fail(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr("backend.supabase_auth_store.httpx.post", fail)
    store = SupabaseAuthStore(
        url="https://project.supabase.co", service_role_key="sb_secret_test-only"
    )

    with pytest.raises(AuthStoreError, match="连接超时"):
        store.issue(**ISSUE_ARGUMENTS)
    assert attempts == 1
