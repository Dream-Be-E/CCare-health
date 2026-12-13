import json
import smtplib
from email.message import EmailMessage

import pytest

from backend.email_auth import (
    EmailAuthError,
    EmailAuthService,
    mask_email,
    normalize_email,
)
from backend.supabase_auth_store import VerificationConsumption, VerificationIssue


class FakeClock:
    def __init__(self, now: float = 1_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


class FakeAuthStore:
    def __init__(self, clock: FakeClock):
        self.clock = clock
        self.records = {}
        self.send_history = {}
        self.users = set()

    def issue(self, *, email, challenge_id, code_digest, expires_in_seconds, resend_cooldown_seconds, max_sends_per_hour, max_verify_attempts):
        history = [when for when in self.send_history.get(email, []) if self.clock.now - when < 3600]
        self.send_history[email] = history
        if history and self.clock.now - history[-1] < resend_cooldown_seconds:
            return VerificationIssue("cooldown", resend_cooldown_seconds - int(self.clock.now - history[-1]))
        if len(history) >= max_sends_per_hour:
            return VerificationIssue("hourly_limit")
        history.append(self.clock.now)
        self.records[challenge_id] = {
            "email": email,
            "digest": code_digest,
            "expires_at": self.clock.now + expires_in_seconds,
            "attempts": max_verify_attempts,
        }
        return VerificationIssue("ok")

    def consume(self, *, challenge_id, email, code_digest):
        record = self.records.get(challenge_id)
        if record is None:
            return VerificationConsumption("missing")
        if record["expires_at"] <= self.clock.now:
            self.records.pop(challenge_id)
            return VerificationConsumption("expired")
        if record["email"] != email:
            return VerificationConsumption("email_mismatch", record["attempts"])
        if record["digest"] != code_digest:
            record["attempts"] -= 1
            if record["attempts"] <= 0:
                self.records.pop(challenge_id)
                return VerificationConsumption("locked")
            return VerificationConsumption("incorrect", record["attempts"])
        self.records.pop(challenge_id)
        self.users.add(email)
        return VerificationConsumption("verified")

    def latest_challenge_id(self, *, email):
        active = [
            challenge_id
            for challenge_id, record in self.records.items()
            if record["email"] == email and record["expires_at"] > self.clock.now
        ]
        return active[-1] if active else ""

    def delete_challenge(self, *, challenge_id):
        self.records.pop(challenge_id, None)


def build_service(clock: FakeClock, **kwargs) -> EmailAuthService:
    store = kwargs.pop("auth_store", FakeAuthStore(clock))
    return EmailAuthService(
        secret=b"test-secret",
        delivery_sender=lambda _email, _code: None,
        auth_store=store,
        code_factory=lambda: "246810",
        **kwargs,
    )


def test_email_normalization_and_masking() -> None:
    assert normalize_email(" User.Name@Example.COM ") == "user.name@example.com"
    assert mask_email("user.name@example.com") == "us***@example.com"
    with pytest.raises(ValueError):
        normalize_email("not-an-email")


def test_code_is_one_time_and_never_stored_as_plaintext() -> None:
    clock = FakeClock()
    service = build_service(clock)

    delivery = service.request_code("user@example.com")

    challenge = service._auth_store.records[delivery.challenge_id]
    assert challenge["digest"] != "246810"
    assert service.verify_code(
        delivery.challenge_id,
        "user@example.com",
        "246810",
    ).ok
    assert not service.verify_code(
        delivery.challenge_id,
        "user@example.com",
        "246810",
    ).ok


def test_resend_cooldown_and_hourly_limit() -> None:
    clock = FakeClock()
    service = build_service(
        clock,
        resend_cooldown_seconds=60,
        max_sends_per_hour=2,
    )

    service.request_code("user@example.com")
    with pytest.raises(EmailAuthError, match="重新获取"):
        service.request_code("user@example.com")

    clock.now += 61
    service.request_code("user@example.com")
    clock.now += 61
    with pytest.raises(EmailAuthError, match="过于频繁"):
        service.request_code("user@example.com")


@pytest.mark.parametrize(("retry_after", "hint"), [(0, "稍后重试"), (35, "35 秒后"), (125, "3 分钟后")])
def test_hourly_limit_shows_the_available_retry_time(monkeypatch, retry_after, hint) -> None:
    store = FakeAuthStore(FakeClock())
    monkeypatch.setattr(store, "issue", lambda **_kwargs: VerificationIssue("hourly_limit", retry_after))
    service = build_service(store.clock, auth_store=store)

    with pytest.raises(EmailAuthError, match=hint):
        service.request_code("user@example.com")


def test_expired_code_and_attempt_limit_are_rejected() -> None:
    clock = FakeClock()
    service = build_service(clock, code_ttl_seconds=60, max_verify_attempts=2)
    expired = service.request_code("user@example.com")
    clock.now += 61
    assert "过期" in service.verify_code(
        expired.challenge_id,
        "user@example.com",
        "246810",
    ).message

    clock.now += 61
    limited = service.request_code("user@example.com")
    first = service.verify_code(limited.challenge_id, "user@example.com", "000000")
    second = service.verify_code(limited.challenge_id, "user@example.com", "000000")
    assert "还可尝试 1 次" in first.message
    assert "错误次数过多" in second.message


def test_code_cannot_be_used_with_another_email() -> None:
    clock = FakeClock()
    service = build_service(clock)
    delivery = service.request_code("user@example.com")

    result = service.verify_code(
        delivery.challenge_id,
        "other@example.com",
        "246810",
    )

    assert not result.ok
    assert "邮箱与验证码不匹配" in result.message


def test_code_can_be_verified_after_browser_session_loses_challenge_id() -> None:
    clock = FakeClock()
    service = build_service(clock)
    delivery = service.request_code("user@example.com")

    assert service.verify_code("", "user@example.com", "246810").ok
    assert delivery.challenge_id not in service._auth_store.records


def test_production_webhook_receives_email_payload(monkeypatch) -> None:
    captured = {}

    class FakeResponse:
        status = 202

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["authorization"] = request.headers.get("Authorization")
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("backend.email_auth.urlopen", fake_urlopen)
    service = EmailAuthService(
        secret=b"test-secret",
        webhook_url="https://email.vendor.example/send",
        webhook_token="token",
        auth_store=FakeAuthStore(FakeClock()),
        code_factory=lambda: "246810",
    )

    service.request_code("User@Example.com")

    assert captured == {
        "url": "https://email.vendor.example/send",
        "body": {
            "email": "user@example.com",
            "code": "246810",
            "purpose": "login",
            "expires_in_seconds": 300,
        },
        "authorization": "Bearer token",
        "timeout": 10,
    }


def test_unconfigured_service_rejects_code_requests(monkeypatch) -> None:
    for key in (
        "CCARE_EMAIL_WEBHOOK_URL",
        "CCARE_EMAIL_WEBHOOK_TOKEN",
        "CCARE_EMAIL_SMTP_HOST",
        "CCARE_EMAIL_SMTP_USERNAME",
        "CCARE_EMAIL_SMTP_PASSWORD",
        "CCARE_EMAIL_FROM",
    ):
        monkeypatch.delenv(key, raising=False)
    service = EmailAuthService(secret=b"test-secret", auth_store=FakeAuthStore(FakeClock()))
    with pytest.raises(EmailAuthError, match="邮件服务尚未配置"):
        service.request_code("user@example.com")


@pytest.mark.parametrize("submit_times_out", [False, True])
def test_smtp_delivery_closes_without_waiting_for_quit(monkeypatch, submit_times_out) -> None:
    captured = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            captured.update(host=host, port=port, timeout=timeout)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            raise smtplib.SMTPResponseException(421, b"Server closed the session after accepting the message")

        def close(self):
            captured["closed"] = True

        def starttls(self, *args, **kwargs):
            captured["starttls"] = True

        def login(self, username, password):
            captured["login"] = (username, password)

        def send_message(self, message: EmailMessage):
            if submit_times_out:
                raise smtplib.SMTPServerDisconnected("relay stopped responding") from TimeoutError("relay timeout")
            captured["message"] = message

    monkeypatch.setattr("backend.email_auth.smtplib.SMTP", FakeSMTP)
    monkeypatch.setenv("CCARE_EMAIL_SMTP_USE_SSL", "0")
    monkeypatch.setenv("CCARE_EMAIL_SMTP_STARTTLS", "1")
    store = FakeAuthStore(FakeClock())
    service = EmailAuthService(
        secret=b"test-secret",
        webhook_url="",
        smtp_host="smtp.example.com",
        smtp_port=587,
        smtp_username="no-reply@example.com",
        smtp_password="smtp-password",
        smtp_from="CCare Assistant <no-reply@example.com>",
        auth_store=store,
        code_factory=lambda: "246810",
    )

    if submit_times_out:
        with pytest.raises(EmailAuthError, match="邮件服务响应超时"):
            service.request_code("user@example.com")
        assert captured["closed"] is True
        assert store.latest_challenge_id(email="user@example.com") == ""
        return

    delivery = service.request_code("user@example.com")

    assert captured["host"] == "smtp.example.com"
    assert captured["port"] == 587
    assert captured["starttls"] is True
    assert captured["closed"] is True
    assert captured["login"] == ("no-reply@example.com", "smtp-password")
    assert captured["message"]["To"] == "user@example.com"
    assert len(delivery.email_reference) == 8
    assert captured["message"]["Subject"].endswith(delivery.email_reference)
    assert "246810" in captured["message"].get_content()
    assert service.verify_code(delivery.challenge_id, "user@example.com", "246810").ok
