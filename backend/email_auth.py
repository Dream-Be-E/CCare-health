"""Email verification-code authentication for the Streamlit application."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import smtplib
import ssl
import time
from contextlib import suppress
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Callable, Optional
from urllib.request import Request, urlopen

from backend.supabase_auth_store import (
    AuthStoreError,
    EmailAuthStore,
    SupabaseAuthStore,
)

logger = logging.getLogger(__name__)


EMAIL_PATTERN = re.compile(
    r"^[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"[a-z]{2,63}$",
    re.IGNORECASE,
)

ACCOUNT_PRIVACY_POLICY_VERSION = "2026-10-27"


def account_owner_key(email: str) -> str:
    """Stable pseudonymous identity for account-scoped device data and audits."""
    payload = f"ccare-user:{email}".encode("utf-8")
    secret = os.getenv("CCARE_AUTH_SECRET", "").encode("utf-8")
    if not secret:
        return hashlib.sha256(payload).hexdigest()[:20]
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()[:20]


def normalize_email(value: object) -> str:
    """Return a canonical, conservative email address for account identity."""
    email = str(value or "").strip().casefold()
    if len(email) > 254 or not EMAIL_PATTERN.fullmatch(email):
        raise ValueError("请输入有效的邮箱地址")
    local_part, _, domain = email.rpartition("@")
    if len(local_part) > 64 or local_part.startswith(".") or local_part.endswith("."):
        raise ValueError("请输入有效的邮箱地址")
    if ".." in local_part or ".." in domain:
        raise ValueError("请输入有效的邮箱地址")
    return email


def mask_email(value: object) -> str:
    """Mask the local part while keeping the destination recognizable."""
    try:
        email = normalize_email(value)
    except ValueError:
        return ""
    local_part, domain = email.rsplit("@", 1)
    visible = local_part[:2] if len(local_part) > 2 else local_part[:1]
    return f"{visible}***@{domain}"


class EmailAuthError(RuntimeError):
    """Safe, user-facing authentication error."""


@dataclass(frozen=True)
class CodeDelivery:
    challenge_id: str
    expires_in_seconds: int
    retry_after_seconds: int
    email_reference: str = ""


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    message: str


class EmailAuthService:
    """Issue and verify short-lived email codes persisted in Supabase."""

    def __init__(
        self,
        *,
        secret: Optional[bytes] = None,
        webhook_url: Optional[str] = None,
        webhook_token: Optional[str] = None,
        smtp_host: Optional[str] = None,
        smtp_port: Optional[int] = None,
        smtp_username: Optional[str] = None,
        smtp_password: Optional[str] = None,
        smtp_from: Optional[str] = None,
        delivery_sender: Optional[Callable[[str, str], None]] = None,
        auth_store: Optional[EmailAuthStore] = None,
        code_ttl_seconds: int = 300,
        resend_cooldown_seconds: int = 60,
        max_sends_per_hour: int = 5,
        max_verify_attempts: int = 5,
        code_factory: Optional[Callable[[], str]] = None,
    ):
        configured_secret = os.getenv("CCARE_AUTH_SECRET", "").encode("utf-8")
        self._secret = secret or configured_secret or secrets.token_bytes(32)
        self.webhook_url = (
            webhook_url
            if webhook_url is not None
            else os.getenv("CCARE_EMAIL_WEBHOOK_URL", "").strip()
        )
        self.webhook_token = (
            webhook_token
            if webhook_token is not None
            else os.getenv("CCARE_EMAIL_WEBHOOK_TOKEN", "").strip()
        )
        self._webhook_configured = bool(self.webhook_url and self.webhook_token)
        self.smtp_host = (
            smtp_host
            if smtp_host is not None
            else os.getenv("CCARE_EMAIL_SMTP_HOST", "").strip()
        )
        configured_port = (
            str(smtp_port)
            if smtp_port is not None
            else os.getenv("CCARE_EMAIL_SMTP_PORT", "587").strip()
        )
        try:
            self.smtp_port = int(configured_port)
        except ValueError as exc:
            raise ValueError("CCARE_EMAIL_SMTP_PORT 必须是有效端口") from exc
        if not 1 <= self.smtp_port <= 65535:
            raise ValueError("CCARE_EMAIL_SMTP_PORT 必须是有效端口")
        self.smtp_username = (
            smtp_username
            if smtp_username is not None
            else os.getenv("CCARE_EMAIL_SMTP_USERNAME", "").strip()
        )
        self.smtp_password = (
            smtp_password
            if smtp_password is not None
            else os.getenv("CCARE_EMAIL_SMTP_PASSWORD", "")
        )
        self.smtp_from = (
            smtp_from
            if smtp_from is not None
            else os.getenv("CCARE_EMAIL_FROM", "").strip()
        )
        self.smtp_use_ssl = os.getenv("CCARE_EMAIL_SMTP_USE_SSL", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        self.smtp_starttls = os.getenv("CCARE_EMAIL_SMTP_STARTTLS", "1").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if self.smtp_use_ssl:
            self.smtp_starttls = False
        self._smtp_configured = bool(
            self.smtp_host
            and self.smtp_username
            and self.smtp_password
            and self.smtp_from
        )
        self._delivery_sender = delivery_sender
        self._auth_store = auth_store or SupabaseAuthStore()
        self.code_ttl_seconds = max(60, int(code_ttl_seconds))
        self.resend_cooldown_seconds = max(10, int(resend_cooldown_seconds))
        self.max_sends_per_hour = max(1, int(max_sends_per_hour))
        self.max_verify_attempts = max(1, int(max_verify_attempts))
        self._code_factory = code_factory or (
            lambda: f"{100000 + secrets.randbelow(900000):06d}"
        )

    def _digest(self, challenge_id: str, email: str, code: str) -> str:
        payload = f"{challenge_id}:{email}:{code}".encode("utf-8")
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest()

    def _deliver_webhook(self, email: str, code: str) -> None:
        if not self._webhook_configured:
            raise EmailAuthError("邮件服务尚未配置，请联系管理员")
        body = json.dumps(
            {
                "email": email,
                "code": code,
                "purpose": "login",
                "expires_in_seconds": self.code_ttl_seconds,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.webhook_token:
            headers["Authorization"] = f"Bearer {self.webhook_token}"
        request = Request(self.webhook_url, data=body, headers=headers, method="POST")
        try:
            with urlopen(request, timeout=10) as response:
                status = int(getattr(response, "status", 200))
                if not 200 <= status < 300:
                    raise EmailAuthError("邮件发送失败，请稍后重试")
        except EmailAuthError:
            raise
        except Exception as exc:
            raise EmailAuthError("邮件发送失败，请稍后重试") from exc

    def _deliver_smtp(self, email: str, code: str, email_reference: str) -> None:
        """Send a plain-text one-time code through an authenticated SMTP relay."""
        if not self._smtp_configured:
            raise EmailAuthError("邮件服务尚未配置，请联系管理员")
        if "\r" in self.smtp_from or "\n" in self.smtp_from:
            raise EmailAuthError("邮件服务配置无效，请联系管理员")

        message = EmailMessage()
        message["Subject"] = f"CCare Assistant 登录验证码 · {email_reference}"
        message["From"] = self.smtp_from
        message["To"] = email
        message.set_content(
            "你的 CCare Assistant 登录验证码是："
            f"{code}\n\n"
            f"验证码将在 {self.code_ttl_seconds // 60} 分钟内失效。"
            "如非本人操作，请忽略此邮件。"
        )
        stage = "connect"
        try:
            client_class = smtplib.SMTP_SSL if self.smtp_use_ssl else smtplib.SMTP
            client = client_class(self.smtp_host, self.smtp_port, timeout=10)
            try:
                if self.smtp_starttls:
                    stage = "starttls"
                    client.starttls(context=ssl.create_default_context())
                stage = "authenticate"
                client.login(self.smtp_username, self.smtp_password)
                stage = "submit"
                client.send_message(message)
            finally:
                # A successful DATA response means the relay accepted the message.
                # Close locally so a failed or delayed QUIT cannot invalidate that code.
                with suppress(OSError):
                    client.close()
        except (OSError, ValueError) as exc:
            logger.warning(
                "Verification mail failed: stage=%s error=%s smtp_code=%s",
                stage,
                type(exc).__name__,
                getattr(exc, "smtp_code", None),
            )
            if isinstance(exc, smtplib.SMTPAuthenticationError):
                raise EmailAuthError("邮件服务认证失败，请联系管理员检查 SMTP 授权配置") from exc
            if isinstance(exc, smtplib.SMTPRecipientsRefused):
                raise EmailAuthError("邮件服务拒绝了收件地址，请核对邮箱后重试") from exc
            if isinstance(exc, TimeoutError) or isinstance(exc.__cause__ or exc.__context__, TimeoutError):
                raise EmailAuthError("邮件服务响应超时，请稍后重新获取验证码") from exc
            raise EmailAuthError("邮件发送失败，请稍后重试") from exc

    def _deliver(self, email: str, code: str, email_reference: str) -> None:
        if self._delivery_sender is not None:
            self._delivery_sender(email, code)
            return
        # Webhook remains available for a provider-specific delivery service;
        # SMTP makes a standard authenticated relay usable without that service.
        if self._webhook_configured:
            self._deliver_webhook(email, code)
            return
        self._deliver_smtp(email, code, email_reference)

    def request_code(self, email_value: object) -> CodeDelivery:
        email = normalize_email(email_value)
        challenge_id = secrets.token_urlsafe(18)
        code = str(self._code_factory()).strip()
        if not re.fullmatch(r"\d{6}", code):
            raise RuntimeError("code_factory must return exactly six digits")
        digest = self._digest(challenge_id, email, code)
        try:
            issued = self._auth_store.issue(
                email=email,
                challenge_id=challenge_id,
                code_digest=digest,
                expires_in_seconds=self.code_ttl_seconds,
                resend_cooldown_seconds=self.resend_cooldown_seconds,
                max_sends_per_hour=self.max_sends_per_hour,
                max_verify_attempts=self.max_verify_attempts,
            )
        except AuthStoreError as exc:
            raise EmailAuthError(str(exc)) from exc
        if issued.status == "cooldown":
            raise EmailAuthError(f"请在 {issued.retry_after_seconds} 秒后重新获取验证码")
        if issued.status == "hourly_limit":
            seconds = issued.retry_after_seconds
            if seconds:
                wait = f"{seconds} 秒" if seconds < 60 else f"{math.ceil(seconds / 60)} 分钟"
                raise EmailAuthError(f"该邮箱获取验证码过于频繁，已达每小时上限。请在约 {wait}后重试")
            raise EmailAuthError("该邮箱获取验证码过于频繁，已达每小时上限。请稍后重试")

        email_reference = ""
        if self._smtp_configured and not self._webhook_configured and self._delivery_sender is None:
            email_reference = hashlib.sha256(challenge_id.encode("ascii")).hexdigest()[:8].upper()
        try:
            self._deliver(email, code, email_reference)
        except EmailAuthError:
            try:
                self._auth_store.delete_challenge(challenge_id=challenge_id)
            except AuthStoreError:
                pass
            raise
        return CodeDelivery(
            challenge_id=challenge_id,
            expires_in_seconds=self.code_ttl_seconds,
            retry_after_seconds=self.resend_cooldown_seconds,
            email_reference=email_reference,
        )

    def verify_code(
        self,
        challenge_id: object,
        email_value: object,
        code_value: object,
    ) -> VerificationResult:
        try:
            email = normalize_email(email_value)
        except ValueError as exc:
            return VerificationResult(False, str(exc))
        code = re.sub(r"\s", "", str(code_value or ""))
        if not re.fullmatch(r"\d{6}", code):
            return VerificationResult(False, "请输入 6 位数字验证码")

        challenge_key = str(challenge_id or "")
        if not challenge_key:
            try:
                challenge_key = self._auth_store.latest_challenge_id(email=email)
            except AuthStoreError as exc:
                return VerificationResult(False, str(exc))
            if not challenge_key:
                return VerificationResult(False, "请先获取验证码")
        expected = self._digest(challenge_key, email, code)
        try:
            consumed = self._auth_store.consume(
                challenge_id=challenge_key,
                email=email,
                code_digest=expected,
            )
        except AuthStoreError as exc:
            return VerificationResult(False, str(exc))
        if consumed.status == "verified":
            return VerificationResult(True, "登录成功")
        if consumed.status == "missing":
            return VerificationResult(False, "请先获取验证码")
        if consumed.status == "expired":
            return VerificationResult(False, "验证码已过期，请重新获取")
        if consumed.status == "email_mismatch":
            return VerificationResult(False, "邮箱与验证码不匹配")
        if consumed.status == "locked":
            return VerificationResult(False, "验证码错误次数过多，请重新获取")
        if consumed.status == "incorrect":
            return VerificationResult(
                False,
                f"验证码错误，还可尝试 {consumed.attempts_remaining} 次",
            )
        return VerificationResult(False, "验证码校验失败，请重新获取")
