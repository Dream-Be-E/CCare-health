"""Server-only persistence for CCare email login challenges in Supabase."""

from __future__ import annotations

import logging
import math
import os
import re
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol
from urllib.parse import urlparse

import httpx


logger = logging.getLogger(__name__)
_CONNECT_RETRY_DELAYS = (0.25, 0.75)


class AuthStoreError(RuntimeError):
    """Raised when the authentication datastore cannot safely complete an action."""


@dataclass(frozen=True)
class VerificationIssue:
    status: str
    retry_after_seconds: int = 0


@dataclass(frozen=True)
class VerificationConsumption:
    status: str
    attempts_remaining: int = 0


class EmailAuthStore(Protocol):
    def issue(
        self,
        *,
        email: str,
        challenge_id: str,
        code_digest: str,
        expires_in_seconds: int,
        resend_cooldown_seconds: int,
        max_sends_per_hour: int,
        max_verify_attempts: int,
    ) -> VerificationIssue: ...

    def consume(
        self, *, challenge_id: str, email: str, code_digest: str
    ) -> VerificationConsumption: ...

    def latest_challenge_id(self, *, email: str) -> str: ...

    def delete_challenge(self, *, challenge_id: str) -> None: ...


class SupabaseAuthStore:
    """Call server-only Supabase RPCs; never expose this credential to a client."""

    def __init__(
        self,
        *,
        url: str | None = None,
        service_role_key: str | None = None,
        timeout_seconds: float = 10,
    ) -> None:
        self.url = (url if url is not None else os.getenv("SUPABASE_URL", "")).strip().rstrip("/")
        self.service_role_key = (
            service_role_key
            if service_role_key is not None
            else os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
        ).strip()
        parsed = urlparse(self.url)
        if (
            parsed.scheme != "https"
            or not parsed.netloc
            or "..." in self.url
            or not self.service_role_key
        ):
            raise AuthStoreError("验证码数据库尚未正确配置，请联系管理员")
        self.timeout_seconds = timeout_seconds
        self._trust_env = os.getenv("SUPABASE_TRUST_ENV", "1").strip() != "0"
        self._headers = {
            "apikey": self.service_role_key,
            "Content-Type": "application/json",
        }
        # New secret keys are opaque API keys, not JWT bearer tokens. Legacy
        # service_role JWTs still need Authorization to select their DB role.
        if not self.service_role_key.startswith("sb_secret_"):
            self._headers["Authorization"] = f"Bearer {self.service_role_key}"

    def _request(
        self, send: Callable[..., httpx.Response], path: str, **kwargs: object
    ) -> httpx.Response:
        url = f"{self.url}/rest/v1/{path}"
        options = {"headers": self._headers, "timeout": self.timeout_seconds, "trust_env": self._trust_env}
        # Retry only connection establishment. A request that reached Supabase
        # may already have created or consumed a verification challenge.
        for delay in _CONNECT_RETRY_DELAYS:
            try:
                return send(url, **options, **kwargs)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                time.sleep(delay)
        return send(url, **options, **kwargs)

    def _request_error(self, operation: str, exc: httpx.HTTPError) -> AuthStoreError:
        """Classify failures without exposing credentials, payloads or emails."""
        status = None
        code = ""
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            try:
                body = exc.response.json()
            except ValueError:
                body = None
            value = body.get("code") if isinstance(body, dict) else None
            if isinstance(value, str) and re.fullmatch(r"[A-Z0-9]{3,12}", value):
                code = value

        logger.warning(
            "Supabase auth request failed: operation=%s host=%s error=%s status=%s code=%s",
            operation,
            urlparse(self.url).hostname,
            type(exc).__name__,
            status,
            code,
        )
        if status in {401, 403}:
            return AuthStoreError("验证码数据库访问被拒绝，请联系管理员检查服务端密钥和权限")
        if code in {"42P01", "42883", "PGRST202", "PGRST205"}:
            return AuthStoreError("验证码数据库尚未初始化，请联系管理员完成数据库迁移")
        if isinstance(exc, httpx.TimeoutException):
            return AuthStoreError("验证码数据库连接超时，请稍后重试")
        if isinstance(exc, httpx.ConnectError):
            cause: BaseException | None = exc
            while cause is not None:
                if isinstance(cause, socket.gaierror):
                    return AuthStoreError("验证码数据库地址无法解析，请联系管理员检查项目地址和运行状态")
                cause = cause.__cause__
            return AuthStoreError("无法连接验证码数据库，请联系管理员检查服务状态和连接配置")
        return AuthStoreError("验证码数据库暂不可用，请稍后重试")

    def _rpc(self, function_name: str, payload: dict[str, object]) -> dict[str, object]:
        try:
            response = self._request(
                httpx.post,
                f"rpc/{function_name}",
                json=payload,
            )
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPError as exc:
            raise self._request_error(function_name, exc) from exc
        except ValueError as exc:
            raise AuthStoreError("验证码数据库返回无效结果，请稍后重试") from exc
        if not isinstance(body, list) or len(body) != 1 or not isinstance(body[0], dict):
            raise AuthStoreError("验证码数据库返回无效结果，请稍后重试")
        return body[0]

    @staticmethod
    def _positive_int(value: object) -> int:
        try:
            return max(0, int(value))
        except (TypeError, ValueError) as exc:
            raise AuthStoreError("验证码数据库返回无效结果，请稍后重试") from exc

    def _hourly_retry_after(self, email: str, max_sends: int) -> int:
        # Older versions of the RPC return no wait time for the hourly limit.
        try:
            response = self._request(
                httpx.get,
                "verification_codes",
                params={
                    "select": "created_at",
                    "email": f"eq.{email}",
                    "order": "created_at.desc",
                    "offset": max_sends - 1,
                    "limit": 1,
                },
            )
            response.raise_for_status()
            created_at = datetime.fromisoformat(response.json()[0]["created_at"].replace("Z", "+00:00"))
            retry_at = created_at + timedelta(hours=1)
            return max(1, math.ceil((retry_at - datetime.now(timezone.utc)).total_seconds()))
        except httpx.HTTPError as exc:
            self._request_error("hourly_retry_after", exc)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            pass
        return 0

    def issue(
        self,
        *,
        email: str,
        challenge_id: str,
        code_digest: str,
        expires_in_seconds: int,
        resend_cooldown_seconds: int,
        max_sends_per_hour: int,
        max_verify_attempts: int,
    ) -> VerificationIssue:
        result = self._rpc(
            "issue_verification_code",
            {
                "p_email": email,
                "p_challenge_id": challenge_id,
                "p_code_digest": code_digest,
                "p_expires_in_seconds": expires_in_seconds,
                "p_resend_cooldown_seconds": resend_cooldown_seconds,
                "p_max_sends_per_hour": max_sends_per_hour,
                "p_max_verify_attempts": max_verify_attempts,
            },
        )
        status = str(result.get("status", ""))
        if status not in {"ok", "cooldown", "hourly_limit"}:
            raise AuthStoreError("验证码数据库返回无效结果，请稍后重试")
        retry_after_seconds = self._positive_int(result.get("retry_after_seconds", 0))
        if status == "hourly_limit" and not retry_after_seconds:
            retry_after_seconds = self._hourly_retry_after(email, max_sends_per_hour)
        return VerificationIssue(
            status=status,
            retry_after_seconds=retry_after_seconds,
        )

    def consume(
        self, *, challenge_id: str, email: str, code_digest: str
    ) -> VerificationConsumption:
        result = self._rpc(
            "consume_verification_code",
            {
                "p_challenge_id": challenge_id,
                "p_email": email,
                "p_code_digest": code_digest,
            },
        )
        status = str(result.get("status", ""))
        if status not in {"verified", "missing", "expired", "email_mismatch", "incorrect", "locked"}:
            raise AuthStoreError("验证码数据库返回无效结果，请稍后重试")
        return VerificationConsumption(
            status=status,
            attempts_remaining=self._positive_int(result.get("attempts_remaining", 0)),
        )

    def latest_challenge_id(self, *, email: str) -> str:
        """Recover an active challenge after a Streamlit browser session refresh."""
        try:
            response = self._request(
                httpx.get,
                "verification_codes",
                params={
                    "select": "challenge_id",
                    "email": f"eq.{email}",
                    "consumed_at": "is.null",
                    "expires_at": f"gt.{datetime.now(timezone.utc).isoformat()}",
                    "order": "created_at.desc",
                    "limit": "1",
                },
            )
            response.raise_for_status()
            rows = response.json()
        except httpx.HTTPError as exc:
            raise self._request_error("latest_challenge_id", exc) from exc
        except ValueError as exc:
            raise AuthStoreError("验证码数据库返回无效结果，请稍后重试") from exc
        if not isinstance(rows, list):
            raise AuthStoreError("验证码数据库返回无效结果，请稍后重试")
        if not rows:
            return ""
        row = rows[0]
        challenge_id = row.get("challenge_id") if isinstance(row, dict) else None
        if not isinstance(challenge_id, str) or not challenge_id:
            raise AuthStoreError("验证码数据库返回无效结果，请稍后重试")
        return challenge_id

    def delete_challenge(self, *, challenge_id: str) -> None:
        try:
            response = self._request(
                httpx.delete,
                "verification_codes",
                params={"challenge_id": f"eq.{challenge_id}"},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            # The delivery failure remains the user-facing error. This cleanup is
            # best effort and the expired challenge will be removed by the RPC.
            raise self._request_error("delete_challenge", exc) from exc
