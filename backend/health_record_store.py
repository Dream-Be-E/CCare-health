"""Server-only, account-scoped health state persistence in Supabase.

Callers must obtain ``email`` from the authenticated server session. The RPCs
resolve that verified account to its stable ``public.users.id``; pairing keys
and browser-supplied account identifiers are never storage identities.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import socket
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from backend.email_auth import normalize_email


logger = logging.getLogger(__name__)

# Four existing 10 MiB image uploads need approximately 54 MiB as base64.
# Keep this limit aligned with the SQL constraint and RPC validation.
MAX_HEALTH_STATE_BYTES = 64 * 1024 * 1024
_MAX_REVISION = (1 << 63) - 1
_INVALID_RESPONSE = "健康资料数据库返回无效结果，请稍后重试"


class HealthStoreError(RuntimeError):
    """A safe, user-facing failure; it must not be treated as an empty account."""


class HealthStoreConflict(HealthStoreError):
    """A stale write token; expose the current revision so callers can retry."""

    def __init__(self, revision: int) -> None:
        self.revision = revision
        super().__init__("健康资料已在其他页面更新，请重新载入后再保存")


@dataclass(frozen=True)
class HealthState:
    state: dict[str, object]
    revision: int


class SupabaseHealthRecordStore:
    """Read and atomically replace one account snapshot through service RPCs."""

    def __init__(
        self,
        *,
        url: str | None = None,
        service_role_key: str | None = None,
        timeout_seconds: float = 15,
    ) -> None:
        self.url = (url if url is not None else os.getenv("SUPABASE_URL", "")).strip().rstrip("/")
        self.service_role_key = (
            service_role_key
            if service_role_key is not None
            else os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
        ).strip()
        try:
            parsed = urlparse(self.url)
            valid_url = (
                parsed.scheme == "https"
                and bool(parsed.hostname)
                and parsed.username is None
                and parsed.password is None
                and not parsed.query
                and not parsed.fragment
                and not parsed.path
                and "..." not in self.url
            )
            valid_timeout = math.isfinite(float(timeout_seconds)) and float(timeout_seconds) > 0
        except (TypeError, ValueError):
            valid_url = valid_timeout = False
        if (
            not valid_url
            or not valid_timeout
            or not self.service_role_key
            or self.service_role_key.startswith("sb_publishable_")
        ):
            raise HealthStoreError("健康资料数据库尚未正确配置，请联系管理员")
        self.timeout_seconds = float(timeout_seconds)
        self._trust_env = os.getenv("SUPABASE_TRUST_ENV", "1").strip() != "0"
        self._headers = {"apikey": self.service_role_key, "Content-Type": "application/json"}
        # New secret API keys are not JWTs. Legacy service_role JWTs also select
        # their database role through the Authorization header.
        if not self.service_role_key.startswith("sb_secret_"):
            self._headers["Authorization"] = f"Bearer {self.service_role_key}"

    @staticmethod
    def _email(value: str) -> str:
        try:
            return normalize_email(value)
        except (TypeError, ValueError):
            raise HealthStoreError("账号信息无效，请重新登录后重试") from None

    @staticmethod
    def _revision(value: object) -> int:
        # bool, rounded floats and numeric strings are not valid CAS tokens.
        if type(value) is not int or not 0 <= value <= _MAX_REVISION:
            raise HealthStoreError(_INVALID_RESPONSE)
        return value

    @staticmethod
    def _validate_state(state: object) -> dict[str, object]:
        if not isinstance(state, dict):
            raise HealthStoreError("健康资料格式无效，无法保存或恢复")
        try:
            # Default separators include spaces, conservatively accounting for
            # jsonb::text size on the server. Reject non-JSON values and NaN.
            encoded = json.dumps(state, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError, UnicodeError, RecursionError):
            raise HealthStoreError("健康资料格式无效，无法保存或恢复") from None
        if len(encoded) > MAX_HEALTH_STATE_BYTES:
            raise HealthStoreError("健康资料及附件总量超过保存上限，请减少附件或记录后重试")
        return state

    def _request_error(self, operation: str, exc: httpx.HTTPError) -> HealthStoreError:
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
        # Do not log exception text, response bodies, URLs, email or state.
        logger.warning(
            "Supabase health request failed: operation=%s error=%s status=%s code=%s",
            operation, type(exc).__name__, status, code,
        )
        if status in {401, 403}:
            return HealthStoreError("健康资料数据库访问被拒绝，请联系管理员检查服务端密钥和权限")
        if code in {"42P01", "42703", "42883", "PGRST202", "PGRST205"}:
            return HealthStoreError("健康资料数据库尚未初始化，请联系管理员完成健康资料数据库迁移")
        if code == "P0002":
            return HealthStoreError("未找到已验证账号，请重新登录后重试")
        if status == 413 or code == "22001":
            return HealthStoreError("健康资料及附件总量超过保存上限，请减少附件或记录后重试")
        if isinstance(exc, httpx.TimeoutException):
            return HealthStoreError("健康资料数据库连接超时，请稍后重试；保存结果需重新载入确认")
        if isinstance(exc, httpx.ConnectError):
            cause: BaseException | None = exc
            while cause is not None:
                if isinstance(cause, socket.gaierror):
                    return HealthStoreError("健康资料数据库地址无法解析，请联系管理员检查项目地址和运行状态")
                cause = cause.__cause__
            return HealthStoreError("无法连接健康资料数据库，请联系管理员检查服务状态和连接配置")
        return HealthStoreError("健康资料数据库暂不可用，请稍后重试")

    def _rpc(self, name: str, payload: dict[str, object]) -> dict[str, object]:
        url = f"{self.url}/rest/v1/rpc/{name}"
        options = {
            "headers": self._headers,
            "json": payload,
            "timeout": self.timeout_seconds,
            "trust_env": self._trust_env,
        }
        try:
            try:
                response = httpx.post(url, **options)
            except httpx.ConnectError:
                # A failed connection could not have reached the save RPC.
                time.sleep(0.25)
                response = httpx.post(url, **options)
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPError as exc:
            # Do not attach HTTP exceptions containing sensitive response text
            # to the user-facing exception's displayed traceback.
            raise self._request_error(name, exc) from None
        except ValueError:
            raise HealthStoreError(_INVALID_RESPONSE) from None
        if not isinstance(body, list) or len(body) != 1 or not isinstance(body[0], dict):
            raise HealthStoreError(_INVALID_RESPONSE)
        return body[0]

    def load(self, *, email: str) -> HealthState:
        row = self._rpc("load_health_state", {"p_email": self._email(email)})
        state = self._validate_state(row.get("state"))
        revision = self._revision(row.get("revision"))
        if revision == 0 and state:
            raise HealthStoreError(_INVALID_RESPONSE)
        return HealthState(state=state, revision=revision)

    def save(self, *, email: str, state: dict[str, object], expected_revision: int) -> int:
        normalized_email = self._email(email)
        self._validate_state(state)
        revision = self._revision(expected_revision)
        if revision == _MAX_REVISION:
            raise HealthStoreError("健康资料版本已达上限，请联系管理员")
        row = self._rpc(
            "save_health_state",
            {"p_email": normalized_email, "p_state": state, "p_expected_revision": revision},
        )
        returned_revision = self._revision(row.get("revision"))
        if row.get("status") == "conflict":
            raise HealthStoreConflict(returned_revision)
        if row.get("status") != "saved" or returned_revision != revision + 1:
            raise HealthStoreError(_INVALID_RESPONSE)
        return returned_revision
