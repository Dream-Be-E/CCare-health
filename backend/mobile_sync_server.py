"""Account-isolated CCare Watch receiver embedded in the Streamlit process."""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import struct
import threading
import time
import uuid
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
CONSENT_AUDIT_PATH = Path(
    os.getenv(
        "CCARE_CONSENT_AUDIT_PATH",
        str(ROOT / "runtime" / "mobile_consent_audit.json"),
    )
)
PAIRING_CODE_PATH = ROOT / "runtime" / "mobile_sync_pairing_code"
PAIRING_GENERATION_PATH = ROOT / "runtime" / "mobile_sync_pairing_generations.json"
MAX_BODY_BYTES = 128 * 1024
MAX_WEBSOCKET_FRAME_BYTES = MAX_BODY_BYTES
MAX_HISTORY_DAYS = 30
MAX_AUDIT_EVENTS = 1_000
MAX_DEVICE_FIELD_LENGTH = 80
PAIRING_OWNER_PATTERN = re.compile(r"^[0-9a-f]{20}$")
CUSTOM_PAIRING_CODE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
MAX_PAIRING_FAILURES = 10
PAIRING_FAILURE_WINDOW_SECONDS = 60
AUDIT_EVENTS = {
    "privacy_consent_accepted",
    "health_authorization_granted",
    "health_authorization_rejected",
    "health_authorization_cancelled",
    "health_service_disabled_or_revoked",
    "personal_data_exported",
    "local_personal_data_deleted",
    "exercise_ai_consent_granted",
    "medical_ai_consent_granted",
    "synced_personal_data_exported",
    "synced_personal_data_deleted",
}
METRIC_KEYS = {
    "steps",
    "distanceMeters",
    "climbedMeters",
    "altitudeMeters",
    "calories",
    "moderateHighIntensityMinutes",
    "activeHours",
    "dailyActivityMinutes",
    "workoutRecords",
}
_BACKGROUND_LOCK = threading.Lock()
_STORAGE_LOCK = threading.Lock()
_BACKGROUND_SERVER: MobileSyncServer | None = None
_BACKGROUND_THREAD: threading.Thread | None = None


def sanitize_snapshot(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict) or value.get("schemaVersion") != 1:
        return None
    metrics = value.get("metrics")
    workouts = value.get("workouts")
    if not isinstance(metrics, dict) or not isinstance(workouts, list) or len(workouts) > 100:
        return None
    if not set(metrics).issubset(METRIC_KEYS):
        return None
    cleaned_metrics: dict[str, int | float] = {}
    for key in METRIC_KEYS:
        raw = metrics.get(key, 0)
        if not isinstance(raw, (int, float)) or isinstance(raw, bool) or raw < 0:
            return None
        cleaned_metrics[key] = raw

    cleaned_workouts: list[dict[str, Any]] = []
    for workout in workouts:
        if not isinstance(workout, dict):
            return None
        cleaned_workouts.append(
            {
                "id": str(workout.get("id", ""))[:120],
                "name": str(workout.get("name", ""))[:120],
                "activityType": str(workout.get("activityType", ""))[:120],
                "durationMinutes": max(0, int(workout.get("durationMinutes", 0) or 0)),
                "activeMinutes": max(0, int(workout.get("activeMinutes", 0) or 0)),
                "distanceMeters": max(0.0, float(workout.get("distanceMeters", 0) or 0)),
                "calories": max(0, int(workout.get("calories", 0) or 0)),
                "detailCount": max(0, int(workout.get("detailCount", 0) or 0)),
            }
        )
    updated_at = value.get("updatedAt")
    if not isinstance(updated_at, (int, float)) or isinstance(updated_at, bool) or updated_at <= 0:
        return None
    return {
        "schemaVersion": 1,
        "updatedAt": int(updated_at),
        "source": "CCare Watch",
        "metrics": cleaned_metrics,
        "workouts": cleaned_workouts,
    }


def _clean_device_field(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return "".join(character for character in value.strip() if character.isprintable())[
        :MAX_DEVICE_FIELD_LENGTH
    ]


def sanitize_device_info(value: Any) -> dict[str, str] | None:
    """Keep display-only device metadata and reject identifiers or extra fields."""
    if not isinstance(value, dict):
        return None
    cleaned = {
        "manufacturer": _clean_device_field(value.get("manufacturer")),
        "model": _clean_device_field(value.get("model")),
        "osVersion": _clean_device_field(value.get("osVersion")),
        "appVersion": _clean_device_field(value.get("appVersion")),
        "deviceType": _clean_device_field(value.get("deviceType")),
    }
    if not any(cleaned.values()):
        return None
    return cleaned


def sanitize_consent_audit(value: Any) -> dict[str, Any] | None:
    """Accept only minimal, pseudonymous authorization event metadata."""
    if not isinstance(value, dict) or value.get("schemaVersion") != 1:
        return None
    event = value.get("event")
    installation_id = value.get("installationId")
    occurred_at = value.get("occurredAt")
    policy_version = value.get("policyVersion")
    if event not in AUDIT_EVENTS:
        return None
    if not isinstance(installation_id, str):
        return None
    try:
        normalized_installation_id = str(uuid.UUID(installation_id))
    except ValueError:
        return None
    if not isinstance(occurred_at, (int, float)) or isinstance(occurred_at, bool) or occurred_at <= 0:
        return None
    if not isinstance(policy_version, str) or not 1 <= len(policy_version) <= 32:
        return None
    return {
        "schemaVersion": 1,
        "installationId": normalized_installation_id,
        "event": event,
        "occurredAt": int(occurred_at),
        "policyVersion": policy_version,
    }


def _snapshot_day(snapshot: dict[str, Any]) -> str:
    """Return the computer-local calendar day represented by a phone snapshot."""
    return datetime.fromtimestamp(float(snapshot["updatedAt"]) / 1000).date().isoformat()


def persist_consent_audit(event: dict[str, Any], audit_path: Path) -> None:
    """Atomically retain a bounded server-side authorization audit trail."""
    audit_path = Path(audit_path)
    with _STORAGE_LOCK:
        try:
            stored = json.loads(audit_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            stored = {}
        raw_events = stored.get("events", []) if isinstance(stored, dict) else []
        events = [item for item in raw_events if isinstance(item, dict)]
        events.append(event)
        events = events[-MAX_AUDIT_EVENTS:]
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = audit_path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps({"schemaVersion": 1, "events": events}, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary_path.replace(audit_path)

    webhook_url = os.getenv("CCARE_AUDIT_WEBHOOK_URL", "").strip()
    if not webhook_url:
        return
    headers = {"Content-Type": "application/json; charset=utf-8"}
    webhook_token = os.getenv("CCARE_AUDIT_WEBHOOK_TOKEN", "").strip()
    if webhook_token:
        headers["Authorization"] = f"Bearer {webhook_token}"
    request = Request(
        webhook_url,
        data=json.dumps(event, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=10) as response:
            if not 200 <= int(getattr(response, "status", 200)) < 300:
                raise OSError("consent audit webhook rejected the event")
    except OSError:
        raise
    except Exception as exc:
        raise OSError("consent audit webhook delivery failed") from exc


def record_web_user_audit(
    owner_key: str,
    event: str,
    *,
    policy_version: str,
    audit_path: Path = CONSENT_AUDIT_PATH,
) -> None:
    """Persist a server-issued web consent event even when phone sync is disabled."""
    if event not in AUDIT_EVENTS or not PAIRING_OWNER_PATTERN.fullmatch(owner_key):
        raise ValueError("invalid user audit event")
    persist_consent_audit(
        {
            "schemaVersion": 1,
            "userKey": owner_key,
            "event": event,
            "occurredAt": int(time.time() * 1000),
            "policyVersion": policy_version[:32],
        },
        audit_path,
    )


def _base64url(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


class PairingCodeError(ValueError):
    """A custom pairing code could not be accepted; safe to display to its owner."""


class PairingCredentialStore:
    """Persist revocation state and keyed hashes, never plaintext pairing codes."""

    def __init__(self, master_secret: str, generation_path: Path) -> None:
        if len(master_secret) < 16:
            raise ValueError("pairing master secret must contain at least 16 characters")
        self._secret = master_secret.encode("utf-8")
        self._generation_path = Path(generation_path)
        self._lock = threading.RLock()
        self._generations, self._custom_hashes, self._reserved_hash_owners = self._load_state()

    def _load_state(self) -> tuple[dict[str, int], dict[str, str], dict[str, str]]:
        try:
            stored = json.loads(self._generation_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}, {}, {}
        except json.JSONDecodeError as error:
            raise ValueError("invalid pairing credential state") from error
        if not isinstance(stored, dict):
            raise ValueError("invalid pairing credential state")
        version = stored.get("schemaVersion", 1)
        if isinstance(version, bool) or not isinstance(version, int) or version not in {1, 2}:
            raise ValueError("invalid pairing credential state")
        generations = stored.get("generations", {})
        custom_hashes = stored.get("customCodeHashes", {})
        reservations = stored.get("reservedCustomCodeHashes", {})
        if not all(isinstance(value, dict) for value in (generations, custom_hashes, reservations)):
            raise ValueError("invalid pairing credential state")
        for owner, generation in generations.items():
            if (not isinstance(owner, str) or not PAIRING_OWNER_PATTERN.fullmatch(owner) or isinstance(generation, bool)
                    or not isinstance(generation, int) or generation < 1):
                raise ValueError("invalid pairing credential state")
        for digest, owner in reservations.items():
            if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                    or not isinstance(owner, str) or not PAIRING_OWNER_PATTERN.fullmatch(owner)):
                raise ValueError("invalid pairing credential state")
        for owner, digest in custom_hashes.items():
            if (not isinstance(owner, str) or not PAIRING_OWNER_PATTERN.fullmatch(owner)
                    or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                raise ValueError("invalid pairing credential state")
            if digest in reservations and reservations[digest] != owner:
                raise ValueError("invalid pairing credential state")
            reservations[digest] = owner
        return generations, custom_hashes, reservations

    def _persist(self, generations: dict[str, int], custom_hashes: dict[str, str],
                 reservations: dict[str, str]) -> None:
        self._generation_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self._generation_path.with_suffix(".tmp")
        with os.fdopen(os.open(temporary_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600),
                       "w", encoding="utf-8") as output:
            json.dump({"schemaVersion": 2, "generations": generations,
                       "customCodeHashes": custom_hashes,
                       "reservedCustomCodeHashes": reservations}, output, sort_keys=True)
            output.flush()
            os.fsync(output.fileno())
        temporary_path.replace(self._generation_path)

    def _custom_digest(self, code: str) -> str:
        return hmac.new(self._secret, b"custom-pairing\0" + code.encode("ascii"), hashlib.sha256).hexdigest()

    def has_custom_code(self, owner_key: str) -> bool:
        with self._lock:
            return owner_key in self._custom_hashes

    def set_custom_code(self, owner_key: str, code: str) -> None:
        if not PAIRING_OWNER_PATTERN.fullmatch(owner_key):
            raise ValueError("invalid pairing owner")
        code = code.strip()
        if (not CUSTOM_PAIRING_CODE_PATTERN.fullmatch(code)
                or not re.search(r"[A-Za-z]", code) or not re.search(r"[0-9]", code)):
            raise PairingCodeError("绑定码需为 16–64 位，包含字母和数字，可使用连字符 - 和下划线 _。")
        digest = self._custom_digest(code)
        with self._lock:
            reserved_owner = self._reserved_hash_owners.get(digest)
            if reserved_owner is not None and reserved_owner != owner_key:
                raise PairingCodeError("该绑定码不可用，请换一个。")
            generations = {**self._generations, owner_key: self._generations.get(owner_key, 1) + 1}
            custom_hashes = {**self._custom_hashes, owner_key: digest}
            reservations = {**self._reserved_hash_owners, digest: owner_key}
            self._persist(generations, custom_hashes, reservations)
            self._generations, self._custom_hashes, self._reserved_hash_owners = generations, custom_hashes, reservations

    def issue(self, owner_key: str) -> str:
        if not PAIRING_OWNER_PATTERN.fullmatch(owner_key):
            raise ValueError("invalid pairing owner")
        with self._lock:
            generation = self._generations.get(owner_key, 1)
        payload = f"v1.{owner_key}.{generation}"
        signature = _base64url(
            hmac.new(self._secret, payload.encode("ascii"), hashlib.sha256).digest()
        )
        return f"{payload}.{signature}"

    def verify(self, token: str) -> str | None:
        if not isinstance(token, str) or len(token) > 128:
            return None
        if CUSTOM_PAIRING_CODE_PATTERN.fullmatch(token):
            digest = self._custom_digest(token)
            with self._lock:
                owner = self._reserved_hash_owners.get(digest)
                return owner if owner and self._custom_hashes.get(owner) == digest else None
        parts = token.split(".")
        if len(parts) != 4 or parts[0] != "v1":
            return None
        _, owner_key, generation_text, signature = parts
        if not PAIRING_OWNER_PATTERN.fullmatch(owner_key) or not re.fullmatch(r"[A-Za-z0-9_-]{43}", signature):
            return None
        try:
            generation = int(generation_text)
        except ValueError:
            return None
        if generation < 1:
            return None
        payload = f"v1.{owner_key}.{generation}"
        expected = _base64url(
            hmac.new(self._secret, payload.encode("ascii"), hashlib.sha256).digest()
        )
        if not hmac.compare_digest(signature, expected):
            return None
        with self._lock:
            if owner_key in self._custom_hashes:
                return None
            current_generation = self._generations.get(owner_key, 1)
        return owner_key if generation == current_generation else None

    def rotate(self, owner_key: str) -> str:
        if not PAIRING_OWNER_PATTERN.fullmatch(owner_key):
            raise ValueError("invalid pairing owner")
        with self._lock:
            generations = {**self._generations, owner_key: self._generations.get(owner_key, 1) + 1}
            custom_hashes = {owner: digest for owner, digest in self._custom_hashes.items() if owner != owner_key}
            self._persist(generations, custom_hashes, self._reserved_hash_owners)
            self._generations, self._custom_hashes = generations, custom_hashes
        return self.issue(owner_key)


class SnapshotHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, _format: str, *_args: object) -> None:
        # Never emit request bodies or authorization values to the terminal.
        return

    def _reply(self, status: HTTPStatus, body: dict[str, Any] | None = None) -> None:
        encoded = b"" if body is None else json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if self.path.startswith("/v1/assistant/"):
            self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        if encoded:
            self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.partition("?")[0]
        if path == "/health":
            self._reply(HTTPStatus.OK, {"status": "ok"})
        elif path == "/v1/realtime":
            self._handle_websocket_upgrade()
        else:
            self._reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def _authenticated_owner(self) -> tuple[str, str] | None:
        if not isinstance(self.server, MobileSyncServer):
            self._reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "receiver_unavailable"})
            return None
        address = self.client_address[0]
        if self.server.pairing_rate_limited(address):
            self.close_connection = True
            self._reply(HTTPStatus.TOO_MANY_REQUESTS, {"error": "pairing_rate_limited"})
            return None
        authorization = self.headers.get("Authorization", "")
        token = authorization[7:].strip() if authorization.startswith("Bearer ") else ""
        owner_key = self.server.verify_pairing_code(token)
        if owner_key:
            return owner_key, token
        self.server.record_pairing_failure(address)
        self.close_connection = True
        self._reply(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
        return None

    def _handle_websocket_upgrade(self) -> None:
        if self.headers.get("Upgrade", "").casefold() != "websocket":
            self._reply(HTTPStatus.UPGRADE_REQUIRED, {"error": "websocket_required"})
            return
        authenticated = self._authenticated_owner()
        if authenticated is None:
            return
        owner_key, bearer_token = authenticated
        websocket_key = self.headers.get("Sec-WebSocket-Key", "").strip()
        if not websocket_key or self.headers.get("Sec-WebSocket-Version") != "13":
            self._reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_websocket_handshake"})
            return
        if not isinstance(self.server, MobileSyncServer):
            self._reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "receiver_unavailable"})
            return

        accept_value = base64.b64encode(
            hashlib.sha1(
                f"{websocket_key}258EAFA5-E914-47DA-95CA-C5AB0DC85B11".encode("ascii")
            ).digest()
        ).decode("ascii")
        self.send_response(HTTPStatus.SWITCHING_PROTOCOLS)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept_value)
        self.end_headers()
        self.close_connection = True

        connection_id = self.server.register_realtime_connection(owner_key)
        try:
            self._send_websocket_json({"type": "ready"})
            while True:
                frame = self._read_websocket_frame()
                if frame is None:
                    break
                if self.server.verify_pairing_code(bearer_token) != owner_key:
                    self._send_websocket_close(4003, "pairing_revoked")
                    break
                opcode, payload = frame
                if opcode == 0x8:
                    self._send_websocket_frame(0x8, payload[:125])
                    break
                if opcode == 0x9:
                    self._send_websocket_frame(0xA, payload)
                    continue
                if opcode == 0xA:
                    continue
                if opcode != 0x1:
                    self._send_websocket_close(1003, "text_frames_only")
                    break
                try:
                    message = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_websocket_json({"type": "error", "error": "invalid_json"})
                    continue
                if not isinstance(message, dict):
                    self._send_websocket_json({"type": "error", "error": "invalid_message_type"})
                    continue
                message_type = message.get("type")
                if message_type == "device_hello":
                    device = sanitize_device_info(message.get("device"))
                    if device is None:
                        self._send_websocket_json({"type": "error", "error": "invalid_device_info"})
                        continue
                    self.server.update_realtime_device(connection_id, device)
                    self._send_websocket_json({"type": "device_ack"})
                    continue
                if message_type != "snapshot":
                    self._send_websocket_json({"type": "error", "error": "invalid_message_type"})
                    continue
                snapshot = sanitize_snapshot(message.get("payload"))
                if snapshot is None:
                    self._send_websocket_json({"type": "error", "error": "invalid_snapshot"})
                    continue
                self.server.accept_paired_snapshot(owner_key, snapshot)
                self.server.mark_realtime_snapshot(connection_id)
                self._send_websocket_json(
                    {
                        "type": "snapshot_ack",
                        "updatedAt": snapshot["updatedAt"],
                    }
                )
        except (ConnectionError, OSError, ValueError):
            return
        finally:
            self.server.unregister_realtime_connection(connection_id)

    def _read_exact(self, length: int) -> bytes:
        output = bytearray()
        while len(output) < length:
            chunk = self.rfile.read(length - len(output))
            if not chunk:
                raise ConnectionError("websocket_closed")
            output.extend(chunk)
        return bytes(output)

    def _read_websocket_frame(self) -> tuple[int, bytes] | None:
        header = self.rfile.read(2)
        if not header:
            return None
        if len(header) != 2:
            raise ConnectionError("incomplete_websocket_header")
        first, second = header
        if first & 0x70 or not first & 0x80:
            raise ValueError("fragmented_or_reserved_frame")
        opcode = first & 0x0F
        masked = bool(second & 0x80)
        length = second & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._read_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._read_exact(8))[0]
        if not masked or length > MAX_WEBSOCKET_FRAME_BYTES:
            raise ValueError("invalid_websocket_frame")
        if opcode >= 0x8 and length > 125:
            raise ValueError("invalid_control_frame")
        mask = self._read_exact(4)
        payload = self._read_exact(length)
        return opcode, bytes(value ^ mask[index % 4] for index, value in enumerate(payload))

    def _send_websocket_json(self, value: dict[str, Any]) -> None:
        self._send_websocket_frame(
            0x1,
            json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        )

    def _send_websocket_close(self, code: int, reason: str) -> None:
        payload = struct.pack("!H", code) + reason.encode("utf-8")[:123]
        self._send_websocket_frame(0x8, payload)

    def _send_websocket_frame(self, opcode: int, payload: bytes) -> None:
        first = 0x80 | opcode
        length = len(payload)
        if length < 126:
            header = struct.pack("!BB", first, length)
        elif length <= 0xFFFF:
            header = struct.pack("!BBH", first, 126, length)
        else:
            header = struct.pack("!BBQ", first, 127, length)
        self.wfile.write(header + payload)
        self.wfile.flush()

    def do_POST(self) -> None:  # noqa: N802
        if self.path.startswith("/v1/assistant/") and isinstance(self.server, MobileSyncServer):
            self.server.assistant.handle(self, self.path.removeprefix("/v1/assistant/"))
            return
        if self.path in {"/v1/obsidian/poll", "/v1/obsidian/result"}:
            from .obsidian_bridge import handle_bridge_post
            handle_bridge_post(self)
            return
        if self.path not in {"/v1/mobile-snapshot", "/v1/consent-audit"}:
            self._reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        authenticated = self._authenticated_owner()
        if authenticated is None:
            return
        owner_key, _bearer_token = authenticated
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY_BYTES:
            self._reply(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "invalid_size"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
            return
        if self.path == "/v1/consent-audit":
            event = sanitize_consent_audit(payload)
            if event is None:
                self._reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_consent_audit"})
                return
            try:
                event["userKey"] = owner_key
                self.server.persist_audit(event)
            except OSError:
                self._reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "storage_failed"})
                return
        else:
            snapshot = sanitize_snapshot(payload)
            if snapshot is None:
                self._reply(HTTPStatus.BAD_REQUEST, {"error": "invalid_snapshot"})
                return
            if not isinstance(self.server, MobileSyncServer):
                self._reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "receiver_unavailable"})
                return
            self.server.accept_paired_snapshot(owner_key, snapshot)
        self._reply(HTTPStatus.NO_CONTENT)


class MobileSyncServer(ThreadingHTTPServer):
    """Pairing-gated receiver with strict account-level in-memory isolation."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        request_handler: type[BaseHTTPRequestHandler],
        pairing_secret: str,
        *,
        audit_path: Path,
        generation_path: Path,
    ) -> None:
        self._snapshot_lock = threading.Lock()
        self._latest_snapshot_by_user: dict[str, dict[str, Any]] = {}
        self._history_by_user_day: dict[str, dict[str, dict[str, Any]]] = {}
        self._realtime_devices: dict[str, dict[str, Any]] = {}
        self._last_connection_by_user: dict[str, int] = {}
        self._last_snapshot_by_user: dict[str, int] = {}
        self._audit_path = Path(audit_path)
        self._pairing_attempt_lock = threading.Lock()
        self._pairing_failures: dict[str, tuple[float, int]] = {}
        self._credentials = PairingCredentialStore(pairing_secret, generation_path)
        from .obsidian_bridge import ObsidianBridge
        from .mobile_assistant_api import MobileAssistantApi
        self.obsidian_bridge = ObsidianBridge(
            pairing_secret, Path(generation_path).with_name("obsidian_bridge_generations.json"),
        )
        self.assistant = MobileAssistantApi(self)
        super().__init__(server_address, request_handler)

    def issue_pairing_code(self, owner_key: str) -> str:
        return self._credentials.issue(owner_key)

    def verify_pairing_code(self, token: str) -> str | None:
        return self._credentials.verify(token)

    def rotate_pairing_code(self, owner_key: str) -> str:
        return self._credentials.rotate(owner_key)

    def has_custom_pairing_code(self, owner_key: str) -> bool:
        return self._credentials.has_custom_code(owner_key)

    def set_custom_pairing_code(self, owner_key: str, code: str) -> None:
        self._credentials.set_custom_code(owner_key, code)

    def pairing_rate_limited(self, address: str) -> bool:
        now = time.monotonic()
        with self._pairing_attempt_lock:
            started, failures = self._pairing_failures.get(address, (now, 0))
            if now - started >= PAIRING_FAILURE_WINDOW_SECONDS:
                self._pairing_failures.pop(address, None)
                return False
            return failures >= MAX_PAIRING_FAILURES

    def record_pairing_failure(self, address: str) -> None:
        now = time.monotonic()
        with self._pairing_attempt_lock:
            # Bound per-address state even when many different clients fail authentication.
            if address not in self._pairing_failures and len(self._pairing_failures) >= 1024:
                oldest = min(self._pairing_failures, key=lambda key: self._pairing_failures[key][0])
                self._pairing_failures.pop(oldest)
            started, failures = self._pairing_failures.get(address, (now, 0))
            if now - started >= PAIRING_FAILURE_WINDOW_SECONDS:
                started, failures = now, 0
            self._pairing_failures[address] = (started, failures + 1)

    def persist_audit(self, event: dict[str, Any]) -> None:
        persist_consent_audit(event, self._audit_path)

    def record_user_audit(
        self,
        owner_key: str,
        event: str,
        *,
        policy_version: str,
    ) -> None:
        if event not in AUDIT_EVENTS or not PAIRING_OWNER_PATTERN.fullmatch(owner_key):
            raise ValueError("invalid user audit event")
        record_web_user_audit(
            owner_key,
            event,
            policy_version=policy_version,
            audit_path=self._audit_path,
        )

    def accept_paired_snapshot(
        self,
        owner_key: str,
        snapshot: dict[str, Any],
    ) -> None:
        """Expose only data accepted by the authenticated pairing endpoint."""
        if not PAIRING_OWNER_PATTERN.fullmatch(owner_key):
            raise ValueError("invalid pairing owner")
        record = {
            "date": _snapshot_day(snapshot),
            "updatedAt": int(snapshot["updatedAt"]),
            "metrics": copy.deepcopy(snapshot["metrics"]),
        }
        with self._snapshot_lock:
            self._latest_snapshot_by_user[owner_key] = copy.deepcopy(snapshot)
            self._last_snapshot_by_user[owner_key] = int(time.time() * 1000)
            history_by_day = self._history_by_user_day.setdefault(owner_key, {})
            previous = history_by_day.get(record["date"])
            if previous is None or record["updatedAt"] >= int(previous["updatedAt"]):
                history_by_day[record["date"]] = record
            if len(history_by_day) > MAX_HISTORY_DAYS:
                retained_days = sorted(history_by_day)[-MAX_HISTORY_DAYS:]
                self._history_by_user_day[owner_key] = {
                    day: history_by_day[day]
                    for day in retained_days
                }

    def latest_paired_snapshot(self, owner_key: str) -> dict[str, Any]:
        with self._snapshot_lock:
            return copy.deepcopy(self._latest_snapshot_by_user.get(owner_key, {}))

    def paired_snapshot_history(self, owner_key: str) -> list[dict[str, Any]]:
        with self._snapshot_lock:
            history_by_day = self._history_by_user_day.get(owner_key, {})
            return [
                copy.deepcopy(history_by_day[day])
                for day in sorted(history_by_day)
            ]

    def register_realtime_connection(self, owner_key: str) -> str:
        if not PAIRING_OWNER_PATTERN.fullmatch(owner_key):
            raise ValueError("invalid pairing owner")
        connection_id = uuid.uuid4().hex
        now = int(time.time() * 1000)
        with self._snapshot_lock:
            self._last_connection_by_user[owner_key] = now
            self._realtime_devices[connection_id] = {
                "ownerKey": owner_key,
                "manufacturer": "",
                "model": "待识别设备",
                "osVersion": "",
                "appVersion": "",
                "deviceType": "mobile",
                "connectedAt": now,
                "lastSeenAt": now,
                "lastSnapshotAt": 0,
                "hasSnapshot": False,
            }
        return connection_id

    def update_realtime_device(
        self,
        connection_id: str,
        device: dict[str, str],
    ) -> None:
        now = int(time.time() * 1000)
        with self._snapshot_lock:
            current = self._realtime_devices.get(connection_id)
            if current is None:
                return
            current.update(copy.deepcopy(device))
            current["lastSeenAt"] = now

    def mark_realtime_snapshot(self, connection_id: str) -> None:
        now = int(time.time() * 1000)
        with self._snapshot_lock:
            current = self._realtime_devices.get(connection_id)
            if current is None:
                return
            current["lastSeenAt"] = now
            current["lastSnapshotAt"] = now
            current["hasSnapshot"] = True

    def unregister_realtime_connection(self, connection_id: str) -> None:
        with self._snapshot_lock:
            self._realtime_devices.pop(connection_id, None)

    @property
    def realtime_connection_count(self) -> int:
        with self._snapshot_lock:
            return len(self._realtime_devices)

    def receiver_status(
        self,
        owner_key: str,
        *,
        include_devices: bool = False,
    ) -> dict[str, Any]:
        """Return diagnostics; device metadata stays internal unless requested."""
        with self._snapshot_lock:
            devices = [
                device
                for device in self._realtime_devices.values()
                if device.get("ownerKey") == owner_key
            ]
            status: dict[str, Any] = {
                "status": "ok",
                "realtimeConnections": len(devices),
                "hasSnapshot": bool(self._latest_snapshot_by_user.get(owner_key)),
                "lastConnectionAt": self._last_connection_by_user.get(owner_key, 0),
                "lastSnapshotAt": self._last_snapshot_by_user.get(owner_key, 0),
            }
            if include_devices:
                status["connectedDevices"] = [
                    {
                        key: copy.deepcopy(value)
                        for key, value in device.items()
                        if key != "ownerKey"
                    }
                    for device in sorted(
                        devices,
                        key=lambda item: int(item.get("connectedAt", 0)),
                    )
                ]
            return status

    def delete_user_data(self, owner_key: str, *, rotate_pairing: bool = True) -> None:
        """Delete one account's snapshots and invalidate its existing phone token."""
        with self._snapshot_lock:
            self._latest_snapshot_by_user.pop(owner_key, None)
            self._history_by_user_day.pop(owner_key, None)
            self._last_connection_by_user.pop(owner_key, None)
            self._last_snapshot_by_user.pop(owner_key, None)
            for connection_id in [
                key
                for key, device in self._realtime_devices.items()
                if device.get("ownerKey") == owner_key
            ]:
                self._realtime_devices.pop(connection_id, None)
        if rotate_pairing:
            self.rotate_pairing_code(owner_key)
        self.record_user_audit(
            owner_key,
            "synced_personal_data_deleted",
            policy_version="2026-07-17",
        )


def load_or_create_pairing_code() -> str:
    """Return the configured code, or persist a random code for local pairing."""
    configured = os.getenv("CCARE_SYNC_TOKEN", "").strip()
    if configured:
        if len(configured) < 16:
            raise ValueError("CCARE_SYNC_TOKEN must contain at least 16 characters")
        return configured

    try:
        existing = PAIRING_CODE_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        existing = ""
    if len(existing) >= 16:
        return existing

    pairing_code = secrets.token_urlsafe(24)
    PAIRING_CODE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = PAIRING_CODE_PATH.with_suffix(".tmp")
    temporary_path.write_text(pairing_code, encoding="utf-8")
    temporary_path.replace(PAIRING_CODE_PATH)
    return pairing_code


def create_server(
    host: str,
    port: int,
    pairing_code: str,
    *,
    audit_path: Path = CONSENT_AUDIT_PATH,
    generation_path: Path = PAIRING_GENERATION_PATH,
) -> MobileSyncServer:
    """Build a receiver with instance-specific pairing credentials."""
    if len(pairing_code) < 16:
        raise ValueError("pairing_code must contain at least 16 characters")
    configured_handler = type("ConfiguredSnapshotHandler", (SnapshotHandler,), {})
    return MobileSyncServer(
        (host, port),
        configured_handler,
        pairing_code,
        audit_path=Path(audit_path),
        generation_path=Path(generation_path),
    )


def start_in_background(
    host: str,
    port: int,
    pairing_code: str,
) -> tuple[MobileSyncServer, threading.Thread]:
    """Start the bridge for an embedding process such as Streamlit."""
    server = create_server(host, port, pairing_code)
    thread = threading.Thread(
        target=server.serve_forever,
        name="ccare-mobile-sync",
        daemon=True,
    )
    thread.start()
    return server, thread


def ensure_background_server(
    host: str,
    port: int,
    pairing_code: str,
) -> tuple[MobileSyncServer, threading.Thread]:
    """Return the process-wide receiver, starting it only once."""
    global _BACKGROUND_SERVER, _BACKGROUND_THREAD
    with _BACKGROUND_LOCK:
        if _BACKGROUND_SERVER is not None and _BACKGROUND_THREAD is not None:
            if _BACKGROUND_THREAD.is_alive():
                return _BACKGROUND_SERVER, _BACKGROUND_THREAD
        _BACKGROUND_SERVER, _BACKGROUND_THREAD = start_in_background(
            host,
            port,
            pairing_code,
        )
        return _BACKGROUND_SERVER, _BACKGROUND_THREAD


def local_lan_address(port: int) -> str:
    """Best-effort phone-reachable URL for display in the desktop UI."""
    configured = os.getenv("CCARE_SYNC_PUBLIC_URL", "").strip().rstrip("/")
    if configured:
        return configured

    candidates: list[tuple[int, str]] = []
    try:
        import psutil

        interface_stats = psutil.net_if_stats()
        for interface_name, addresses in psutil.net_if_addrs().items():
            is_up = interface_stats.get(interface_name)
            if is_up is not None and not is_up.isup:
                continue
            for item in addresses:
                if item.family != socket.AF_INET:
                    continue
                score = lan_address_score(interface_name, item.address)
                if score >= 0:
                    candidates.append((score, item.address))
    except (ImportError, OSError):
        candidates = []

    if candidates:
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return f"http://{candidates[0][1]}:{port}"

    try:
        address = socket.gethostbyname(socket.gethostname())
    except OSError:
        address = "127.0.0.1"
    if lan_address_score("", address) < 0:
        address = "127.0.0.1"
    return f"http://{address}:{port}"


def lan_address_score(interface_name: str, address: str) -> int:
    """Rank RFC1918 addresses while rejecting proxy, VPN and hotspot adapters."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return -1
    private_lan = (
        ip in ipaddress.ip_network("10.0.0.0/8")
        or ip in ipaddress.ip_network("172.16.0.0/12")
        or ip in ipaddress.ip_network("192.168.0.0/16")
    )
    if not private_lan:
        return -1

    name = interface_name.casefold()
    virtual_markers = (
        "mihomo", "clash", "tun", "tap", "vpn", "veth", "vethernet",
        "loopback", "bluetooth", "蓝牙",
    )
    if any(marker in name for marker in virtual_markers):
        return -1

    score = 0
    if any(marker in name for marker in ("wi-fi", "wifi", "wlan", "无线")):
        score += 100
    elif any(marker in name for marker in ("ethernet", "以太网", "en0", "eth")):
        score += 80
    if ip in ipaddress.ip_network("192.168.0.0/16"):
        score += 30
    elif ip in ipaddress.ip_network("10.0.0.0/8"):
        score += 20
    else:
        score += 10
    # Windows mobile-hotspot adapters normally contain an asterisk and should
    # rank below the active Wi-Fi/Ethernet adapter when both are available.
    if "*" in interface_name:
        score -= 20
    return score


def main() -> None:
    parser = argparse.ArgumentParser(description="CCare Watch local synchronization bridge")
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 only on a trusted LAN")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--token", default=os.getenv("CCARE_SYNC_TOKEN", ""))
    args = parser.parse_args()
    try:
        pairing_code = args.token.strip() or load_or_create_pairing_code()
    except ValueError as error:
        parser.error(str(error))

    server = create_server(args.host, args.port, pairing_code)
    print(f"CCare local sync bridge listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
