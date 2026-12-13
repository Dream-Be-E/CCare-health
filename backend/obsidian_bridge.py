"""Account-bound RPC relay for desktop-initiated HTTPS long polling.

The relay never connects to arbitrary URLs or executes commands. Requests and
results exist only while a web caller is waiting, and are not persisted.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class BridgeError(RuntimeError):
    pass


ALLOWED_OPERATIONS = {"status", "medical_snapshot", "list_notes", "read_note", "search_notes", "write_note"}
MAX_MESSAGE_BYTES = 250_000
TOKEN_RE = re.compile(r"^ob1\.([a-f0-9]{20})\.([a-f0-9]{24})\.([1-9][0-9]{0,8})\.([A-Za-z0-9_-]{43})$")
CLIENT_RE = re.compile(r"^[a-f0-9]{32}$")


@dataclass
class Pending:
    owner: str
    client: str
    operation: str
    arguments: dict[str, Any]
    expires: float
    event: threading.Event = field(default_factory=threading.Event)
    delivered: bool = False
    reply: dict[str, Any] | None = None


class ObsidianBridge:
    def __init__(self, secret: str, state_path: Path, *, request_timeout: float = 25):
        self._key = hmac.new(secret.encode(), b"ccare-obsidian-bridge-v1", hashlib.sha256).digest()
        self._path = Path(state_path)
        self._lock = threading.Condition(threading.RLock())
        self._generation = {}
        if self._path.exists():
            state = json.loads(self._path.read_text(encoding="utf-8"))
            if (not isinstance(state, dict) or any(not re.fullmatch(r"[a-f0-9]{20}", k)
                    or type(v) is not int or not 1 <= v < 1_000_000_000 for k, v in state.items())):
                raise ValueError("invalid Obsidian credential state")
            self._generation = state
        self._clients: dict[str, dict[str, Any]] = {}
        self._pending: dict[str, Pending] = {}
        self.request_timeout = request_timeout

    def issue(self, owner: str, account_key: str) -> str:
        if not re.fullmatch(r"[a-f0-9]{20}", owner) or not re.fullmatch(r"[a-f0-9]{24}", account_key):
            raise BridgeError("invalid_account")
        with self._lock:
            payload = f"ob1.{owner}.{account_key}.{self._generation.get(owner, 1)}"
        signature = base64.urlsafe_b64encode(hmac.new(self._key, payload.encode(), hashlib.sha256).digest()).decode().rstrip("=")
        return payload + "." + signature

    def verify(self, token: str) -> tuple[str, str] | None:
        match = TOKEN_RE.fullmatch(token) if isinstance(token, str) else None
        if not match:
            return None
        owner, account_key, generation, _sig = match.groups()
        with self._lock:
            if int(generation) != self._generation.get(owner, 1):
                return None
            expected = self.issue(owner, account_key)
        return (owner, account_key) if hmac.compare_digest(expected, token) else None

    def revoke(self, owner: str) -> None:
        with self._lock:
            state = dict(self._generation, **{owner: self._generation.get(owner, 1) + 1})
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_name(self._path.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as output:
                json.dump(state, output)
            os.replace(tmp, self._path)
            self._generation = state
            self._clients.pop(owner, None)
            for request in self._pending.values():
                if request.owner == owner:
                    request.reply = {"ok": False, "error": "revoked"}
                    request.event.set()
            self._lock.notify_all()

    def connection(self, owner: str) -> dict[str, Any]:
        with self._lock:
            client = self._clients.get(owner)
            online = bool(client and time.monotonic() - client["seen"] < 45)
            return {"online": online, "transport": "desktop_https_poll",
                    "revision": self._generation.get(owner, 1), "client": client["id"] if online else None}

    def poll(self, token: str, client_id: str, *, timeout: float = 18) -> dict[str, Any]:
        identity = self.verify(token)
        if not identity or not CLIENT_RE.fullmatch(client_id):
            raise BridgeError("unauthorized")
        owner, account_key = identity
        deadline = time.monotonic() + min(timeout, 20)
        with self._lock:
            previous = self._clients.get(owner)
            if previous and previous["id"] != client_id and time.monotonic() - previous["seen"] < 45:
                raise BridgeError("connector_already_online")
            self._clients[owner] = {"id": client_id, "seen": time.monotonic(), "account_key": account_key}
            while True:
                if self.verify(token) != identity:
                    raise BridgeError("unauthorized")
                self._clients[owner]["seen"] = time.monotonic()
                for request_id, request in self._pending.items():
                    if (request.owner == owner and request.client == client_id and not request.delivered
                            and request.expires > time.monotonic() and not request.event.is_set()):
                        request.delivered = True
                        return {"request": {"id": request_id, "operation": request.operation,
                                             "arguments": request.arguments}}
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {"request": None}
                self._lock.wait(min(remaining, 2))

    def complete(self, token: str, client_id: str, request_id: str, reply: dict[str, Any]) -> bool:
        identity = self.verify(token)
        if not identity or not CLIENT_RE.fullmatch(client_id):
            raise BridgeError("unauthorized")
        if not isinstance(reply, dict) or type(reply.get("ok")) is not bool:
            raise BridgeError("invalid_reply")
        if len(json.dumps(reply, ensure_ascii=False, allow_nan=False).encode()) > MAX_MESSAGE_BYTES:
            raise BridgeError("result_too_large")
        with self._lock:
            request = self._pending.get(request_id)
            if (request is None or request.owner != identity[0] or request.client != client_id
                    or not request.delivered or request.event.is_set() or request.expires <= time.monotonic()):
                return False
            request.reply = reply
            request.event.set()
            self._clients[identity[0]]["seen"] = time.monotonic()
            return True

    def call(self, owner: str, operation: str, arguments: dict[str, Any]) -> Any:
        if operation not in ALLOWED_OPERATIONS or not isinstance(arguments, dict):
            raise BridgeError("unsupported_operation")
        with self._lock:
            if not self.connection(owner)["online"]:
                raise BridgeError("desktop_offline")
            if sum(p.owner == owner for p in self._pending.values()) >= 6 or len(self._pending) >= 256:
                raise BridgeError("bridge_busy")
            client = self._clients[owner]
            request_id = secrets.token_hex(16)
            request = Pending(owner, client["id"], operation, arguments, time.monotonic() + self.request_timeout)
            self._pending[request_id] = request
            self._lock.notify_all()
        try:
            if not request.event.wait(self.request_timeout):
                raise BridgeError("desktop_timeout")
            if not request.reply or not request.reply.get("ok"):
                raise BridgeError("desktop_operation_failed")
            return request.reply.get("result")
        finally:
            with self._lock:
                self._pending.pop(request_id, None)


def handle_bridge_post(handler) -> None:
    """HTTP adapter shared with the existing authenticated HTTPS receiver."""
    from http import HTTPStatus

    authorization = handler.headers.get("Authorization", "")
    token = authorization[7:] if authorization.startswith("Bearer ") else ""
    server = handler.server
    broker = server.obsidian_bridge
    address = handler.client_address[0]
    if server.pairing_rate_limited(address) or broker.verify(token) is None:
        server.record_pairing_failure(address)
        handler.close_connection = True
        handler._reply(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
        return
    try:
        length = int(handler.headers.get("Content-Length", "0"))
        if not 0 < length <= MAX_MESSAGE_BYTES:
            raise BridgeError("invalid_size")
        payload = json.loads(handler.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise BridgeError("invalid_json")
        client = payload.get("client_id", "")
        if not isinstance(client, str):
            raise BridgeError("invalid_client")
        if handler.path == "/v1/obsidian/poll":
            result = broker.poll(token, client)
        else:
            request_id = payload.get("request_id")
            if not isinstance(request_id, str):
                raise BridgeError("invalid_request")
            accepted = broker.complete(token, client, request_id, payload.get("reply"))
            result = {"accepted": accepted}
        handler._reply(HTTPStatus.OK, result)
    except (ValueError, TypeError, BridgeError):
        handler.close_connection = True
        handler._reply(HTTPStatus.BAD_REQUEST, {"error": "bridge_request_rejected"})
