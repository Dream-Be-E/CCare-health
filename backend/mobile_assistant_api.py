"""Native Android interface to CCare's existing account and medical agents."""

from __future__ import annotations

import base64
import json
import logging
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from functools import cached_property
from http import HTTPStatus
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from backend.email_auth import (
    ACCOUNT_PRIVACY_POLICY_VERSION,
    EmailAuthError,
    EmailAuthService,
    account_owner_key,
    normalize_email,
)
from backend.health_record_store import HealthStoreConflict, HealthStoreError, SupabaseHealthRecordStore
from backend.upload_validation import MAX_IMAGE_BYTES, MAX_IMAGE_FILES
from medical_assistant.account_memory import archive_images, referenced_attachments, restore_images
from medical_assistant.agents import WatchHealthAnalysisAgent, WatchSymptomCorrelationAgent
from medical_assistant.qa import ConversationMemory, DiagnosticFlow, MedicalQAAgent, SmartRouter
from medical_assistant.qa_models import IntentType, QAResponse
from medical_assistant.safety import health_context_summary, sanitize_health_context
from medical_assistant.unified import get_unified_engine

if TYPE_CHECKING:
    from backend.mobile_sync_server import MobileSyncServer, SnapshotHandler

logger = logging.getLogger(__name__)
SESSION_SECONDS = 8 * 60 * 60
MAX_ENCODED_IMAGE = ((MAX_IMAGE_BYTES + 2) // 3) * 4
SMALL_REQUEST_BYTES = 64 * 1024
MODEL_ROUTES = {"chat", "diagnosis", "watch"}
SESSION_ROUTES = MODEL_ROUTES | {"state", "consent", "logout", "record", "export", "attachment"}
CONSENT_AUDITS = {
    "medical": "medical_ai_consent_granted",
    "exercise": "exercise_ai_consent_granted",
}


class ApiError(Exception):
    def __init__(self, status: HTTPStatus, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class AssistantSession:
    email: str
    expires: float
    consents: set[str] = field(default_factory=set)

    @property
    def owner(self) -> str:
        return account_owner_key(self.email)


def _text(data: dict, key: str, limit: int, *, required: bool = False) -> str:
    value = data.get(key, "")
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        raise ValueError(f"请检查输入内容（{key}）")
    return value.strip()


def _images(data: dict) -> tuple[list[bytes], list[str]]:
    raw = data.get("images", [])
    if not isinstance(raw, list) or len(raw) > MAX_IMAGE_FILES:
        raise ValueError("每次最多上传 4 张图片")
    images, names = [], []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("无法读取检查图片")
        encoded = _text(item, "data_base64", MAX_ENCODED_IMAGE, required=True)
        try:
            image = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise ValueError("无法读取检查图片") from exc
        images.append(image)
        names.append(_text(item, "name", 240) or "检查图片")
    return images, names


def _conversation(state: dict) -> ConversationMemory:
    memory = ConversationMemory(SimpleNamespace(), max_turns=40, session_id="main_chat")
    if state.get("conversation") is not None:
        memory.restore_state(state["conversation"])
    return memory


def _source_links(items: object) -> list[str]:
    if not isinstance(items, list):
        return []
    links: list[str] = []
    for item in items:
        if isinstance(item, dict):
            links.extend(str(item[key]) for key in ("url", "link", "evidence_url", "source_url") if item.get(key))
    return list(dict.fromkeys(links))


class MobileAssistantApi:
    def __init__(self, receiver: MobileSyncServer):
        self.receiver = receiver
        self._sessions: dict[str, AssistantSession] = {}
        self._lock = threading.Lock()
        self._active_accounts: set[str] = set()
        self._model_slots = threading.BoundedSemaphore(4)
        self._request_slots = threading.BoundedSemaphore(8)

    @cached_property
    def auth(self) -> EmailAuthService:
        return EmailAuthService()

    @cached_property
    def records(self) -> SupabaseHealthRecordStore:
        return SupabaseHealthRecordStore()

    def handle(self, handler: SnapshotHandler, route: str) -> None:
        if route not in SESSION_ROUTES | {"send-code", "verify"}:
            handler._reply(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        if not self._request_slots.acquire(blocking=False):
            handler._reply(HTTPStatus.TOO_MANY_REQUESTS, {"message": "助手正在处理其他请求，请稍后再试"})
            return
        try:
            self._handle_request(handler, route)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ApiError as exc:
            handler._reply(exc.status, {"message": str(exc)})
        except EmailAuthError as exc:
            handler._reply(HTTPStatus.BAD_REQUEST, {"message": str(exc)})
        except (HealthStoreError, OSError):
            handler._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"message": "账号服务暂不可用，请稍后重试"})
        except ValueError:
            handler._reply(HTTPStatus.BAD_REQUEST, {"message": "请求内容无效，请检查填写的信息后重试"})
        except Exception as exc:
            logger.error("Android assistant request failed: %s", type(exc).__name__)
            handler._reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"message": "助手暂时无法处理请求"})
        finally:
            self._request_slots.release()

    def _handle_request(self, handler: SnapshotHandler, route: str) -> None:
        if route in {"send-code", "verify"}:
            data = self._read(handler)
            result = self._login(route, data)
        else:
            token = handler.headers.get("Authorization", "").removeprefix("Bearer ")
            with self._lock:
                session = self._sessions.get(token)
                if session and session.expires <= time.monotonic():
                    del self._sessions[token]
                    session = None
            if session is None:
                raise ApiError(HTTPStatus.UNAUTHORIZED, "请重新登录 AI 助手")
            if route in MODEL_ROUTES:
                self._model_request(handler, route, session)
                return
            result = self._account_request(route, self._read(handler), token, session)
        handler._reply(HTTPStatus.OK, result)

    @staticmethod
    def _read(handler: SnapshotHandler, *, with_images: bool = False) -> dict:
        limit = SMALL_REQUEST_BYTES + (MAX_IMAGE_FILES * MAX_ENCODED_IMAGE if with_images else 0)
        try:
            size = int(handler.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= limit:
            raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "请求超过大小限制")
        handler.connection.settimeout(30)
        payload = json.loads(handler.rfile.read(size))
        if not isinstance(payload, dict):
            raise ValueError("invalid JSON object")
        return payload

    def _login(self, route: str, data: dict) -> dict:
        email = normalize_email(data.get("email"))
        if route == "send-code":
            challenge = self.auth.request_code(email)
            return {"challenge_id": challenge.challenge_id, "retry_after": challenge.retry_after_seconds}
        if data.get("accepted") is not True:
            raise ApiError(HTTPStatus.BAD_REQUEST, "请先阅读并同意服务协议和隐私保护指引")
        challenge = _text(data, "challenge_id", 100, required=True)
        verified = self.auth.verify_code(challenge, email, _text(data, "code", 6, required=True))
        if not verified.ok:
            raise ApiError(HTTPStatus.BAD_REQUEST, verified.message)
        self._audit(account_owner_key(email), "privacy_consent_accepted")
        token = secrets.token_urlsafe(32)
        now = time.monotonic()
        with self._lock:
            self._sessions = {key: value for key, value in self._sessions.items() if value.expires > now}
            if len(self._sessions) >= 4096:
                raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "登录请求较多，请稍后重试")
            self._sessions[token] = AssistantSession(email, now + SESSION_SECONDS)
        return {
            "token": token,
            "provider": os.getenv("CCARE_LLM_PROVIDER_NAME", "").strip() or "管理员配置的大模型服务商",
            "region": os.getenv("CCARE_LLM_PROCESSING_REGION", "").strip() or "尚未公示",
        }

    def _audit(self, owner: str, event: str) -> None:
        self.receiver.record_user_audit(owner, event, policy_version=ACCOUNT_PRIVACY_POLICY_VERSION)

    def _account_request(self, route: str, data: dict, token: str, session: AssistantSession) -> dict:
        if route == "logout":
            with self._lock:
                self._sessions.pop(token, None)
            return {}
        if route == "consent":
            kind = data.get("kind")
            if not isinstance(kind, str) or kind not in CONSENT_AUDITS or data.get("accepted") is not True:
                raise ApiError(HTTPStatus.BAD_REQUEST, "需要单独同意后才能使用此功能")
            self._audit(session.owner, CONSENT_AUDITS[kind])
            with self._lock:
                session.consents.add(kind)
            return {}

        state = self._load(session.email)
        records = state.get("diagnosis_records", [])
        if route == "state":
            return {
                "messages": self._public_messages(state),
                "records": [
                    {key: item.get(key, "") for key in ("id", "symptoms", "city", "time")}
                    for item in records
                ],
            }
        if route == "export":
            return {"records": records}
        if route == "attachment":
            attachment_id = _text(data, "id", 64, required=True)
            archive = state.get("attachments", {})
            if attachment_id not in archive:
                raise ApiError(HTTPStatus.NOT_FOUND, "该附件已不存在")
            restore_images(archive, [attachment_id])
            return archive[attachment_id]
        record_id = _text(data, "id", 100, required=True)
        for item in records:
            if item.get("id") == record_id:
                return self._record_for_client(item, state.get("attachments", {}))
        raise ApiError(HTTPStatus.NOT_FOUND, "该询问记录已不存在")

    def _load(self, email: str) -> dict:
        state = self.records.load(email=email).state
        if not state:
            return {"schema_version": 1}
        if state.get("schema_version") != 1 or any(
            not isinstance(state.get(key, {}), dict)
            for key in ("patient_profile", "attachments", "diagnosis_form")
        ):
            raise HealthStoreError("unsupported account archive")
        records = state.get("diagnosis_records", [])
        if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
            raise HealthStoreError("invalid account records")
        return state

    @staticmethod
    def _public_messages(state: dict) -> list[dict]:
        messages = []
        for item in _conversation(state).export_state()["messages"]:
            metadata = item.get("metadata", {})
            messages.append({
                "role": item["role"],
                "content": item["content"],
                "sources": metadata.get("sources", []),
                "attachments": MobileAssistantApi._attachment_names(
                    metadata.get("attachment_ids"), state.get("attachments", {}),
                ),
            })
        return messages

    @staticmethod
    def _attachment_names(ids, archive: dict) -> list[dict]:
        if not isinstance(ids, list):
            return []
        return [
            {"id": key, "name": archive[key].get("name", "检查图片")}
            for key in ids
            if isinstance(key, str) and isinstance(archive.get(key), dict)
        ]

    @classmethod
    def _record_for_client(cls, record: dict, archive: dict) -> dict:
        return {**record, "attachments": cls._attachment_names(record.get("attachment_ids"), archive)}

    def _watch_input(self, owner: str) -> tuple[dict, dict]:
        snapshot = self.receiver.latest_paired_snapshot(owner)
        history = self.receiver.paired_snapshot_history(owner)
        health = sanitize_health_context({**snapshot, "history": history} if snapshot else {})
        return health, {
            "date": datetime.fromtimestamp(snapshot["updatedAt"] / 1000).date().isoformat() if snapshot else "",
            "today": health.get("metrics", {}),
            "history": history,
            "workouts": health.get("workouts", []),
        }

    def _model_request(self, handler: SnapshotHandler, route: str, session: AssistantSession) -> None:
        if not self._model_slots.acquire(blocking=False):
            raise ApiError(HTTPStatus.TOO_MANY_REQUESTS, "助手较忙，请稍后重试")
        try:
            with self._lock:
                if session.email in self._active_accounts:
                    raise ApiError(HTTPStatus.CONFLICT, "当前账号已有请求正在处理")
                self._active_accounts.add(session.email)
            try:
                self._run_model(handler, route, session)
            finally:
                with self._lock:
                    self._active_accounts.discard(session.email)
        finally:
            self._model_slots.release()

    def _run_model(self, handler: SnapshotHandler, route: str, session: AssistantSession) -> None:
        data = self._read(handler, with_images=route in {"chat", "diagnosis"})
        if route == "watch":
            period = data.get("days", 30)
            if period not in (7, 14, 30):
                raise ValueError("invalid period")
            use_ai = data.get("ai") is True
            if use_ai and "exercise" not in session.consents:
                raise ApiError(HTTPStatus.FORBIDDEN, "请先同意运动数据 AI 分析")
            _, payload = self._watch_input(session.owner)
            payload["periodDays"] = period
            agent = WatchHealthAnalysisAgent()
            report = agent.summarize(payload, period_days=period)
            content = agent.analyze(payload) if use_ai else agent.local_analysis(report)
            handler._reply(HTTPStatus.OK, {"content": content, "quality": report["quality"]})
            return

        if "medical" not in session.consents:
            raise ApiError(HTTPStatus.FORBIDDEN, "请先同意医疗辅助 AI 处理")
        prompt = _text(data, "prompt", 10000, required=True)
        images, names = _images(data)
        uploaded: dict = {}
        attachment_ids = archive_images(uploaded, images, names)
        state = self._load(session.email)
        profile = state.get("patient_profile", {})
        city = _text(data, "city", 100) or str(profile.get("location") or "未提供地区")
        prior_history = profile.get("medical_history")
        history_text = _text(data, "history", 2000)
        history = [history_text] if history_text else (
            [str(item)[:500] for item in prior_history[:16]] if isinstance(prior_history, list) else []
        )
        prior_age = profile.get("age")
        age = data.get("age", prior_age if type(prior_age) is int and 1 <= prior_age <= 120 else 30)
        gender = _text(data, "gender", 20) or str(profile.get("gender") or "unknown")
        if type(age) is not int or not 1 <= age <= 120:
            raise ValueError("invalid age")
        health, _ = self._watch_input(session.owner)
        request_id = _text(data, "request_id", 64) or uuid4().hex
        if route == "chat":
            if any(
                item.metadata.get("mobile_request_id") == request_id
                for item in _conversation(state).messages
            ):
                self._completed_stream(handler, {"messages": self._public_messages(state)})
                return
        elif any(item.get("id") == request_id for item in state.get("diagnosis_records", [])):
            record = next(item for item in state["diagnosis_records"] if item["id"] == request_id)
            self._completed_stream(handler, {"record": self._record_for_client(record, state.get("attachments", {}))})
            return

        send = self._stream(handler)
        record = None
        try:
            if route == "chat":
                memory = _conversation(state)
                memory.update_patient_info(**{
                    key: profile[key] for key in ("age", "gender", "location", "medical_history", "weight", "height")
                    if key in profile
                })
                memory.update_patient_info(location=city, local_knowledge_context=health_context_summary(health))
                response = self._chat(prompt, city, memory, images, health, send)
                if response.diagnostic_result:
                    raw = response.diagnostic_result
                    record = self._record(request_id, prompt, city, attachment_ids, {
                        "patient_summary": response.content,
                        "potential_diagnoses": raw.get("diseases", []),
                        "doctor_recommendations": raw.get("doctors", []),
                        "lifestyle_advice": raw.get("lifestyle", {}),
                        "next_steps": raw.get("next_steps", []),
                        "disclaimer": response.disclaimer,
                    }, "chat_diagnosis")
                saved = self._save(session.email, record, uploaded, (
                    request_id, prompt, attachment_ids, names, response, memory,
                ))
                result = {"messages": self._public_messages(saved)}
            else:
                send("progress", text="正在分析症状与检查资料")
                report = get_unified_engine().run_text(
                    prompt, city, age=age, gender=gender, medical_history=history,
                    checkup_images=images or None, health_context=health,
                    progress_callback=lambda icon, step, msg: send("progress", text=str(step)),
                )
                if report.get("source") != "non_medical_query_guard" and report.get("triage_level") not in {
                    "emergency", "insufficient",
                }:
                    try:
                        report["watch_symptom_analysis"] = WatchSymptomCorrelationAgent().analyze(prompt, health, report)
                    except Exception as exc:
                        logger.warning("Android watch correlation failed: %s", type(exc).__name__)
                record = self._record(request_id, prompt, city, attachment_ids, report, "diagnosis")
                saved = self._save(session.email, record, uploaded)
                result = {"record": self._record_for_client(record, saved.get("attachments", {}))}
            send("result", **result)
        except HealthStoreError:
            send("error", text="账号资料暂未保存，请稍后重试。")
        except Exception as exc:
            logger.error("Android assistant analysis failed: %s", type(exc).__name__)
            send("error", text="本次分析未完成，请稍后重试。")

    @staticmethod
    def _stream(handler: SnapshotHandler):
        handler.send_response(HTTPStatus.OK)
        handler.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.close_connection = True
        disconnected = False

        def send(kind: str, **fields: Any) -> None:
            nonlocal disconnected
            if not disconnected:
                try:
                    handler.wfile.write((json.dumps({"type": kind, **fields}, ensure_ascii=False) + "\n").encode("utf-8"))
                    handler.wfile.flush()
                except OSError:
                    disconnected = True

        return send

    def _completed_stream(self, handler: SnapshotHandler, result: dict) -> None:
        self._stream(handler)("result", **result)

    @staticmethod
    def _chat(prompt, city, memory, images, health, send) -> QAResponse:
        intent = SmartRouter().classify(prompt, memory)
        if intent == IntentType.GREETING and not images:
            return QAResponse(content="你好。你可以提出健康问题，也可以上传检查报告。", intent_type=intent)
        if intent == IntentType.SYMPTOM_DESCRIPTION:
            return DiagnosticFlow().process(
                prompt, city, memory, images=images or None, health_context=health,
                progress_callback=lambda icon, step, msg: send("progress", text=str(step)),
            )
        agent = MedicalQAAgent()
        answer = []
        sources = []
        for item in agent.answer_stream(prompt, memory, images=images or None):
            if isinstance(item, str):
                send("progress", text=item[:120])
            elif item.get("type") == "token":
                text = str(item.get("text") or "")
                answer.append(text)
                send("token", text=text)
            elif item.get("type") == "sources":
                sources = item.get("sources", [])
        content = "".join(answer).strip()
        return QAResponse(content=content, intent_type=intent, sources=sources) if content else agent.answer(
            prompt, memory, images=images or None,
        )

    @staticmethod
    def _record(request_id, prompt, city, attachments, report, kind) -> dict:
        return {
            "id": request_id, "time": datetime.now().isoformat(sep=" ", timespec="minutes"),
            "symptoms": prompt, "city": city, "attachment_ids": attachments,
            "type": kind, "result": report,
            "source_links": _source_links(report.get("literature_references")),
        }

    def _save(self, email, record, uploaded, chat=None) -> dict:
        latest = self.records.load(email=email)
        # Rebase only the completed turn/report, preserving other account fields.
        for attempt in range(3):
            state = dict(latest.state or {"schema_version": 1})
            if state.get("schema_version") != 1:
                raise HealthStoreError("unsupported account archive")
            if chat:
                request_id, prompt, attachment_ids, names, response, worker = chat
                memory = _conversation(state)
                memory.update_patient_info(**{
                    key: value for key, value in worker.patient_info.items()
                    if key not in {"local_knowledge_context", "obsidian_context"}
                })
                if response.diagnostic_result:
                    memory.diagnosis_cache = worker.diagnosis_cache
                if not any(item.metadata.get("mobile_request_id") == request_id for item in memory.messages):
                    memory.add_user_message(
                        prompt, images=list(zip(names, ["..."] * len(names))) or None,
                        attachment_ids=attachment_ids,
                    )
                    memory.add_assistant_message(
                        response.content, intent_type=response.intent_type,
                        diagnostic=response.diagnostic_result, sources=response.sources,
                        suggestions=response.suggestions, mobile_request_id=request_id,
                    )
                state["conversation"] = memory.export_state()
            if record:
                state["diagnosis_records"] = [record] + [
                    item for item in state.get("diagnosis_records", []) if item.get("id") != record["id"]
                ][:49]
                if record["type"] == "diagnosis":
                    state["diagnosis_result"] = record["result"]
            state["attachments"] = referenced_attachments(state, {**state.get("attachments", {}), **uploaded})
            try:
                self.records.save(email=email, state=state, expected_revision=latest.revision)
                return state
            except HealthStoreConflict:
                if attempt == 2:
                    raise
                latest = self.records.load(email=email)
        raise AssertionError("unreachable")
