"""CCare unified health command center."""
from __future__ import annotations
import base64
import hashlib
import html
import json
import math
import os
import random
import re
import threading
import time
from copy import deepcopy
from contextvars import copy_context
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List
from uuid import uuid4
import streamlit as st

st.set_page_config(
    page_title="CCare Assistant",
    page_icon=str(Path(__file__).resolve().parent / "assets" / "ccare-favicon.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style id="ccare-preboot-hide">
html,
body,
.stApp,
[data-testid="stApp"],
[data-testid="stAppViewContainer"] {
    background: #f6f7f8 !important;
    color-scheme: light !important;
}
section[data-testid="stSidebar"],
[data-testid="stSidebarNav"],
header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] {
    display: none !important;
}
</style>
    """,
    unsafe_allow_html=True,
)

import plotly.graph_objects as go
import streamlit.components.v1 as components
from backend.mobile_sync_server import (
    PairingCodeError,
    ensure_background_server,
    load_or_create_pairing_code,
    local_lan_address,
    record_web_user_audit,
)
from backend.email_auth import (
    ACCOUNT_PRIVACY_POLICY_VERSION,
    account_owner_key as _auth_user_key,
    EmailAuthError,
    EmailAuthService,
    mask_email,
    normalize_email,
)
from backend.production_readiness import production_readiness_errors
from backend.supabase_auth_store import AuthStoreError
from backend.upload_validation import UploadValidationError, validate_image_uploads
from backend.health_record_store import HealthStoreConflict, HealthStoreError, SupabaseHealthRecordStore
from medical_assistant.account_memory import (
    FORM_KEYS, archive_images, clean_diagnosis_form, referenced_attachments,
    restore_images, snapshot_digest,
)
from medical_assistant.qa import ConversationMemory, DiagnosticFlow, MedicalQAAgent, SmartRouter
from medical_assistant.qa_models import IntentType, MessageRole, QAResponse
from medical_assistant.agents import WatchHealthAnalysisAgent, WatchSymptomCorrelationAgent
from medical_assistant.agents.chinese_references import chinese_references_for_report
from medical_assistant.clinical_rationale import is_explanatory_statement, report_explanation
from medical_assistant.clinical_references import clinical_references, record_symptoms
from medical_assistant.agents.watch_health import WATCH_METRICS
from medical_assistant.safety import health_context_summary, sanitize_health_context
from medical_assistant.tools import DiagnosticTraceBuilder
from medical_assistant.hospital_db import get_hospital_db
from medical_assistant.tools.city_hospitals import hospital_map_url, search_city_hospitals
from medical_assistant.obsidian_ui import (
    clear_obsidian_session, personal_enabled as obsidian_personal_enabled,
    render_obsidian_controls, sync_personal_if_enabled,
)
from medical_assistant.tools.obsidian_remote import remote_enabled as obsidian_remote_enabled
from medical_assistant.unified import get_unified_engine


ROOT = Path(__file__).resolve().parent
BODY_ASSET = ROOT / "assets" / "health-hologram-body-cutout.png"
BODY_MASK_ASSET = ROOT / "assets" / "health-hologram-body-mask.svg"
PRIVACY_POLICY_VERSION = ACCOUNT_PRIVACY_POLICY_VERSION
PRODUCTION_READINESS_ERRORS = production_readiness_errors()


@st.cache_data(show_spinner=False)
def asset_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


BODY_URI = asset_data_uri(BODY_ASSET)
BODY_MASK_URI = "data:image/svg+xml;base64," + base64.b64encode(BODY_MASK_ASSET.read_bytes()).decode("ascii")
BODY_MASK_STYLE = f"mask: url('{BODY_MASK_URI}') center / 100% 100% no-repeat; -webkit-mask: url('{BODY_MASK_URI}') center / 100% 100% no-repeat;"


@st.cache_resource(show_spinner=False)
def get_email_auth_service() -> EmailAuthService:
    """Reuse the email code signer and retry-capable database store across browser reruns."""
    return EmailAuthService()


def get_health_record_store() -> SupabaseHealthRecordStore:
    # A cached store can outlive the imported HealthStoreError class after a reload.
    return SupabaseHealthRecordStore()


NO_HEALTH_DATA = "--"

# The Android companion currently requests only exercise-related Health Kit
# scopes. Exercise data is exposed only by the active, pairing-gated receiver;
# legacy JSON snapshot files are deliberately not used as a data source.
MOBILE_METRIC_META: Dict[str, Dict[str, str]] = {
    "步数": {"record_type": "steps", "title": "今日步数", "body": "下肢", "node_class": "legs"},
    "距离与海拔": {"record_type": "distanceMeters", "title": "距离、爬高与海拔", "body": "下肢", "node_class": "legs"},
    "热量": {"record_type": "calories", "title": "活动热量", "body": "胸腹", "node_class": "stress"},
    "中高强度": {"record_type": "moderateHighIntensityMinutes", "title": "中高强度活动", "body": "下肢", "node_class": "legs"},
    "活动小时": {"record_type": "activeHours", "title": "活动小时", "body": "全身", "node_class": "brain"},
    "日常活动": {"record_type": "dailyActivityMinutes", "title": "日常活动时长", "body": "下肢", "node_class": "legs"},
    "锻炼记录": {"record_type": "workoutRecords", "title": "锻炼记录概要", "body": "全身", "node_class": "heart"},
}
HEALTH_FOCUS_ORDER = list(MOBILE_METRIC_META)


@st.cache_resource(show_spinner=False)
def mobile_sync_bridge_info() -> Dict[str, object]:
    """Start the mobile receiver with the Streamlit process instead of a second terminal."""
    if PRODUCTION_READINESS_ERRORS:
        return {
            "running": False,
            "disabled": False,
            "error": "production_readiness_failed",
        }
    enabled = os.getenv("CCARE_SYNC_ENABLED", "0").strip().lower() not in {"0", "false", "no", "off"}
    if not enabled:
        return {"running": False, "disabled": True, "error": ""}
    host = os.getenv("CCARE_SYNC_HOST", "0.0.0.0").strip() or "0.0.0.0"
    try:
        port = int(os.getenv("CCARE_SYNC_PORT", "8765"))
        if not 1 <= port <= 65535:
            raise ValueError
        pairing_secret = load_or_create_pairing_code()
        server, thread = ensure_background_server(host, port, pairing_secret)
    except (OSError, ValueError) as error:
        return {"running": False, "disabled": False, "error": str(error)}
    return {
        "running": thread.is_alive(),
        "disabled": False,
        "error": "",
        "host": host,
        "port": port,
        "server": server,
        "thread": thread,
    }


MOBILE_SYNC_BRIDGE = mobile_sync_bridge_info()


_MOBILE_SYNC_SERVER_METHODS = (
    "delete_user_data",
    "issue_pairing_code",
    "latest_paired_snapshot",
    "paired_snapshot_history",
    "receiver_status",
    "record_user_audit",
    "rotate_pairing_code",
    "has_custom_pairing_code",
    "set_custom_pairing_code",
)


def _mobile_sync_server() -> object | None:
    """Return a usable cached receiver, including one created before a hot reload.

    Streamlit keeps ``st.cache_resource`` values across script reruns. During a
    source hot reload that cached server can be an instance of the previous
    ``MobileSyncServer`` class object, so an ``isinstance`` check incorrectly
    rejects an otherwise healthy receiver. The bridge is private process state;
    validating its required interface keeps the cache safe and reload-tolerant.
    """
    server = MOBILE_SYNC_BRIDGE.get("server")
    if server is None:
        return None
    if not all(callable(getattr(server, name, None)) for name in _MOBILE_SYNC_SERVER_METHODS):
        return None
    return server


def _obsidian_remote_options() -> dict:
    if not obsidian_remote_enabled():
        return {}
    server = _mobile_sync_server()
    return {
        "broker": getattr(server, "obsidian_bridge", None),
        "owner": _current_sync_owner(),
        "server_url": os.getenv("CCARE_SYNC_PUBLIC_URL", "").rstrip("/"),
    }


def _current_sync_owner() -> str:
    if not st.session_state.get("authenticated", False):
        return ""
    owner_key = str(st.session_state.get("auth_user_key") or "").strip().lower()
    if re.fullmatch(r"[0-9a-f]{20}", owner_key):
        return owner_key

    email = str(
        st.session_state.get("auth_email")
        or st.session_state.get("auth_email_input")
        or ""
    ).strip()
    try:
        normalized_email = normalize_email(email)
    except ValueError:
        return ""
    owner_key = _auth_user_key(normalized_email)
    st.session_state.auth_email = normalized_email
    st.session_state.auth_user_key = owner_key
    return owner_key


def _restore_custom_pairing_input(owner_key: str) -> None:
    """Restore submitted input after Streamlit removes an unrendered widget."""
    if st.session_state.get("sync_custom_pairing_owner") != owner_key:
        for key in ("sync_custom_pairing_input", "sync_custom_pairing_value", "sync_pairing_notice"):
            st.session_state.pop(key, None)
        st.session_state.sync_custom_pairing_owner = owner_key
    if "sync_custom_pairing_input" not in st.session_state:
        st.session_state.sync_custom_pairing_input = st.session_state.get("sync_custom_pairing_value", "")


def _save_current_custom_pairing_code() -> None:
    server = _mobile_sync_server()
    owner_key = _current_sync_owner()
    code = str(st.session_state.get("sync_custom_pairing_input") or "")
    # Keep submitted input outside widget state, which is cleaned up on navigation.
    if owner_key and st.session_state.get("sync_custom_pairing_owner") == owner_key:
        st.session_state.sync_custom_pairing_value = code
    try:
        if server is None or not owner_key:
            st.session_state.sync_pairing_notice = ("error", "当前账号暂时无法设置绑定码，请重新登录后再试。")
            return
        if st.session_state.get("sync_custom_pairing_owner") != owner_key:
            st.session_state.sync_pairing_notice = ("error", "账号状态已变化，请重新打开页面后再设置绑定码。")
            return
        server.set_custom_pairing_code(owner_key, code)
    except PairingCodeError as error:
        st.session_state.sync_pairing_notice = ("error", str(error))
    except (OSError, ValueError):
        st.session_state.sync_pairing_notice = ("error", "自定义绑定码保存失败，请稍后重试。")
    else:
        st.session_state.sync_pairing_notice = (
            "success", "自定义绑定码已保存，旧绑定码已失效。请在手机端填写新码后重新连接。",
        )


def _record_sync_user_audit(event: str) -> bool:
    server = _mobile_sync_server()
    owner_key = _current_sync_owner()
    if not owner_key:
        return False
    try:
        if server is not None:
            server.record_user_audit(
                owner_key,
                event,
                policy_version=PRIVACY_POLICY_VERSION,
            )
        else:
            record_web_user_audit(
                owner_key,
                event,
                policy_version=PRIVACY_POLICY_VERSION,
            )
    except (OSError, ValueError):
        return False
    return True


def load_mobile_snapshot() -> Dict[str, object]:
    server = _mobile_sync_server()
    owner_key = _current_sync_owner()
    if server is None or not owner_key:
        return {}
    return server.latest_paired_snapshot(owner_key)


def _mobile_snapshot_day(updated_at: object) -> str:
    try:
        return datetime.fromtimestamp(float(updated_at) / 1000).date().isoformat()
    except (TypeError, ValueError, OSError):
        return ""


def load_mobile_snapshot_history() -> List[Dict[str, object]]:
    """Return only snapshots received by the active pairing-gated receiver."""
    server = _mobile_sync_server()
    owner_key = _current_sync_owner()
    raw_records = (
        server.paired_snapshot_history(owner_key)
        if server is not None and owner_key
        else []
    )
    records_by_day: Dict[str, Dict[str, object]] = {}
    for raw in raw_records:
        if not isinstance(raw, dict):
            continue
        updated_at = raw.get("updatedAt", 0)
        day = str(raw.get("date") or _mobile_snapshot_day(updated_at))
        metrics = raw.get("metrics")
        if not day or not isinstance(metrics, dict) or not isinstance(updated_at, (int, float)):
            continue
        record = {"date": day, "updatedAt": int(updated_at), "metrics": metrics}
        previous = records_by_day.get(day)
        if previous is None or int(updated_at) >= int(previous.get("updatedAt", 0)):
            records_by_day[day] = record
    return [records_by_day[day] for day in sorted(records_by_day)][-30:]


def _history_metric_display(name: str, record: Dict[str, object]) -> str:
    metrics = record.get("metrics", {})
    data = metrics if isinstance(metrics, dict) else {}
    raw = data.get(MOBILE_METRIC_META[name]["record_type"], 0)
    value = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else 0.0
    if name == "步数":
        return f"{int(value)} 步"
    if name == "距离与海拔":
        return f"{value / 1000:.2f} km"
    if name == "热量":
        return f"{int(value)} kcal"
    if name in {"中高强度", "日常活动"}:
        return f"{int(value)} 分钟"
    if name == "活动小时":
        return f"{int(value)} 小时"
    return f"{int(value)} 条"


def empty_health_metrics() -> Dict[str, Dict[str, object]]:
    return {
        name: {
            **meta,
            "score": NO_HEALTH_DATA,
            "value": NO_HEALTH_DATA,
            "summary": "尚未收到手机 App 同步数据。",
            "history": "请在 CCare Watch 中完成 HUAWEI Health 同步，并同步到 CCare Assistant。",
            "timeline": [NO_HEALTH_DATA] * 7,
            "record": [NO_HEALTH_DATA],
            "note": NO_HEALTH_DATA,
            "alert": "",
        }
        for name, meta in MOBILE_METRIC_META.items()
    }


def snapshot_health_metrics(snapshot: Dict[str, object]) -> Dict[str, Dict[str, object]]:
    raw_metrics = snapshot.get("metrics", {})
    metrics_data = raw_metrics if isinstance(raw_metrics, dict) else {}
    updated_at = snapshot.get("updatedAt", 0)
    try:
        updated_text = datetime.fromtimestamp(float(updated_at) / 1000).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, OSError):
        updated_text = "刚刚"

    def number(key: str) -> float:
        value = metrics_data.get(key, 0)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0

    values = {
        "步数": (f"{int(number('steps'))} 步", "手机 App 当天步数汇总"),
        "距离与海拔": (
            f"{number('distanceMeters') / 1000:.2f} km",
            f"爬高 {number('climbedMeters'):.0f} m · 海拔 {number('altitudeMeters'):.0f} m",
        ),
        "热量": (f"{int(number('calories'))} kcal", "手机 App 当天活动热量"),
        "中高强度": (f"{int(number('moderateHighIntensityMinutes'))} 分钟", "中高强度活动时长"),
        "活动小时": (f"{int(number('activeHours'))} 小时", "有活动记录的小时数"),
        "日常活动": (f"{int(number('dailyActivityMinutes'))} 分钟", "日常活动累计时长"),
        "锻炼记录": (f"{int(number('workoutRecords'))} 条", "当天锻炼记录数量"),
    }
    workouts = snapshot.get("workouts", [])
    history_records = load_mobile_snapshot_history()
    workout_lines = []
    if isinstance(workouts, list):
        for workout in workouts[:7]:
            if not isinstance(workout, dict):
                continue
            workout_lines.append(
                f"{workout.get('name') or '锻炼记录'} · {int(workout.get('durationMinutes', 0) or 0)} 分钟 · "
                f"{float(workout.get('distanceMeters', 0) or 0) / 1000:.2f} km"
            )

    output: Dict[str, Dict[str, object]] = {}
    for name, meta in MOBILE_METRIC_META.items():
        value, detail = values[name]
        history_values = [_history_metric_display(name, record) for record in history_records]
        output[name] = {
            **meta,
            "score": value,
            "value": value,
            "summary": f"来自 CCare Watch 的最新局域网同步，时间：{updated_text}。",
            "history": f"已记录 {len(history_records)} 个同步日。",
            "timeline": history_values or [value],
            "record": workout_lines if name == "锻炼记录" and workout_lines else [detail, f"同步时间：{updated_text}"],
            "note": detail,
            "alert": "",
        }
    return output


def is_watch_connected() -> bool:
    return bool(load_mobile_snapshot())


def is_realtime_device_connected() -> bool:
    server = _mobile_sync_server()
    owner_key = _current_sync_owner()
    if server is None or not owner_key:
        return False
    status = server.receiver_status(owner_key)
    return int(status.get("realtimeConnections", 0) or 0) > 0


def current_health_metrics() -> Dict[str, Dict[str, object]]:
    snapshot = load_mobile_snapshot()
    return snapshot_health_metrics(snapshot) if snapshot else empty_health_metrics()


EXERCISE_ANALYSIS_METRIC_KEYS = (
    "steps",
    "distanceMeters",
    "climbedMeters",
    "altitudeMeters",
    "calories",
    "moderateHighIntensityMinutes",
    "activeHours",
    "dailyActivityMinutes",
    "workoutRecords",
)


def build_exercise_analysis_payload(snapshot: Dict[str, object]) -> Dict[str, object]:
    """Normalize only the authorized exercise fields before sending them to the Agent."""
    metrics = sanitize_health_context(snapshot)["metrics"]

    def number(value: object) -> float:
        if isinstance(value, bool):
            return 0.0
        try:
            result = float(value)
            return result if math.isfinite(result) else 0.0
        except (TypeError, ValueError, OverflowError):
            return 0.0

    def normalized_metrics(source: Dict[str, object]) -> Dict[str, object]:
        output: Dict[str, object] = {}
        clean = sanitize_health_context({"metrics": source})["metrics"]
        for key in EXERCISE_ANALYSIS_METRIC_KEYS:
            if key in clean:
                output[key] = clean[key]
        return output

    synced_at = ""
    try:
        synced_at = datetime.fromtimestamp(float(snapshot.get("updatedAt", 0)) / 1000).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, OSError):
        pass

    history: List[Dict[str, object]] = []
    for record in load_mobile_snapshot_history()[-30:]:
        record_metrics = record.get("metrics", {})
        if not isinstance(record_metrics, dict):
            continue
        history.append({"date": str(record.get("date") or ""), **normalized_metrics(record_metrics)})

    workouts: List[Dict[str, object]] = []
    raw_workouts = snapshot.get("workouts", [])
    if isinstance(raw_workouts, list):
        for raw_workout in raw_workouts[:10]:
            if not isinstance(raw_workout, dict):
                continue
            workouts.append(
                {
                    "name": str(raw_workout.get("name") or "锻炼记录")[:60],
                    "durationMinutes": round(number(raw_workout.get("durationMinutes", 0)), 1),
                    "distanceMeters": round(number(raw_workout.get("distanceMeters", 0)), 1),
                    "calories": round(number(raw_workout.get("calories", 0)), 1),
                }
            )

    return {
        "date": _mobile_snapshot_day(snapshot.get("updatedAt")),
        "syncedAt": synced_at,
        "today": normalized_metrics(metrics),
        "history": history,
        "workouts": workouts,
    }


def exercise_analysis_fingerprint(payload: Dict[str, object]) -> str:
    """Fingerprint the values, not the transport timestamp, to avoid duplicate Agent calls."""
    stable_payload = {
        "date": payload.get("date", ""),
        "periodDays": payload.get("periodDays", 30),
        "referenceDate": date.today().isoformat(),
        "today": payload.get("today", {}),
        "history": payload.get("history", []),
        "workouts": payload.get("workouts", []),
    }
    encoded = json.dumps(stable_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def init_state() -> None:
    defaults = {
        "active_module": "仪表盘",
        "diagnosis_result": None,
        "diagnosis_records": [],
        "health_focus": HEALTH_FOCUS_ORDER[0],
        "health_view": "overview",
        "diagnosis_job": None,
        "chat_job": None,
        "exercise_analysis_job": None,
        "exercise_analysis_result": "",
        "exercise_analysis_fingerprint": "",
        "exercise_ai_consent": False,
        "medical_ai_consent": False,
        "sync_delete_confirm": False,
        "authenticated": False,
        "auth_email": "",
        "auth_user_key": "",
        "auth_terms_accepted": False,
        "auth_email_input": "",
        "auth_code_input": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()

if st.session_state.health_focus not in HEALTH_FOCUS_ORDER:
    st.session_state.health_focus = HEALTH_FOCUS_ORDER[0]

metric_param = st.query_params.get("metric")
if metric_param in HEALTH_FOCUS_ORDER:
    st.session_state.health_focus = metric_param
    if st.query_params.get("history") == "1":
        st.session_state.health_view = "history"
    st.query_params.clear()
    st.rerun()

def _clear_session_records() -> bool:
    """Delete the account's reports as well as their visible cached copies."""
    st.session_state.diagnosis_records = []
    st.session_state.diagnosis_result = None
    kb = ensure_local_knowledge()
    kb["inquiry_records"] = []
    if ConversationMemory.STATE_KEY in st.session_state:
        ConversationMemory(st.session_state, max_turns=40).diagnosis_cache = None
    return _save_account_memory()


def _append_local_record(record: dict) -> None:
    """Cache an account report; the caller saves the complete account archive."""
    if not isinstance(record, dict) or not record.get("id"):
        record["id"] = f"rec_{datetime.now().strftime('%Y%m%d%H%M%S')}_{random.randint(100, 999)}"
    if "time" not in record:
        record["time"] = datetime.now().strftime("%Y-%m-%d %H:%M")

    records = list(st.session_state.get("diagnosis_records", []))
    # 去重
    records = [r for r in records if r.get("id") != record["id"]]
    records.insert(0, record)
    st.session_state.diagnosis_records = records[:50]

    # 同步到本地知识上下文，供对话和记录摘要复用
    kb = ensure_local_knowledge()
    kb_records = [r for r in kb.get("inquiry_records", []) if r.get("id") != record["id"]]
    kb_records.insert(0, dict(record))
    kb["inquiry_records"] = kb_records[:30]
    if obsidian_personal_enabled(_current_account_email()):
        sync_personal_if_enabled(
            _current_account_email(), dict(kb.get("patient_profile", {})),
            kb["inquiry_records"], build_watch_health_context(),
        )

def _h(value: object) -> str:
    return html.escape(str(value or ""), quote=True)


def _current_account_email() -> str:
    if not st.session_state.get("authenticated"):
        return ""
    try:
        return normalize_email(st.session_state.get("auth_email"))
    except ValueError:
        return ""


def _account_memory_snapshot() -> dict:
    kb = ensure_local_knowledge()
    conversation = None
    if ConversationMemory.STATE_KEY in st.session_state:
        conversation = ConversationMemory(st.session_state, max_turns=40).export_state()
        # Rebuild live device/record context on use, rather than restoring stale metrics.
        conversation["patient_info"].pop("local_knowledge_context", None)
        conversation["patient_info"].pop("obsidian_context", None)
    snapshot = {
        "schema_version": 1,
        "patient_profile": deepcopy(kb.get("patient_profile", {})),
        "diagnosis_records": deepcopy(st.session_state.get("diagnosis_records", [])[:50]),
        "diagnosis_result": deepcopy(st.session_state.get("diagnosis_result")),
        "conversation": conversation,
        "diagnosis_form": clean_diagnosis_form(st.session_state.get("account_diagnosis_form", {})),
    }
    snapshot["attachments"] = referenced_attachments(snapshot, st.session_state.get("account_attachments", {}))
    return snapshot


def _restore_account_memory() -> bool:
    """Load once after authentication. A failed read must never become an empty write."""
    email = _current_account_email()
    if not email:
        return False
    previous_owner = st.session_state.get("account_memory_owner")
    if previous_owner and previous_owner != email:
        _clear_user_session_data()
    if st.session_state.get("account_memory_owner") == email:
        if st.session_state.get("account_memory_loaded"):
            return True
        if st.session_state.get("account_memory_load_attempted"):
            return False
    st.session_state.account_memory_owner = email
    st.session_state.account_memory_load_attempted = True
    try:
        saved = get_health_record_store().load(email=email)
        snapshot = saved.state
        if snapshot:
            if snapshot.get("schema_version") != 1:
                raise ValueError("unsupported archive version")
            for key in ("patient_profile", "diagnosis_form", "attachments"):
                if not isinstance(snapshot.get(key, {}), dict):
                    raise ValueError("invalid account archive")
            records = snapshot.get("diagnosis_records", [])
            if not isinstance(records, list) or any(not isinstance(item, dict) for item in records):
                raise ValueError("invalid reports")
            conversation = snapshot.get("conversation")
            restored_memory = None
            if conversation is not None:
                holder = SimpleNamespace()
                restored_memory = ConversationMemory(holder, max_turns=40)
                restored_memory.restore_state(conversation)
            # Validate the whole archive before replacing any current session data.
            kb = ensure_local_knowledge()
            kb["patient_profile"] = deepcopy(snapshot.get("patient_profile", {}))
            kb["inquiry_records"] = deepcopy(records[:30])
            st.session_state.diagnosis_records = deepcopy(records[:50])
            latest = snapshot.get("diagnosis_result")
            st.session_state.diagnosis_result = deepcopy(latest) if isinstance(latest, dict) else None
            st.session_state.account_diagnosis_form = clean_diagnosis_form(snapshot.get("diagnosis_form", {}))
            st.session_state.account_attachments = deepcopy(snapshot.get("attachments", {}))
            if restored_memory is not None:
                ConversationMemory(st.session_state, max_turns=40).restore_state(restored_memory.export_state())
            else:
                st.session_state.pop(ConversationMemory.STATE_KEY, None)
            st.session_state.pop("main_chat_memory", None)
        st.session_state.account_memory_revision = saved.revision
        st.session_state.account_memory_loaded = True
        st.session_state.account_memory_conflict = False
        st.session_state.account_memory_error = ""
        # An existing browser may contain data from before persistence was enabled.
        # Do not mark those local-only values as already stored in an empty account.
        st.session_state.account_memory_digest = snapshot_digest(_account_memory_snapshot()) if snapshot else ""
        return True
    except (HealthStoreError, ValueError, TypeError) as exc:
        st.session_state.account_memory_loaded = False
        st.session_state.account_memory_error = str(exc) if isinstance(exc, HealthStoreError) else "账号资料格式异常，暂时无法恢复，请联系管理员。"
        return False


def _save_account_snapshot(*, email: str, snapshot: dict) -> int:
    """Keep the current page's contents when another session saves first."""
    store = get_health_record_store()
    expected_revision = st.session_state.get("account_memory_revision", 0)
    for attempt in range(3):
        try:
            return store.save(email=email, state=snapshot, expected_revision=expected_revision)
        except HealthStoreConflict as exc:
            if attempt == 2:
                raise
            # Retry the same local snapshot against the latest revision without
            # restoring remote contents over the user's current inputs.
            expected_revision = exc.revision


def _save_account_memory() -> bool:
    email = _current_account_email()
    if (not email or st.session_state.get("account_memory_owner") != email
            or not st.session_state.get("account_memory_loaded")):
        return False
    try:
        snapshot = _account_memory_snapshot()
        digest = snapshot_digest(snapshot)
        if (digest == st.session_state.get("account_memory_digest")
                and not st.session_state.get("account_memory_conflict")):
            st.session_state.account_memory_error = ""
            st.session_state.pop("account_logout_pending", None)
            return True
        revision = _save_account_snapshot(email=email, snapshot=snapshot)
        st.session_state.account_memory_revision = revision
        st.session_state.account_memory_digest = digest
        st.session_state.account_memory_conflict = False
        st.session_state.account_memory_error = ""
        st.session_state.pop("account_logout_pending", None)
        return True
    except HealthStoreConflict:
        st.session_state.account_memory_conflict = True
        st.session_state.account_memory_error = "账号资料更新较频繁，当前填写已保留，请稍后重试保存。"
    except (HealthStoreError, ValueError, TypeError) as exc:
        st.session_state.account_memory_error = "资料尚未确认保存，请保留当前页面。"
        if isinstance(exc, HealthStoreError):
            st.session_state.account_memory_error += f" {exc}"
    return False


def _capture_diagnosis_form() -> None:
    form = dict(st.session_state.get("account_diagnosis_form", {}))
    for key in FORM_KEYS:
        if key in st.session_state:
            form[key] = st.session_state[key]
    st.session_state.account_diagnosis_form = clean_diagnosis_form(form)


def _restore_diagnosis_form() -> None:
    form = clean_diagnosis_form(st.session_state.get("account_diagnosis_form", {}))
    for key in FORM_KEYS:
        if key not in st.session_state and key in form:
            st.session_state[key] = form[key]
    # Initialize these widget defaults in the same place as restored values.
    st.session_state.setdefault("diag_age", 30)
    st.session_state.setdefault("diag_weight", 65.0)
    st.session_state.setdefault("diag_height", 170.0)
    st.session_state.setdefault("diag_show_analysis_progress", True)


def _archive_account_images(contents: list, names: list) -> list:
    archive = st.session_state.setdefault("account_attachments", {})
    return archive_images(archive, contents, names)


def _render_saved_attachments(references: list, *, key_prefix: str) -> None:
    if not references:
        return
    try:
        contents, names = restore_images(st.session_state.get("account_attachments", {}), references)
    except ValueError as exc:
        st.warning(str(exc))
        return
    for index, (data, name) in enumerate(zip(contents, names)):
        st.download_button(f"下载附件：{name}", data=data, file_name=name,
                           key=f"{key_prefix}_{index}")


def _render_account_memory_status() -> None:
    error = st.session_state.get("account_memory_error")
    if not error:
        return
    st.warning(error)
    if st.button("重试恢复或保存资料", key="retry_account_memory"):
        if st.session_state.get("account_memory_loaded"):
            _save_account_memory()
        else:
            st.session_state.account_memory_load_attempted = False
            _restore_account_memory()
        st.rerun()
    if st.session_state.get("account_logout_pending"):
        st.button("放弃未保存的修改并退出登录", key="discard_changes_logout",
                  on_click=_logout_current_user, kwargs={"force": True})


def _delete_account_health_data() -> bool:
    """Remove stored health contents before clearing their in-memory copies."""
    email = _current_account_email()
    if (not email or st.session_state.get("account_memory_owner") != email
            or not st.session_state.get("account_memory_loaded")):
        return False
    empty = {"schema_version": 1, "patient_profile": {}, "diagnosis_records": [],
             "diagnosis_result": None, "conversation": None, "diagnosis_form": {}, "attachments": {}}
    try:
        _save_account_snapshot(email=email, snapshot=empty)
    except HealthStoreConflict:
        st.session_state.account_memory_conflict = True
        st.session_state.account_memory_error = "账号资料更新较频繁，尚未删除，请稍后重试。"
        return False
    except HealthStoreError as exc:
        st.session_state.account_memory_error = str(exc)
        return False
    _clear_user_session_data()
    return _restore_account_memory()


def _continue_diagnosis_record(record: dict) -> None:
    original = record.get("input", {})
    form = clean_diagnosis_form(original.get("diagnosis_form", {}) if isinstance(original, dict) else {})
    form["attachment_ids"] = list(record.get("attachment_ids", []))
    for key in list(st.session_state):
        if key.startswith("diag_"):
            st.session_state.pop(key, None)
    st.session_state.account_diagnosis_form = form
    st.session_state.active_module = "病情诊断"
    _save_account_memory()


def _clear_watch_session_data() -> None:
    """Revoke watch caches without discarding account drafts or pending saves."""
    kb = ensure_local_knowledge()
    kb["watch_snapshot"] = {}
    kb["watch_synced_at"] = ""
    for key in (
        "exercise_analysis_job", "exercise_analysis_result", "exercise_analysis_fingerprint",
        "exercise_ai_consent_checked", "sync_delete_confirm", "sync_custom_pairing_input",
        "sync_custom_pairing_value", "sync_custom_pairing_owner", "sync_pairing_notice",
    ):
        st.session_state.pop(key, None)
    st.session_state.exercise_ai_consent = False
    if ConversationMemory.STATE_KEY in st.session_state:
        memory = ConversationMemory(st.session_state, max_turns=40)
        memory.patient_info.pop("local_knowledge_context", None)


HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
HTML_ONLY_PATTERN = re.compile(r"^\s*(?:</?[^>]+>\s*)+$")


def _plain_text(value: object) -> str:
    raw = str(value or "")
    if HTML_ONLY_PATTERN.match(raw):
        return ""
    text = html.unescape(raw)
    text = re.sub(r"<br\s*/?>", "；", text, flags=re.IGNORECASE)
    text = HTML_TAG_PATTERN.sub("", text)
    text = re.sub(r"\s+", " ", text).strip(" \t\r\n;；")
    return text


def _public_patient_summary(value: object) -> str:
    """Hide legacy internal wearable context appended to saved summaries."""
    text = _plain_text(value)
    markers = ("运动背景（非诊断证据）：", "运动背景（非诊断证据）:")
    positions = [text.find(marker) for marker in markers if marker in text]
    if positions:
        text = text[:min(positions)].rstrip(" ；;，,")
    return text


def _progress_text(value: object) -> str:
    text = _plain_text(value)
    return text[:260]


def _fmt_number(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return f"{number:g}"


def _merge_select_and_free(choice: str, free_text: str, empty_values: tuple[str, ...] = ("", "请选择")) -> str:
    selected = str(choice or "").strip()
    custom = str(free_text or "").strip()
    if selected in empty_values or selected == "其他…":
        return custom
    if custom:
        return f"{selected}；{custom}"
    return selected


KNOWN_CITY_NAMES = {
    "石家庄", "北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "天津", "重庆",
    "南京", "苏州", "西安", "郑州", "长沙", "济南", "青岛", "沈阳", "大连", "哈尔滨",
    "长春", "太原", "合肥", "福州", "厦门", "南昌", "南宁", "昆明", "贵阳", "兰州",
    "乌鲁木齐", "呼和浩特", "银川", "西宁", "拉萨", "海口", "三亚",
}
INVALID_FIELD_WORDS = {"我们", "你们", "他们", "这里", "那里", "这个", "那个", "无", "没有", "不知道", "随便"}
OCCUPATION_WORDS = {
    "医生", "护士", "教师", "老师", "学生", "司机", "工人", "程序员", "工程师", "会计",
    "销售", "客服", "厨师", "外卖", "快递", "文员", "设计师", "自由职业", "退休", "农民",
    "个体", "公务员", "办公室", "管理", "运营", "研究员", "店员", "服务员", "互联网", "IT",
}
FOOD_WORDS = {
    "烧烤", "烤肉", "火锅", "米饭", "面条", "水果", "奶茶", "咖啡", "啤酒", "白酒", "零食",
    "海鲜", "牛奶", "鸡蛋", "坚果", "辣", "油腻", "外卖", "夜宵",
}
MEDICAL_HISTORY_WORDS = {
    "病", "炎", "症", "癌", "瘤", "结节", "囊肿", "骨折", "手术", "外伤", "住院", "高血压",
    "糖尿病", "冠心病", "哮喘", "胃病", "肝炎", "肾病", "卒中", "甲亢", "甲减",
    "胆结石", "脂肪肝", "痛风", "贫血", "癫痫", "抑郁", "焦虑", "偏头痛",
}
MEDICATION_WORDS = {
    "药", "片", "胶囊", "颗粒", "口服液", "注射", "胰岛素", "抗生素", "头孢", "青霉素",
    "阿莫西林", "布洛芬", "对乙酰氨基酚", "硝苯地平", "二甲双胍", "阿司匹林", "中药",
    "降压", "降糖", "止痛", "退烧", "抗凝", "激素", "保健品",
}
SYMPTOM_WORDS = {
    "痛", "疼", "晕", "咳", "喘", "吐", "恶心", "腹泻", "发热", "发烧", "胸闷",
    "心悸", "乏力", "麻木", "皮疹", "瘙痒", "失眠", "胃口", "食欲",
}
ALLERGEN_WORDS = {
    "青霉素", "头孢", "磺胺", "阿司匹林", "海鲜", "花粉", "尘螨", "芒果", "酒精",
    "造影剂", "乳胶", "猫毛", "狗毛", "牛奶", "鸡蛋", "坚果", "药物",
}
FAMILY_RELATION_WORDS = {"父", "母", "爸", "妈", "兄", "弟", "姐", "妹", "爷", "奶", "外公", "外婆", "子女", "家族"}
EXPOSURE_WORDS = {
    "接触", "旅行", "出差", "聚集", "感冒", "发热病人", "宠物", "粉尘", "化学", "装修",
    "疫苗", "蚊虫", "叮咬", "烟雾", "冷空气", "潮湿", "熬夜", "饮酒", "吃了", "进食",
}


def _looks_like_city(value: str) -> bool:
    text = str(value or "").strip()
    if not text or text in INVALID_FIELD_WORDS:
        return False
    if any(ch.isdigit() for ch in text):
        return False
    if text in KNOWN_CITY_NAMES:
        return True
    if len(text) < 2 or len(text) > 12:
        return False
    return text.endswith(("市", "县", "区", "州", "盟", "旗")) or text[:-1] in KNOWN_CITY_NAMES


def _field_mismatch_reason(field: str, value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if text in INVALID_FIELD_WORDS:
        return "内容过于模糊，请填写具体信息。"
    has_food = any(word in text for word in FOOD_WORDS)
    has_history = any(word in text for word in MEDICAL_HISTORY_WORDS)
    has_medication = any(word in text for word in MEDICATION_WORDS)
    has_symptom = any(word in text for word in SYMPTOM_WORDS)
    has_occupation = any(word in text for word in OCCUPATION_WORDS)
    has_allergen = any(word in text for word in ALLERGEN_WORDS)
    has_family = any(word in text for word in FAMILY_RELATION_WORDS)
    has_exposure = any(word in text for word in EXPOSURE_WORDS)

    if field == "occupation":
        if _looks_like_city(text):
            return "这里应填写职业/身份，不应填写城市。"
        if (has_food and not has_occupation) or has_history or has_medication or has_symptom:
            return "这里应填写职业/身份，不应填写饮食、病史、药品或症状。"
        if not has_occupation:
            return "职业/工种应填写工作或身份类型，例如：办公室文员、司机、学生。"
        return ""

    if field == "history":
        if has_food or has_occupation or has_medication or _looks_like_city(text):
            return "这里应填写既往疾病、手术、外伤或住院史，不应填写饮食、职业、城市或药品。"
        if has_symptom and not has_history:
            return "这里是既往病史，不是当前症状；当前不适请写在主要症状里。"
        if not has_history:
            return "补充既往病史应填写疾病、手术、外伤、住院或慢性病信息。"
        return ""

    if field == "medication":
        if has_food or has_occupation or has_history or _looks_like_city(text):
            return "这里应填写正在或近期使用的药品，不应填写饮食、职业、城市或疾病名称。"
        if has_symptom and not has_medication:
            return "这里是用药记录，不是症状描述；症状请写在主要症状里。"
        if not has_medication:
            return "补充用药记录应填写药品或治疗用药名称，例如：布洛芬、二甲双胍、阿莫西林。"
        return ""

    if field == "allergy":
        if has_occupation or _looks_like_city(text) or (has_symptom and not has_allergen):
            return "这里应填写过敏原或过敏药物，不应填写职业、城市或症状。"
        if not (has_allergen or has_food or has_medication):
            return "补充过敏原应填写药物、食物或环境过敏原，例如：青霉素、海鲜、花粉。"
        return ""

    if field == "family":
        if has_food or has_medication or has_occupation or _looks_like_city(text):
            return "这里应填写家属疾病史，不应填写饮食、药品、职业或城市。"
        if not (has_family and has_history):
            return "补充家族史应包含亲属关系和疾病，例如：父亲高血压、母亲糖尿病。"
        return ""

    if field == "exposure":
        if has_medication or has_occupation or _looks_like_city(text):
            return "这里应填写接触/暴露情况，不应填写药品、职业或城市。"
        if not (has_exposure or has_food):
            return "补充接触/暴露应填写旅行、接触病人、宠物、粉尘、装修、饮酒或进食等线索。"
        return ""

    return ""


def ensure_local_knowledge() -> Dict[str, object]:
    if "local_knowledge" not in st.session_state:
        st.session_state.local_knowledge = {
            "patient_profile": {},
            "inquiry_records": [],
            "watch_snapshot": {},
            "updated_at": None,
        }
    return st.session_state.local_knowledge


def update_patient_knowledge(**kwargs: object) -> None:
    kb = ensure_local_knowledge()
    profile = dict(kb.get("patient_profile", {}))
    for key, value in kwargs.items():
        if value in (None, "", [], {}):
            continue
        profile[key] = value
    kb["patient_profile"] = profile
    kb["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")


def update_watch_knowledge() -> None:
    kb = ensure_local_knowledge()
    if not is_watch_connected():
        kb["watch_snapshot"] = {}
        kb["watch_synced_at"] = ""
        kb["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        return

    snapshot = load_mobile_snapshot()
    synced_at = ""
    try:
        if snapshot.get("updatedAt"):
            synced_at = datetime.fromtimestamp(float(snapshot["updatedAt"]) / 1000).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, OSError):
        synced_at = ""
    kb["watch_snapshot"] = {
        name: {
            "value": meta.get("value"),
            "summary": meta.get("summary"),
            "history": meta.get("history"),
            "alert": meta.get("alert", ""),
        }
        for name, meta in current_health_metrics().items()
    }
    kb["watch_synced_at"] = synced_at
    kb["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")


def build_watch_knowledge_context() -> str:
    return health_context_summary(build_watch_health_context())


def build_watch_health_context() -> Dict[str, object]:
    """Return a validated, structured wearable context for diagnostic calls."""

    snapshot = load_mobile_snapshot()
    if not snapshot:
        return sanitize_health_context({})
    context = dict(snapshot)
    context["history"] = load_mobile_snapshot_history()
    return sanitize_health_context(context)


def build_local_knowledge_context() -> str:
    kb = ensure_local_knowledge()
    profile = dict(kb.get("patient_profile", {}))
    records = list(kb.get("inquiry_records", []))
    lines: List[str] = []

    if profile:
        readable = []
        label_map = {
            "age": "年龄",
            "gender": "性别",
            "weight": "体重",
            "height": "身高",
            "location": "所在城市",
            "occupation": "职业",
            "medical_history": "病史/用药/过敏",
        }
        for key, label in label_map.items():
            value = profile.get(key)
            if value:
                if isinstance(value, list):
                    value = "；".join(str(v) for v in value if v)
                readable.append(f"{label}: {value}")
        if readable:
            lines.append("个人信息：" + "；".join(readable))

    watch_context = build_watch_knowledge_context()
    if watch_context:
        lines.append(watch_context)

    if records:
        lines.append("最近询问记录：")
        for record in records[:4]:
            result = record.get("result", {}) if isinstance(record.get("result"), dict) else {}
            diseases = result.get("potential_diagnoses", [])
            names = "、".join(str(item.get("name", "")) for item in diseases[:3] if item.get("name"))
            lines.append(
                f"- {record.get('time')} {record.get('city', '')}："
                f"{record.get('symptoms', '')}"
                + (f"；可能方向：{names}" if names else "")
            )

    return "\n".join(lines)


def sync_memory_with_local_knowledge(memory: ConversationMemory) -> None:
    kb = ensure_local_knowledge()
    profile = dict(kb.get("patient_profile", {}))
    if profile:
        memory.update_patient_info(**profile)
    context = build_local_knowledge_context()
    if context:
        memory.update_patient_info(local_knowledge_context=context)


def current_location(default: str = "石家庄") -> str:
    kb = ensure_local_knowledge()
    profile = dict(kb.get("patient_profile", {}))
    location = str(profile.get("location") or "").strip()
    if location:
        return location
    choice = str(st.session_state.get("diag_city_choice", "") or "").strip()
    if choice and choice != "其他/手动输入":
        return choice
    custom = str(st.session_state.get("diag_city_custom", "") or "").strip()
    return custom or default


def _new_background_job(kind: str, payload: Dict[str, object]) -> Dict[str, object]:
    return {
        "id": f"{kind}-{uuid4().hex}",
        "kind": kind,
        "owner_email": _current_account_email(),
        "payload": payload,
        "status": "running",
        "progress": [],
        "partial": "",
        "stream_sections": {},
        "stream_lock": threading.Lock(),
        "result": None,
        "error": "",
        "started_at": time.time(),
        "finished_at": None,
        "persisted": False,
    }


def _job_append(job: Dict[str, object], icon: str, step: str, msg: str) -> None:
    events = job.setdefault("progress", [])
    if not isinstance(events, list):
        events = []
        job["progress"] = events
    clean_step = _progress_text(step) or "任务步骤"
    clean_msg = _progress_text(msg)
    if str(msg or "").strip() and not clean_msg:
        return
    if not clean_msg:
        clean_msg = "正在处理"
    previous_stage = int(events[-1].get("stage", 0)) if events and isinstance(events[-1], dict) else 0
    item = {
        "icon": _progress_text(icon)[:2],
        "step": clean_step,
        "msg": clean_msg,
        "time": datetime.now().strftime("%H:%M:%S"),
        "stage": str(DiagnosticTraceBuilder.stage_for(clean_step, clean_msg, previous_stage)),
    }
    if events and events[-1].get("step") == item["step"] and events[-1].get("msg") == item["msg"]:
        return
    events.append(item)


def _job_stream_append(
    job: Dict[str, object],
    section_id: str,
    title: str,
    token: str,
) -> None:
    """Keep the latest checked text independently of the UI's display speed."""
    text = str(token or "")
    key = str(section_id or "diagnosis")
    with job["stream_lock"]:
        sections = job["stream_sections"]
        if not title and not text:
            sections.pop(key, None)
            return
        if key not in sections:
            order_match = re.search(r"(\d+)$", key)
            sections[key] = {
                "title": _plain_text(title) or "候选方向",
                "text": "",
                "visible": 0,
                "order": int(order_match.group(1)) if order_match else 999,
            }
        sections[key]["text"] += text


def _diagnosis_stream_preview(job: Dict[str, object]) -> str:
    """Smooth bursts of approved text without blocking the diagnosis worker."""
    with job["stream_lock"]:
        sections = sorted(job["stream_sections"].values(), key=lambda item: item["order"])
        blocks = []
        for item in sections:
            size = len(item["text"])
            # Small chunks appear on the next frame. A burst catches up in
            # at most 20 frames, even for a provider without SSE support.
            item["visible"] = min(size, item["visible"] + max(2, math.ceil(size / 20)))
            text = item["text"][:item["visible"]].strip()
            blocks.append(f"**{item['title']}**\n\n{text}".rstrip())
    return "\n\n".join(["### 候选方向实时生成", *blocks]) if blocks else ""


def _job_elapsed(job: Dict[str, object]) -> float:
    try:
        return max(0.0, time.time() - float(job.get("started_at") or time.time()))
    except (TypeError, ValueError):
        return 0.0


def _finish_job(job: Dict[str, object], result: object = None, error: str = "") -> None:
    job["finished_at"] = time.time()
    if error:
        job["error"] = error
        job["status"] = "error"
    else:
        job["result"] = result
        job["status"] = "done"


def _is_job_running(job: object) -> bool:
    return isinstance(job, dict) and job.get("status") == "running"


def _execute_diagnosis_job(
    job: Dict[str, object],
    payload: Dict[str, object],
) -> None:
    """Run the diagnostic workflow and record progress for the result panel."""

    def emit_progress(icon: str, step: str, msg: str) -> None:
        _job_append(job, icon, step, msg)

    def emit_token(section_id: str, title: str, token: str) -> None:
        _job_stream_append(job, section_id, title, token)

    try:
        emit_progress(
            "📥",
            "输入读取",
            (
                f"症状文本 {len(str(payload.get('combined') or ''))} 字，"
                f"检查图片 {len(payload.get('checkup_images') or [])} 张"
            ),
        )
        medical_history = list(payload.get("medical_history") or [])
        health_context = payload.get("health_context") if isinstance(payload.get("health_context"), dict) else {}
        if health_context.get("metrics"):
            quality = health_context.get("quality", {}) if isinstance(health_context.get("quality"), dict) else {}
            emit_progress(
                "⌚",
                "运动背景",
                f"已接入 {len(health_context.get('metrics', {}))} 项活动指标；质量状态 {quality.get('status', 'unknown')}，仅作为趋势背景",
            )
        result = get_unified_engine().run_text(
            str(payload["combined"]),
            str(payload["location"]),
            age=int(payload["age"]),
            gender=str(payload["gender"]),
            medical_history=medical_history,
            checkup_images=list(payload.get("checkup_images") or []) or None,
            weight_kg=payload.get("weight_kg"),
            height_cm=payload.get("height_cm"),
            health_context=health_context,
            progress_callback=emit_progress,
            stream_callback=emit_token,
        )
        if isinstance(result, dict) and result.get("source") != "non_medical_query_guard" and result.get("triage_level") not in {"emergency", "insufficient"}:
            emit_progress("⌚", "关联分析 Agent", "核对本次症状与已授权的手表运动记录")
            try:
                result["watch_symptom_analysis"] = WatchSymptomCorrelationAgent().analyze(
                    str(payload.get("symptom_text") or ""), health_context, result
                )
                engineering_meta = result.get("engineering_meta")
                if isinstance(engineering_meta, dict):
                    workflow = engineering_meta.get("workflow")
                    if isinstance(workflow, list):
                        workflow.append("手表数据与症状关联 Agent")
            except Exception:
                # An optional activity summary must never prevent the clinical
                # safety and diagnosis result from being shown.
                result["watch_symptom_analysis"] = {
                    "agent": "手表数据与症状关联 Agent",
                    "interpretation": "本次手表数据关联分析暂未完成，请以主报告为准。",
                    "observations": [],
                    "limitations": [],
                }
        emit_progress("✅", "结果生成", "综合诊断报告已生成并等待写入页面")
        _finish_job(job, result=result)
    except Exception as exc:
        _finish_job(job, error=str(exc) or type(exc).__name__)


def _stream_diagnosis_job(
    job: Dict[str, object],
    output,
    *,
    show_progress: bool,
) -> None:
    """Update the preview without resending the elapsed timer or the full log."""
    with output.container(key="diag_live"):
        st.markdown("### AI 诊断实时分析")
        summary = st.empty()
        summary.markdown("**诊断分析中**")
        preview_panel = st.empty()
        if show_progress:
            with st.expander("查看分析过程"):
                log = st.container()
        if job.get("thread") is None:
            # Position the panel once on submission. Subsequent updates leave
            # the user free to scroll back through the form or the transcript.
            components.html(
                """
                <script>
                const panel = window.parent.document.querySelector(".st-key-diag_live");
                if (panel && panel.getBoundingClientRect().top > window.parent.innerHeight / 2) {
                    panel.scrollIntoView({block: "start", behavior: "instant"});
                }
                </script>
                """,
                height=0,
            )

    thread = job.get("thread")
    if thread is None:
        thread = threading.Thread(
            target=copy_context().run,
            args=(_execute_diagnosis_job, job, job["payload"]),
            daemon=True,
        )
        thread.start()
        job["thread"] = thread
        _save_account_memory()

    progress_count = 0
    last_preview = ""
    next_elapsed_refresh = 0.0
    while _is_job_running(job):
        if show_progress:
            events = job["progress"][progress_count:]
            progress_count += len(events)
            lines = []
            for event in events:
                step = _compact_stage_name(event["step"]) or "分析步骤"
                lines.append(f"> {event['icon']} **{step}**：{event['msg']}")
            if lines:
                log.markdown("\n\n".join(lines))
            now = time.monotonic()
            if events or now >= next_elapsed_refresh:
                progress = job["progress"][:progress_count]
                latest = progress[-1]["msg"] if progress else "正在准备分析"
                if len(latest) > 40:
                    latest = latest[:39] + "…"
                summary.markdown(
                    f"**{latest}**\n\n已运行 {_job_elapsed(job):.1f} 秒 · "
                    f"当前进度约 {_progress_percent(progress)}%"
                )
                next_elapsed_refresh = now + 0.5

        preview = _diagnosis_stream_preview(job)
        if preview != last_preview:
            if preview:
                preview_panel.markdown(preview)
            else:
                preview_panel.empty()
            last_preview = preview
        # Never wait for a display animation once the report is ready.
        thread.join(timeout=0.05)
    output.empty()


def _llm_symptom_hint(text: str) -> str | None:
    """调用 LLM 根据用户症状描述生成补全提示。失败返回 None，外层自动降级。"""
    try:
        from medical_assistant.llm_client import TongyiLLMClient
        client = TongyiLLMClient()
        if not client.enabled:
            return None
        resp = client.chat(
            system_prompt=(
                "你是症状线索补全助手。根据用户描述的症状，用 1-2 句话指出还需要补充的关键信息，"
                "如部位、性质（刺痛/钝痛/胀痛）、持续时间、诱因、严重程度和伴随症状。"
                "语气温和简洁，不要诊断。仅输出提示中文文本。"
            ),
            user_prompt=f"用户描述：{text[:300]}\n请生成提示：",
            temperature=0.3,
            max_tokens=120,
        )
        if resp and len(resp.strip()) >= 6:
            return resp.strip()
    except Exception:
        pass
    return None


def render_global_style(show_sidebar: bool = True) -> None:
    sidebar_css = """
    section[data-testid="stSidebar"] {
        display: block !important;
    }
    /* Streamlit renders the reopen control inside stHeader/stToolbar. Keep the
       chrome visually collapsed while allowing that single control to work. */
    header[data-testid="stHeader"] {
        display: flex !important;
        height: 0 !important;
        min-height: 0 !important;
        background: transparent !important;
        pointer-events: none !important;
    }
    [data-testid="stToolbar"] {
        display: flex !important;
        width: auto !important;
        height: 0 !important;
        min-height: 0 !important;
        background: transparent !important;
        pointer-events: none !important;
    }
    [data-testid="stExpandSidebarButton"] {
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        position: fixed !important;
        top: .8rem !important;
        left: .8rem !important;
        z-index: 1000001 !important;
        pointer-events: auto !important;
        width: 2.65rem !important;
        height: 2.65rem !important;
        padding: 0 !important;
        border: 1px solid rgba(47, 127, 143, .32) !important;
        border-radius: 14px !important;
        background: #173f50 !important;
        color: #f7fbfc !important;
        box-shadow: 0 10px 28px rgba(23, 63, 80, .24) !important;
    }
    [data-testid="stExpandSidebarButton"] button {
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 100% !important;
        height: 100% !important;
        padding: 0 !important;
        border: 0 !important;
        border-radius: inherit !important;
        background: transparent !important;
        color: inherit !important;
    }
    [data-testid="stExpandSidebarButton"]:hover,
    [data-testid="stExpandSidebarButton"] button:hover {
        transform: translateY(-1px) !important;
        background: #205f6d !important;
        border-color: rgba(47, 127, 143, .58) !important;
    }
    [data-testid="stExpandSidebarButton"] svg {
        color: #f7fbfc !important;
        fill: currentColor !important;
        stroke: currentColor !important;
        opacity: 1 !important;
    }
    [data-testid="stExpandSidebarButton"] svg * {
        color: #f7fbfc !important;
        fill: currentColor !important;
        stroke: currentColor !important;
        opacity: 1 !important;
    }
    [data-testid="stExpandSidebarButton"] span,
    [data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] {
        color: #f7fbfc !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebarCollapseButton"] {
        display: flex !important;
    }
    """ if show_sidebar else """
    section[data-testid="stSidebar"],
    [data-testid="stExpandSidebarButton"] {
        display: none !important;
    }
    """
    landing_css = "" if show_sidebar else """
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] > .main,
    [data-testid="stAppViewContainer"] > .main > div,
    section.main,
    section.main > div {
        min-height: 100vh !important;
    }
    [data-testid="stAppViewContainer"] {
        overflow: hidden !important;
        background:
            radial-gradient(ellipse at 18% 72%, rgba(56, 189, 248, .24), transparent 38%),
            radial-gradient(ellipse at 58% 32%, rgba(125, 211, 252, .16), transparent 34%),
            radial-gradient(ellipse at 82% 18%, rgba(247, 184, 139, .12), transparent 34%),
            linear-gradient(135deg, #050b13 0%, #081522 52%, #04070c 100%) !important;
    }
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"] {
        display: none !important;
    }
    .main .block-container,
    section.main .block-container,
    .block-container {
        width: 100vw !important;
        max-width: none !important;
        height: 100vh !important;
        min-height: 100vh !important;
        padding: 0 !important;
        margin: 0 !important;
        overflow: hidden !important;
    }
    [data-testid="stVerticalBlock"],
    [data-testid="stVerticalBlock"] > div,
    [data-testid="element-container"] {
        width: 100% !important;
        max-width: none !important;
    }
    [data-testid="stVerticalBlock"] {
        gap: 0 !important;
    }
    [data-testid="element-container"] {
        margin: 0 !important;
        padding: 0 !important;
        min-height: 100vh !important;
        background:
            radial-gradient(ellipse at 18% 72%, rgba(56, 189, 248, .24), transparent 38%),
            radial-gradient(ellipse at 58% 32%, rgba(125, 211, 252, .16), transparent 34%),
            radial-gradient(ellipse at 82% 18%, rgba(247, 184, 139, .12), transparent 34%),
            linear-gradient(135deg, #050b13 0%, #081522 52%, #04070c 100%) !important;
    }
    iframe,
    [data-testid="stIFrame"],
    iframe[title="streamlit.components.v1.html"] {
        display: block !important;
        width: 100vw !important;
        height: 100vh !important;
        min-height: 100vh !important;
        border: 0 !important;
    }
    """
    workspace_css = """
    .st-key-diag_live {
        min-height: min(60vh, 36rem);
        scroll-margin-top: 2rem;
    }
    :root {
        --cc-bg0: #c8bdcf;
        --cc-bg1: #b7aabf;
        --cc-bg2: #4a4052;
        --cc-panel: rgba(63, 53, 72, .94);
        --cc-panel-strong: rgba(52, 43, 61, .98);
        --cc-line: rgba(255, 255, 255, .11);
        --cc-line-strong: rgba(238, 228, 241, .28);
        --cc-text: #fbf8fc;
        --cc-muted: rgba(232, 224, 235, .68);
        --cc-cyan: #e6dce8;
        --cc-warm: #d7ad70;
        --cc-violet: #b9a9c0;
        --cc-rose: #d8a86c;
        --cc-amber: #f0d49e;
    }
    .stApp {
        background:
            radial-gradient(circle at 86% 6%, rgba(255,255,255,.24), transparent 24%),
            radial-gradient(circle at 12% 94%, rgba(91,72,104,.16), transparent 32%),
            linear-gradient(145deg, #d4cad9 0%, #c3b6cb 48%, #b3a5bd 100%) !important;
    }
    .stApp::before {
        background:
            linear-gradient(rgba(73, 59, 83, .035) 1px, transparent 1px),
            linear-gradient(90deg, rgba(73, 59, 83, .035) 1px, transparent 1px) !important;
        background-size: 64px 64px !important;
        opacity: .45 !important;
        animation: none !important;
        filter: none !important;
    }
    .stApp::after {
        background: radial-gradient(circle at 58% 2%, rgba(255,255,255,.22), transparent 34%) !important;
        opacity: 1 !important;
        animation: none !important;
        filter: none !important;
    }
    .block-container {
        width: min(100%, 1520px) !important;
        max-width: 1520px !important;
        padding: 1rem 1.15rem 3rem !important;
    }
    section[data-testid="stSidebar"] {
        min-width: 256px !important;
        width: 256px !important;
        background:
            radial-gradient(circle at 18% 0%, rgba(216,200,222,.14), transparent 30%),
            linear-gradient(180deg, #342c3c 0%, #2f2737 100%) !important;
        border-right: 0 !important;
        box-shadow: 18px 0 44px rgba(49, 38, 57, .18) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        padding: 1rem .88rem 1.1rem !important;
    }
    .sidebar-brand {
        border: 1px solid rgba(255,255,255,.09) !important;
        border-radius: 22px !important;
        padding: 1rem !important;
        background: rgba(255,255,255,.045) !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.05) !important;
    }
    .sidebar-brand::after {
        background: rgba(218,203,223,.12) !important;
    }
    .sidebar-brand-top,
    .sidebar-section-title {
        color: rgba(229,217,233,.74) !important;
    }
    .brand-symbol {
        border-color: rgba(255,255,255,.16) !important;
        color: #342b3c !important;
        background: #f5f0f4 !important;
    }
    .sidebar-brand .desc,
    .sidebar-record,
    .side-vital .label {
        color: rgba(229,220,232,.62) !important;
    }
    section[data-testid="stSidebar"] .stButton > button,
    [class*="st-key-sidebar_focus_"] button {
        min-height: 2.72rem !important;
        border: 1px solid transparent !important;
        border-radius: 14px !important;
        background: transparent !important;
        color: rgba(244,238,246,.82) !important;
        box-shadow: none !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover,
    [class*="st-key-sidebar_focus_"] button:hover {
        border-color: rgba(255,255,255,.08) !important;
        background: rgba(255,255,255,.07) !important;
        color: #fff !important;
        transform: none !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"],
    [class*="st-key-sidebar_focus_"] button[kind="primary"] {
        border-color: rgba(255,255,255,.68) !important;
        background: #f6f1f5 !important;
        color: #352c3d !important;
        box-shadow: 0 8px 24px rgba(15,10,18,.16) !important;
    }
    .side-vital {
        border-color: rgba(255,255,255,.08) !important;
        background: rgba(255,255,255,.045) !important;
    }
    .side-vital .value {
        color: #fbf8fc !important;
    }
    .page-eyebrow,
    .sidebar-brand-top {
        color: #eadfed !important;
    }
    .page-head {
        border-bottom-color: rgba(61, 49, 70, .16) !important;
    }
    .page-head h2 {
        color: #342b3c !important;
    }
    .page-head .sub {
        color: rgba(55, 44, 63, .66) !important;
    }
    .status-pill {
        border-color: rgba(60,48,70,.14) !important;
        background: rgba(255,255,255,.42) !important;
        color: #413549 !important;
    }
    .status-pill::before {
        background: #796882 !important;
        box-shadow: 0 0 0 4px rgba(121,104,130,.12) !important;
    }
    [class*="st-key-diag_card_"],
    [class*="st-key-chat_shell"],
    [class*="st-key-records_shell"],
    [class*="st-key-health_alert_card"],
    [class*="st-key-exercise_analysis_card"],
    [class*="st-key-health_history_module"],
    .result-overview,
    .glass-card,
    .history-card,
    .knowledge-card,
    .condition-card,
    .lit-card,
    .trial-card {
        border-color: rgba(255,255,255,.09) !important;
        background:
            radial-gradient(circle at 96% 0%, rgba(220,201,225,.10), transparent 32%),
            linear-gradient(145deg, #44394d, #382f41) !important;
        box-shadow: 0 20px 44px rgba(57,43,65,.16), inset 0 1px 0 rgba(255,255,255,.055) !important;
    }
    .stButton > button {
        border-color: rgba(255,255,255,.10) !important;
        background: #493e52 !important;
        color: #f9f5fa !important;
    }
    .stButton > button:hover {
        border-color: rgba(255,255,255,.26) !important;
        background: #55485f !important;
        box-shadow: 0 12px 28px rgba(53,40,61,.16) !important;
    }
    .stButton > button[kind="primary"] {
        border-color: rgba(255,255,255,.72) !important;
        background: #f4eef3 !important;
        color: #362d3e !important;
        box-shadow: 0 12px 28px rgba(53,40,61,.14) !important;
    }
    .stTextInput input,
    .stTextArea textarea,
    .stNumberInput input,
    .stSelectbox > div > div,
    .stMultiSelect > div > div {
        border-color: rgba(255,255,255,.10) !important;
        background: rgba(43,35,50,.78) !important;
        color: #fff !important;
    }
    [data-testid="stAlert"],
    [data-testid="stExpander"] {
        border-color: rgba(255,255,255,.09) !important;
        background: rgba(60,49,69,.82) !important;
    }
    [data-testid="stChatMessage"] > div:first-child {
        border-color: rgba(255,255,255,.09) !important;
        background: rgba(60,49,69,.88) !important;
    }
    .body-stage {
        border-color: rgba(255,255,255,.11) !important;
        background:
            radial-gradient(circle at 50% 46%, rgba(248,241,249,.18), transparent 34%),
            linear-gradient(160deg, #4a3d54, #332b3b) !important;
    }
    .dashboard-shell {
        position: relative;
        display: flex;
        flex-direction: column;
        container: dashboard / inline-size;
        overflow: hidden;
        min-height: 100vh;
        min-height: 100dvh;
        padding: clamp(.9rem, 1.65vw, 1.5rem);
        border: 1px solid rgba(255,255,255,.09);
        background:
            radial-gradient(circle at 76% 8%, rgba(224,208,229,.10), transparent 24%),
            linear-gradient(145deg, #3d3346 0%, #342b3d 56%, #302838 100%);
        color: #f8f4f9;
        box-shadow: 0 30px 70px rgba(55,41,64,.24), inset 0 1px 0 rgba(255,255,255,.06);
    }
    .dashboard-shell::after {
        content: "";
        position: absolute;
        width: 420px;
        height: 420px;
        right: -210px;
        top: -230px;
        border-radius: 50%;
        background: rgba(226,213,230,.07);
        pointer-events: none;
    }
    .dashboard-topbar {
        position: relative;
        z-index: 2;
        display: grid;
        grid-template-columns: 1fr auto;
        align-items: center;
        gap: 1rem;
        margin-bottom: 1.25rem;
    }
    .dashboard-brand {
        display: flex;
        align-items: center;
        gap: .72rem;
    }
    .dashboard-mark {
        display: grid;
        place-items: center;
        width: 38px;
        height: 38px;
        border-radius: 12px;
        background: #f6f1f5;
        color: #352c3d;
        font-size: 1rem;
        font-weight: 950;
        box-shadow: 0 8px 22px rgba(12,8,15,.16);
    }
    .dashboard-brand-copy strong {
        display: block;
        color: #fff;
        font-size: .83rem;
        font-weight: 900;
        letter-spacing: .1em;
    }
    .dashboard-brand-copy span {
        color: rgba(231,222,234,.56);
        font-size: .66rem;
    }
    .dashboard-profile {
        display: flex;
        align-items: center;
        gap: .58rem;
    }
    .dashboard-profile-copy {
        text-align: right;
    }
    .dashboard-profile-copy strong {
        display: block;
        font-size: .72rem;
    }
    .dashboard-profile-copy span {
        color: rgba(229,219,232,.52);
        font-size: .61rem;
    }
    .dashboard-avatar {
        display: grid;
        place-items: center;
        width: 38px;
        height: 38px;
        border: 2px solid rgba(255,255,255,.72);
        border-radius: 50%;
        background: linear-gradient(145deg, #d9cadc, #9d8ba6);
        color: #362d3e;
        font-size: .68rem;
        font-weight: 950;
    }
    .dashboard-grid {
        position: relative;
        z-index: 1;
        display: grid;
        flex: 1;
        grid-template-columns: minmax(0, 1.45fr) minmax(0, .8fr);
        gap: 1.25rem;
    }
    .dashboard-left {
        min-width: 0;
        padding: .2rem .1rem 0 .15rem;
        container: dashboard-metrics / inline-size;
    }
    .dashboard-heading {
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: .95rem;
    }
    .dashboard-kicker {
        margin-bottom: .26rem;
        color: rgba(222,209,226,.55);
        font-size: .61rem;
        font-weight: 850;
        letter-spacing: .13em;
        text-transform: uppercase;
    }
    .dashboard-heading h1 {
        margin: 0;
        color: #fff;
        font-size: clamp(1.6rem, 2.5vw, 2.35rem);
        font-weight: 900;
        letter-spacing: -.045em;
        line-height: 1.04;
    }
    .dashboard-date {
        color: rgba(229,221,232,.54);
        font-size: .68rem;
        white-space: nowrap;
    }
    .dashboard-section-title {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: .68rem;
    }
    .dashboard-section-title strong {
        color: #f9f6fa;
        font-size: .93rem;
        font-weight: 850;
    }
    .dashboard-section-title span {
        color: rgba(226,216,229,.48);
        font-size: .62rem;
    }
    .dashboard-metric-stack {
        --metric-overlap: .95rem;
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        isolation: isolate;
        padding: clamp(.5rem, .7cqi, 1rem) .3rem;
    }
    .dashboard-metric-card {
        position: relative;
        min-height: 168px;
        padding: .92rem .88rem;
        border: 1px solid rgba(255,255,255,.60);
        border-radius: 22px;
        color: #362f3d;
        box-shadow: 0 18px 32px rgba(18,12,21,.20), inset 0 1px 0 rgba(255,255,255,.58);
        transition: transform .2s ease;
    }
    .dashboard-metric-card:not(:last-child) {
        margin-inline-end: calc(-1 * var(--metric-overlap));
        padding-inline-end: calc(.88rem + var(--metric-overlap));
    }
    .dashboard-metric-card:nth-child(1) {
        transform: rotate(-2deg);
        background: linear-gradient(160deg, #d7cbe0, #b8a9c5);
    }
    .dashboard-metric-card:nth-child(2) {
        transform: translateY(-5px) rotate(2.4deg);
        background: linear-gradient(160deg, #cfe3dc, #a9c7bf);
    }
    .dashboard-metric-card:nth-child(3) {
        transform: translateY(3px) rotate(-1.6deg);
        background: linear-gradient(160deg, #e4dec8, #c8bb92);
    }
    .dashboard-metric-card:nth-child(4) {
        transform: translateY(-2px) rotate(2.2deg);
        background: linear-gradient(160deg, #d8c6c2, #bba29e);
    }
    .dashboard-metric-card:hover {
        transform: translateY(-8px) rotate(0deg);
    }
    .metric-card-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: .5rem;
        margin-bottom: 1.15rem;
    }
    .metric-card-icon {
        display: grid;
        place-items: center;
        flex: none;
        width: 30px;
        height: 30px;
        border-radius: 50%;
        background: rgba(55,46,63,.82);
        color: #fff;
        font-size: .78rem;
    }
    .metric-card-tag {
        color: rgba(55,46,63,.58);
        font-size: .55rem;
        font-weight: 800;
        letter-spacing: .04em;
    }
    .dashboard-metric-card .label {
        color: rgba(55,46,63,.62);
        font-size: .61rem;
        font-weight: 760;
    }
    .dashboard-metric-card .value {
        margin-top: .18rem;
        color: #312936;
        font-size: clamp(1.05rem, 1.6vw, 1.42rem);
        font-weight: 950;
        letter-spacing: -.04em;
        overflow-wrap: anywhere;
    }
    .metric-mini-chart {
        display: flex;
        align-items: flex-end;
        gap: 4px;
        height: 28px;
        margin-top: .82rem;
    }
    .metric-mini-chart i {
        flex: 1;
        min-width: 3px;
        border-radius: 999px;
        background: rgba(55,46,63,.25);
    }
    .metric-mini-chart i:last-child {
        background: rgba(55,46,63,.76);
    }
    .dashboard-history {
        margin-top: .55rem;
        padding: 1rem 1.05rem .78rem;
        border: 1px solid rgba(255,255,255,.065);
        border-radius: 22px;
        background: rgba(255,255,255,.045);
    }
    .dashboard-history-head,
    .dashboard-history-row {
        display: grid;
        grid-template-columns: 1.25fr 1fr .65fr .72fr;
        align-items: center;
        gap: .7rem;
    }
    .dashboard-history-head {
        padding: 0 .2rem .55rem;
        color: rgba(226,216,229,.42);
        font-size: .56rem;
        letter-spacing: .04em;
    }
    .dashboard-history-row {
        min-height: 42px;
        padding: .46rem .2rem;
        border-top: 1px solid rgba(255,255,255,.055);
        color: rgba(246,241,247,.78);
        font-size: .65rem;
    }
    .history-event {
        display: flex;
        align-items: center;
        gap: .52rem;
        min-width: 0;
        color: #f8f4f9;
        font-weight: 780;
    }
    .history-event i {
        flex: 0 0 auto;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #d8c9dc;
        box-shadow: 0 0 0 4px rgba(216,201,220,.08);
    }
    .history-event span {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .history-status {
        color: #d9bd8c;
        font-weight: 800;
    }
    .dashboard-feature {
        position: relative;
        display: flex;
        flex-direction: column;
        overflow: hidden;
        min-height: 548px;
        border: 1px solid rgba(255,255,255,.58);
        border-radius: 28px;
        background: linear-gradient(180deg, #d8d5e4 0%, #c7bfd4 52%, #d2ae7c 100%);
        color: #352d3d;
        box-shadow: 0 24px 50px rgba(17,11,20,.22), inset 0 1px 0 rgba(255,255,255,.68);
    }
    .dashboard-feature::before {
        content: "";
        position: absolute;
        inset: 0 0 auto 0;
        height: 30%;
        background:
            radial-gradient(circle at 18% 20%, rgba(255,255,255,.90) 0 3px, transparent 4px),
            radial-gradient(circle at 72% 44%, rgba(255,255,255,.70) 0 4px, transparent 5px),
            radial-gradient(circle at 88% 18%, rgba(255,255,255,.82) 0 3px, transparent 4px);
        background-size: 94px 82px, 122px 106px, 72px 70px;
        opacity: .56;
    }
    .dashboard-feature-top {
        position: relative;
        z-index: 2;
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 1.1rem 1.15rem .2rem;
    }
    .feature-identity {
        display: flex;
        align-items: center;
        gap: .58rem;
    }
    .feature-avatar {
        display: grid;
        place-items: center;
        width: 34px;
        height: 34px;
        border: 2px solid rgba(255,255,255,.76);
        border-radius: 50%;
        background: #b39fba;
        color: #fff;
        font-size: .62rem;
        font-weight: 900;
    }
    .feature-identity strong {
        display: block;
        color: #3d3444;
        font-size: .77rem;
    }
    .feature-identity span {
        display: block;
        margin-top: .1rem;
        color: rgba(60,50,67,.54);
        font-size: .57rem;
    }
    .feature-status {
        display: flex;
        align-items: center;
        gap: .32rem;
        padding: .38rem .58rem;
        border-radius: 999px;
        background: rgba(255,255,255,.52);
        color: rgba(52,43,60,.70);
        font-size: .57rem;
        font-weight: 850;
    }
    .feature-status i {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: #6e8e78;
    }
    .feature-visual {
        position: relative;
        display: grid;
        place-items: center;
        flex: 1;
        min-height: 315px;
        margin: .15rem .8rem 0;
    }
    .feature-orbit {
        position: absolute;
        width: 246px;
        height: 246px;
        border: 1px solid rgba(72,58,79,.12);
        border-radius: 50%;
        box-shadow: 0 0 0 28px rgba(255,255,255,.08), 0 0 0 64px rgba(255,255,255,.045);
    }
    .feature-score-ring {
        position: absolute;
        display: grid;
        place-items: center;
        width: 176px;
        height: 176px;
        border-radius: 50%;
        background: conic-gradient(#67576f var(--score-angle), rgba(255,255,255,.24) 0);
        box-shadow: 0 16px 38px rgba(79,57,76,.18);
    }
    .feature-score-ring::after {
        content: "";
        position: absolute;
        inset: 10px;
        border-radius: 50%;
        background: rgba(231,226,238,.88);
    }
    .feature-score {
        position: relative;
        z-index: 2;
        text-align: center;
    }
    .feature-score strong {
        display: block;
        color: #382f40;
        font-size: 2.6rem;
        font-weight: 950;
        letter-spacing: -.08em;
        line-height: .95;
    }
    .feature-score span {
        display: block;
        margin-top: .35rem;
        color: rgba(55,46,62,.54);
        font-size: .58rem;
        font-weight: 820;
    }
    .feature-body {
        position: absolute;
        right: -14px;
        bottom: calc(50% - 182px);
        width: 152px;
        max-height: 275px;
        object-fit: contain;
        opacity: .32;
        filter: grayscale(1) sepia(.18) hue-rotate(236deg) saturate(.7) contrast(.92);
        pointer-events: none;
    }
    .feature-caption {
        position: relative;
        z-index: 2;
        padding: .55rem 1.15rem 1.15rem;
    }
    .feature-caption .eyebrow {
        color: rgba(62,49,65,.52);
        font-size: .57rem;
        font-weight: 850;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .feature-caption h2 {
        margin: .25rem 0 .18rem;
        color: #302837;
        font-size: 1.55rem;
        font-weight: 950;
        letter-spacing: -.045em;
    }
    .feature-caption p {
        margin: 0;
        color: rgba(55,44,59,.62);
        font-size: .64rem;
    }
    .feature-chips {
        position: relative;
        z-index: 2;
        display: flex;
        gap: .5rem;
        padding: .65rem 1.15rem 1rem;
    }
    .feature-chip {
        flex: 1;
        min-width: 0;
        padding: .62rem .7rem;
        border: 1px solid rgba(255,255,255,.32);
        border-radius: 14px;
        background: rgba(64,48,57,.22);
        color: #fffaf5;
    }
    .feature-chip span {
        display: block;
        font-size: .51rem;
        opacity: .68;
    }
    .feature-chip strong {
        display: block;
        margin-top: .18rem;
        overflow: hidden;
        font-size: .7rem;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    @container dashboard (max-width: 58rem) {
        .dashboard-grid {
            grid-template-columns: minmax(0, 1fr);
        }
        .dashboard-feature {
            min-height: 510px;
        }
    }
    @container dashboard-metrics (max-width: 34rem) {
        .dashboard-metric-stack {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            row-gap: .9rem;
        }
        .dashboard-metric-card:nth-child(even) {
            margin-inline-end: 0;
            padding-inline-end: .88rem;
        }
    }
    @container dashboard (max-width: 38rem) {
        .dashboard-profile-copy {
            display: none;
        }
        .dashboard-heading {
            display: block;
        }
        .dashboard-date {
            display: block;
            margin-top: .45rem;
        }
        .dashboard-history-head,
        .dashboard-history-row {
            grid-template-columns: 1.3fr .8fr .7fr;
        }
        .dashboard-history-head span:nth-child(2),
        .dashboard-history-row > span:nth-child(2) {
            display: none;
        }
    }

    /* Final workspace theme: light blue-grey surfaces with deep teal accents. */
    :root {
        --cc-bg0: #e7eff1;
        --cc-bg1: #dce8eb;
        --cc-bg2: #cbdde2;
        --cc-panel: rgba(255,255,255,.88);
        --cc-panel-strong: #ffffff;
        --cc-line: rgba(48,111,126,.18);
        --cc-line-strong: rgba(47,132,147,.34);
        --cc-text: #17394b;
        --cc-muted: #607986;
        --cc-cyan: #2f8493;
        --cc-mint: #64aeb3;
        --cc-violet: #718aa5;
        --cc-rose: #c78e77;
        --cc-amber: #b99b63;
    }
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMainBlockContainer"] {
        background:
            radial-gradient(circle at 8% 4%, rgba(255,255,255,.82), transparent 30%),
            radial-gradient(circle at 88% 88%, rgba(93,161,174,.14), transparent 38%),
            linear-gradient(145deg, #e7eff1 0%, #dce8eb 54%, #d2e1e5 100%) !important;
        color: #17394b !important;
    }
    .stApp::before {
        background:
            linear-gradient(rgba(47,132,147,.045) 1px, transparent 1px),
            linear-gradient(90deg, rgba(47,132,147,.045) 1px, transparent 1px) !important;
        background-size: 64px 64px !important;
        opacity: .42 !important;
        filter: none !important;
        animation: none !important;
    }
    .stApp::after {
        background: radial-gradient(circle at 72% 0%, rgba(255,255,255,.70), transparent 38%) !important;
        opacity: 1 !important;
        filter: none !important;
        animation: none !important;
    }
    .block-container {
        width: min(100%, 1480px) !important;
        max-width: 1480px !important;
        padding: 1.25rem 1.5rem 3.2rem !important;
    }
    h1, h2, h3, h4, p, label, span, small, dt, dd {
        color: #17394b !important;
    }
    .page-eyebrow, .sidebar-section-title, .brand-kicker, .metric-label {
        color: #2f8493 !important;
    }
    .page-head {
        border-bottom-color: rgba(47,111,127,.18) !important;
    }
    .page-head h2 {
        color: #17394b !important;
    }
    .page-head .sub, .card-muted, .sidebar-note, .sidebar-brand .desc {
        color: #607986 !important;
    }
    .status-pill {
        border-color: rgba(47,132,147,.22) !important;
        background: rgba(255,255,255,.72) !important;
        color: #285467 !important;
        box-shadow: 0 8px 18px rgba(47,91,105,.08) !important;
    }
    .status-pill::before {
        background: #2f8493 !important;
        box-shadow: 0 0 0 4px rgba(47,132,147,.13) !important;
    }
    [class*="st-key-diag_card_"],
    [class*="st-key-chat_shell"],
    [class*="st-key-records_shell"],
    [class*="st-key-health_alert_card"],
    [class*="st-key-exercise_analysis_card"],
    [class*="st-key-health_history_module"],
    .command-shell,
    .glass-card,
    .result-overview,
    .history-card,
    .knowledge-card,
    .condition-card,
    .lit-card,
    .trial-card {
        border-color: rgba(47,111,127,.16) !important;
        background: linear-gradient(145deg, rgba(255,255,255,.92), rgba(239,247,248,.88)) !important;
        color: #17394b !important;
        box-shadow: 0 18px 42px rgba(47,91,105,.10), inset 0 1px 0 rgba(255,255,255,.92) !important;
        backdrop-filter: blur(14px) saturate(1.02) !important;
    }
    [class*="st-key-diag_card_"] *,
    [class*="st-key-chat_shell"] *,
    [class*="st-key-records_shell"] *,
    [class*="st-key-health_history_module"] *,
    .command-shell *, .glass-card *, .result-overview *, .history-card *,
    .knowledge-card *, .condition-card *, .lit-card *, .trial-card * {
        color: #17394b !important;
    }
    .section-label .section-index,
    .stream-bar span {
        background: linear-gradient(90deg, #2f8493, #64aeb3, #c78e77) !important;
    }
    .section-label .section-title {
        color: #17394b !important;
    }
    .stButton > button {
        min-height: 2.65rem !important;
        border: 1px solid #a8c8d0 !important;
        border-radius: 12px !important;
        background: #ffffff !important;
        color: #245064 !important;
        -webkit-text-fill-color: #245064 !important;
        box-shadow: 0 8px 18px rgba(47,91,105,.08) !important;
    }
    .stButton > button * {
        color: #245064 !important;
        -webkit-text-fill-color: #245064 !important;
    }
    .stButton > button:hover {
        border-color: #5aa7b2 !important;
        background: #eef8f8 !important;
        box-shadow: 0 12px 24px rgba(47,132,147,.13) !important;
    }
    .stButton > button[kind="primary"] {
        border-color: #2f8493 !important;
        background: linear-gradient(135deg, #2f8493, #286d7e) !important;
        color: #f7feff !important;
        -webkit-text-fill-color: #f7feff !important;
        box-shadow: 0 12px 26px rgba(47,132,147,.22) !important;
    }
    .stButton > button[kind="primary"] * {
        color: #f7feff !important;
        -webkit-text-fill-color: #f7feff !important;
    }
    .stTextInput input, .stTextArea textarea, .stNumberInput input,
    .stSelectbox > div, .stSelectbox > div > div,
    .stSelectbox [data-baseweb="select"], .stSelectbox [data-baseweb="select"] > div,
    .stMultiSelect > div, .stMultiSelect > div > div,
    .stMultiSelect [data-baseweb="select"], .stMultiSelect [data-baseweb="select"] > div,
    [data-baseweb="input"], [data-baseweb="textarea"] {
        min-height: 2.7rem !important;
        border: 1px solid #a8c8d0 !important;
        border-radius: 12px !important;
        background: #ffffff !important;
        color: #17394b !important;
        -webkit-text-fill-color: #17394b !important;
        box-shadow: 0 6px 16px rgba(47,91,105,.06) !important;
    }
    .stTextInput input::placeholder, .stTextArea textarea::placeholder {
        color: #76909a !important;
        -webkit-text-fill-color: #76909a !important;
        opacity: 1 !important;
    }
    .stSelectbox [data-baseweb="select"] *, .stMultiSelect [data-baseweb="select"] * {
        color: #17394b !important;
        -webkit-text-fill-color: #17394b !important;
    }
    .symptom-hint-line {
        border-color: #a8d1d5 !important;
        background: #dceff1 !important;
        color: #245064 !important;
    }
    .symptom-hint-line * {
        color: #245064 !important;
        -webkit-text-fill-color: #245064 !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus, .stNumberInput input:focus,
    [data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within {
        border-color: #2f8493 !important;
        box-shadow: 0 0 0 3px rgba(47,132,147,.13) !important;
    }
    [data-testid="stAlert"] {
        border: 1px solid #a5d7d0 !important;
        border-radius: 14px !important;
        background: #e5f4f1 !important;
        color: #1d5060 !important;
        box-shadow: 0 8px 18px rgba(47,91,105,.07) !important;
    }
    [data-testid="stAlert"] *, [data-testid="stAlert"] p {
        color: #1d5060 !important;
        -webkit-text-fill-color: #1d5060 !important;
    }
    [data-testid="stExpander"] {
        border: 1px solid rgba(47,111,127,.16) !important;
        border-radius: 15px !important;
        background: rgba(255,255,255,.72) !important;
    }
    [data-testid="stExpander"] * {
        color: #234c5d !important;
    }
    .body-stage {
        border-color: #a8c8d0 !important;
        background: linear-gradient(145deg, #f1f7f7, #dcecee) !important;
        box-shadow: inset 0 0 80px rgba(47,132,147,.06), 0 24px 60px rgba(47,91,105,.12) !important;
    }
    .body-stage::before {
        background-image:
            radial-gradient(circle at 50% 50%, rgba(47,132,147,.08), transparent 60%),
            linear-gradient(rgba(47,132,147,.06) 1px, transparent 1px),
            linear-gradient(90deg, rgba(47,132,147,.06) 1px, transparent 1px) !important;
    }
    .body-image {
        filter: saturate(.68) hue-rotate(-35deg) brightness(1.08) !important;
        mix-blend-mode: multiply !important;
        opacity: .78 !important;
    }
    .node.heart::after { background: #c78e77 !important; box-shadow: 0 0 16px rgba(199,142,119,.38) !important; }
    .node.legs::after { background: #2f8493 !important; box-shadow: 0 0 16px rgba(47,132,147,.35) !important; }
    .sidebar-brand,
    .side-vital,
    section[data-testid="stSidebar"] [data-testid="stExpander"] {
        border-color: rgba(194,230,233,.18) !important;
        background: rgba(255,255,255,.075) !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.08) !important;
    }
    section[data-testid="stSidebar"] {
        min-width: 264px !important;
        width: 264px !important;
        background: linear-gradient(180deg, #234653 0%, #1a3947 100%) !important;
        border-right: 1px solid rgba(195,231,233,.20) !important;
        box-shadow: 18px 0 44px rgba(31,67,80,.18) !important;
    }
    section[data-testid="stSidebar"] * {
        color: #eaf7f7 !important;
    }
    .sidebar-brand .mark, .sidebar-section-title, .sidebar-brand-top {
        color: #a9dadd !important;
    }
    .sidebar-brand .name, .sidebar-brand .desc, .sidebar-note, .side-vital .label {
        color: #d9eeee !important;
    }
    .side-vital .value {
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] .stButton > button,
    [class*="st-key-sidebar_focus_"] button {
        min-height: 2.55rem !important;
        border: 1px solid transparent !important;
        border-radius: 12px !important;
        background: transparent !important;
        color: #e6f5f5 !important;
        -webkit-text-fill-color: #e6f5f5 !important;
        box-shadow: none !important;
    }
    section[data-testid="stSidebar"] .stButton > button *,
    [class*="st-key-sidebar_focus_"] button * {
        color: inherit !important;
        -webkit-text-fill-color: inherit !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover,
    [class*="st-key-sidebar_focus_"] button:hover {
        background: rgba(182,226,229,.12) !important;
        border-color: rgba(182,226,229,.18) !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"],
    [class*="st-key-sidebar_focus_"] button[kind="primary"] {
        background: #d8edef !important;
        border-color: #b6d9dd !important;
        color: #1b4656 !important;
        -webkit-text-fill-color: #1b4656 !important;
        box-shadow: 0 8px 20px rgba(9,37,47,.18) !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] *,
    [class*="st-key-sidebar_focus_"] button[kind="primary"] * {
        color: #1b4656 !important;
        -webkit-text-fill-color: #1b4656 !important;
    }
    .sidebar-record {
        color: #c9ecee !important;
        border-color: rgba(182,226,229,.20) !important;
        background: rgba(111,190,194,.12) !important;
    }
    .chip, .stream-answer, .health-history-kpi {
        border-color: rgba(47,111,127,.15) !important;
        background: rgba(255,255,255,.65) !important;
        color: #244d5d !important;
    }
    .condition-card .name,
    .history-card .name {
        color: #17394b !important;
        -webkit-text-fill-color: #17394b !important;
    }
    .condition-card .meta,
    .history-card .meta {
        color: #5c7480 !important;
        -webkit-text-fill-color: #5c7480 !important;
    }
    .condition-card .advice-list,
    .history-card .advice-list,
    .condition-card .advice-list li,
    .history-card .advice-list li {
        color: #244d5d !important;
        -webkit-text-fill-color: #244d5d !important;
    }

    /* Dashboard palette: keep the layered composition, but bring every surface
       into the same light blue-grey / deep teal system as the rest of the app. */
    .dashboard-shell {
        border-color: #a8c8d0 !important;
        background:
            radial-gradient(circle at 78% 8%, rgba(255,255,255,.82), transparent 25%),
            linear-gradient(145deg, #f1f7f8 0%, #e5f0f2 56%, #dcebed 100%) !important;
        color: #17394b !important;
        box-shadow: 0 30px 70px rgba(47,91,105,.16), inset 0 1px 0 rgba(255,255,255,.94) !important;
    }
    .dashboard-shell::after {
        background: rgba(111,190,194,.11) !important;
    }
    .dashboard-mark {
        background: #1f5365 !important;
        color: #f5feff !important;
        box-shadow: 0 8px 22px rgba(31,83,101,.20) !important;
    }
    .dashboard-brand-copy strong,
    .dashboard-profile-copy strong,
    .dashboard-heading h1,
    .dashboard-section-title strong,
    .feature-identity strong,
    .feature-score strong,
    .feature-caption h2 {
        color: #17394b !important;
    }
    .dashboard-brand-copy span,
    .dashboard-profile-copy span,
    .dashboard-kicker,
    .dashboard-date,
    .dashboard-section-title span,
    .feature-identity span,
    .feature-caption .eyebrow,
    .feature-caption p {
        color: #607986 !important;
    }
    .dashboard-kicker {
        color: #2f8493 !important;
    }
    .dashboard-avatar,
    .feature-avatar {
        border-color: #d4e6e9 !important;
        background: linear-gradient(145deg, #f7fbfb, #b9d8dd) !important;
        color: #245064 !important;
    }
    .dashboard-metric-card {
        border-color: rgba(255,255,255,.90) !important;
        color: #17394b !important;
        box-shadow: 0 18px 32px rgba(47,91,105,.15), inset 0 1px 0 rgba(255,255,255,.86) !important;
    }
    .dashboard-metric-card:nth-child(1) {
        background: linear-gradient(160deg, #d8eef1, #b9d9df) !important;
    }
    .dashboard-metric-card:nth-child(2) {
        background: linear-gradient(160deg, #d9ece7, #b9d6ce) !important;
    }
    .dashboard-metric-card:nth-child(3) {
        background: linear-gradient(160deg, #e9ead5, #d3dcb9) !important;
    }
    .dashboard-metric-card:nth-child(4) {
        background: linear-gradient(160deg, #e5e9ed, #c4d3dc) !important;
    }
    .metric-card-icon {
        background: #28586a !important;
        color: #f4feff !important;
    }
    .metric-card-tag,
    .dashboard-metric-card .label,
    .dashboard-metric-card .value {
        color: #17394b !important;
    }
    .metric-card-tag,
    .dashboard-metric-card .label {
        opacity: .78;
    }
    .metric-mini-chart i {
        background: rgba(31,83,101,.24) !important;
    }
    .metric-mini-chart i:last-child {
        background: rgba(31,83,101,.74) !important;
    }
    .dashboard-history {
        border-color: rgba(47,111,127,.18) !important;
        background: rgba(255,255,255,.58) !important;
        box-shadow: 0 14px 30px rgba(47,91,105,.08), inset 0 1px 0 rgba(255,255,255,.78) !important;
        color: #17394b !important;
    }
    .dashboard-history-head {
        color: #607986 !important;
    }
    .dashboard-history-row {
        border-top-color: rgba(47,111,127,.13) !important;
        color: #365c6b !important;
    }
    .history-event {
        color: #17394b !important;
    }
    .history-event i {
        background: #64aeb3 !important;
        box-shadow: 0 0 0 4px rgba(100,174,179,.18) !important;
    }
    .history-status {
        color: #2f8493 !important;
    }
    .dashboard-feature {
        border-color: #a8c8d0 !important;
        background: linear-gradient(160deg, #eff7f7 0%, #dcecee 58%, #d8e5e4 100%) !important;
        color: #17394b !important;
        box-shadow: 0 24px 50px rgba(47,91,105,.16), inset 0 1px 0 rgba(255,255,255,.92) !important;
    }
    .dashboard-feature::before {
        background:
            radial-gradient(circle at 18% 20%, rgba(255,255,255,.96) 0 3px, transparent 4px),
            radial-gradient(circle at 72% 44%, rgba(255,255,255,.78) 0 4px, transparent 5px),
            radial-gradient(circle at 88% 18%, rgba(255,255,255,.88) 0 3px, transparent 4px) !important;
        opacity: .52 !important;
    }
    .feature-status {
        background: rgba(255,255,255,.72) !important;
        color: #285467 !important;
    }
    .feature-status i {
        background: #2f8493 !important;
    }
    .feature-orbit {
        border-color: rgba(47,111,127,.18) !important;
        box-shadow: 0 0 0 28px rgba(255,255,255,.24), 0 0 0 64px rgba(100,174,179,.10) !important;
    }
    .feature-score-ring {
        background: conic-gradient(#2f8493 var(--score-angle), rgba(255,255,255,.42) 0) !important;
        box-shadow: 0 16px 38px rgba(47,91,105,.14) !important;
    }
    .feature-score-ring::after {
        background: rgba(242,249,249,.92) !important;
    }
    .feature-score span {
        color: #607986 !important;
    }
    .feature-body {
        opacity: .28 !important;
        filter: grayscale(1) sepia(.08) hue-rotate(144deg) saturate(.55) contrast(.92) !important;
    }
    .feature-caption .eyebrow {
        color: #2f8493 !important;
    }
    .feature-chips {
        background: transparent !important;
    }
    .feature-chip {
        border-color: rgba(47,111,127,.18) !important;
        background: rgba(255,255,255,.54) !important;
        color: #17394b !important;
    }
    .feature-chip span,
    .feature-chip strong {
        color: #285467 !important;
    }
    /* Streamlit native controls that keep their own dark surface unless
       explicitly themed: uploads, chat composer and number steppers. */
    [data-testid="stFileUploaderDropzone"] {
        border: 1px dashed #a8c8d0 !important;
        border-radius: 14px !important;
        background: linear-gradient(145deg, #ffffff, #eef7f8) !important;
        color: #245064 !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.90), 0 8px 18px rgba(47,91,105,.06) !important;
    }
    [data-testid="stFileUploaderDropzone"] * {
        color: #245064 !important;
        -webkit-text-fill-color: #245064 !important;
    }
    [data-testid="stFileUploaderDropzone"] svg {
        color: #2f8493 !important;
        fill: none !important;
        stroke: #2f8493 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        border: 1px solid #a8c8d0 !important;
        border-radius: 10px !important;
        background: #e5f4f1 !important;
        color: #245064 !important;
        -webkit-text-fill-color: #245064 !important;
        box-shadow: none !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover {
        border-color: #5aa7b2 !important;
        background: #dceff1 !important;
    }
    [data-testid="stChatInput"],
    [data-testid="stChatInputContainer"],
    .stChatInput {
        border: 1px solid #a8c8d0 !important;
        border-radius: 14px !important;
        background: #ffffff !important;
        box-shadow: 0 8px 20px rgba(47,91,105,.08) !important;
    }
    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInputContainer"] textarea,
    .stChatInput textarea {
        background: transparent !important;
        color: #17394b !important;
        -webkit-text-fill-color: #17394b !important;
        caret-color: #2f8493 !important;
    }
    [data-testid="stChatInput"] textarea::placeholder,
    [data-testid="stChatInputContainer"] textarea::placeholder,
    .stChatInput textarea::placeholder {
        color: #76909a !important;
        -webkit-text-fill-color: #76909a !important;
        opacity: 1 !important;
    }
    [data-testid="stChatInput"] button,
    [data-testid="stChatInputContainer"] button,
    .stChatInput button {
        color: #2f8493 !important;
        -webkit-text-fill-color: #2f8493 !important;
        background: transparent !important;
    }
    [data-testid="stChatInput"] button svg,
    [data-testid="stChatInputContainer"] button svg,
    .stChatInput button svg {
        color: #2f8493 !important;
        fill: #2f8493 !important;
    }
    [data-testid="stNumberInput"] [data-baseweb="input"] {
        border-color: #a8c8d0 !important;
        background: #ffffff !important;
        color: #17394b !important;
    }
    [data-testid="stNumberInput"] input {
        background: transparent !important;
        color: #17394b !important;
        -webkit-text-fill-color: #17394b !important;
    }
    [data-testid="stNumberInput"] button {
        min-width: 2.25rem !important;
        border-left: 1px solid #a8c8d0 !important;
        background: #e5f4f1 !important;
        color: #2f8493 !important;
        -webkit-text-fill-color: #2f8493 !important;
    }
    [data-testid="stNumberInput"] button:hover {
        background: #dceff1 !important;
        color: #1f6374 !important;
        -webkit-text-fill-color: #1f6374 !important;
    }
    [data-testid="stNumberInput"] button svg {
        color: #2f8493 !important;
        fill: #2f8493 !important;
    }
    """ if show_sidebar else ""
    st.markdown(
        """
<style>
    :root {
        --cc-bg0: #050b13;
        --cc-bg1: #081522;
        --cc-bg2: #0f2235;
        --cc-panel: rgba(8, 20, 34, .76);
        --cc-panel-strong: rgba(10, 25, 42, .92);
        --cc-line: rgba(126, 214, 255, .20);
        --cc-line-hot: rgba(247, 184, 139, .42);
        --cc-text: #f6fbff;
        --cc-muted: rgba(216, 232, 241, .74);
        --cc-cyan: #7dd3fc;
        --cc-mint: #bae6fd;
        --cc-violet: #9fdcff;
        --cc-rose: #f7b88b;
        --cc-amber: #ffd4b8;
    }
    #MainMenu, footer, [data-testid="stSidebarNav"] { display: none !important; }
    /*SIDEBAR_CSS*/
    /*LANDING_CSS*/
    header[data-testid="stHeader"] {
        background: transparent !important;
        color: var(--cc-text) !important;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 18% 76%, rgba(142, 202, 230, .20), transparent 34%),
            radial-gradient(ellipse at 50% 34%, rgba(125, 211, 252, .12), transparent 28%),
            radial-gradient(ellipse at 84% 12%, rgba(247, 184, 139, .12), transparent 32%),
            linear-gradient(135deg, var(--cc-bg0) 0%, var(--cc-bg1) 52%, #07080b 100%) !important;
        color: var(--cc-text) !important;
    }
    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;
        z-index: 0;
        pointer-events: none;
        background:
            radial-gradient(ellipse at 24% 64%, rgba(142, 202, 230, .16), transparent 35%),
            radial-gradient(ellipse at 44% 38%, rgba(125, 211, 252, .10), transparent 30%),
            conic-gradient(from 210deg at 46% 50%, transparent, rgba(125, 211, 252, .09), transparent 34%, rgba(247, 184, 139, .09), transparent 64%);
        filter: blur(24px) saturate(1.12);
        animation: ccGridDrift 18s ease-in-out infinite alternate;
        background-attachment: scroll;
    }
    .stApp::after {
        content: "";
        position: fixed;
        inset: -20% -10%;
        z-index: 0;
        pointer-events: none;
        background:
            linear-gradient(115deg, transparent 0%, rgba(255,255,255,.055) 35%, transparent 50%),
            radial-gradient(ellipse at 46% 45%, rgba(142, 202, 230, .12), transparent 36%);
        filter: blur(24px);
        opacity: .64;
        animation: ccAurora 14s ease-in-out infinite alternate;
        background-attachment: scroll;
    }
    .stApp > div, section[data-testid="stSidebar"] {
        position: relative;
        z-index: 1;
    }
    @keyframes ccGridDrift {
        from { transform: translate3d(-2%, 1%, 0) scale(1) rotate(-2deg); }
        to { transform: translate3d(2%, -1%, 0) scale(1.06) rotate(4deg); }
    }
    @keyframes ccAurora {
        from { transform: translate3d(-2%, -1%, 0) rotate(0deg); opacity: .54; }
        to { transform: translate3d(2%, 1%, 0) rotate(8deg); opacity: .88; }
    }
    .block-container {
        max-width: 1280px !important;
        padding: .85rem 1rem 1.7rem !important;
        margin-left: auto !important;
        margin-right: auto !important;
        overflow-y: visible !important;
    }
    /*LANDING_CSS*/
    section[data-testid="stSidebar"] {
        height: 100vh !important;
        max-height: 100vh !important;
        overflow: hidden !important;
        background:
            linear-gradient(180deg, rgba(12, 15, 22, .96), rgba(20, 25, 34, .92)),
            radial-gradient(circle at 30% 0%, rgba(142, 202, 230, .16), transparent 32%) !important;
        border-right: 1px solid var(--cc-line) !important;
        box-shadow: 18px 0 70px rgba(0, 0, 0, .28);
        backdrop-filter: blur(28px) saturate(1.28);
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        max-height: 100vh !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        scrollbar-width: thin;
        scrollbar-color: rgba(142,202,230,.32) transparent;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        padding: .9rem 1rem 1.05rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar {
        width: 6px;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar-thumb {
        background: rgba(142,202,230,.30);
        border-radius: 999px;
    }
    section[data-testid="stSidebar"] * {
        color: var(--cc-text) !important;
    }
    section[data-testid="stSidebar"] .stButton > button {
        justify-content: flex-start !important;
        min-height: 2.34rem !important;
        border-radius: 14px !important;
        padding: .28rem .58rem !important;
        background: rgba(8, 24, 42, .45) !important;
        border: 1px solid rgba(137,220,255,.12) !important;
        box-shadow: none !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background:
            linear-gradient(135deg, rgba(125,211,252,.24), rgba(247,184,139,.18)) !important;
        border-color: rgba(142,202,230,.42) !important;
        box-shadow: 0 10px 28px rgba(142,202,230,.10) !important;
    }
    .sidebar-brand {
        border: 1px solid rgba(142,202,230,.18);
        border-radius: 18px;
        padding: .70rem .82rem;
        margin-bottom: .48rem;
        background:
            radial-gradient(circle at 18% 10%, rgba(142,202,230,.18), transparent 34%),
            linear-gradient(145deg, rgba(30,38,50,.88), rgba(14,18,27,.62));
        box-shadow: inset 0 1px 0 rgba(255,255,255,.07);
    }
    .sidebar-brand .mark {
        color: #7dd3fc !important;
        font-weight: 900;
        font-size: .62rem;
        text-transform: uppercase;
    }
    .sidebar-brand .name {
        color: #fff !important;
        font-size: 1.08rem;
        font-weight: 950;
        line-height: 1.1;
        margin-top: .14rem;
    }
    .sidebar-brand .desc,
    .sidebar-note {
        color: var(--cc-muted) !important;
        font-size: .64rem;
        line-height: 1.38;
        margin-top: .20rem;
    }
    .sidebar-section-title {
        color: #8bdff0 !important;
        font-size: .68rem;
        font-weight: 900;
        margin: .58rem .2rem .30rem;
        text-transform: uppercase;
    }
    .sidebar-vital-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: .38rem;
        margin: .42rem 0 .38rem;
    }
    .side-vital {
        border: 1px solid rgba(137,220,255,.14);
        border-radius: 14px;
        padding: .48rem .56rem;
        background: rgba(8, 24, 42, .48);
    }
    .side-vital .label {
        color: var(--cc-muted) !important;
        font-size: .68rem;
        font-weight: 760;
    }
    .side-vital .value {
        color: #fff !important;
        font-size: .94rem;
        font-weight: 950;
        margin-top: .08rem;
    }
    .side-vital.wide {
        grid-column: 1 / -1;
    }
    .sidebar-record {
        border: 1px solid rgba(125,211,252,.18);
        border-radius: 14px;
        padding: .54rem .62rem;
        background: rgba(14, 116, 144, .10);
        color: #cffafe !important;
        font-size: .72rem;
    }
    .sidebar-sub-title {
        color: rgba(194, 210, 226, .78) !important;
        font-size: .62rem;
        font-weight: 900;
        margin: .36rem .28rem .22rem;
        text-transform: uppercase;
    }
    [class*="st-key-sidebar_focus_"] button {
        min-height: 1.82rem !important;
        border-radius: 12px !important;
        padding: .18rem .52rem !important;
        font-size: .76rem !important;
        background: rgba(18, 26, 38, .58) !important;
        border-color: rgba(142,202,230,.14) !important;
    }
    [class*="st-key-sidebar_focus_"] button[kind="primary"] {
        background: linear-gradient(135deg, rgba(125,211,252,.24), rgba(247,184,139,.14)) !important;
        border-color: rgba(142,202,230,.38) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] {
        border: 1px solid rgba(142,202,230,.18) !important;
        border-radius: 14px !important;
        background: rgba(8, 24, 42, .45) !important;
        margin: .12rem 0 .54rem !important;
        overflow: hidden !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] details {
        border: 0 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] summary {
        min-height: 2.34rem !important;
        padding: .32rem .68rem !important;
        font-size: .92rem !important;
        font-weight: 900 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stVerticalBlock"] {
        gap: .38rem !important;
    }
    h1, h2, h3, h4, p, label, span, div {
        letter-spacing: 0 !important;
    }
    h1, h2, h3, h4, p, label {
        color: var(--cc-text) !important;
    }
    .command-shell {
        min-height: auto;
        border: 1px solid var(--cc-line);
        border-radius: 30px;
        padding: .95rem;
        width: 100%;
        margin: 0 auto;
        background: linear-gradient(145deg, rgba(11, 28, 49, .78), rgba(5, 14, 28, .58));
        box-shadow: 0 30px 90px rgba(0, 0, 0, .34), inset 0 1px 0 rgba(255,255,255,.08);
        backdrop-filter: blur(28px) saturate(1.2);
        overflow: visible;
    }
    .command-shell:empty {
        display: none !important;
    }
    .topbar {
        display: flex; justify-content: space-between; align-items: center; gap: 1rem;
        padding: .35rem .8rem .5rem;
    }
    .brand-kicker {
        color: #67e8f9 !important; font-size: .76rem; font-weight: 800;
        letter-spacing: 0 !important; text-transform: uppercase;
    }
    .brand-kicker:empty, .brand-title:empty, .brand-sub:empty {
        display: none;
    }
    .brand-title {
        font-size: clamp(1.8rem, 3.5vw, 3.2rem);
        line-height: 1; font-weight: 900; color: #f8feff !important;
    }
    .brand-sub {
        color: #94c7da !important; font-size: .92rem; max-width: 780px; line-height: 1.7;
    }
    .status-pill {
        display: inline-flex; align-items: center; gap: .45rem;
        padding: .46rem .78rem; border-radius: 999px;
        border: 1px solid rgba(142, 202, 230, .25);
        background: rgba(24, 31, 43, .76);
        color: #dff9ff !important; font-size: .78rem; font-weight: 800;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.08);
    }
    .grid-3 {
        display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem;
    }
    .grid-4 {
        display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1rem;
    }
    .glass-card {
        border: 1px solid rgba(142, 202, 230, .17);
        border-radius: 20px;
        padding: 1rem;
        background: linear-gradient(145deg, rgba(27, 33, 44, .86), rgba(12, 16, 24, .70));
        box-shadow: 0 16px 44px rgba(0,0,0,.22), inset 0 1px 0 rgba(255,255,255,.06);
        backdrop-filter: blur(22px);
        overflow: hidden;
    }
    .glass-card.soft {
        background: linear-gradient(145deg, rgba(33, 40, 54, .64), rgba(13, 18, 27, .52));
    }
    .task-stream,
    .analysis-stream {
        padding: 0;
        border: 0;
        border-radius: 0;
        background: transparent;
        box-shadow: none;
        margin: .55rem 0 .85rem;
        overflow: visible;
    }
    .stream-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        color: #f4fbff !important;
        font-size: 1.02rem;
        font-weight: 920;
    }
    .stream-head-left {
        display: inline-flex;
        align-items: center;
        gap: .55rem;
        min-width: 0;
    }
    .stream-bar {
        height: 8px;
        background: rgba(124,201,220,.14);
        border-radius: 999px;
        overflow: hidden;
        margin: .72rem 0 .55rem;
    }
    .stream-bar span {
        display: block;
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg,#38bdf8,#7dd3fc,#f7b88b);
    }
    .stream-muted {
        color: #a8c6d4 !important;
        font-size: .88rem;
        line-height: 1.58;
        margin-bottom: .72rem;
    }
    .stream-log {
        display: flex;
        flex-direction: column;
        gap: .55rem;
    }
    .stream-row {
        display: block;
        color: #dff7ff !important;
        border: 0;
        border-radius: 0;
        background: transparent;
        padding: .15rem 0;
        min-width: 0;
        width: 100%;
    }
    .stream-row.active {
        border-color: transparent;
        box-shadow: none;
    }
    .stream-time {
        display: inline-flex;
        align-items: center;
        width: auto;
        max-width: 100%;
        color: #7ea2b2 !important;
        font-weight: 820;
        font-size: .74rem;
        white-space: nowrap;
        margin-bottom: .36rem;
    }
    .stream-line {
        display: flex;
        gap: .45rem;
        align-items: start;
        min-width: 0;
        width: 100%;
    }
    .stream-dot {
        display: inline-grid;
        place-items: center;
        width: 1.32rem;
        height: 1.32rem;
        border-radius: 50%;
        background: rgba(34,211,238,.14);
        border: 1px solid rgba(94,234,212,.28);
        font-size: .78rem;
        line-height: 1;
        flex: 0 0 auto;
        margin-top: .02rem;
    }
    .stream-text {
        min-width: 0;
        width: 100%;
    }
    .stream-title {
        color: #f5fdff !important;
        font-weight: 900;
        line-height: 1.38;
        font-size: .86rem;
        white-space: normal;
        word-break: normal;
        overflow-wrap: anywhere;
    }
    .stream-msg {
        color: #a9c7d7 !important;
        line-height: 1.5;
        margin-top: .08rem;
        font-size: .8rem;
        white-space: normal;
        word-break: normal;
        overflow-wrap: anywhere;
    }
    .stream-answer {
        margin-top: .75rem;
        padding: .8rem .9rem;
        border: 1px solid rgba(148,225,255,.12);
        border-radius: 14px;
        background: rgba(11,28,44,.48);
        color: #eafcff !important;
        line-height: 1.7;
    }
    [class*="st-key-diag_card_"],
    [class*="st-key-chat_shell"],
    [class*="st-key-records_shell"],
    [class*="st-key-health_alert_card"],
    [class*="st-key-exercise_analysis_card"],
    [class*="st-key-health_history_module"] {
        border: 1px solid rgba(142, 202, 230, .18);
        border-radius: 20px;
        padding: 1rem 1.08rem;
        background:
            radial-gradient(circle at 92% 0%, rgba(247,184,139,.10), transparent 28%),
            linear-gradient(145deg, rgba(26, 32, 43, .88), rgba(12, 16, 24, .72));
        box-shadow: 0 16px 42px rgba(0,0,0,.20), inset 0 1px 0 rgba(255,255,255,.06);
        backdrop-filter: blur(22px) saturate(1.16);
        margin-bottom: .82rem;
    }
    .health-history-head {
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: .8rem;
    }
    .health-history-title {
        color: #f5fdff !important;
        font-size: 1.08rem;
        font-weight: 950;
        letter-spacing: .01em;
    }
    .health-history-subtitle {
        color: #92b8c8 !important;
        font-size: .78rem;
        line-height: 1.55;
        margin-top: .22rem;
    }
    .health-history-range {
        flex: 0 0 auto;
        border: 1px solid rgba(125, 211, 252, .28);
        border-radius: 999px;
        padding: .34rem .68rem;
        color: #a9e6f7 !important;
        background: rgba(14, 50, 69, .42);
        font-size: .72rem;
        font-weight: 850;
    }
    .health-history-kpis {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: .65rem;
        margin-bottom: .45rem;
    }
    .health-history-kpi {
        min-width: 0;
        border: 1px solid rgba(142, 202, 230, .14);
        border-radius: 14px;
        padding: .7rem .76rem;
        background: rgba(7, 25, 38, .56);
    }
    .health-history-kpi .label {
        color: #87aebe !important;
        font-size: .7rem;
        font-weight: 800;
    }
    .health-history-kpi .value {
        color: #f7fdff !important;
        font-size: 1.05rem;
        font-weight: 950;
        margin-top: .18rem;
        overflow-wrap: anywhere;
    }
    @media (max-width: 760px) {
        .health-history-head { align-items: flex-start; }
        .health-history-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    [class*="st-key-diag_card_"] [data-testid="stVerticalBlock"] {
        gap: .46rem !important;
    }
    .page-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        margin: .1rem 0 .82rem;
        padding: .2rem .1rem;
    }
    .page-head h2 {
        margin: 0;
        color: #f8feff !important;
        font-size: clamp(1.55rem, 2vw, 2.1rem);
        font-weight: 950;
        line-height: 1.1;
    }
    .page-head .sub {
        color: #94c7da !important;
        font-size: .86rem;
        line-height: 1.6;
        max-width: 760px;
        margin-top: .28rem;
    }
    .section-label {
        position: relative;
        z-index: 2;
        color: #f3fbff !important;
        font-size: 1rem;
        font-weight: 950;
        line-height: 1.15;
        margin: .08rem 0 .7rem;
        display: inline-flex;
        align-items: center;
        gap: .7rem;
        width: auto;
        max-width: 100%;
        text-shadow: 0 1px 10px rgba(0,0,0,.42);
    }
    .section-label .section-index {
        display: inline-grid;
        place-items: center;
        width: 42px;
        height: 32px;
        flex: 0 0 42px;
        background: linear-gradient(135deg, rgba(56,189,248,.90), rgba(247,184,139,.82));
        border: 1px solid rgba(255,255,255,.24);
        border-radius: 12px;
        padding: 0;
        color: #061827 !important;
        font-size: .72rem;
        font-weight: 950;
        text-shadow: none;
        box-shadow: 0 10px 24px rgba(0,0,0,.18), inset 0 1px 0 rgba(255,255,255,.30);
    }
    .section-label .section-title {
        display: inline-block;
        min-width: 0;
        padding: 0;
        border: 0;
        background: transparent !important;
        color: #f6fbff !important;
        font-size: 1rem;
        font-weight: 950;
        line-height: 1.18;
        white-space: normal;
        overflow-wrap: anywhere;
        text-shadow: 0 1px 10px rgba(0,0,0,.52);
    }
    .result-grid {
        display: grid;
        grid-template-columns: 1fr;
        gap: .82rem;
        align-items: start;
    }
    .result-overview {
        border: 1px solid rgba(142, 202, 230, .18);
        border-radius: 20px;
        padding: 1rem 1.05rem;
        margin: .35rem 0 .82rem;
        background:
            radial-gradient(circle at 9% 10%, rgba(142,202,230,.16), transparent 34%),
            linear-gradient(145deg, rgba(27, 33, 44, .90), rgba(13, 17, 25, .76));
        box-shadow: 0 18px 42px rgba(0,0,0,.22), inset 0 1px 0 rgba(255,255,255,.06);
    }
    .result-flow {
        display: grid;
        grid-template-columns: 1fr;
        gap: .72rem;
        margin-top: .82rem;
        align-items: start;
    }
    .result-flow .section-divider {
        display: none;
    }
    .result-flow > .history-card,
    .result-flow > .disclaimer-footer {
        margin: 0;
        height: 100%;
    }
    .result-flow > .disclaimer-footer {
        grid-column: 1 / -1;
        height: auto;
    }
    .condition-card,
    .knowledge-card,
    .alert-card,
    .history-card {
        border: 1px solid rgba(142, 202, 230, .16);
        border-radius: 16px;
        padding: .82rem .86rem;
        margin: .62rem 0;
        background: rgba(16, 21, 31, .60);
        box-shadow: inset 0 1px 0 rgba(255,255,255,.05);
    }
    .condition-card .name,
    .history-card .name {
        color: #ffffff !important;
        font-weight: 950;
        font-size: 1rem;
    }
    .condition-card .meta,
    .history-card .meta {
        color: #9fc8d7 !important;
        font-size: .78rem;
        line-height: 1.55;
        margin-top: .28rem;
    }
    .condition-card .meta.clinical-explanation {
        font-size: .92rem;
        line-height: 1.7;
        margin: .55rem 0;
        overflow-wrap: anywhere;
    }
    .advice-list {
        margin: .58rem 0 0;
        padding-left: 1rem;
        color: #d7f6fb !important;
        font-size: .82rem;
        line-height: 1.62;
    }
    .advice-list li {
        margin: .18rem 0;
    }
    .inline-metrics {
        display: flex;
        gap: .45rem;
        flex-wrap: wrap;
        margin-top: .55rem;
    }
    .health-history-grid {
        display: grid;
        grid-template-columns: repeat(7, minmax(0, 1fr));
        gap: .4rem;
        align-items: end;
        min-height: 96px;
        margin: .8rem 0 .45rem;
    }
    .history-bar {
        display: flex;
        flex-direction: column;
        justify-content: flex-end;
        gap: .28rem;
        min-width: 0;
    }
    .history-bar .bar {
        min-height: 18px;
        border-radius: 999px 999px 7px 7px;
        background: linear-gradient(180deg, rgba(103,232,249,.88), rgba(247,184,139,.68));
        box-shadow: 0 0 18px rgba(34,211,238,.18);
    }
    .history-bar.empty .bar {
        min-height: 10px;
        background: rgba(148, 163, 184, .22);
        box-shadow: none;
    }
    .history-bar .day {
        color: #9fc8d7 !important;
        font-size: .68rem;
        text-align: center;
        white-space: nowrap;
    }
    .alert-card.active {
        border-color: rgba(244, 191, 108, .40);
        background:
            radial-gradient(circle at 92% 12%, rgba(244,191,108,.16), transparent 28%),
            rgba(39, 30, 14, .48);
    }
    .alert-card .rule {
        color: #fef3c7 !important;
        font-weight: 900;
        font-size: .88rem;
    }
    .alert-card .desc {
        color: #f7e8bd !important;
        font-size: .78rem;
        line-height: 1.55;
        margin-top: .22rem;
    }
    @media (max-width: 980px) {
        .page-head {
            display: block;
        }
        .result-grid {
            grid-template-columns: 1fr;
        }
    }
    .card-title {
        color: #f8feff !important; font-size: 1.04rem; font-weight: 900; margin-bottom: .4rem;
    }
    .card-muted {
        color: #9fc8d7 !important; font-size: .82rem; line-height: 1.65;
    }
    .metric-value {
        color: #ffffff !important; font-weight: 950; font-size: 2rem; line-height: 1;
    }
    .metric-label {
        color: #8bdff0 !important; font-size: .78rem; font-weight: 850;
    }
    .metric-delta {
        color: #b6e8f3 !important; font-size: .78rem;
    }
    .section-band {
        border-radius: 28px;
        border: 1px solid rgba(148, 225, 255, .18);
        padding: 1rem;
        background: rgba(8, 20, 36, .42);
    }
    .chip {
        display: inline-flex; align-items: center; justify-content: center;
        padding: .34rem .68rem; border-radius: 999px;
        border: 1px solid rgba(125, 211, 252, .24);
        background: rgba(14, 45, 73, .66);
        color: #cffafe !important; font-size: .78rem; font-weight: 750;
        margin: .18rem .18rem .18rem 0;
    }
    /* ── 人体电子大屏 ── */
    .body-stage {
        position: relative;
        min-height: 620px;
        border-radius: 30px;
        overflow: hidden;
        background:
            radial-gradient(circle at 50% 48%, rgba(34,211,238,.18), transparent 36%),
            radial-gradient(ellipse at 50% 50%, rgba(11, 31, 52, .94), rgba(5, 16, 31, .96));
        border: 1px solid rgba(103, 232, 249, .22);
        box-shadow: inset 0 0 100px rgba(34,211,238,.06), 0 24px 70px rgba(0,0,0,.30);
    }
    .body-stage::before {
        content: "";
        position: absolute; inset: 0; z-index: 0;
        background-image:
            radial-gradient(circle at 50% 50%, rgba(34,211,238,.08), transparent 60%),
            linear-gradient(rgba(103,232,249,.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(103,232,249,.03) 1px, transparent 1px);
        background-size: 100% 100%, 38px 38px, 38px 38px;
        mask-image: radial-gradient(ellipse at 50% 48%, black 30%, transparent 74%);
    }
    .body-image {
        position: absolute; left: 50%; top: 50%;
        transform: translate(-50%, -50%);
        height: min(90%, 540px);
        max-width: 90%;
        filter: none;
        mix-blend-mode: screen;
        opacity: .94;
        z-index: 1;
        pointer-events: none;
    }
    .scan-line {
        position: absolute; left: 6%; right: 6%; height: 2px; z-index: 5;
        background: linear-gradient(90deg, transparent, rgba(103,232,249,.92), transparent);
        animation: scan 4.8s ease-in-out infinite;
        box-shadow: 0 0 22px rgba(103,232,249,.7);
        border-radius: 2px;
    }
    @keyframes scan {
        0%, 100% { top: 8%; opacity:.15; }
        50% { top: 86%; opacity:.9; }
    }
    /* 数据节点 */
    .node {
        position: absolute; z-index: 3;
        min-width: 130px; max-width: 170px;
        padding: .6rem .7rem;
        border-radius: 16px;
        border: 1px solid rgba(125,211,252,.28);
        background: rgba(7, 24, 43, .78);
        box-shadow: 0 14px 38px rgba(0,0,0,.26), inset 0 0 24px rgba(34,211,238,.06);
        backdrop-filter: blur(14px);
        cursor: pointer;
        transition: all .3s ease;
    }
    .node:hover {
        border-color: rgba(34,211,238,.55);
        box-shadow: 0 18px 48px rgba(0,0,0,.34), inset 0 0 36px rgba(34,211,238,.14);
        transform: translateY(-2px);
    }
    .node::after {
        content: "";
        position: absolute; width: 8px; height: 8px; border-radius: 50%;
        background: #67e8f9; box-shadow: 0 0 18px #22d3ee;
        animation: nodePulse 2.4s ease-in-out infinite;
    }
    @keyframes nodePulse {
        0%,100% { box-shadow: 0 0 18px #22d3ee; }
        50% { box-shadow: 0 0 30px #22d3ee, 0 0 44px rgba(34,211,238,.4); }
    }
    .node .n-icon { font-size:1.1rem; display:inline-block; margin-right:4px; vertical-align:middle; }
    .node .n-label { color:#9cecff !important; font-size:.7rem; font-weight:850; }
    .node .n-value { color:#ffffff !important; font-size:1.2rem; font-weight:950; line-height:1.2; }
    .node .n-note { color:#9fbfd0 !important; font-size:.68rem; margin-top:2px; }

    /* 四个节点精确锚定人体部位 */
    .node.brain  { left: 3%; top: 2%; }           /* 头部上方 */
    .node.brain::after  { right:-34px; top:38px; }
    .node.heart  { left: 2%; top: 36%; }           /* 心脏左侧 */
    .node.heart::after  { right:-34px; top:36px; background:#f7b88b; box-shadow:0 0 20px #f7b88b; }
    .node.lungs  { right: 2%; top: 30%; }          /* 呼吸右上 */
    .node.lungs::after  { left:-34px; top:36px; background:#7dd3fc; box-shadow:0 0 20px #7dd3fc; }
    .node.legs   { right: 3%; bottom: 8%; }        /* 下肢右下 */
    .node.legs::after   { left:-34px; top:32px; background:#ffd4b8; box-shadow:0 0 20px #ffd4b8; }

    @media (max-width: 980px) {
        .body-stage { min-height: 580px; }
        .body-silhouette { width: 70px; height: 200px; }
        .node { left: auto !important; right: auto !important; min-width: 110px; max-width: 150px; padding: .45rem .55rem; }
        .node.brain { left: 2%; top: 2%; }
        .node.heart { left: 2%; top: 34%; }
        .node.lungs { right: 2%; top: 28%; }
        .node.legs  { right: 2%; bottom: 4%; }
    }
    .stButton > button {
        border-radius: 999px !important;
        min-height: 2.55rem !important;
        background: linear-gradient(135deg, rgba(42, 55, 72, .94), rgba(86, 61, 55, .76)) !important;
        border: 1px solid rgba(142,202,230,.24) !important;
        color: var(--cc-text) !important;
        font-weight: 850 !important;
        box-shadow: 0 12px 28px rgba(0,0,0,.22) !important;
    }
    /* 持续时间快捷按钮 --- 缩小 */
    [data-testid="stVerticalBlock"] button[kind="secondary"] {
        min-height: 1.85rem !important;
        padding: .2rem .5rem !important;
        font-size: .74rem !important;
        font-weight: 700 !important;
        border-radius: 14px !important;
    }
    .stButton > button:hover {
        border-color: rgba(247, 184, 139, .58) !important;
        box-shadow: 0 0 0 4px rgba(247,184,139,.10), 0 16px 36px rgba(0,0,0,.26) !important;
    }
    .stTextInput input, .stTextArea textarea, .stNumberInput input,
    .stSelectbox > div > div, .stMultiSelect > div > div {
        background: rgba(12, 17, 25, .78) !important;
        border: 1px solid rgba(142, 202, 230, .22) !important;
        color: #ecfeff !important;
        border-radius: 14px !important;
    }
    .stTextArea textarea {
        min-height: 132px !important;
    }
    [class*="st-key-diag_card_symptom"] .stTextArea textarea {
        min-height: 220px !important;
        padding-bottom: .85rem !important;
        line-height: 1.56 !important;
        resize: vertical !important;
    }
    [class*="st-key-diag_card_checkup"] .stTextArea textarea {
        min-height: 86px !important;
    }
    .symptom-hint-line {
        position: relative;
        z-index: 3;
        margin: .45rem .05rem .1rem;
        padding: .58rem .72rem;
        border: 1px solid rgba(142,202,230,.16);
        color: rgba(207, 250, 254, .78) !important;
        font-size: .76rem;
        line-height: 1.55;
        max-width: 100%;
        max-height: none;
        overflow: visible;
        pointer-events: auto;
        background: linear-gradient(135deg, rgba(18, 23, 34, .74), rgba(36, 27, 31, .62));
        border-radius: 12px;
    }
    .doctor-resource-list li {
        margin-bottom: .55rem;
    }
    .doctor-resource-list span {
        color: rgba(207,250,254,.68) !important;
        font-size: .74rem;
        line-height: 1.5;
    }
    .record-list {
        max-height: 55vh;
        overflow-y: auto;
        padding-right: 4px;
    }
    .record-list::-webkit-scrollbar {
        width: 5px;
    }
    .record-list::-webkit-scrollbar-thumb {
        background: rgba(125,211,252,.25);
        border-radius: 3px;
    }
    [data-testid="stChatMessage"] > div:first-child {
        background: rgba(14, 40, 66, .68) !important;
        border: 1px solid rgba(125, 211, 252, .18) !important;
        border-radius: 20px !important;
    }
    @media (max-width: 980px) {
        .grid-3, .grid-4 { grid-template-columns: 1fr; }
    }
    /* ── 文献引用 / 临床试验 / 表型 / 免责声明 ── */
    .lit-card, .trial-card {
        padding: .65rem .85rem;
        border-radius: 14px;
        background: rgba(16, 21, 31, .58);
        border: 1px solid rgba(142, 202, 230, .16);
        margin-bottom: .5rem;
    }
    .lit-card .lit-title, .trial-card .trial-title {
        font-weight: 800;
        font-size: .85rem;
        color: #dffcff;
        margin-bottom: .2rem;
    }
    .lit-card .lit-source, .trial-card .trial-meta {
        font-size: .72rem;
        color: rgba(159, 191, 208, .82);
        margin-bottom: .2rem;
    }
    .lit-card .lit-excerpt {
        font-size: .74rem;
        color: rgba(189, 247, 255, .78);
        line-height: 1.45;
    }
    .lit-card a, .trial-card a {
        color: #67e8f9;
        font-size: .72rem;
        text-decoration: underline;
    }
    .phenotype-section {
        margin-bottom: .45rem;
    }
    .phenotype-section .pheno-label {
        font-weight: 800;
        font-size: .72rem;
        color: rgba(125, 211, 252, .78);
        margin-bottom: .15rem;
    }
    .disclaimer-footer {
        margin-top: .82rem;
        padding: .6rem .78rem;
        border-radius: 12px;
        background: #fff8ed;
        border: 1px solid #ead5b8;
        font-size: .875rem;
        color: #5b3d1f;
        line-height: 1.65;
        overflow-wrap: anywhere;
    }
    .section-divider {
        margin: 1rem 0 .5rem;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(125, 211, 252, .22), transparent);
    }
    /* ── 工作台配色统一：匹配主界面 Liquid Ether ── */
    .stApp {
        background:
            radial-gradient(ellipse at 18% 76%, rgba(56, 189, 248, .18), transparent 34%),
            radial-gradient(ellipse at 52% 34%, rgba(125, 211, 252, .12), transparent 28%),
            radial-gradient(ellipse at 86% 14%, rgba(247, 184, 139, .11), transparent 32%),
            linear-gradient(135deg, var(--cc-bg0) 0%, var(--cc-bg1) 52%, #04070c 100%) !important;
    }
    .stApp::before {
        background:
            radial-gradient(ellipse at 24% 64%, rgba(56, 189, 248, .14), transparent 35%),
            radial-gradient(ellipse at 58% 38%, rgba(125, 211, 252, .10), transparent 30%),
            conic-gradient(from 210deg at 46% 50%, transparent, rgba(125, 211, 252, .10), transparent 34%, rgba(247, 184, 139, .10), transparent 64%);
        filter: blur(22px) saturate(1.08);
    }
    .stApp::after {
        background:
            linear-gradient(115deg, transparent 0%, rgba(255,255,255,.052) 35%, transparent 50%),
            radial-gradient(ellipse at 46% 45%, rgba(186,230,253,.13), transparent 36%);
        filter: blur(20px);
    }
    section[data-testid="stSidebar"] {
        background:
            radial-gradient(circle at 24% 0%, rgba(125, 211, 252, .16), transparent 32%),
            linear-gradient(180deg, rgba(5, 12, 22, .96), rgba(8, 20, 34, .92)) !important;
        border-right: 1px solid var(--cc-line) !important;
    }
    .sidebar-brand,
    .side-vital,
    section[data-testid="stSidebar"] [data-testid="stExpander"],
    section[data-testid="stSidebar"] .stButton > button,
    [class*="st-key-sidebar_focus_"] button {
        background:
            radial-gradient(circle at 18% 10%, rgba(125, 211, 252, .13), transparent 34%),
            linear-gradient(145deg, rgba(10, 30, 48, .74), rgba(5, 13, 24, .58)) !important;
        border-color: rgba(126, 214, 255, .18) !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"],
    [class*="st-key-sidebar_focus_"] button[kind="primary"] {
        background:
            linear-gradient(135deg, rgba(56, 189, 248, .24), rgba(247, 184, 139, .17)) !important;
        border-color: rgba(126, 214, 255, .42) !important;
        box-shadow: 0 10px 30px rgba(56, 189, 248, .10) !important;
    }
    .sidebar-brand .mark,
    .sidebar-section-title,
    .brand-kicker,
    .metric-label {
        color: var(--cc-cyan) !important;
    }
    .command-shell,
    .glass-card,
    .result-overview,
    .condition-card,
    .knowledge-card,
    .alert-card,
    .history-card,
    .lit-card,
    .trial-card,
    [data-testid="stChatMessage"] > div:first-child,
    [class*="st-key-diag_card_"],
    [class*="st-key-chat_shell"],
    [class*="st-key-records_shell"],
    [class*="st-key-health_alert_card"],
    [class*="st-key-exercise_analysis_card"] {
        border-color: rgba(126, 214, 255, .18) !important;
        background:
            radial-gradient(circle at 92% 0%, rgba(247, 184, 139, .10), transparent 28%),
            radial-gradient(circle at 9% 10%, rgba(125, 211, 252, .12), transparent 34%),
            linear-gradient(145deg, rgba(10, 25, 42, .86), rgba(5, 13, 24, .72)) !important;
        box-shadow: 0 18px 48px rgba(0,0,0,.24), inset 0 1px 0 rgba(255,255,255,.06) !important;
    }
    .glass-card.soft,
    .stream-answer,
    .status-pill,
    .chip {
        border-color: rgba(126, 214, 255, .20) !important;
        background: rgba(7, 21, 34, .62) !important;
    }
    .section-label .section-index,
    .stream-bar span {
        background: linear-gradient(90deg, #38bdf8, #7dd3fc, #f7b88b) !important;
    }
    .section-label .section-title {
        background: transparent !important;
        border: 0 !important;
        box-shadow: none !important;
        color: #f8feff !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, rgba(10, 31, 48, .94), rgba(31, 42, 52, .76)) !important;
        border-color: rgba(126, 214, 255, .24) !important;
        color: var(--cc-text) !important;
    }
    .stButton > button:hover {
        border-color: rgba(247, 184, 139, .58) !important;
        box-shadow: 0 0 0 4px rgba(247,184,139,.10), 0 16px 36px rgba(0,0,0,.26) !important;
    }
    .stTextInput input, .stTextArea textarea, .stNumberInput input,
    .stSelectbox > div > div, .stMultiSelect > div > div {
        background: rgba(5, 13, 24, .78) !important;
        border-color: rgba(126, 214, 255, .22) !important;
        color: #ecfeff !important;
    }
    .alert-card.active {
        border-color: rgba(247, 184, 139, .42) !important;
        background:
            radial-gradient(circle at 92% 12%, rgba(247,184,139,.18), transparent 28%),
            linear-gradient(145deg, rgba(42, 27, 18, .54), rgba(8, 20, 34, .64)) !important;
    }
    .alert-card .rule {
        color: #ffe6d2 !important;
    }
    .alert-card .desc {
        color: rgba(255, 223, 199, .78) !important;
    }
    .body-stage {
        background:
            radial-gradient(circle at 50% 48%, rgba(125,211,252,.18), transparent 36%),
            radial-gradient(ellipse at 82% 18%, rgba(247,184,139,.10), transparent 30%),
            radial-gradient(ellipse at 50% 50%, rgba(7, 25, 42, .94), rgba(4, 13, 24, .96)) !important;
        border-color: rgba(126, 214, 255, .24) !important;
    }
    .node.heart::after {
        background: #f7b88b !important;
        box-shadow: 0 0 20px #f7b88b !important;
    }
    .node.legs::after {
        background: #ffd4b8 !important;
        box-shadow: 0 0 20px #ffd4b8 !important;
    }
    /* ── Premium workspace refinement ── */
    :root {
        --cc-bg0: #060a10;
        --cc-bg1: #0a111b;
        --cc-bg2: #111c29;
        --cc-panel: rgba(14, 24, 36, .86);
        --cc-panel-strong: rgba(15, 27, 41, .96);
        --cc-line: rgba(151, 196, 216, .14);
        --cc-line-strong: rgba(128, 205, 234, .30);
        --cc-text: #f4f8fb;
        --cc-muted: rgba(190, 211, 221, .68);
        --cc-cyan: #78cae8;
        --cc-warm: #d7a67f;
    }
    html, body, [class*="css"] {
        font-family: Inter, "SF Pro Display", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif !important;
        -webkit-font-smoothing: antialiased;
        text-rendering: optimizeLegibility;
    }
    .stApp {
        background:
            radial-gradient(circle at 74% -8%, rgba(70, 142, 172, .13), transparent 30%),
            radial-gradient(circle at 18% 92%, rgba(54, 91, 125, .12), transparent 32%),
            linear-gradient(145deg, #060a10 0%, #09111b 48%, #070b12 100%) !important;
    }
    .stApp::before {
        background:
            linear-gradient(rgba(130, 180, 202, .025) 1px, transparent 1px),
            linear-gradient(90deg, rgba(130, 180, 202, .025) 1px, transparent 1px) !important;
        background-size: 56px 56px !important;
        filter: none !important;
        opacity: .55 !important;
        animation: none !important;
        mask-image: linear-gradient(to bottom, rgba(0,0,0,.68), transparent 86%);
    }
    .stApp::after {
        background: radial-gradient(circle at 50% 0%, rgba(121, 202, 232, .07), transparent 38%) !important;
        filter: none !important;
        opacity: 1 !important;
        animation: none !important;
    }
    .block-container {
        width: min(100%, 1480px) !important;
        max-width: 1480px !important;
        padding: 1.35rem 1.65rem 3.5rem !important;
    }
    [data-testid="stHorizontalBlock"] {
        gap: 1rem !important;
        align-items: stretch;
    }
    [data-testid="stVerticalBlock"] {
        gap: .72rem;
    }
    section[data-testid="stSidebar"] {
        min-width: 292px !important;
        width: 292px !important;
        background: rgba(8, 14, 23, .94) !important;
        border-right: 1px solid rgba(151, 196, 216, .12) !important;
        box-shadow: 20px 0 60px rgba(0, 0, 0, .22) !important;
        backdrop-filter: blur(30px) saturate(1.08) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        padding: 1.15rem 1rem 1.3rem !important;
    }
    .sidebar-brand {
        position: relative;
        border: 1px solid rgba(151, 196, 216, .14) !important;
        border-radius: 20px !important;
        padding: .95rem !important;
        margin-bottom: .8rem !important;
        background: linear-gradient(150deg, rgba(20, 36, 52, .92), rgba(11, 20, 31, .88)) !important;
        box-shadow: 0 16px 32px rgba(0,0,0,.18), inset 0 1px 0 rgba(255,255,255,.055) !important;
        overflow: hidden;
    }
    .sidebar-brand::after {
        content: "";
        position: absolute;
        width: 110px;
        height: 110px;
        right: -50px;
        top: -54px;
        border-radius: 50%;
        background: rgba(120, 202, 232, .11);
        filter: blur(2px);
    }
    .sidebar-brand-top {
        position: relative;
        z-index: 1;
        display: flex;
        align-items: center;
        gap: .5rem;
        color: #9edcf0 !important;
        font-size: .64rem;
        font-weight: 900;
        letter-spacing: .13em !important;
    }
    .brand-symbol {
        display: inline-grid;
        place-items: center;
        width: 22px;
        height: 22px;
        border: 1px solid rgba(158, 220, 240, .38);
        border-radius: 7px;
        color: #d8f5ff !important;
        background: rgba(120, 202, 232, .10);
        font-size: .88rem;
        letter-spacing: 0 !important;
    }
    .sidebar-brand .name {
        position: relative;
        z-index: 1;
        margin-top: .72rem !important;
        font-size: 1.22rem !important;
        letter-spacing: -.02em !important;
    }
    .sidebar-brand .desc {
        position: relative;
        z-index: 1;
        margin-top: .32rem !important;
        font-size: .7rem !important;
        color: rgba(190, 211, 221, .62) !important;
    }
    .sidebar-section-title {
        margin: .85rem .35rem .38rem !important;
        color: rgba(157, 190, 204, .62) !important;
        font-size: .61rem !important;
        font-weight: 850 !important;
        letter-spacing: .12em !important;
        text-transform: uppercase;
    }
    section[data-testid="stSidebar"] .stButton > button,
    [class*="st-key-sidebar_focus_"] button {
        min-height: 2.6rem !important;
        border: 1px solid transparent !important;
        border-radius: 12px !important;
        padding: .38rem .68rem !important;
        background: transparent !important;
        color: rgba(225, 237, 243, .82) !important;
        box-shadow: none !important;
        transition: background .18s ease, border-color .18s ease, color .18s ease !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover,
    [class*="st-key-sidebar_focus_"] button:hover {
        background: rgba(120, 202, 232, .075) !important;
        border-color: rgba(120, 202, 232, .12) !important;
        color: #f5fcff !important;
        transform: none !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"],
    [class*="st-key-sidebar_focus_"] button[kind="primary"] {
        background: linear-gradient(90deg, rgba(120, 202, 232, .16), rgba(120, 202, 232, .055)) !important;
        border-color: rgba(120, 202, 232, .25) !important;
        color: #effbff !important;
        box-shadow: inset 3px 0 0 #78cae8 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stExpander"] {
        border: 1px solid rgba(151, 196, 216, .11) !important;
        border-radius: 14px !important;
        background: rgba(16, 28, 41, .56) !important;
        box-shadow: none !important;
    }
    .side-vital {
        border-color: rgba(151, 196, 216, .11) !important;
        border-radius: 12px !important;
        padding: .58rem .62rem !important;
        background: rgba(16, 28, 41, .58) !important;
        box-shadow: none !important;
    }
    .side-vital .value {
        font-size: .98rem !important;
        font-variant-numeric: tabular-nums;
    }
    .page-head {
        position: relative;
        display: flex;
        align-items: flex-end;
        padding: .45rem .15rem 1.1rem !important;
        margin: 0 0 1.15rem !important;
        border-bottom: 1px solid rgba(151, 196, 216, .10);
    }
    .page-eyebrow {
        margin-bottom: .38rem;
        color: #78cae8 !important;
        font-size: .65rem;
        font-weight: 900;
        letter-spacing: .14em !important;
        text-transform: uppercase;
    }
    .page-head h2 {
        font-size: clamp(1.75rem, 2.4vw, 2.35rem) !important;
        font-weight: 880 !important;
        letter-spacing: -.035em !important;
    }
    .page-head .sub {
        max-width: 860px !important;
        margin-top: .4rem !important;
        color: rgba(190, 211, 221, .66) !important;
        font-size: .82rem !important;
        line-height: 1.58 !important;
    }
    .status-pill {
        position: relative;
        padding: .5rem .78rem .5rem 1.65rem !important;
        border-color: rgba(120, 202, 232, .18) !important;
        background: rgba(14, 26, 38, .72) !important;
        color: rgba(224, 242, 248, .82) !important;
        box-shadow: none !important;
        white-space: nowrap;
    }
    .status-pill::before {
        content: "";
        position: absolute;
        left: .72rem;
        top: 50%;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        transform: translateY(-50%);
        background: #78cae8;
        box-shadow: 0 0 0 4px rgba(120,202,232,.10);
    }
    [class*="st-key-diag_card_"],
    [class*="st-key-chat_shell"],
    [class*="st-key-records_shell"],
    [class*="st-key-health_alert_card"],
    [class*="st-key-exercise_analysis_card"],
    [class*="st-key-health_history_module"],
    .result-overview,
    .glass-card,
    .history-card,
    .knowledge-card,
    .condition-card,
    .lit-card,
    .trial-card {
        border-color: rgba(151, 196, 216, .13) !important;
        border-radius: 18px !important;
        background: linear-gradient(145deg, rgba(16, 28, 41, .90), rgba(10, 18, 28, .88)) !important;
        box-shadow: 0 18px 42px rgba(0,0,0,.18), inset 0 1px 0 rgba(255,255,255,.035) !important;
        backdrop-filter: blur(18px) saturate(1.04) !important;
    }
    [class*="st-key-diag_card_"],
    [class*="st-key-chat_shell"],
    [class*="st-key-records_shell"],
    [class*="st-key-exercise_analysis_card"],
    [class*="st-key-health_history_module"] {
        padding: 1.15rem 1.2rem !important;
        margin-bottom: 1rem !important;
    }
    .card-title {
        margin-bottom: .52rem !important;
        font-size: 1rem !important;
        font-weight: 850 !important;
        letter-spacing: -.012em !important;
    }
    .card-muted {
        color: rgba(190, 211, 221, .64) !important;
        line-height: 1.62 !important;
    }
    .metric-value {
        font-variant-numeric: tabular-nums;
        letter-spacing: -.035em !important;
    }
    .health-history-kpi,
    .stream-answer {
        border-color: rgba(151, 196, 216, .11) !important;
        background: rgba(9, 19, 29, .58) !important;
        box-shadow: none !important;
    }
    .health-history-kpi {
        border-radius: 13px !important;
        padding: .78rem .82rem !important;
    }
    .health-history-kpi .value {
        font-variant-numeric: tabular-nums;
        letter-spacing: -.02em !important;
    }
    [data-testid="stExpander"] {
        border: 1px solid rgba(151, 196, 216, .13) !important;
        border-radius: 15px !important;
        background: rgba(12, 23, 35, .66) !important;
        overflow: hidden;
    }
    [data-testid="stExpander"] summary {
        min-height: 3rem;
        font-weight: 820 !important;
    }
    .stTextInput input,
    .stTextArea textarea,
    .stNumberInput input,
    .stSelectbox > div > div,
    .stMultiSelect > div > div {
        min-height: 2.7rem !important;
        border: 1px solid rgba(151, 196, 216, .15) !important;
        border-radius: 12px !important;
        background: rgba(7, 15, 24, .78) !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,.025) !important;
    }
    .stTextInput input:focus,
    .stTextArea textarea:focus,
    .stNumberInput input:focus {
        border-color: rgba(120, 202, 232, .52) !important;
        box-shadow: 0 0 0 3px rgba(120,202,232,.08) !important;
    }
    .stButton > button {
        min-height: 2.65rem !important;
        border-radius: 12px !important;
        border: 1px solid rgba(151, 196, 216, .16) !important;
        background: rgba(16, 29, 42, .82) !important;
        box-shadow: none !important;
        font-weight: 820 !important;
        transition: transform .18s ease, border-color .18s ease, background .18s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        border-color: rgba(120, 202, 232, .38) !important;
        background: rgba(21, 38, 53, .92) !important;
        box-shadow: 0 12px 26px rgba(0,0,0,.16) !important;
    }
    .stButton > button[kind="primary"] {
        border-color: rgba(144, 216, 239, .52) !important;
        background: linear-gradient(135deg, #a8dff0, #78bad6) !important;
        color: #07131c !important;
        box-shadow: 0 12px 28px rgba(56, 150, 184, .16) !important;
    }
    [data-testid="stAlert"] {
        border: 1px solid rgba(151, 196, 216, .13) !important;
        border-radius: 14px !important;
        background: rgba(12, 24, 36, .72) !important;
    }
    [data-testid="stChatMessage"] > div:first-child {
        border-radius: 16px !important;
        border-color: rgba(151, 196, 216, .12) !important;
        background: rgba(13, 26, 39, .72) !important;
        box-shadow: none !important;
    }
    .chip {
        border-color: rgba(120, 202, 232, .18) !important;
        background: rgba(120, 202, 232, .075) !important;
        color: rgba(222, 245, 251, .88) !important;
    }
    * {
        scrollbar-width: thin;
        scrollbar-color: rgba(120,202,232,.24) transparent;
    }
    @media (max-width: 1100px) {
        .block-container { padding: 1rem 1rem 2.5rem !important; }
        section[data-testid="stSidebar"] { min-width: 268px !important; width: 268px !important; }
    }
    @media (max-width: 760px) {
        .block-container { padding: .8rem .72rem 2rem !important; }
        .page-head { display: block !important; padding-bottom: .9rem !important; }
        .status-pill { margin-top: .8rem; width: fit-content; }
        .health-history-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
        [data-testid="stHorizontalBlock"] { gap: .72rem !important; }
    }
    /*LANDING_CSS*/
    /*WORKSPACE_CSS*/
</style>
        """.replace("/*SIDEBAR_CSS*/", sidebar_css).replace("/*LANDING_CSS*/", landing_css).replace("/*WORKSPACE_CSS*/", workspace_css),
        unsafe_allow_html=True,
    )


def render_interface_style() -> None:
    """Shared visual tokens and controls, after the legacy page layout styles."""
    st.html(f'<style>{(ROOT / "assets" / "interface.css").read_text(encoding="utf-8")}</style>')


def _clear_user_session_data() -> None:
    """Remove user-specific state before login changes ownership."""
    clear_obsidian_session()
    for key in list(st.session_state):
        if key.startswith(("diag_", "account_")):
            st.session_state.pop(key, None)
    for key in (
        "local_knowledge",
        "main_chat_memory",
        ConversationMemory.STATE_KEY,
        "main_chat_flow",
        "main_chat_router",
        "main_chat_agent",
        "chat_img_upload",
        "auth_pending_delivery",
        "auth_challenge_id",
        "auth_code_expires_at",
        "auth_resend_at",
        "medical_ai_consent_checked",
        "delete_account_health_confirm",
        "exercise_ai_consent_checked",
        "watch_analysis_period",
        "watch_analysis_metric",
        "sync_custom_pairing_input",
        "sync_custom_pairing_value",
        "sync_custom_pairing_owner",
        "sync_pairing_notice",
    ):
        st.session_state.pop(key, None)
    st.session_state.diagnosis_records = []
    st.session_state.diagnosis_result = None
    st.session_state.diagnosis_job = None
    st.session_state.chat_job = None
    st.session_state.exercise_analysis_job = None
    st.session_state.exercise_analysis_result = ""
    st.session_state.exercise_analysis_fingerprint = ""
    st.session_state.exercise_ai_consent = False
    st.session_state.medical_ai_consent = False


def _complete_email_login(email: str) -> bool:
    normalized = normalize_email(email)
    owner_key = _auth_user_key(normalized)
    try:
        record_web_user_audit(
            owner_key,
            "privacy_consent_accepted",
            policy_version=PRIVACY_POLICY_VERSION,
        )
    except (OSError, ValueError):
        return False
    _clear_user_session_data()
    st.session_state.authenticated = True
    st.session_state.auth_email = normalized
    st.session_state.auth_user_key = owner_key
    st.session_state.sync_delete_confirm = False
    st.session_state.active_module = "仪表盘"
    _restore_account_memory()
    st.query_params.clear()
    return True


def _logout_current_user(*, force: bool = False) -> None:
    if st.session_state.get("active_module") == "病情诊断":
        _capture_diagnosis_form()
    if not force:
        saved = _save_account_memory()
        if not saved and st.session_state.get("account_memory_loaded"):
            st.session_state.account_logout_pending = True
            return
    _clear_user_session_data()
    st.session_state.authenticated = False
    st.session_state.auth_email = ""
    st.session_state.auth_user_key = ""
    st.session_state.auth_terms_accepted = False
    st.session_state.auth_email_input = ""
    st.session_state.auth_code_input = ""
    st.query_params.clear()


def render_email_login() -> None:
    try:
        service = get_email_auth_service()
    except (AuthStoreError, ValueError):
        service = None

    st.markdown(
        """
<style>
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(circle at 18% 16%, rgba(255,255,255,.17), transparent 30%),
    radial-gradient(circle at 82% 78%, rgba(91,72,104,.11), transparent 30%),
    linear-gradient(145deg, #a79fab 0%, #9d95a4 50%, #958c9c 100%) !important;
}
.block-container {
  width: 100% !important;
  max-width: none !important;
  padding: 0 !important;
  margin: 0 !important;
}
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main,
[data-testid="stMainBlockContainer"] {
  min-height: 100vh !important;
}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
  gap: 0 !important;
}
[data-testid="stHorizontalBlock"] {
  min-height: 100vh !important;
  align-items: stretch !important;
  gap: 0 !important;
}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
  min-width: 0 !important;
}
[class*="st-key-auth_shell"],
[class*="st-key-auth_preview_shell"] {
  width: 100% !important;
  min-height: 100vh !important;
  height: 100vh !important;
}
[class*="st-key-auth_shell"] {
  border: 0 !important;
  border-radius: 0 !important;
  padding: clamp(2.5rem, 9vh, 6rem) clamp(2rem, 5vw, 5rem);
  margin: 0 !important;
  background:
    radial-gradient(circle at 90% 4%, rgba(244,233,247,.20), transparent 27%),
    radial-gradient(circle at 96% 86%, rgba(220,184,153,.12), transparent 32%),
    linear-gradient(150deg, #8e8492 0%, #867b8b 56%, #7e7383 100%);
  box-shadow: -22px 0 56px rgba(70, 58, 78, .07) !important;
}
[class*="st-key-auth_preview_shell"] {
  overflow: hidden !important;
  background:
    radial-gradient(circle at 18% 16%, rgba(255,255,255,.18), transparent 30%),
    radial-gradient(circle at 82% 84%, rgba(203,171,148,.10), transparent 30%),
    linear-gradient(145deg, #a79fab, #988f9f) !important;
}
[class*="st-key-auth_preview_shell"] [data-testid="element-container"] {
  min-height: 100vh !important;
  height: 100vh !important;
  margin: 0 !important;
  padding: 0 !important;
  background: transparent !important;
}
[class*="st-key-auth_preview_shell"] [data-testid="stIFrame"],
[class*="st-key-auth_preview_shell"] iframe {
  display: block !important;
  width: 100% !important;
  height: 100vh !important;
  min-height: 100vh !important;
  border: 0 !important;
  border-radius: 0 !important;
}
.auth-card-title {
  color: #fbf8fc;
  font-size: 1.55rem;
  font-weight: 900;
  letter-spacing: -.035em;
  margin-bottom: .32rem;
}
.auth-card-title::before {
  content: "CC";
  display: grid;
  place-items: center;
  width: 38px;
  height: 38px;
  margin-bottom: 1.15rem;
  border-radius: 12px;
  background: #f6f1f5;
  color: #352c3d;
  font-size: .72rem;
  font-weight: 950;
  letter-spacing: 0;
  box-shadow: 0 10px 26px rgba(16,10,19,.18);
}
.auth-card-sub {
  color: rgba(232, 223, 235, .62);
  font-size: .82rem;
  line-height: 1.65;
  margin-bottom: 1.25rem;
}
.auth-security {
  color: rgba(226, 216, 229, .52);
  font-size: .72rem;
  line-height: 1.65;
  margin-top: .9rem;
}
[class*="st-key-auth_shell"] label,
[class*="st-key-auth_shell"] [data-testid="stWidgetLabel"] {
  color: rgba(246, 240, 247, .82) !important;
  font-weight: 760 !important;
}
[class*="st-key-auth_shell"] [data-testid="stHorizontalBlock"] {
  min-height: 0 !important;
  height: auto !important;
  align-items: flex-end !important;
  gap: .65rem !important;
}
[class*="st-key-auth_shell"] [data-testid="stHorizontalBlock"]:has(div[class*="st-key-auth_code_input"]) {
  margin-bottom: 1.1rem !important;
}
[class*="st-key-auth_shell"] [data-testid="element-container"] {
  min-height: 0 !important;
  height: auto !important;
  background: transparent !important;
}
[class*="st-key-auth_shell"] [data-baseweb="input"] {
  min-height: 3rem !important;
  border: 1px solid rgba(255,255,255,.11) !important;
  border-radius: 14px !important;
  background: #f5f0f4 !important;
  box-shadow: 0 8px 20px rgba(18,11,21,.08) !important;
  overflow: hidden !important;
}
[class*="st-key-auth_shell"] .stTextInput input {
  background: transparent !important;
  color: #352c3d !important;
  -webkit-text-fill-color: #352c3d !important;
  caret-color: #765d7c !important;
}
[class*="st-key-auth_shell"] .stTextInput input::placeholder {
  color: rgba(53,44,61,.38) !important;
}
[class*="st-key-auth_shell"] [data-baseweb="input"]:focus-within {
  border-color: rgba(235,225,238,.52) !important;
  box-shadow: 0 0 0 4px rgba(225,211,230,.09) !important;
}
div[class*="st-key-auth_email_input"] [data-baseweb="input"],
div[class*="st-key-auth_code_input"] [data-baseweb="input"] {
  border: 1px solid rgba(73,58,80,.16) !important;
  background: #f7f3f1 !important;
  box-shadow: 0 8px 20px rgba(18,11,21,.09) !important;
}
div[class*="st-key-auth_email_input"] input,
div[class*="st-key-auth_code_input"] input {
  background: transparent !important;
  color: #302936 !important;
  -webkit-text-fill-color: #302936 !important;
  caret-color: #765d7c !important;
  opacity: 1 !important;
}
div[class*="st-key-auth_email_input"] input::placeholder,
div[class*="st-key-auth_code_input"] input::placeholder {
  color: rgba(48,41,54,.42) !important;
  -webkit-text-fill-color: rgba(48,41,54,.42) !important;
  opacity: 1 !important;
}
div[class*="st-key-auth_email_input"] input:-webkit-autofill,
div[class*="st-key-auth_code_input"] input:-webkit-autofill {
  -webkit-text-fill-color: #302936 !important;
  -webkit-box-shadow: 0 0 0 1000px #f7f3f1 inset !important;
  box-shadow: 0 0 0 1000px #f7f3f1 inset !important;
}
div[class*="st-key-auth_send_code"] button {
  min-height: 3rem !important;
  border: 1px solid rgba(255,255,255,.11) !important;
  border-radius: 14px !important;
  background: rgba(255,255,255,.075) !important;
  color: #f7f2f8 !important;
  box-shadow: none !important;
}
div[class*="st-key-auth_send_code"] button:hover {
  border-color: rgba(255,255,255,.26) !important;
  background: rgba(255,255,255,.12) !important;
  transform: translateY(-1px) !important;
}
div[class*="st-key-auth_login_button"] button[kind="primary"] {
  min-height: 3.15rem !important;
  border: 1px solid rgba(255,255,255,.76) !important;
  border-radius: 14px !important;
  background: #f5eff4 !important;
  color: #352c3d !important;
  box-shadow: 0 14px 30px rgba(18,11,21,.20) !important;
}
div[class*="st-key-auth_login_button"] button[kind="primary"]:hover {
  border-color: #fff !important;
  background: #fffafd !important;
  box-shadow: 0 18px 36px rgba(18,11,21,.24) !important;
  transform: translateY(-1px) !important;
}
div[class*="st-key-auth_login_button"] button[kind="primary"] * {
  color: #352c3d !important;
}
div[class*="st-key-auth_login_button"] {
  margin-top: .35rem !important;
  padding-top: .15rem !important;
}
html body div[class*="st-key-auth_email_input"] div[data-baseweb="input"],
html body div[class*="st-key-auth_code_input"] div[data-baseweb="input"] {
  color-scheme: light !important;
  border-color: rgba(73,58,80,.16) !important;
  background-color: #f7f3f1 !important;
  background-image: none !important;
}
html body div[class*="st-key-auth_email_input"] input,
html body div[class*="st-key-auth_code_input"] input {
  color: #302936 !important;
  -webkit-text-fill-color: #302936 !important;
  background: transparent !important;
}
[class*="st-key-auth_shell"] [data-testid="stAlert"] {
  border: 1px solid rgba(255,255,255,.10) !important;
  border-radius: 14px !important;
  background: rgba(255,255,255,.065) !important;
  color: #f7f1f8 !important;
}
@media (max-width: 760px) {
  [data-testid="stHorizontalBlock"] {
    min-height: auto !important;
  }
  [data-testid="stColumn"]:has([class*="st-key-auth_preview_shell"]) {
    display: none !important;
  }
  [data-testid="stColumn"]:has([class*="st-key-auth_shell"]) {
    width: 100% !important;
    min-width: 100% !important;
    flex: 1 1 100% !important;
  }
  [class*="st-key-auth_shell"] {
    width: 100% !important;
    min-height: 100svh !important;
    height: auto !important;
    padding: 3rem 1.25rem;
  }
  [class*="st-key-auth_preview_shell"],
  [class*="st-key-auth_preview_shell"] [data-testid="stIFrame"],
  [class*="st-key-auth_preview_shell"] iframe {
    min-height: 100svh !important;
    height: 100svh !important;
  }
}

/* Login refresh: quiet blue-grey surfaces with a single teal action. */
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(circle at 6% 4%, rgba(255,255,255,.78), transparent 30%),
    radial-gradient(circle at 94% 92%, rgba(107,166,180,.14), transparent 36%),
    linear-gradient(135deg, #e2ebef 0%, #d9e3e8 52%, #d1dde3 100%) !important;
}
[class*="st-key-auth_preview_shell"] {
  border-right: 1px solid rgba(37,72,91,.10) !important;
  background:
    radial-gradient(circle at 18% 12%, rgba(255,255,255,.55), transparent 34%),
    radial-gradient(circle at 80% 88%, rgba(102,163,176,.18), transparent 42%),
    linear-gradient(145deg, #dbe8ed 0%, #d4e1e6 54%, #cbdbe1 100%) !important;
}
[class*="st-key-auth_shell"] {
  display: flex !important;
  align-items: center !important;
  border-left: 0 !important;
  background:
    radial-gradient(circle at 90% 9%, rgba(255,255,255,.86), transparent 34%),
    linear-gradient(155deg, #f1f5f7 0%, #e9f0f3 56%, #e1ebef 100%) !important;
  box-shadow: inset 18px 0 40px rgba(35,72,88,.035) !important;
  padding: clamp(2rem, 7vh, 5rem) clamp(1.25rem, 5vw, 5.5rem) !important;
}
[class*="st-key-auth_shell"] > [data-testid="stVerticalBlock"] {
  width: min(100%, 500px) !important;
  margin: 0 auto !important;
  padding: clamp(1.6rem, 4vw, 2.65rem) !important;
  border: 1px solid rgba(64,104,122,.13) !important;
  border-radius: 28px !important;
  background: rgba(255,255,255,.76) !important;
  box-shadow: 0 24px 70px rgba(47,79,94,.13), inset 0 1px 0 rgba(255,255,255,.88) !important;
  backdrop-filter: blur(16px) !important;
}
.auth-card-title {
  color: #193448 !important;
  font-size: clamp(1.65rem, 2.4vw, 2.1rem) !important;
  letter-spacing: -.045em !important;
  margin-bottom: .45rem !important;
}
.auth-card-title::before {
  width: 44px !important;
  height: 44px !important;
  margin-bottom: 1.25rem !important;
  border-radius: 15px !important;
  background: #193f53 !important;
  color: #f3fbfd !important;
  box-shadow: 0 12px 25px rgba(25,63,83,.20) !important;
}
.auth-card-sub {
  color: #607787 !important;
  margin-bottom: 1.55rem !important;
}
.auth-security {
  color: #6d8390 !important;
  margin-top: 1.1rem !important;
}
[class*="st-key-auth_shell"] label,
[class*="st-key-auth_shell"] [data-testid="stWidgetLabel"],
[class*="st-key-auth_shell"] [data-testid="stWidgetLabel"] p {
  color: #18384b !important;
  -webkit-text-fill-color: #18384b !important;
  font-size: .88rem !important;
  font-weight: 900 !important;
}
[class*="st-key-auth_shell"] [data-testid="stHorizontalBlock"] {
  gap: .75rem !important;
}
[class*="st-key-auth_shell"] [data-baseweb="input"],
[class*="st-key-auth_shell"] input[aria-label="邮箱"],
[class*="st-key-auth_shell"] input[aria-label="验证码"] {
  min-height: 3.25rem !important;
  border: 1px solid #aac1cb !important;
  border-radius: 15px !important;
  background: #ffffff !important;
  color-scheme: light !important;
  box-shadow: 0 8px 20px rgba(38,72,87,.07) !important;
}
[class*="st-key-auth_shell"] input[aria-label="邮箱"],
[class*="st-key-auth_shell"] input[aria-label="验证码"],
div[class*="st-key-auth_email_input"] input,
div[class*="st-key-auth_code_input"] input {
  background: #ffffff !important;
  color: #142b3c !important;
  -webkit-text-fill-color: #142b3c !important;
  caret-color: #1f7d8b !important;
  opacity: 1 !important;
}
[class*="st-key-auth_shell"] input[aria-label="邮箱"]::placeholder,
[class*="st-key-auth_shell"] input[aria-label="验证码"]::placeholder,
div[class*="st-key-auth_email_input"] input::placeholder,
div[class*="st-key-auth_code_input"] input::placeholder {
  color: #75909e !important;
  -webkit-text-fill-color: #75909e !important;
  opacity: 1 !important;
}
[class*="st-key-auth_shell"] [data-baseweb="input"]:focus-within {
  border-color: #2f8493 !important;
  box-shadow: 0 0 0 4px rgba(47,132,147,.14), 0 8px 20px rgba(38,72,87,.08) !important;
}
div[class*="st-key-auth_send_code"] button {
  min-height: 3.25rem !important;
  border: 1px solid #a5c0ca !important;
  border-radius: 15px !important;
  background: #e5f0f3 !important;
  color: #285467 !important;
  -webkit-text-fill-color: #285467 !important;
  box-shadow: none !important;
}
div[class*="st-key-auth_send_code"] button * {
  color: #285467 !important;
  -webkit-text-fill-color: #285467 !important;
}
div[class*="st-key-auth_send_code"] button:hover {
  border-color: #5aa7b2 !important;
  background: #d7ebef !important;
  color: #1e4b5d !important;
}
div[class*="st-key-auth_login_button"] {
  margin-top: .6rem !important;
  padding-top: .25rem !important;
}
div[class*="st-key-auth_login_button"] button[kind="primary"] {
  min-height: 3.4rem !important;
  border: 1px solid #277888 !important;
  border-radius: 15px !important;
  background: linear-gradient(135deg, #2c7f8d 0%, #276b7d 100%) !important;
  color: #f7feff !important;
  box-shadow: 0 14px 28px rgba(39,107,125,.24) !important;
}
div[class*="st-key-auth_login_button"] button[kind="primary"] * {
  color: #f7feff !important;
}
div[class*="st-key-auth_login_button"] button[kind="primary"]:hover {
  border-color: #1e6272 !important;
  background: linear-gradient(135deg, #287585 0%, #1f6071 100%) !important;
  box-shadow: 0 18px 34px rgba(39,107,125,.30) !important;
  transform: translateY(-1px) !important;
}
.auth-legal-consent {
  margin: .1rem 0 0 !important;
  color: #526f7c !important;
  font-size: .86rem !important;
  line-height: 1.6 !important;
  text-align: left !important;
}
.auth-legal-consent a {
  color: #167fbd !important;
  -webkit-text-fill-color: #167fbd !important;
  font-weight: 720 !important;
  text-decoration: none !important;
}
.auth-legal-consent a:hover {
  color: #0d679d !important;
  -webkit-text-fill-color: #0d679d !important;
  text-decoration: underline !important;
  text-underline-offset: 3px !important;
}
div.st-key-auth_legal_consent_row {
  margin: .55rem 2px .15rem !important;
}
div.st-key-auth_legal_consent_row [data-testid="stHorizontalBlock"] {
  align-items: center !important;
  gap: .3rem !important;
}
div.st-key-auth_legal_consent_row [data-testid="stColumn"]:first-child {
  min-width: 1.45rem !important;
  width: 1.45rem !important;
  flex: 0 0 1.45rem !important;
}
div.st-key-auth_legal_consent_row .stCheckbox {
  margin: 0 !important;
}
div.st-key-auth_legal_consent_row .stCheckbox label {
  padding: 0 !important;
}
[class*="st-key-auth_shell"] [data-testid="stAlert"] {
  border: 1px solid rgba(59,128,144,.18) !important;
  border-radius: 14px !important;
  background: #e8f3f5 !important;
  color: #285467 !important;
}
[class*="st-key-auth_shell"] [data-testid="stAlert"] *,
[class*="st-key-auth_shell"] [data-testid="stAlert"] p,
[class*="st-key-auth_shell"] [data-testid="stAlert"] span {
  color: #1d5060 !important;
  -webkit-text-fill-color: #1d5060 !important;
}
@media (max-width: 760px) {
  [class*="st-key-auth_shell"] > [data-testid="stVerticalBlock"] {
    border-radius: 22px !important;
  }
}
</style>
        """,
        unsafe_allow_html=True,
    )

    render_interface_style()
    preview_col, form_col = st.columns([1.12, .88], gap=None)
    with preview_col:
        with st.container(key="auth_preview_shell"):
            render_landing()

    with form_col:
        with st.container(key="auth_shell"):
            st.markdown(
                '<div class="auth-card-title">邮箱登录</div>'
                '<div class="auth-card-sub">欢迎来到 CCare，开始照顾自己的每一天。<br>新邮箱验证后即可使用。</div>',
                unsafe_allow_html=True,
            )
            with st.form("auth_email_form", border=False, enter_to_submit=False):
                email = st.text_input(
                    "邮箱",
                    placeholder="请输入邮箱地址",
                    key="auth_email_input",
                    disabled=service is None,
                    max_chars=254,
                )
                code_col, send_col = st.columns([1.15, .85])
                with code_col:
                    code = st.text_input(
                        "验证码",
                        placeholder="6 位数字",
                        key="auth_code_input",
                        disabled=service is None,
                        max_chars=6,
                    )
                with send_col:
                    send_clicked = st.form_submit_button(
                        "获取验证码", key="auth_send_code", use_container_width=True,
                        disabled=service is None,
                    )

                login_clicked = st.form_submit_button(
                    "验证并登录", key="auth_login_button", type="primary", use_container_width=True,
                    disabled=service is None,
                )
                notice = st.empty()
                with st.container(key="auth_legal_consent_row"):
                    consent_col, legal_text_col = st.columns([0.06, 0.94])
                    with consent_col:
                        terms_accepted = st.checkbox(
                            "同意服务协议与隐私保护指引",
                            key="auth_terms_accepted",
                            label_visibility="collapsed",
                        )
                    with legal_text_col:
                        st.markdown(
                            '<div class="auth-legal-consent">验证并登录即表示你已阅读并同意 '
                            '<a href="?legal=service" target="_self">服务协议</a> 和 '
                            '<a href="?legal=privacy" target="_self">隐私保护指引</a>'
                            "</div>",
                            unsafe_allow_html=True,
                        )

            if service is None:
                notice.info("登录暂未启用。请管理员按 DEPLOYMENT.md 配置 Supabase 和验证码邮件服务。")
                return

            normalized_email = email.strip().casefold()
            delivery_email, delivery, sent_at = st.session_state.get("auth_pending_delivery", ("", None, 0.0))
            if delivery and (
                delivery_email != normalized_email or time.time() >= sent_at + delivery.expires_in_seconds
            ):
                delivery = None

            # Render all controls before waiting on the verification store or mail provider.
            if login_clicked:
                if not terms_accepted:
                    notice.warning("请先勾选“同意服务协议与隐私保护指引”，再验证登录。")
                    return
                challenge_id = delivery.challenge_id if delivery else ""
                notice.info("正在校验验证码，请稍候…")
                result = service.verify_code(challenge_id, email, code)
                if not result.ok:
                    notice.error(result.message)
                elif _complete_email_login(email):
                    st.rerun()
                else:
                    notice.error("无法保存隐私同意记录，本次未登录。请稍后重新获取验证码。")
                return

            if send_clicked:
                notice.info("正在向邮箱发送验证码。邮件服务器响应可能需要几十秒，请稍候…")
                try:
                    delivery = service.request_code(email)
                except (ValueError, EmailAuthError) as exc:
                    notice.error(str(exc))
                    return
                st.session_state.auth_pending_delivery = (normalized_email, delivery, time.time())

            if delivery:
                notice.success(
                    f"验证码已发送至 {mask_email(email)}，{delivery.expires_in_seconds // 60} 分钟内有效。"
                )


def render_legal_document(document: str) -> None:
    is_privacy = document == "privacy"
    title = "隐私保护指引" if is_privacy else "CCare Assistant 服务协议"
    eyebrow = "PRIVACY NOTICE" if is_privacy else "TERMS OF SERVICE"
    version = (
        PRIVACY_POLICY_VERSION
        if is_privacy
        else os.getenv("CCARE_TERMS_VERSION", "2026-07-23")
    )
    contact = _h(os.getenv("CCARE_PRIVACY_CONTACT", "请联系服务运营方"))
    operator = _h(os.getenv("CCARE_DEVELOPER_NAME", "待配置的服务运营方"))
    data_region = _h(os.getenv("CCARE_DATA_REGION", "待配置"))

    st.markdown(
        """
<style id="ccare-legal-page-style">
  html,
  body,
  .stApp,
  [data-testid="stAppViewContainer"],
  [data-testid="stAppViewContainer"] > .main,
  section.main {
    height: auto !important;
    min-height: 100vh !important;
    overflow-x: hidden !important;
    overflow-y: auto !important;
  }
  .main .block-container,
  section.main .block-container,
  .block-container {
    width: 100% !important;
    max-width: 1080px !important;
    height: auto !important;
    min-height: 100vh !important;
    margin: 0 auto !important;
    padding: 0 1.25rem !important;
    overflow: visible !important;
  }
  [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"],
  [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] > div,
  [data-testid="stMainBlockContainer"] [data-testid="element-container"] {
    width: 100% !important;
    height: auto !important;
    min-height: 0 !important;
    background: transparent !important;
  }
  [data-testid="stAppViewContainer"] {
    background:
      radial-gradient(circle at 12% 8%, rgba(97,166,175,.14), transparent 28%),
      linear-gradient(145deg, #edf5f6 0%, #f6f8f8 54%, #ece8ee 100%) !important;
  }
  [class*="st-key-legal_page_shell"] {
    max-width: 920px !important;
    margin: 2.2rem auto 3rem !important;
  }
  [class*="st-key-legal_page_shell"] > [data-testid="stVerticalBlock"] {
    padding: clamp(1.4rem, 3vw, 2.7rem) !important;
    border: 1px solid #b7cdd2 !important;
    border-radius: 24px !important;
    background: rgba(255,255,255,.94) !important;
    box-shadow: 0 24px 58px rgba(47,91,105,.13) !important;
  }
  .legal-back {
    display: inline-flex !important;
    align-items: center !important;
    gap: .35rem !important;
    margin-bottom: 1.25rem !important;
    color: #2f7f8f !important;
    -webkit-text-fill-color: #2f7f8f !important;
    font-size: .9rem !important;
    font-weight: 760 !important;
    text-decoration: none !important;
  }
  .legal-back:hover {
    color: #205f6d !important;
    -webkit-text-fill-color: #205f6d !important;
    text-decoration: underline !important;
    text-underline-offset: 3px !important;
  }
  .legal-eyebrow {
    margin-bottom: .45rem !important;
    color: #7d6d82 !important;
    font-size: .76rem !important;
    font-weight: 820 !important;
    letter-spacing: .13em !important;
  }
  .legal-title {
    margin: 0 !important;
    color: #173f50 !important;
    font-size: clamp(1.75rem, 4vw, 2.6rem) !important;
    font-weight: 880 !important;
    line-height: 1.18 !important;
  }
  .legal-version {
    margin: .7rem 0 1.5rem !important;
    padding-bottom: 1rem !important;
    border-bottom: 1px solid #d8e5e8 !important;
    color: #66808a !important;
    font-size: .86rem !important;
  }
  [class*="st-key-legal_page_shell"] h2 {
    margin-top: 1.7rem !important;
    color: #214f60 !important;
    font-size: 1.12rem !important;
  }
  [class*="st-key-legal_page_shell"] p,
  [class*="st-key-legal_page_shell"] li {
    color: #425f6a !important;
    font-size: .96rem !important;
    line-height: 1.85 !important;
  }
  [class*="st-key-legal_page_shell"] strong {
    color: #244f60 !important;
  }
  @media (max-width: 760px) {
    [class*="st-key-legal_page_shell"] {
      margin: .7rem auto 1.5rem !important;
    }
    [class*="st-key-legal_page_shell"] > [data-testid="stVerticalBlock"] {
      border-radius: 18px !important;
    }
  }
</style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="legal_page_shell"):
        st.markdown(
            '<a class="legal-back" href="./" target="_self">← 返回登录</a>'
            f'<div class="legal-eyebrow">{_h(eyebrow)}</div>'
            f'<h1 class="legal-title">{_h(title)}</h1>'
            f'<div class="legal-version">版本：{_h(version)} · 请在使用服务前仔细阅读</div>',
            unsafe_allow_html=True,
        )
        if is_privacy:
            st.markdown(
                f"""
## 1. 我们处理哪些信息

- **服务运营者**：{operator}。
- **账号与验证信息**：邮箱地址、验证码验证结果及必要的安全记录，用于登录、安全防护和账号数据隔离。
- **你主动填写的信息**：症状、病史、用药、过敏、检查描述及你选择上传的检查图片。
- **经你授权的运动健康汇总**：步数、距离、海拔、热量、活动时长和锻炼概要。不会接收华为账号令牌或原始运动轨迹坐标。
- **设备连接信息**：设备厂商、型号、系统版本和 App 版本，用于显示已连接设备和排查同步问题；不采集 IMEI、序列号等硬件标识。

健康、病史和症状信息属于敏感个人信息。只有在你主动填写、上传或完成相应授权后，相关功能才会处理这些信息。

## 2. 信息如何使用

我们使用上述信息完成邮箱登录、健康数据同步、问诊信息整理、风险提示、记录管理和你主动发起的辅助分析。系统提供的是健康信息整理和一般性辅助建议，不能替代执业医师诊断、处方或紧急救援。

## 3. AI 与第三方服务

只有在功能页面明确提示并获得相应同意后，才会将完成该次分析所必需的最少信息发送给管理员配置的模型服务。拒绝 AI 分析不影响查看已同步的原始运动数据。第三方服务商、服务器区域及可能的跨境处理应由正式部署方在启用前另行告知。

## 4. 保存、隔离与安全

你填写的健康资料、诊断表单、已完成的分析报告、聊天记录及检查附件会按账号保存到服务器数据库，用于重新登录后的恢复。当前保留最近 50 条询问记录和最近 40 条聊天消息。你可以在“询问记录”页面导出或删除账号健康资料；退出登录会清理当前页面缓存，已保存的账号资料继续保留。表单恢复后，请核对症状、病史和用药是否仍适用于本次分析。

健康同步数据按登录账号隔离，服务端仅保留最近 30 个同步日。当前公示的数据处理/存储区域为：**{data_region}**。系统采用账号专属配对凭证、访问控制和 HTTPS/WSS 等措施保护传输。任何安全措施都无法保证绝对安全，请妥善保管验证码和配对凭据。

## 5. 你的权利

你可以查看、更正、导出或删除自己的记录，停止手机同步，撤回 HUAWEI Health 授权，并拒绝非必要的 AI 分析。撤回授权不影响撤回前基于有效授权完成的处理。

## 6. 未成年人

未成年人应在监护人阅读并同意本指引后使用服务。涉及儿童个人信息时，部署方应按适用法律取得监护人单独同意。

## 7. 更新与联系

本指引发生实质变化时，应在产品内以适当方式提示。隐私问题、权利请求或安全反馈请联系：**{contact}**。
                """
            )
        else:
            st.markdown(
                f"""
## 1. 服务说明

CCare Assistant 用于整理用户主动提供的症状资料和经授权的运动健康汇总，提供健康信息展示、问诊线索整理、风险提示及一般性辅助建议。

## 2. 账号与使用

邮箱验证成功后会创建对应的账号会话。你应使用本人有权控制的邮箱，妥善保管验证码，不得冒用他人身份、干扰服务运行或利用服务从事违法活动。

## 3. 医疗边界

本服务不是医疗机构，输出内容**不构成疾病确诊、处方、用药指令或紧急救援**。分析可能存在遗漏、延迟或不准确，不应作为停止就医或自行改变治疗方案的唯一依据。出现胸痛、严重呼吸困难、意识异常、大量出血等紧急情况时，应立即联系当地急救机构或前往急诊。

## 4. 用户提供的信息

你应尽量提供真实、准确和必要的信息，并在提交前检查症状、病史、用药、过敏及检查资料。因输入不完整或错误导致的分析偏差，应通过补充资料或线下就医核实。

## 5. 健康数据与隐私

服务只在你主动配置、授权或提交后处理相应信息。个人信息的具体范围、用途、保存方式和权利说明见《隐私保护指引》。继续使用某项需要额外授权的功能前，系统仍可能要求单独确认。

## 6. 服务变化与可用性

系统可能因维护、网络、第三方接口或安全原因暂停部分功能。部署方应尽力保持服务稳定，但不承诺服务永不中断，也不保证 AI 输出完全准确。

## 7. 知识产权与合理使用

产品界面、程序和依法受保护的内容归相应权利人所有。你可以为个人健康管理合理使用服务，但不得未经许可复制、出售、反向攻击或批量提取服务内容。

## 8. 协议更新与联系

协议发生重要变化时，应在产品内提示。继续使用前请阅读更新内容；如不同意，可以停止使用并按隐私指引申请处理个人数据。问题反馈请联系：**{contact}**。
                """
            )


def render_landing() -> None:
    """The original interactive card preview beside the email login form."""
    components.html(
        (ROOT / "assets" / "welcome.html").read_text(encoding="utf-8"),
        height=780,
        scrolling=False,
    )


@st.fragment(run_every=3.0)
def render_dashboard() -> None:
    """Render the signed-in home dashboard using live watch data when available."""
    metrics = current_health_metrics()
    connected = is_watch_connected()
    realtime_connected = is_realtime_device_connected()
    now = datetime.now()
    weekdays = "一二三四五六日"
    date_text = f"{now:%Y 年 %m 月 %d 日} · 星期{weekdays[now.weekday()]}"

    def metric_value(name: str) -> str:
        return str(metrics.get(name, {}).get("value") or NO_HEALTH_DATA)

    def metric_number(name: str) -> float:
        match = re.search(r"-?\d+(?:\.\d+)?", metric_value(name).replace(",", ""))
        return float(match.group(0)) if match else 0.0

    steps = metric_number("步数")
    daily_minutes = metric_number("日常活动")
    moderate_minutes = metric_number("中高强度")
    active_minutes = max(daily_minutes, moderate_minutes)
    vitality = min(100, round(min(steps / 10000, 1) * 64 + min(active_minutes / 30, 1) * 36)) if connected else None
    score_text = str(vitality) if vitality is not None else "--"
    score_angle = f"{max(vitality or 0, 3) * 3.6:.0f}deg"
    connection_label = (
        "实时连接" if realtime_connected and connected
        else "已连接 · 等待运动数据" if realtime_connected
        else "最近同步" if connected
        else "等待连接"
    )
    email = mask_email(st.session_state.get("auth_email"))

    history = load_mobile_snapshot_history()[-6:]

    def mini_chart(name: str) -> str:
        key = MOBILE_METRIC_META[name]["record_type"]
        values = [record.get("metrics", {}).get(key) for record in history]
        values = [float(value) for value in values
                  if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)]
        peak = max(values, default=0)
        heights = [max(8, round(value / peak * 90)) for value in values] if peak > 0 else [8] * 6
        state = "" if peak > 0 else " is-empty"
        bars = "".join(f'<i style="height:{height}%"></i>' for height in heights)
        return f'<div class="metric-mini-chart{state}" aria-hidden="true">{bars}</div>'

    metric_cards = [
        ("步数", "今日步数", "⌁", "STEPS"),
        ("日常活动", "活动时长", "◷", "ACTIVE"),
        ("热量", "活动热量", "◇", "ENERGY"),
        ("距离与海拔", "移动距离", "↗", "DISTANCE"),
    ]
    metric_cards_html = "".join(
        f"""
<article class="dashboard-metric-card">
  <div class="metric-card-head"><span class="metric-card-icon">{_h(icon)}</span><span class="metric-card-tag">{_h(tag)}</span></div>
  <div class="label">{_h(label)}</div>
  <div class="value">{_h(metric_value(name))}</div>
  {mini_chart(name)}
</article>
        """
        for name, label, icon, tag in metric_cards
    )

    records = list(st.session_state.get("diagnosis_records", []))
    history_rows = []
    for record in reversed(records[-3:]):
        result = record.get("result", {}) if isinstance(record, dict) else {}
        diagnoses = result.get("potential_diagnoses", []) if isinstance(result, dict) else []
        event = str(record.get("symptoms") or ("交互对话" if record.get("type") == "chat_diagnosis" else "病情诊断"))
        source = str(record.get("city") or "CCare Agent")
        amount = f"{len(diagnoses)} 项建议" if diagnoses else "已完成"
        record_time = str(record.get("time") or "最近")
        history_rows.append((event, source, amount, record_time, "已归档"))

    if not history_rows:
        history_rows = [
            ("运动数据同步", "CCare Watch", "已连接" if realtime_connected else ("已同步" if connected else "待连接"), "今日", connection_label),
            ("账号询问记录", "健康档案", f"{len(records)} 条", "当前", "已保护"),
            ("账号安全验证", email or "当前账号", "已开启", "当前", "正常"),
        ]

    history_html = "".join(
        f"""
<div class="dashboard-history-row">
  <div class="history-event"><i></i><span>{_h(event)}</span></div>
  <span>{_h(source)}</span>
  <span>{_h(amount)}</span>
  <span><span class="history-status">{_h(status)}</span> · {_h(record_time)}</span>
</div>
        """
        for event, source, amount, record_time, status in history_rows
    )

    body_visual = f'<img class="feature-body" src="{BODY_URI}" style="{BODY_MASK_STYLE}" alt="" />' if BODY_URI else ""
    feature_note = (
        "根据今日步数与活动时长计算，不作为医疗评估。" if connected
        else "手机已连接，请在移动端首页同步 HUAWEI Health 运动数据。" if realtime_connected
        else ""
    )
    feature_note_html = f"<p>{_h(feature_note)}</p>" if feature_note else ""

    st.html(
        f"""
<div class="dashboard-shell">
  <header class="dashboard-topbar">
    <div class="dashboard-brand">
      <div class="dashboard-mark">CC</div>
      <div class="dashboard-brand-copy">
        <strong>CCARE ASSISTANT</strong>
        <span>个人健康智能中枢</span>
      </div>
    </div>
    <div class="dashboard-profile">
      <div class="dashboard-profile-copy">
        <strong>健康账户</strong>
        <span>{_h(email)}</span>
      </div>
      <div class="dashboard-avatar">CC</div>
    </div>
  </header>

  <div class="dashboard-grid">
    <section class="dashboard-left">
      <div class="dashboard-heading">
        <div>
          <div class="dashboard-kicker">PERSONAL HEALTH DASHBOARD</div>
          <h1>今天，也照顾好自己。</h1>
        </div>
        <span class="dashboard-date">{_h(date_text)}</span>
      </div>

      <div class="dashboard-section-title">
        <strong>今日健康数据</strong>
        <span>{_h(connection_label)} · 仅展示已授权数据</span>
      </div>
      <div class="dashboard-metric-stack">
        {metric_cards_html}
      </div>

      <div class="dashboard-history">
        <div class="dashboard-section-title">
          <strong>近期记录</strong>
          <span>本地健康时间线</span>
        </div>
        <div class="dashboard-history-head">
          <span>事件</span><span>来源</span><span>摘要</span><span>状态 / 时间</span>
        </div>
        {history_html}
      </div>

    </section>

    <aside class="dashboard-feature {'is-connected' if realtime_connected or connected else 'is-waiting'}">
      <div class="dashboard-feature-top">
        <div class="feature-identity">
          <div class="feature-avatar">CC</div>
          <div><strong>我的健康节奏</strong><span>{_h(email)}</span></div>
        </div>
        <div class="feature-status"><i></i>{_h(connection_label)}</div>
      </div>
      <div class="feature-visual">
        <div class="feature-orbit"></div>
        <div class="feature-score-ring" style="--score-angle:{score_angle}">
          <div class="feature-score"><strong>{_h(score_text)}</strong><span>今日活力 / 100</span></div>
        </div>
        {body_visual}
      </div>
      <div class="feature-caption">
        <div class="eyebrow">YOUR DAILY RHYTHM</div>
        <h2>保持自己的节奏</h2>
        {feature_note_html}
      </div>

    </aside>
  </div>
</div>
        """
    )


def _set_active_module(module: str) -> None:
    if st.session_state.get("active_module") == "病情诊断":
        _capture_diagnosis_form()
    _save_account_memory()
    st.session_state.active_module = module


@st.fragment(run_every=3.0)
def _render_sidebar_health_summary() -> None:
    metrics = current_health_metrics()
    snapshot_cards = "".join(
        f'<div class="side-vital"><div class="label">{_h(name)}</div><div class="value">{_h(str(metrics[name]["value"]))}</div></div>'
        for name in HEALTH_FOCUS_ORDER[:3]
    )
    st.markdown(
        f"""
<div class="sidebar-section-title">实时摘要</div>
<div class="sidebar-vital-grid">
  {snapshot_cards}
</div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_nav() -> str:
    modules = {"仪表盘", "个人实时信息", "手表数据分析", "病情诊断", "交互对话", "询问记录", "设置"}
    if st.session_state.active_module not in modules:
        st.session_state.active_module = "仪表盘"
    st.sidebar.markdown(
        """
<div class="sidebar-brand">
  <div class="sidebar-brand-top"><span class="brand-symbol">+</span><span>CCare<span class="brand-wordmark-sub">ASSISTANT</span></span></div>
  <div class="desc">让关怀，融入每一天。</div>
</div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown('<div class="sidebar-section-title">功能模块</div>', unsafe_allow_html=True)
    st.sidebar.button(
        "仪表盘",
        key="sidebar_dashboard_module",
        icon=":material/dashboard:",
        use_container_width=True,
        type="primary" if st.session_state.active_module == "仪表盘" else "secondary",
        on_click=_set_active_module,
        args=("仪表盘",),
    )
    st.sidebar.button(
        "个人实时信息",
        key="sidebar_health_module",
        icon=":material/monitor_heart:",
        use_container_width=True,
        type="primary" if st.session_state.active_module == "个人实时信息" else "secondary",
        on_click=_set_active_module,
        args=("个人实时信息",),
    )

    for module, icon in (
        ("手表数据分析", "watch"),
        ("病情诊断", "clinical_notes"),
        ("交互对话", "chat_bubble_outline"),
        ("询问记录", "history"),
        ("设置", "settings"),
    ):
        st.sidebar.button(
            module,
            key=f"sidebar_{module}_module",
            icon=f":material/{icon}:",
            use_container_width=True,
            type="primary" if st.session_state.active_module == module else "secondary",
            on_click=_set_active_module,
            args=(module,),
        )
    with st.sidebar:
        _render_sidebar_health_summary()
    if st.session_state.diagnosis_records:
        st.sidebar.markdown(
            f'<div class="sidebar-record">询问记录 {len(st.session_state.diagnosis_records)} 条</div>',
            unsafe_allow_html=True,
        )
    st.sidebar.markdown('<div class="sidebar-section-title">当前账号</div>', unsafe_allow_html=True)
    st.sidebar.markdown(
        f'<div class="sidebar-record">邮箱 · {_h(mask_email(st.session_state.get("auth_email")))}</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.button(
        "退出登录",
        key="sidebar_logout",
        icon=":material/logout:",
        use_container_width=True,
        on_click=_logout_current_user,
    )
    return st.session_state.active_module


# ── 诊断表单分区标题 ──
def _section_label(num: int, title: str) -> str:
    return f'<div class="section-label"><span class="section-index">{num:02d}</span><span class="section-title">{_h(title)}</span></div>'

# ── 筛查选项库 ──

def _has_any(text: str, keywords: List[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def _missing_symptom_items(text: str, gender_label: str) -> List[str]:
    normalized = str(text or "").strip().lower()
    if not normalized:
        return ["请先描述主要不适"]

    # ── 身体区域定义（触发词 → 区域名）──
    BODY_REGIONS = [
        ("头部", ["头", "脑", "额", "太阳穴", "眼", "耳", "鼻", "咽", "喉", "颈", "头晕", "头痛"]),
        ("胸部/心脏", ["胸", "心悸", "心慌", "胸闷", "心口"]),
        ("腹部/胃肠", ["腹", "肚子", "肚", "胃", "肠", "恶心", "呕", "吐",
                        "腹泻", "拉肚子", "稀便", "反酸", "烧心", "胃口", "食欲",
                        "吃不下", "纳差"]),
        ("呼吸", ["咳", "痰", "喘", "咳嗽", "咽痛", "流涕", "鼻塞"]),
        ("四肢/关节/脊柱", ["手", "腕", "手臂", "手指", "肘", "腿", "膝", "脚", "脚踝",
                             "关节", "肩", "腰", "背", "脊柱", "颈椎", "腰椎"]),
        ("皮肤", ["皮疹", "红斑", "痒", "淤青", "出血点", "风团", "疹"]),
        ("全身/系统性", ["发热", "发烧", "烧", "乏力", "疲劳", "无力", "失眠", "瘦了",
                         "胖了", "全身", "忽冷忽热", "盗汗", "体重下降", "体重增加"]),
    ]

    # ── 步骤1：检测命中了哪些区域 ──
    detected_regions: List[str] = []
    for region_name, keywords in BODY_REGIONS:
        if _has_any(normalized, keywords):
            detected_regions.append(region_name)

    # ── 步骤2：通用维度检查 ──
    nature_words = [
        "刺痛", "胀痛", "搏动", "跳痛", "钝痛", "灼烧", "麻", "酸", "痒", "闷", "绞痛",
        "撕裂", "压榨", "疼", "痛", "晕", "咳", "喘", "烧",
    ]
    duration_words = ["天", "周", "月", "年", "小时", "分钟", "今天", "昨天", "刚", "持续", "反复", "开始", "最近", "长期"]
    severity_words = ["轻微", "中等", "较重", "严重", "剧烈", "难忍", "很", "比较", "特别", "影响", "受不了"]
    onset_words = ["突然", "慢慢", "逐渐", "阵发", "持续", "反复", "加重", "缓解", "发作", "运动后", "休息后", "饭后"]
    previous_words = ["以前", "既往", "曾经", "上次", "反复", "老毛病", "类似"]
    accompanying_words = [
        "伴", "恶心", "呕", "发热", "烧", "畏光", "视物", "模糊", "乏力", "无力",
        "肌无力", "发冷", "畏寒", "胸闷", "心悸", "腹泻", "反酸", "烧心",
    ]

    missing: List[str] = []
    if not detected_regions:
        missing.append("主要部位")
    if not _has_any(normalized, nature_words):
        missing.append("感受性质（刺痛/胀痛/麻木/胸闷等）")
    if not _has_any(normalized, duration_words):
        missing.append("持续时间")
    if not _has_any(normalized, severity_words):
        missing.append("严重程度")
    if not _has_any(normalized, onset_words):
        missing.append("发作方式或变化趋势")

    contextual: List[str] = []

    # ── 步骤3：多部位提示 ──
    if len(detected_regions) >= 2:
        region_labels = "、".join(detected_regions)
        contextual.append(
            f"你提到了 {region_labels} 多个部位的不适，"
            "哪个最严重或最早开始？可以分别说明各自的时间线和诱因。"
        )

    # ── 步骤4：每个检测到的区域独立生成追问（不限制每部位的条数）──
    for region_name in detected_regions:
        _append_region_gaps(contextual, normalized, region_name)

    # ── 步骤5：多区域联合追问 ──
    if len(detected_regions) >= 2:
        joint = _joint_questions(normalized, detected_regions)
        if joint:
            contextual.append(joint)

    # ── 步骤6：通用补充 ──
    if not _has_any(normalized, accompanying_words) and not contextual:
        missing.append("伴随症状")
    if not _has_any(normalized, previous_words):
        missing.append("既往是否类似")
    if gender_label == "女" and _has_any(normalized, ["腹", "肚子", "恶心", "呕", "头晕"]) and not _has_any(normalized, ["月经", "怀孕", "妊娠", "经期"]):
        contextual.append("女性健康：末次月经/是否可能怀孕")

    return missing[:3] + contextual


def _append_region_gaps(contextual: List[str], normalized: str, region_name: str) -> None:
    """将指定区域的缺口追问追加到 contextual 列表。每个区域的缺口全部输出，不做内部截断。"""
    if region_name == "头部":
        head_checks = []
        for label, words in [
            ("畏光", ["畏光", "怕光"]),
            ("视物模糊", ["视物", "模糊", "看不清"]),
            ("发热", ["发热", "发烧", "烧"]),
            ("肢体麻木/无力", ["麻木", "无力", "偏瘫"]),
        ]:
            if not _has_any(normalized, words):
                head_checks.append(label)
        if head_checks:
            contextual.append("头痛相关：" + "、".join(head_checks))
        if "头晕" in normalized or "眩晕" in normalized:
            vertigo = []
            for label, words in [
                ("天旋地转感", ["天旋地转", "旋转"]),
                ("耳鸣", ["耳鸣", "耳朵响"]),
                ("站立加重", ["站", "起", "体位"]),
            ]:
                if not _has_any(normalized, words):
                    vertigo.append(label)
            if vertigo:
                contextual.append("头晕相关：" + "、".join(vertigo))

    elif region_name == "胸部/心脏":
        chest_gaps = []
        for label, words in [
            ("放射痛", ["放射", "左肩", "后背"]),
            ("出汗", ["出汗", "大汗", "冷汗"]),
            ("气短", ["气短", "喘不上气", "呼吸困难"]),
            ("活动后加重", ["活动", "运动", "走路", "上楼", "用力"]),
        ]:
            if not _has_any(normalized, words):
                chest_gaps.append(label)
        if chest_gaps:
            contextual.append("胸部相关：是否" + "、".join(chest_gaps))
        # 如果都没提但没写明诱因
        if not chest_gaps:
            contextual.append("胸部相关：持续多久？何时发作（活动/静止/夜间）？")

    elif region_name == "腹部/胃肠":
        gut_checks = []
        for label, words in [
            ("腹痛/腹胀", ["腹痛", "肚子痛", "腹胀", "肚胀"]),
            ("呕吐/反酸", ["呕", "吐", "反酸", "烧心"]),
            ("发热", ["发热", "发烧", "烧"]),
            ("进食或饮水关系", ["饭后", "进食", "吃完", "空腹", "餐后", "喝水", "饮水"]),
        ]:
            if not _has_any(normalized, words):
                gut_checks.append(label)
        diarrhea_words = ["腹泻", "拉肚子", "稀便"]
        diarrhea_detail_words = ["次", "水样", "稀水", "血便", "黑便", "黏液", "脓血", "里急后重"]
        if _has_any(normalized, diarrhea_words) and not _has_any(normalized, diarrhea_detail_words):
            gut_checks.insert(1, "腹泻次数/大便性状")
        elif not _has_any(normalized, diarrhea_words):
            gut_checks.insert(1, "有无腹泻")
        if gut_checks:
            contextual.append("胃肠相关：" + "、".join(gut_checks))
        # 食欲/体重变化
        if not _has_any(normalized, ["胃口", "食欲", "吃不下", "纳差", "体重"]):
            contextual.append("胃肠相关：胃口/体重有无变化？")

    elif region_name == "呼吸":
        resp_gaps = []
        for label, words in [
            ("痰色/痰量", ["痰色", "黄痰", "白痰", "痰量"]),
            ("发热", ["发热", "发烧", "烧"]),
            ("气短", ["气短", "喘不上气", "呼吸困难"]),
            ("咽痛", ["咽痛", "嗓子疼", "喉咙痛"]),
        ]:
            if not _has_any(normalized, words):
                resp_gaps.append(label)
        if resp_gaps:
            contextual.append("呼吸相关：" + "、".join(resp_gaps))

    elif region_name == "四肢/关节/脊柱":
        limb_gaps = []
        for label, words in [
            ("肿胀", ["肿胀", "肿", "水肿"]),
            ("活动受限", ["活动受限", "动不了", "不能弯", "不能转"]),
            ("麻木/无力", ["麻木", "无力", "发麻", "肌力"]),
            ("外伤/负重史", ["外伤", "扭", "摔", "撞", "负重", "健身", "运动"]),
        ]:
            if not _has_any(normalized, words):
                limb_gaps.append(label)
        if limb_gaps:
            contextual.append("四肢/关节相关：" + "、".join(limb_gaps))

    elif region_name == "皮肤":
        skin_gaps = []
        for label, words in [
            ("分布部位", ["脸上", "身上", "四肢", "躯干", "全身"]),
            ("瘙痒程度", ["瘙痒", "痒", "不痒"]),
            ("是否发热", ["发热", "发烧", "烧"]),
            ("近期接触物", ["接触", "吃了", "新", "换", "化妆品", "药物"]),
        ]:
            if not _has_any(normalized, words):
                skin_gaps.append(label)
        if skin_gaps:
            contextual.append("皮肤相关：" + "、".join(skin_gaps))

    elif region_name == "全身/系统性":
        sys_gaps = []
        for label, words in [
            ("体温变化", ["体温", "度", "发热", "发烧", "烧", "发冷", "寒战"]),
            ("持续时间", ["天", "周", "小时", "持续"]),
            ("体重变化", ["体重", "瘦", "胖", "kg", "公斤", "斤"]),
            ("睡眠/精力", ["睡眠", "失眠", "困", "精神", "乏力", "疲劳"]),
        ]:
            if not _has_any(normalized, words):
                sys_gaps.append(label)
        if sys_gaps:
            contextual.append("全身/系统性相关：" + "、".join(sys_gaps))


def _joint_questions(normalized: str, regions: List[str]) -> str:
    """多部位联合追问 --- 引导用户说清部位间的关系。"""
    parts: List[str] = []
    # 时间关系
    if not _has_any(normalized, ["同时", "一起", "先后", "先", "后来", "然后"]):
        parts.append("这些不适是否同时出现、还是先后发生")
    # 严重度对比
    if not _has_any(normalized, ["最严重", "最难受", "主要", "重点"]):
        parts.append("哪个部位最严重或最早开始")
    if parts:
        return "多个部位间的关系：" + "；".join(parts) + "？"
    return ""



def _smart_hint(t: str, g: str) -> str:
    items = _missing_symptom_items(t, g)
    if items == ["请先描述主要不适"]:
        return "请先描述主要不适。"
    return "；".join(items) if items else "信息较完整，可以继续补充检查结果或诱因。"


def _on_symptom_change() -> None:
    """记录症状输入的最后变化时间（用于防抖）。"""
    st.session_state._symptom_change_ts = time.time()


def _try_llm_symptom_hint(text: str, gender_label: str) -> str | None:
    """防抖后，若关键词匹配未能识别身体部位，则调用 LLM 生成智能提示。

    结果缓存在 session_state 中以避免重复调用。
    """
    raw = str(text or "").strip()
    if not raw:
        st.session_state.pop("_symptom_llm_hint", None)
        st.session_state.pop("_symptom_last_llm_text", None)
        return None

    # 命中缓存 --- 文本未变
    last_text = st.session_state.get("_symptom_last_llm_text", "")
    if raw == last_text:
        return st.session_state.get("_symptom_llm_hint")

    # 防抖 --- 用户仍在输入中
    last_ts = st.session_state.get("_symptom_change_ts", 0)
    if time.time() - last_ts < 2.5:
        return st.session_state.get("_symptom_llm_hint")

    # 关键词已能识别部位 --- 不需要 LLM
    items = _missing_symptom_items(raw, gender_label)
    if "主要部位" not in items:
        st.session_state.pop("_symptom_llm_hint", None)
        st.session_state["_symptom_last_llm_text"] = raw
        return None

    # 调用 LLM
    llm_result = _llm_symptom_hint(raw)
    st.session_state["_symptom_llm_hint"] = llm_result
    st.session_state["_symptom_last_llm_text"] = raw
    return llm_result


def _symptom_placeholder(text: str, gender_label: str) -> str:
    hint = _smart_hint(text, gender_label)
    base = (
        "请直接在这里描述主要症状，并尽量包含：\n"
        "1. 主要部位：头部/胸部/腹部/上肢/下肢/全身等。\n"
        "2. 感受性质：搏动性、胀痛、刺痛、灼烧、麻木、胸闷等。\n"
        "3. 持续时间：今天刚开始、持续几天/几周、是否反复发作。\n"
        "4. 严重程度：轻微/中等/较重/严重。\n"
        "5. 发作方式：突然发生、慢慢加重、阵发性或持续性。\n"
        "6. 伴随症状和既往类似情况：如恶心、发热、视物模糊，以前是否出现过。\n\n"
    )
    return base + f"当前提示：{hint}\n\n示例：头疼 2 天，额头胀痛，中等程度，慢慢加重，伴恶心，没有发热，以前偶尔熬夜后头疼。"


def _symptom_textarea_height(text: str) -> int:
    value = str(text or "")
    if not value.strip():
        return 300
    visual_lines = 0
    for line in value.splitlines() or [""]:
        visual_lines += max(1, math.ceil(len(line) / 34))
    return max(190, min(520, 118 + visual_lines * 30))


def _render_symptom_live_hint_script(gender_label: str) -> None:
    components.html(
        f"""
<script>
(function() {{
  const gender = {json.dumps(gender_label, ensure_ascii=False)};
  const selector = 'textarea[aria-label="请描述主要不适（必填）"]';
  const hasAny = (text, words) => words.some(word => text.includes(word));
  // ── 身体区域定义 ──
  const BODY_REGIONS = [
    ['头部', ['头','脑','额','太阳穴','眼','耳','鼻','咽','喉','颈','头晕','头痛']],
    ['胸部/心脏', ['胸','心悸','心慌','胸闷','心口']],
    ['腹部/胃肠', ['腹','肚子','肚','胃','肠','恶心','呕','吐','腹泻','拉肚子','稀便','反酸','烧心','胃口','食欲','吃不下','纳差']],
    ['呼吸', ['咳','痰','喘','咳嗽','咽痛','流涕','鼻塞']],
    ['四肢/关节/脊柱', ['手','腕','手臂','手指','肘','腿','膝','脚','脚踝','关节','肩','腰','背','脊柱','颈椎','腰椎']],
    ['皮肤', ['皮疹','红斑','痒','淤青','出血点','风团','疹']],
    ['全身/系统性', ['发热','发烧','烧','乏力','疲劳','无力','失眠','瘦了','胖了','全身','忽冷忽热','盗汗','体重下降','体重增加']]
  ];
  function detectRegions(text) {{
    const found = [];
    for (const [name, keywords] of BODY_REGIONS) {{
      if (hasAny(text, keywords)) found.push(name);
    }}
    return found;
  }}
  function headGaps(text) {{
    const parts = [];
    const checks = [];
    if (!hasAny(text, ['畏光','怕光'])) checks.push('畏光');
    if (!hasAny(text, ['视物','模糊','看不清'])) checks.push('视物模糊');
    if (!hasAny(text, ['发热','发烧','烧'])) checks.push('发热');
    if (!hasAny(text, ['麻木','无力','偏瘫'])) checks.push('肢体麻木/无力');
    if (checks.length) parts.push('头痛相关：'+checks.join('、'));
    if (hasAny(text, ['头晕','眩晕'])) {{
      const v = [];
      if (!hasAny(text, ['天旋地转','旋转'])) v.push('天旋地转感');
      if (!hasAny(text, ['耳鸣','耳朵响'])) v.push('耳鸣');
      if (!hasAny(text, ['站','起','体位'])) v.push('站立加重');
      if (v.length) parts.push('头晕相关：'+v.join('、'));
    }}
    return parts.join('；');
  }}
  function chestGaps(text) {{
    const gaps = [];
    if (!hasAny(text, ['放射','左肩','后背'])) gaps.push('放射痛');
    if (!hasAny(text, ['出汗','大汗','冷汗'])) gaps.push('出汗');
    if (!hasAny(text, ['气短','喘不上气','呼吸困难'])) gaps.push('气短');
    if (!hasAny(text, ['活动','运动','走路','上楼','用力'])) gaps.push('活动后加重');
    if (gaps.length) return '胸部相关：是否'+gaps.join('、');
    return '胸部相关：持续多久？何时发作（活动/静止/夜间）？';
  }}
  function gutGaps(text) {{
    const gutChecks = [];
    if (!hasAny(text, ['腹痛','肚子痛','腹胀','肚胀'])) gutChecks.push('腹痛/腹胀');
    if (hasAny(text, ['腹泻','拉肚子','稀便']) && !hasAny(text, ['次','水样','稀水','血便','黑便','黏液','脓血','里急后重'])) gutChecks.push('腹泻次数/大便性状');
    else if (!hasAny(text, ['腹泻','拉肚子','稀便'])) gutChecks.push('有无腹泻');
    if (!hasAny(text, ['呕','吐','反酸','烧心'])) gutChecks.push('呕吐/反酸');
    if (!hasAny(text, ['发热','发烧','烧'])) gutChecks.push('发热');
    if (!hasAny(text, ['饭后','进食','吃完','空腹','餐后','喝水','饮水'])) gutChecks.push('进食或饮水关系');
    if (!hasAny(text, ['胃口','食欲','吃不下','纳差','体重'])) gutChecks.push('胃口/体重变化');
    return gutChecks.length ? '胃肠相关：'+gutChecks.join('、') : '';
  }}
  function respGaps(text) {{
    const gaps = [];
    if (!hasAny(text, ['痰色','黄痰','白痰','痰量'])) gaps.push('痰色/痰量');
    if (!hasAny(text, ['发热','发烧','烧'])) gaps.push('发热');
    if (!hasAny(text, ['气短','喘不上气','呼吸困难'])) gaps.push('气短');
    if (!hasAny(text, ['咽痛','嗓子疼','喉咙痛'])) gaps.push('咽痛');
    return gaps.length ? '呼吸相关：'+gaps.join('、') : '';
  }}
  function limbGaps(text) {{
    const gaps = [];
    if (!hasAny(text, ['肿胀','肿','水肿'])) gaps.push('肿胀');
    if (!hasAny(text, ['活动受限','动不了','不能弯','不能转'])) gaps.push('活动受限');
    if (!hasAny(text, ['麻木','无力','发麻','肌力'])) gaps.push('麻木/无力');
    if (!hasAny(text, ['外伤','扭','摔','撞','负重','健身','运动'])) gaps.push('外伤/负重史');
    return gaps.length ? '四肢/关节相关：'+gaps.join('、') : '';
  }}
  function skinGaps(text) {{
    const gaps = [];
    if (!hasAny(text, ['脸上','身上','四肢','躯干','全身'])) gaps.push('分布部位');
    if (!hasAny(text, ['瘙痒','痒','不痒'])) gaps.push('瘙痒程度');
    if (!hasAny(text, ['发热','发烧','烧'])) gaps.push('是否发热');
    if (!hasAny(text, ['接触','吃了','新','换','化妆品','药物'])) gaps.push('近期接触物');
    return gaps.length ? '皮肤相关：'+gaps.join('、') : '';
  }}
  function systemicGaps(text) {{
    const gaps = [];
    if (!hasAny(text, ['体温','度','发热','发烧','烧','发冷','寒战'])) gaps.push('体温变化');
    if (!hasAny(text, ['天','周','小时','持续'])) gaps.push('持续时间');
    if (!hasAny(text, ['体重','瘦','胖','kg','公斤','斤'])) gaps.push('体重变化');
    if (!hasAny(text, ['睡眠','失眠','困','精神','乏力','疲劳'])) gaps.push('睡眠/精力');
    return gaps.length ? '全身/系统性相关：'+gaps.join('、') : '';
  }}
  const REGION_GAPS = {{
    '头部': headGaps,
    '胸部/心脏': chestGaps,
    '腹部/胃肠': gutGaps,
    '呼吸': respGaps,
    '四肢/关节/脊柱': limbGaps,
    '皮肤': skinGaps,
    '全身/系统性': systemicGaps
  }};
  function missingItems(raw) {{
    const text = String(raw || '').trim().toLowerCase();
    if (!text) return ['请先描述主要不适'];
    const missing = [];
    const contextual = [];
    // 通用维度
    const allBodyWords = BODY_REGIONS.flatMap(r => r[1]);
    const natureWords = ['刺痛','胀痛','搏动','跳痛','钝痛','灼烧','麻','酸','痒','闷','绞痛','撕裂','压榨','疼','痛','晕','咳','喘','烧'];
    const durationWords = ['天','周','月','年','小时','分钟','今天','昨天','刚','持续','反复','开始','最近','长期'];
    const severityWords = ['轻微','中等','较重','严重','剧烈','难忍','很','比较','特别','影响','受不了'];
    const onsetWords = ['突然','慢慢','逐渐','阵发','持续','反复','加重','缓解','发作','运动后','休息后','饭后'];
    const previousWords = ['以前','既往','曾经','上次','反复','老毛病','类似'];
    const accompanyingWords = ['伴','恶心','呕','发热','烧','畏光','视物','模糊','乏力','无力','肌无力','发冷','畏寒','胸闷','心悸','腹泻','反酸','烧心'];
    if (!hasAny(text, allBodyWords)) missing.push('主要部位');
    if (!hasAny(text, natureWords)) missing.push('感受性质（刺痛/胀痛/麻木/胸闷等）');
    if (!hasAny(text, durationWords)) missing.push('持续时间');
    if (!hasAny(text, severityWords)) missing.push('严重程度');
    if (!hasAny(text, onsetWords)) missing.push('发作方式或变化趋势');
    // 区域检测
    const regions = detectRegions(text);
    if (regions.length >= 2) {{
      contextual.push('你提到了 '+regions.join('、')+' 多个部位的不适，哪个最严重或最早开始？可以分别说明各自的时间线和诱因。');
    }}
    for (const r of regions) {{
      const fn = REGION_GAPS[r];
      if (fn) {{ const g = fn(text); if (g) contextual.push(g); }}
    }}
    if (regions.length >= 2) {{
      const joint = [];
      if (!hasAny(text, ['同时','一起','先后','先','后来','然后'])) joint.push('是否同时出现还是先后发生');
      if (!hasAny(text, ['最严重','最难受','主要','重点'])) joint.push('哪个部位最严重或最早开始');
      if (joint.length) contextual.push('多个部位间的关系：'+joint.join('；')+'？');
    }}
    if (!hasAny(text, accompanyingWords) && contextual.length === 0) missing.push('伴随症状');
    if (!hasAny(text, previousWords)) missing.push('既往是否类似');
    if (gender === '女' && hasAny(text, ['腹','肚子','恶心','呕','头晕']) && !hasAny(text, ['月经','怀孕','妊娠','经期'])) {{
      contextual.push('女性健康：末次月经/是否可能怀孕');
    }}
    return missing.slice(0, 3).concat(contextual);
  }}
  function heightFor(value) {{
    const text = String(value || '');
    if (!text.trim()) return 300;
    let lines = 0;
    for (const line of (text.split(/\\r?\\n/) || [''])) {{
      lines += Math.max(1, Math.ceil(line.length / 34));
    }}
    return Math.max(190, Math.min(520, 118 + lines * 30));
  }}
  function attach() {{
    const doc = window.parent.document;
    const textarea = doc.querySelector(selector);
    const hint = doc.getElementById('symptom-live-hint');
    if (!textarea || !hint) return false;
    const update = () => {{
      const text = textarea.value || '';
      textarea.style.height = heightFor(text) + 'px';
      const items = missingItems(text);
      hint.textContent = '还需要补充：' + items.join('；');
    }};
    textarea.removeEventListener('input', textarea.__ccareSymptomUpdate || (() => {{}}));
    textarea.__ccareSymptomUpdate = update;
    textarea.addEventListener('input', update);
    update();
    return true;
  }}
  let tries = 0;
  const timer = setInterval(() => {{
    tries += 1;
    if (attach() || tries > 40) clearInterval(timer);
  }}, 150);
}})();
</script>
        """,
        height=0,
        scrolling=False,
    )


def _hospital_display(doc: Dict[str, object], location: str) -> str:
    # 医院名称只能来自结果数据本身，不根据地区补写院区或占位名称。
    return str(doc.get("hospital") or doc.get("hospital_name") or "").strip()


UNCERTAIN_CONDITION_NAMES = {"症状待进一步评估", "待进一步评估", "暂无明确病症方向"}


def _condition_name(disease: Dict[str, object]) -> str:
    return str(disease.get("name") or disease.get("disease_name") or "").strip()


def _is_uncertain_condition(disease: Dict[str, object]) -> bool:
    name = _condition_name(disease)
    source = str(disease.get("source") or "").lower()
    return name in UNCERTAIN_CONDITION_NAMES or (source == "fallback" and "进一步评估" in name)


def _confident_diseases(result: Dict[str, object]) -> List[Dict[str, object]]:
    return [
        disease
        for disease in result.get("potential_diagnoses", [])
        if isinstance(disease, dict) and not _is_uncertain_condition(disease)
    ]


def _is_uncertain_result(result: Dict[str, object]) -> bool:
    diagnoses = [d for d in result.get("potential_diagnoses", []) if isinstance(d, dict)]
    return bool(diagnoses) and not _confident_diseases(result)


def _result_text(result: Dict[str, object]) -> str:
    parts = [_public_patient_summary(result.get("patient_summary"))]
    for disease in result.get("potential_diagnoses", []):
        if isinstance(disease, dict):
            parts.extend([
                _condition_name(disease),
                str(disease.get("rationale") or ""),
                " ".join(str(item) for item in disease.get("supporting_evidence", []) or []),
            ])
    return " ".join(part for part in parts if part)


def _contextual_warning_items(result: Dict[str, object]) -> List[str]:
    text = _result_text(result)
    items: List[str] = []
    if any(token in text for token in ["头", "脑", "头痛", "头疼"]) and any(token in text for token in ["呕吐", "剧烈", "非常严重", "肢体麻木", "无力", "意识"]):
        items.append("头痛伴反复呕吐、意识改变、肢体麻木/无力或突发剧烈加重时，应尽快急诊评估。")
    if any(token in text for token in ["腹泻", "呕吐"]) and any(token in text for token in ["非常严重", "严重", "发热", "尿少", "脱水", "血便", "黑便"]):
        items.append("反复呕吐/腹泻伴尿少、明显口渴、血便、黑便或持续高热时，应尽快线下就医。")
    if any(token in text for token in ["胸痛", "胸闷", "呼吸困难", "气短", "口唇发紫"]):
        items.append("胸痛、呼吸困难、口唇发紫或大汗濒死感出现时，应立即急诊或拨打 120。")
    return items


def _condition_advice(disease: Dict[str, object], result: Dict[str, object]) -> List[str]:
    if _is_uncertain_condition(disease):
        return []
    department = str(disease.get("department") or "").strip()
    tests = [str(item) for item in disease.get("diagnostic_tests", []) if item]
    advice = []
    if department:
        advice.append(f"建议优先挂 {department}，由医生结合查体决定是否需要转专科。")
    if tests:
        advice.append("可先准备或咨询这些检查：" + "、".join(tests[:4]) + "。")
    return advice[:4]


def _render_condition_cards(result: Dict[str, object]) -> str:
    triage_level = str(result.get("triage_level") or "routine")
    if triage_level == "emergency":
        flags = result.get("safety_flags", []) or []
        warning = result.get("lifestyle_advice", {}).get("warning_signs", []) if isinstance(result.get("lifestyle_advice"), dict) else []
        items = list(warning[:2]) or ["请立即拨打 120 或前往最近的急诊。"]
        return (
            '<div class="alert-card active">'
            '<div class="rule">🚨 安全分诊：停止疾病推断</div>'
            f'<div class="desc">检测到：{_h("、".join(str(item) for item in flags[:5])) or "可能的急症危险信号"}。'
            f'<br>{_h("；".join(str(item) for item in items))}</div>'
            '</div>'
        )
    if triage_level == "insufficient":
        warning = result.get("lifestyle_advice", {}).get("warning_signs", []) if isinstance(result.get("lifestyle_advice"), dict) else []
        phenotype = result.get("phenotype_profile")
        gaps = phenotype.get("information_gaps") if isinstance(phenotype, dict) else None
        engineering_meta = result.get("engineering_meta")
        candidate_status = engineering_meta.get("candidate_status") if isinstance(engineering_meta, dict) else None
        show_gaps = candidate_status in (None, "", "no_candidates", "no_supported_candidates")
        gap_items = "".join(f"<li>{_h(gap)}</li>" for gap in gaps[:2]) if show_gaps and isinstance(gaps, list) else ""
        gap_list = (
            f'<div class="meta">如有这些信息，可补充用于后续评估。</div><ul class="advice-list">{gap_items}</ul>'
            if gap_items else ""
        )
        return (
            '<div class="condition-card">'
            '<div class="name">本次未生成疾病方向</div>'
            f'<div class="meta">{_h(str(warning[0]) if warning else "请补充部位、起病时间、持续时间、严重程度和伴随症状。")}</div>'
            f'{gap_list}'
            '</div>'
        )
    cards = []
    diseases = _confident_diseases(result)
    if not diseases:
        summary = _public_patient_summary(
            result.get("patient_summary", "当前资料还不足以形成可靠疾病匹配。")
        )
        return f"""
<div class="condition-card">
  <div class="name">暂未形成可靠疾病匹配</div>
  <div class="meta">当前不是"没有问题"，而是输入线索还不足以把症状稳定匹配到某个疾病方向。</div>
  <div class="meta">已识别线索：{_h(summary)}</div>
  <div class="meta" style="margin-top:.55rem;font-weight:900;color:#dffcff!important;">建议补充</div>
  <ul class="advice-list">
    <li>症状具体部位、起病方式、持续时间、加重/缓解因素。</li>
    <li>体温、呕吐/腹泻次数、大便性状、饮水和尿量变化。</li>
    <li>是否有意识改变、肢体麻木无力、胸痛气短、血便黑便等危险信号。</li>
  </ul>
</div>
        """
    for disease in diseases[:4]:
        basis, differential = report_explanation(disease)
        tests = disease.get("diagnostic_tests", [])
        chips = "".join(
            f'<span class="chip">{_h(item)}</span>'
            for item in ([disease.get("department", "")] + list(tests)[:3])
            if item
        )
        evidence = [
            item for item in disease.get("supporting_evidence", []) or []
            if item != disease.get("rationale") and item != basis and is_explanatory_statement(str(item))
        ]
        evidence_html = ""
        if evidence:
            evidence_html = (
                '<ul class="advice-list">'
                + "".join(f"<li>{_h(item)}</li>" for item in evidence[:2])
                + "</ul>"
            )
        # 关联文献
        refs = disease.get("references", []) or []
        if basis and not refs and _condition_name(disease):
            refs = [
                ref.model_dump() for ref in clinical_references(
                    {"raw_symptoms": record_symptoms(disease)}, _condition_name(disease)
                )
            ]
        refs_html = ""
        if refs:
            ref_lines = []
            for r in refs[:2]:
                r_title = str(r.get("title", ""))
                r_link = str(r.get("link", ""))
                r_text = _h(r_title)
                if r_link and r_link.startswith("http"):
                    r_text = f'<a href="{_h(r_link)}" target="_blank" rel="noopener">{r_text}</a>'
                ref_lines.append(f"<li>📖 {r_text}</li>")
            if ref_lines:
                refs_html = (
                    '<div class="meta" style="margin-top:.4rem;font-weight:900;color:#dffcff!important;">相关医学资料</div>'
                    '<ul class="advice-list">' + "".join(ref_lines) + "</ul>"
                )
        # 证据来源
        sources = disease.get("evidence_sources", []) or []
        sources_html = ""
        if sources:
            src_lines = []
            for s in sources[:2]:
                s_title = str(s.get("title", ""))
                s_link = str(s.get("link", ""))
                s_text = _h(s_title)
                if s_link and s_link.startswith("http"):
                    s_text = f'<a href="{_h(s_link)}" target="_blank" rel="noopener">{s_text}</a>'
                src_lines.append(f"<li>🔗 {s_text}</li>")
            if src_lines:
                sources_html = (
                    '<div class="meta" style="margin-top:.3rem;font-weight:900;color:#9cecff!important;">证据网页</div>'
                    '<ul class="advice-list">' + "".join(src_lines) + "</ul>"
                )
        rationale_html = ""
        if basis:
            rationale_html = f'<div class="meta clinical-explanation"><strong>医学依据</strong>　{_h(basis)}</div>'
        if differential:
            rationale_html += f'<div class="meta clinical-explanation"><strong>鉴别要点</strong>　{_h(differential)}</div>'
        advice_items = _condition_advice(disease, result)
        advice_html = ""
        if advice_items:
            advice_html = (
                '<div class="meta" style="margin-top:.55rem;font-weight:900;color:#dffcff!important;">就诊建议</div>'
                '<ul class="advice-list">'
                + "".join(f"<li>{_h(item)}</li>" for item in advice_items)
                + "</ul>"
            )
        cards.append(
            f"""
<div class="condition-card">
  <div class="name">{_h(disease.get('name', '待进一步评估'))}</div>
  {rationale_html}
  <div class="inline-metrics">{chips}</div>
  {refs_html}
  {advice_html}
  {evidence_html}
  {sources_html}
</div>
            """
        )
    return "".join(cards)


def _progress_percent(progress_steps: List[Dict[str, str]], done: bool = False) -> int:
    return DiagnosticTraceBuilder.percent_for_events(progress_steps, done=done)


def _progress_stage_groups(progress_steps: List[Dict[str, str]]) -> List[Dict[str, object]]:
    return DiagnosticTraceBuilder.groups_for_events(progress_steps)


def _build_analysis_trace(progress_steps: List[Dict[str, str]], elapsed: float, done: bool = False) -> Dict[str, object]:
    events = [dict(item) for item in progress_steps]
    return {
        "events": events,
        "groups": _progress_stage_groups(events),
        "percent": _progress_percent(events, done=done),
        "elapsed_seconds": round(float(elapsed or 0), 2),
        "finished_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S") if done else "",
    }


def _compact_stage_name(value: object) -> str:
    text = _plain_text(value)
    text = re.sub(r"^第\d+步\s*[·.、-]?\s*", "", text)
    return text.strip()


def _clean_progress_events(progress_steps: List[Dict[str, str]]) -> List[Dict[str, str]]:
    cleaned: List[Dict[str, str]] = []
    for item in progress_steps or []:
        if not isinstance(item, dict):
            continue
        step = _progress_text(item.get("step", ""))
        msg = _progress_text(item.get("msg", ""))
        if not step and not msg:
            continue
        if msg in {"正在处理", "任务步骤"} and step in {"过程", "结果", "工具", "分析步骤"}:
            continue
        cleaned.append(
            {
                "icon": _progress_text(item.get("icon", "")),
                "step": step or "任务步骤",
                "msg": msg or "正在处理",
                "time": _progress_text(item.get("time", "")),
                "stage": str(item.get("stage", "")),
            }
        )
    return cleaned


def _progress_summary_text(progress_steps: List[Dict[str, str]], elapsed: float, done: bool = False) -> str:
    events = _clean_progress_events(progress_steps)
    percent = _progress_percent(events, done=done)
    groups = _progress_stage_groups(events)
    stage_names = [_compact_stage_name(group.get("title", "")) for group in groups]
    stage_names = [name for name in stage_names if name]
    latest = events[-1] if events else {}
    latest_step = _compact_stage_name(latest.get("step", "")) or "准备分析"
    latest_msg = _progress_text(latest.get("msg", ""))
    latest_text = latest_msg if latest_step in {"过程", "结果", "工具"} else f"{latest_step}，{latest_msg}"
    latest_text = latest_text.strip(" ，。")

    if done:
        done_stages = "、".join(stage_names) if stage_names else "收集信息、分析线索、整理报告"
        return f"分析已完成，用时 {elapsed:.1f} 秒。系统已完成{done_stages}，结果已写入当前页面。"

    if stage_names:
        completed = "、".join(stage_names[:-1])
        current = stage_names[-1]
    else:
        completed = ""
        current = latest_step
    prefix = f"已运行 {elapsed:.1f} 秒，当前进度约 {percent}%。"
    if completed:
        return f"{prefix}已完成{completed}；当前正在{current}。{latest_text}。"
    return f"{prefix}当前正在{current}。{latest_text}。"


def _render_analysis_progress(
    progress_steps: List[Dict[str, str]],
    *,
    elapsed: float,
    done: bool = False,
) -> str:
    state = "分析完成" if done else "多智能体协作分析中"
    return f"**{state}**\n\n{_progress_summary_text(progress_steps, elapsed, done=done)}"


def _primary_tests(result: Dict[str, object]) -> List[str]:
    tests: List[str] = []
    for disease in _confident_diseases(result)[:2]:
        for item in disease.get("diagnostic_tests", []) or []:
            value = str(item or "").strip()
            if value and value not in tests:
                tests.append(value)
    return tests[:4]


def _warning_items(result: Dict[str, object]) -> List[str]:
    warnings = [] if _is_uncertain_result(result) else [
        str(item).strip("。；; ")
        for item in result.get("lifestyle_advice", {}).get("warning_signs", [])
        if str(item or "").strip()
    ]
    merged: List[str] = []
    for item in warnings + _contextual_warning_items(result):
        if item and item not in merged:
            merged.append(item)
    return merged[:5]


# ══════════════════════════════════════════════════════════════
# 新增渲染区块：文献 / 表型 / 生活建议 / 专家 / 免责声明
# ══════════════════════════════════════════════════════════════

def _render_literature_section(result: Dict[str, object]) -> str:
    """展示问诊报告的中文医学参考。"""
    refs = chinese_references_for_report(result)[:6]
    if not refs:
        return ""
    cards = []
    for ref in refs:
        title = str(ref.get("title", "未命名资料"))
        source = str(ref.get("source", ""))
        year = str(ref.get("year", ""))
        excerpt = str(ref.get("excerpt", ""))
        link = str(ref.get("link", ""))
        source_line = " · ".join(part for part in [source, year] if part)
        excerpt_html = (
            f'<div class="lit-excerpt">{_h(excerpt[:260])}{"…" if len(excerpt) > 260 else ""}</div>'
            if excerpt else ""
        )
        cards.append(
            f"""<div class="lit-card">
  <div class="lit-title">{_h(title)}</div>
  <div class="lit-source">{_h(source_line)} <a href="{_h(link)}" target="_blank" rel="noopener">查看来源</a></div>
  {excerpt_html}
</div>"""
        )
    return (
        '<div class="section-divider"></div>'
        '<div class="history-card">'
        '<div class="name">📚 中文医学参考</div>'
        f'{"".join(cards)}'
        '</div>'
    )


def _render_lifestyle_detail(result: Dict[str, object]) -> str:
    """渲染生活建议详情：每日习惯 + 疾病专项建议。"""
    lifestyle = result.get("lifestyle_advice", {}) or {}
    daily = [str(h).strip() for h in (lifestyle.get("daily_habits", []) or []) if str(h).strip()]
    disease = [str(a).strip() for a in (lifestyle.get("disease_specific_advice", []) or []) if str(a).strip()]
    if not daily and not disease:
        return ""
    parts = []
    if daily:
        parts.append(
            '<div class="phenotype-section">'
            '<div class="pheno-label">🕐 每日习惯建议</div>'
            '<ul class="advice-list">'
            + "".join(f"<li>{_h(item)}</li>" for item in daily[:6])
            + '</ul></div>'
        )
    if disease:
        parts.append(
            '<div class="phenotype-section">'
            '<div class="pheno-label">💊 疾病专项建议</div>'
            '<ul class="advice-list">'
            + "".join(f"<li>{_h(item)}</li>" for item in disease[:6])
            + '</ul></div>'
        )
    return (
        '<div class="history-card">'
        '<div class="name">💚 生活建议详情</div>'
        + "".join(parts)
        + '</div>'
    )


_GENERIC_DOCTOR_DISPLAY_NAMES = {
    "", "门诊接诊团队", "门诊团队", "对应专科门诊", "门诊专家",
}

_TRUSTED_HOSPITAL_INFORMATION_SOURCES = {
    "医院官方页面核验",
    "政府/医学院页面核验",
}


def _doctor_identity_text(doc: Dict[str, object]) -> str:
    """只展示已经有具体姓名的医生身份；过滤历史数据中的占位词。"""
    name = str(doc.get("name") or doc.get("expert_name") or "").strip()
    if name in _GENERIC_DOCTOR_DISPLAY_NAMES or any(
        token in name for token in ("团队", "待确认", "对应专科")
    ):
        return ""
    title = str(doc.get("title") or "").strip()
    return f"{name}，{title}" if title else name


def _hospital_detail_text(doc: Dict[str, object]) -> str:
    """返回比“门诊团队”更有用且有数据依据的医院/科室详情。"""
    details = []
    for value in (doc.get("hospital_level"), doc.get("department_note")):
        text = str(value or "").strip()
        if text and text not in details:
            details.append(text)
    return "；".join(details)


def _recommendation_heading(doc: Dict[str, object]) -> str:
    parts = [f"<strong>{_h(doc.get('hospital', ''))}</strong>"]
    if doc.get("department"):
        parts.append(f" · {_h(doc['department'])}")
    identity = _doctor_identity_text(doc)
    details = _hospital_detail_text(doc)
    parenthetical = identity or details
    if parenthetical:
        parts.append(f"（{_h(parenthetical)}）")
    return "".join(parts)


def _is_displayable_hospital_recommendation(doc: Dict[str, object]) -> bool:
    """医院推荐必须有实体、科室和可追溯来源；不接受任何占位名称。"""
    hospital = str(doc.get("hospital") or doc.get("hospital_name") or "").strip()
    department = str(doc.get("department") or "").strip()
    source = str(doc.get("information_source") or "").strip()
    evidence_url = str(doc.get("evidence_url") or "").strip()
    verified_at = str(doc.get("verified_at") or "").strip()
    if not hospital or "医院" not in hospital or not department:
        return False
    if hospital in {"推荐医院", "当地三级医院"} or re.fullmatch(r"[^\s]*三级医院", hospital):
        return False
    return (
        source in _TRUSTED_HOSPITAL_INFORMATION_SOURCES
        and evidence_url.startswith(("http://", "https://"))
        and bool(verified_at)
    )


def _recommendation_markdown_line(doc: Dict[str, object], location: str = "") -> str:
    if not _is_displayable_hospital_recommendation(doc):
        return ""
    hospital = _hospital_display(doc, location)
    department = str(doc.get("department") or "").strip()
    suffix = _doctor_identity_text(doc) or _hospital_detail_text(doc)
    line = " · ".join(part for part in (hospital, department) if part)
    return f"- {line}{f'（{suffix}）' if suffix else ''}"


def _render_specialist_cards(result: Dict[str, object], location: str = "") -> str:
    """渲染按疾病分组的专家推荐卡片，含科室和联系方式。"""
    cards = result.get("specialist_recommendations", []) or []
    items = []
    for card in cards[:3]:
        condition = str(card.get("condition", ""))
        department = str(card.get("department", ""))
        doctors = [
            doc for doc in (card.get("doctors", []) or [])
            if isinstance(doc, dict) and _is_displayable_hospital_recommendation(doc)
        ]
        if not doctors:
            continue
        header = f"{_h(condition)}"
        if department:
            header += f" — 推荐挂号 {_h(department)}"
        doc_entries = []
        for d in doctors:
            meta_parts = []
            if d.get("reason"):
                meta_parts.append(f"推荐依据：{_h(d['reason'])}")
            if d.get("information_source"):
                meta_parts.append(f"信息来源：{_h(d['information_source'])}")
            evidence_url = str(d.get("evidence_url") or d.get("website") or "").strip()
            if evidence_url.startswith(("http://", "https://")):
                evidence_title = str(d.get("evidence_title") or "查看推荐依据").strip()
                meta_parts.append(
                    f'证据页：<a href="{_h(evidence_url)}" target="_blank" '
                    f'rel="noopener noreferrer">{_h(evidence_title)}</a>'
                )
            if d.get("verified_at"):
                meta_parts.append(f"核验时间：{_h(d['verified_at'])}")
            if d.get("public_account"):
                meta_parts.append(f"公众号：{_h(d['public_account'])}")
            if d.get("phone"):
                meta_parts.append(f"电话：{_h(d['phone'])}")
            if d.get("address"):
                meta_parts.append(f"地址：{_h(d['address'])}")
            if d.get("appointment"):
                meta_parts.append(f"预约建议：{_h(d['appointment'])}")
            entry = _recommendation_heading(d)
            if meta_parts:
                entry += f"<br><span>{'；'.join(meta_parts)}</span>"
            doc_entries.append(entry)
        doc_html = "".join(f"<li>{entry}</li>" for entry in doc_entries)
        doc_html = f'<ul class="advice-list doctor-resource-list">{doc_html}</ul>'
        items.append(
            f'<div class="lit-card">'
            f'<div class="lit-title">🩺 {header}</div>'
            f'{doc_html}'
            f'</div>'
        )
    if not items:
        return ""
    return (
        '<div class="history-card">'
        '<div class="name">🏥 按病症方向匹配就诊资源</div>'
        '<div class="meta">以下是地区 + 科室的信息匹配，不是医院排名：优先显示本地资料库中城市和科室精确匹配的记录，再补充公开网页可核验结果；不代表对医院等级、距离、号源或诊疗效果的评价。就诊前请通过医院官方渠道核验排班与院区。</div>'
        + "".join(items)
        + '</div>'
    )


def _render_disclaimer_footer(result: Dict[str, object]) -> str:
    """渲染医疗免责声明（小字底部）。"""
    disclaimer = str(result.get("disclaimer", "")).replace("匹配分数不是患病概率，", "").strip()
    if not disclaimer:
        disclaimer = (
            "CCare 是多智能体 AI 健康助手，提供的信息仅供参考，"
            "不构成医疗诊断或处方。如有身体不适，请及时前往正规医疗机构就诊。"
        )
    return f'<div class="disclaimer-footer">⚠️ 免责声明：{_h(disclaimer)}</div>'


def _render_urgent_warning_section(result: Dict[str, object]) -> str:
    warning_html = "".join(f"<li>{_h(item)}</li>" for item in _warning_items(result))
    if not warning_html:
        return ""
    return f"""
<div class="alert-card active">
  <div class="rule">需要尽快线下处理的信号</div>
  <ul class="advice-list">{warning_html}</ul>
</div>
    """


def _render_action_plan(result: Dict[str, object]) -> str:
    tests = _primary_tests(result)

    # 动态生成就诊前准备事项（基于诊断结果）
    top_disease = (_confident_diseases(result) or [{}])[0]
    disease_name = str(top_disease.get("name", ""))
    disease_dept = str(top_disease.get("department", "")).strip()
    prep_items = [
        "带身份证/医保卡、既往检查报告、正在服用的药和过敏史记录。",
    ]
    if disease_name and disease_dept:
        prep_items.append(
            f"就诊时告诉医生：你主要担心{disease_name}方向，"
            f"可先挂{disease_dept}由医生进一步查体。"
        )
    disease_tests = top_disease.get("diagnostic_tests", []) or tests
    if disease_tests:
        prep_items.append(
            f"如果近期已做过{'、'.join(disease_tests[:2])}，带好报告。"
        )
    else:
        prep_items.append(
            "把本次症状的开始时间、严重程度、诱因和缓解因素写在纸上，方便向医生描述。"
        )
    warnings = _warning_items(result)
    if warnings:
        prep_items.append(f"如果出现{_h(warnings[0])}，不要等门诊，直接去急诊。")

    # 可向医生确认的问题
    questions = [str(q).strip() for q in result.get("questions_for_doctor", []) or [] if str(q).strip()]
    questions_html = ""
    if questions:
        questions_html = (
            '<div class="history-card action-plan-card">'
            '<div class="name">可向医生确认</div>'
            '<ul class="advice-list">'
            + "".join(f"<li>{_h(item)}</li>" for item in questions[:4])
            + '</ul></div>'
        )

    return f"""
<div class="history-card action-plan-card">
  <div class="name">去医院前的准备</div>
  <ul class="advice-list">{''.join(f"<li>{_h(item)}</li>" for item in prep_items)}</ul>
</div>
{questions_html}
    """


def _render_job_stream(
    job: Dict[str, object],
    title: str,
    *,
    answer: str = "",
) -> str:
    events = [item for item in job.get("progress", []) if isinstance(item, dict)]
    done = job.get("status") in ("done", "error")
    progress_text = _render_analysis_progress(
        events,
        elapsed=_job_elapsed(job),
        done=done,
    )
    if job.get("status") == "error":
        status_line = f"\n\n任务失败：{_plain_text(job.get('error', ''))}"
    elif job.get("status") == "done":
        status_line = "\n\n任务完成，结果已写入当前会话。"
    else:
        status_line = ""
    answer_text = _plain_text(answer)
    answer_block = f"\n\n{answer_text}" if answer_text else ""
    return progress_text.replace("多智能体协作分析中", title).replace("分析完成", f"{title} · 完成") + status_line + answer_block


def _autorefresh_if_running(job: object) -> None:
    if _is_job_running(job):
        time.sleep(0.45)
        st.rerun()


def _persist_diagnosis_job() -> None:
    job = st.session_state.get("diagnosis_job")
    if not isinstance(job, dict) or job.get("persisted") or job.get("status") != "done":
        return
    if job.get("owner_email") != _current_account_email():
        st.session_state.diagnosis_job = None
        return
    payload = job.get("payload", {}) if isinstance(job.get("payload"), dict) else {}
    raw_result = job.get("result") if isinstance(job.get("result"), dict) else {}
    result_payload = dict(raw_result)
    elapsed = _job_elapsed(job)
    analysis_trace = _build_analysis_trace(
        [item for item in job.get("progress", []) if isinstance(item, dict)],
        elapsed,
        done=True,
    )
    result_payload["analysis_trace"] = analysis_trace
    result_payload["location"] = str(payload.get("location") or "")
    st.session_state.diagnosis_result = result_payload
    update_patient_knowledge(
        age=int(payload.get("age") or 30),
        gender=str(payload.get("gender_label") or ""),
        weight=str(payload.get("weight_text") or ""),
        height=str(payload.get("height_text") or ""),
        location=str(payload.get("location") or ""),
        occupation=str(payload.get("occupation") or ""),
        medical_history=list(payload.get("medical_history") or []),
    )
    _append_local_record({
        "id": str(job["id"]),
        "city": str(payload.get("location") or ""),
        "symptoms": str(payload.get("symptom_text") or ""),
        "input": {key: deepcopy(value) for key, value in payload.items() if key != "checkup_images"},
        "attachment_ids": list(payload.get("attachment_ids") or []),
        "result": result_payload,
        "analysis_trace": analysis_trace,
        "profile": dict(ensure_local_knowledge().get("patient_profile", {})),
        "type": "diagnosis",
    })
    job["persisted"] = True


def _persist_chat_job(memory: ConversationMemory, city: str) -> None:
    job = st.session_state.get("chat_job")
    if not isinstance(job, dict) or job.get("persisted") or job.get("status") not in ("done", "error"):
        return
    if job.get("owner_email") != _current_account_email():
        st.session_state.chat_job = None
        return
    if job.get("status") == "error":
        response = QAResponse(
            content=f"回答生成失败：{job.get('error', '未知错误')}",
            intent_type=IntentType.GENERAL_MEDICAL,
        )
    else:
        response = job.get("result")
        if not isinstance(response, QAResponse):
            response = QAResponse(
                content=str(job.get("partial") or "我暂时没有组织出有效回答，请补充上下文后再试。"),
                intent_type=IntentType.GENERAL_MEDICAL,
            )
    worker_snapshot = job.get("conversation_state")
    if job.get("status") == "done" and isinstance(worker_snapshot, dict):
        initial_profile = job.get("initial_patient_info", {})
        updates = {
            key: deepcopy(value) for key, value in worker_snapshot.get("patient_info", {}).items()
            if value != initial_profile.get(key) and memory.patient_info.get(key) == initial_profile.get(key)
        }
        if updates:
            memory.update_patient_info(**updates)
        if response.diagnostic_result:
            memory.diagnosis_cache = deepcopy(worker_snapshot.get("diagnosis_cache"))
    memory.add_assistant_message(
        response.content,
        intent_type=response.intent_type,
        diagnostic=response.diagnostic_result,
        suggestions=response.suggestions,
        sources=response.sources,
    )
    if response.diagnostic_result:
        _append_local_record({
            "id": str(job["id"]),
            "city": city,
            "symptoms": str((job.get("payload") or {}).get("prompt") or "")[:80],
            "result": {
                "potential_diagnoses": response.diagnostic_result.get("diseases", []),
                "doctor_recommendations": response.diagnostic_result.get("doctors", []),
                "lifestyle_advice": response.diagnostic_result.get("lifestyle", {}),
                "next_steps": response.diagnostic_result.get("next_steps", []),
            },
            "analysis_trace": _build_analysis_trace(
                [item for item in job.get("progress", []) if isinstance(item, dict)],
                _job_elapsed(job),
                done=True,
            ),
            "type": "chat_diagnosis",
            "attachment_ids": list((job.get("payload") or {}).get("attachment_ids") or []),
        })
    job["persisted"] = True
    st.session_state.chat_job = None
    _save_account_memory()


@st.cache_data(ttl=300, max_entries=128, show_spinner=False)
def _lookup_city_hospitals(city: str, api_key: str) -> list[dict[str, str]] | None:
    return search_city_hospitals(city, api_key)


def _render_city_hospitals(location: str) -> None:
    city = location.strip().removesuffix("市")
    hospitals = [
        hospital for hospital in get_hospital_db().query_by_city(city)
        if hospital.get("directory_url", "").startswith("https://")
    ]
    source = "官方资料"
    api_key = os.getenv("CCARE_AMAP_WEB_KEY", "").strip()
    with st.expander(f"{city} · 当地医院推荐"):
        if not hospitals and api_key:
            with st.spinner("正在查询当地医院…"):
                hospitals = _lookup_city_hospitals(city, api_key)
            source = "高德地图"

        if hospitals:
            st.caption("按所在城市提供综合医院参考。就诊前请确认院区、接诊科室和挂号安排。")
            items = []
            for hospital in hospitals[:3]:
                items.append(
                    f'<li><strong>{_h(hospital["name"])}</strong> · {_h(hospital["address"])} '
                    f'<a href="{_h(hospital["directory_url"])}" target="_blank" '
                    f'rel="noopener noreferrer">{source}</a></li>'
                )
            st.markdown('<ul class="advice-list">' + "".join(items) + "</ul>", unsafe_allow_html=True)
        elif hospitals is None:
            st.caption("地图查询暂时不可用，可通过下方入口继续查找。")
        else:
            st.caption(f"暂未找到{city}的医院条目，可通过下方入口继续查找。")

        st.markdown(
            f"[在高德地图查找{city}的医院]({hospital_map_url(city)}) · "
            "[核验医疗机构执业信息](https://app.gjzwfw.gov.cn/jmopen/webapp/html5/zwfwunitsearch/index.html)"
        )


def render_diagnosis() -> None:
    render_obsidian_controls(
        _current_account_email(), dict(ensure_local_knowledge().get("patient_profile", {})),
        list(ensure_local_knowledge().get("inquiry_records", [])), build_watch_health_context(),
        **_obsidian_remote_options(),
    )
    _restore_diagnosis_form()
    if st.session_state.get("account_diagnosis_form"):
        st.caption("已恢复保存的表单，请核对病史、用药和症状是否仍适用于本次分析。")
    st.markdown(
        """
<div class="page-head">
  <div>
    <div class="page-eyebrow">CLINICAL INTAKE</div>
    <h2>病情诊断</h2>
    <div class="sub">把症状、病史、用药、过敏和检查资料收进同一条线索，结果会保存到当前账号的健康档案和询问记录。</div>
  </div>
  <div class="status-pill">结构化问诊</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="diag_card_basic"):
        st.markdown(_section_label(1, "基本信息"), unsafe_allow_html=True)
        top_a, top_b, top_c = st.columns([1, 1, 1.4])
        with top_a:
            age = st.number_input("年龄", min_value=1, max_value=120, step=1, key="diag_age")
        with top_b:
            gender_label = st.selectbox("性别", ["男", "女"], key="diag_gender")
        with top_c:
            city_choice = st.selectbox(
                "所在城市",
                ["石家庄", "北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "其他/手动输入"],
                key="diag_city_choice",
            )
            if city_choice == "其他/手动输入":
                custom_city = st.text_input("输入城市", placeholder="例如：南京市、佛山市", key="diag_city_custom")
            else:
                custom_city = ""
        low_a, low_b, low_c = st.columns([1, 1, 1.4])
        with low_a:
            weight = st.number_input("体重(kg)", min_value=1.0, max_value=300.0, step=0.5, key="diag_weight")
        with low_b:
            height = st.number_input("身高(cm)", min_value=30.0, max_value=250.0, step=0.5, key="diag_height")
        with low_c:
            occupation = st.text_input("职业/工种", placeholder="办公室文员/司机/学生...", key="diag_occupation")
        weight_text = _fmt_number(weight)
        height_text = _fmt_number(height)
        location = custom_city.strip() if city_choice == "其他/手动输入" else city_choice
        city_error = ""
        occupation_error = ""
        if city_choice == "其他/手动输入" and location and (
            not re.fullmatch(r"[\u3400-\u9fff]{2,12}", location) or not _looks_like_city(location)
        ):
            city_error = "请输入真实城市/地区名称，例如：石家庄、北京市、长沙市。"
            st.warning(city_error)
        if occupation.strip():
            occupation_error = _field_mismatch_reason("occupation", occupation)
        if occupation_error:
            st.warning(occupation_error)
        update_patient_knowledge(
            age=int(age),
            gender=gender_label,
            weight=weight_text,
            height=height_text,
            location=location,
            occupation=occupation.strip(),
        )

    if location and not city_error:
        _render_city_hospitals(location)

    symptom_col = st.container()
    history_col = st.container()
    with symptom_col:
        with st.container(key="diag_card_symptom"):
            st.markdown(_section_label(2, "主要症状"), unsafe_allow_html=True)
            current_symptom_text = str(st.session_state.get("diag_symptom_text", ""))
            symptom_text = st.text_area(
                "请描述主要不适（必填）",
                placeholder=_symptom_placeholder(current_symptom_text, gender_label),
                height=_symptom_textarea_height(current_symptom_text),
                key="diag_symptom_text",
                on_change=_on_symptom_change,
            )
            st.markdown(
                f'<div id="symptom-live-hint" class="symptom-hint-line">还需要补充：{_h(_smart_hint(symptom_text, gender_label))}</div>',
                unsafe_allow_html=True,
            )
            # A submission must not wait for a separate symptom hint request.
            llm_hint = None
            if not st.session_state.get("diag_analyze") and not _is_job_running(st.session_state.get("diagnosis_job")):
                llm_hint = _try_llm_symptom_hint(symptom_text, gender_label)
            if llm_hint:
                st.markdown(
                    f'<div class="symptom-hint-line" style="border-color:rgba(247,184,139,.30);'
                    f'background:linear-gradient(135deg,rgba(247,184,139,.12),rgba(8,20,34,.58));">'
                    f'💡 AI分析：{_h(llm_hint)}</div>',
                    unsafe_allow_html=True,
                )
            _render_symptom_live_hint_script(gender_label)
            duration = "未说明"
            severity = onset = body_part = accompanying = prev_episode = ""

    with history_col:
        with st.container(key="diag_card_history"):
            st.markdown(_section_label(3, "病史与用药"), unsafe_allow_html=True)
            HIST_PRESETS = ["无", "高血压", "糖尿病", "冠心病", "哮喘", "肝炎", "肾病", "胃病", "肿瘤", "手术史", "外伤史", "住院史", "其他…"]
            DRUG_PRESETS = ["无", "降压药", "降糖药", "抗凝药", "激素", "止痛药", "抗生素", "保健品", "中药", "其他…"]
            for state_key in ("diag_hist", "diag_drug"):
                if st.session_state.get(state_key) in (None, "", "无/否认"):
                    st.session_state[state_key] = "无"
            h1, h2 = st.columns(2)
            with h1:
                hist_choice = st.selectbox("既往病史", HIST_PRESETS, key="diag_hist")
            with h2:
                drug_choice = st.selectbox("用药记录", DRUG_PRESETS, key="diag_drug")
            hist_custom = st.text_input("补充既往病史", placeholder="可补充：甲状腺结节、胆结石、骨折史…", key="diag_hist_custom")
            drug_custom = st.text_input("补充用药记录", placeholder="可补充：硝苯地平、二甲双胍、阿莫西林…", key="diag_drug_custom")
            history_error = ""
            medication_error = ""
            if hist_custom.strip():
                history_error = _field_mismatch_reason("history", hist_custom)
            if history_error:
                st.warning(history_error)
            if drug_custom.strip():
                medication_error = _field_mismatch_reason("medication", drug_custom)
            if medication_error:
                st.warning(medication_error)
            hist_text = _merge_select_and_free(hist_choice, hist_custom)
            drug_text = _merge_select_and_free(drug_choice, drug_custom)

    lmp = regular = preg = abnorm = ""
    risk_col = st.container()
    checkup_col = st.container()
    with risk_col:
        with st.container(key="diag_card_risk"):
            st.markdown(_section_label(4, "风险背景"), unsafe_allow_html=True)
            ALLERGY_PRESETS = ["无", "青霉素", "头孢", "磺胺", "阿司匹林", "海鲜", "花粉", "酒精", "造影剂", "其他…"]
            FAMILY_PRESETS = ["无", "父亲高血压", "母亲糖尿病", "父母冠心病", "兄弟姐妹类似症状", "其他…"]
            EXPO_PRESETS = ["无", "家人感冒", "同事感冒", "近期外出旅行", "接触宠物", "粉尘/化学物", "近期接种疫苗", "其他…"]
            for state_key in ("diag_allergy", "diag_family", "diag_expo"):
                if st.session_state.get(state_key) in (None, "", "无/否认"):
                    st.session_state[state_key] = "无"
            r1, r2 = st.columns(2)
            with r1:
                allergy_choice = st.selectbox("过敏史", ALLERGY_PRESETS, key="diag_allergy")
            with r2:
                family_choice = st.selectbox("家族史", FAMILY_PRESETS, key="diag_family")
            allergy_custom = st.text_input("补充过敏原", placeholder="可补充：芒果、尘螨、乳胶…", key="diag_allergy_custom")
            family_custom = st.text_input("补充家族史", placeholder="可补充：父亲高血压；母亲糖尿病…", key="diag_family_custom")
            allergy_error = _field_mismatch_reason("allergy", allergy_custom) if allergy_custom.strip() else ""
            family_error = _field_mismatch_reason("family", family_custom) if family_custom.strip() else ""
            if allergy_error:
                st.warning(allergy_error)
            if family_error:
                st.warning(family_error)
            allergy_text = _merge_select_and_free(allergy_choice, allergy_custom)
            family = _merge_select_and_free(family_choice, family_custom)
            expo_choice = st.selectbox("接触史/暴露史", EXPO_PRESETS, key="diag_expo")
            expo_custom = st.text_input("补充接触/暴露", placeholder="可补充：入住新装修房屋、蚊虫叮咬…", key="diag_expo_custom")
            exposure_error = _field_mismatch_reason("exposure", expo_custom) if expo_custom.strip() else ""
            if exposure_error:
                st.warning(exposure_error)
            expo_text = _merge_select_and_free(expo_choice, expo_custom)

        if gender_label == "女":
            with st.container(key="diag_card_female"):
                st.markdown(_section_label(5, "女性健康信息"), unsafe_allow_html=True)
                m1, m2 = st.columns(2)
                with m1:
                    lmp = st.text_input("末次月经日期", placeholder="2026-06-01", key="diag_lmp")
                with m2:
                    regular = st.selectbox("月经是否规律", ["", "规律", "不规律", "已绝经", "哺乳期"], key="diag_period")
                m3, m4 = st.columns(2)
                with m3:
                    preg = st.selectbox("是否可能怀孕？", ["", "不确定", "否", "是（已确认）", "备孕中"], key="diag_pregnant")
                with m4:
                    abnorm = st.text_input("异常月经/痛经等", placeholder="痛经、量多、周期紊乱...", key="diag_abnorm_m")

    with checkup_col:
        with st.container(key="diag_card_checkup"):
            st.markdown(_section_label(6 if gender_label == "女" else 5, "检查报告与分析"), unsafe_allow_html=True)
            checkup_image_bytes: List[bytes] = []
            checkup_image_names: List[str] = []
            checkup_image_error = ""
            saved_image_ids = list(st.session_state.get("account_diagnosis_form", {}).get("attachment_ids", []))
            checkup_images = st.file_uploader(
                "上传检查报告图片（可选）",
                type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                key="diag_checkup_img",
                help="支持 PNG、JPEG、WebP；每次最多 4 张，每张不超过 10 MB。",
            )
            if checkup_images:
                try:
                    checkup_image_bytes, checkup_image_names = validate_image_uploads(checkup_images)
                except UploadValidationError as exc:
                    checkup_image_error = str(exc)
                    st.error(checkup_image_error)
                else:
                    saved_image_ids = _archive_account_images(checkup_image_bytes, checkup_image_names)
                    form = dict(st.session_state.get("account_diagnosis_form", {}))
                    form["attachment_ids"] = saved_image_ids
                    st.session_state.account_diagnosis_form = form
                    cols = st.columns(min(len(checkup_images), 4))
                    for i, img_file in enumerate(checkup_images):
                        with cols[i % 4]:
                            st.image(img_file, use_container_width=True, caption=img_file.name)
            elif saved_image_ids:
                try:
                    checkup_image_bytes, checkup_image_names = restore_images(
                        st.session_state.get("account_attachments", {}), saved_image_ids,
                    )
                except ValueError as exc:
                    checkup_image_error = str(exc)
                    st.error(checkup_image_error)
                else:
                    st.caption("已恢复上次保存的检查图片，请核对是否适用于本次分析。")
                    for data, name in zip(checkup_image_bytes, checkup_image_names):
                        st.image(data, use_container_width=True, caption=name)
                if st.button("本次移除已恢复的检查图片", key="remove_restored_checkup_images"):
                    st.session_state.account_diagnosis_form["attachment_ids"] = []
                    _save_account_memory()
                    st.rerun()
            checkup_text = st.text_area(
                "检查报告文字描述（可选）",
                placeholder='如：2026-05-20 心电图正常；血常规白细胞偏高；胸片未见异常。无写"无"。',
                height=96,
                key="diag_checkup",
            )
            action_col, trace_col = st.columns([.64, .36])
            with action_col:
                analyze = st.button("开始 AI 综合诊断分析", key="diag_analyze", type="primary", use_container_width=True)
            with trace_col:
                show_analysis_progress = st.toggle("显示分析过程", key="diag_show_analysis_progress")

    _capture_diagnosis_form()

    # ═══════════════════ 结果展示 ═══════════════════
    validation = st.empty()
    output = st.empty()
    report = st.empty()
    if analyze:
        # 症状文本（仅症状相关内容，体重/身高分离为独立参数）
        parts = [symptom_text]
        if accompanying.strip() and accompanying.strip() != "无": parts.append(f"伴随：{accompanying.strip()}")
        if body_part: parts.append(f"部位：{body_part}")
        if onset: parts.append(f"发作：{onset}")
        if duration != "未说明": parts.append(f"持续：{duration}")
        if severity: parts.append(f"程度：{severity}")
        if prev_episode.strip(): parts.append(f"既往类似：{prev_episode.strip()}")
        if checkup_text.strip() and checkup_text.strip() != "无": parts.append(f"检查：{checkup_text.strip()}")
        combined = "；".join(parts)

        # 基础体征（单独传递，不混入症状文本）
        patient_extra = {}
        if weight_text:
            patient_extra["weight_kg"] = float(weight_text)
        if height_text:
            patient_extra["height_cm"] = float(height_text)

        mh = []
        if hist_text.strip() and not any(w in hist_text for w in ("无","否","没有","否认")):
            mh.append("既往："+hist_text.strip())
        if drug_text.strip() and not any(w in drug_text for w in ("无","否","没有","否认")):
            mh.append("用药："+drug_text.strip())
        if allergy_text.strip() and not any(w in allergy_text for w in ("无","否","没有","否认")):
            mh.append("过敏："+allergy_text.strip())
        if expo_text.strip() and not any(w in expo_text for w in ("无","否","没有","否认")):
            mh.append("接触："+expo_text.strip())
        if family.strip() and family.strip() != "无": mh.append(f"家族：{family.strip()}")
        if gender_label == "女":
            fp = []
            if lmp.strip(): fp.append(f"末次月经{lmp}")
            if regular: fp.append(f"月经{regular}")
            if preg: fp.append(f"怀孕:{preg}")
            if abnorm.strip(): fp.append(abnorm.strip())
            if fp: mh.append("月经/妊娠："+"; ".join(fp))

        if not location:
            validation.error("请选择所在城市。")
        elif checkup_image_error:
            validation.error(checkup_image_error)
        elif city_error or occupation_error or history_error or medication_error or allergy_error or family_error or exposure_error:
            with validation.container():
                for message in (city_error, occupation_error, history_error, medication_error, allergy_error, family_error, exposure_error):
                    if message:
                        st.error(message)
        elif len(symptom_text.strip()) < 4:
            validation.warning("请先输入症状描述。")
        else:
            if _is_job_running(st.session_state.get("diagnosis_job")):
                validation.warning("已有诊断任务正在后台运行，请等待当前任务完成。")
            else:
                payload = {
                    "combined": combined,
                    "location": location,
                    "age": int(age),
                    "gender_label": gender_label,
                    "gender": {"男": "male", "女": "female"}[gender_label],
                    "medical_history": mh,
                    "checkup_images": checkup_image_bytes,
                    "attachment_ids": saved_image_ids,
                    "diagnosis_form": deepcopy(st.session_state.get("account_diagnosis_form", {})),
                    "weight_kg": patient_extra.get("weight_kg"),
                    "height_cm": patient_extra.get("height_cm"),
                    "weight_text": weight_text,
                    "height_text": height_text,
                    "occupation": occupation.strip(),
                    "symptom_text": symptom_text.strip(),
                    "health_context": build_watch_health_context(),
                }
                job = _new_background_job("diagnosis", payload)
                st.session_state.diagnosis_job = job
                _job_append(job, "🟢", "任务启动", "正在建立诊断流")

    diagnosis_job = st.session_state.get("diagnosis_job")
    if _is_job_running(diagnosis_job):
        _stream_diagnosis_job(diagnosis_job, output, show_progress=show_analysis_progress)
    _persist_diagnosis_job()
    result = st.session_state.diagnosis_result
    failed = isinstance(diagnosis_job, dict) and diagnosis_job.get("status") == "error"
    if failed or result:
        # A new block keeps Streamlit from retaining children of the live
        # panel when the final report has fewer elements than the preview.
        with report.container():
            if failed:
                st.error(f"诊断分析失败：{_plain_text(diagnosis_job.get('error'))}")
                if result:
                    st.caption("上次分析结果")
            if result:
                _render_diagnosis_result(result)


def _render_diagnosis_result(result: Dict[str, object]) -> None:
    st.write("")
    # 非医疗输入：显示简洁提示，不渲染诊断卡片和医院推荐
    if result.get("source") == "non_medical_query_guard":
        st.info("ℹ️ 您的输入未识别为医疗健康问题，请描述具体症状、不适或健康咨询需求。")
        st.caption("提示：描述身体部位的不适、疼痛、异常感觉，或询问就医/用药建议，可获得诊断推荐。")
        return
    triage_level = str(result.get("triage_level") or "routine")
    profile = result.get("phenotype_profile")
    raw_only = isinstance(profile, dict) and profile.get("extraction_status") == "raw_only"
    if triage_level in {"emergency", "insufficient"}:
        engineering_meta = result.get("engineering_meta")
        analyzed = isinstance(engineering_meta, dict) and engineering_meta.get("candidate_status")
        title = "已识别的症状" if analyzed else "安全分层结果"
        if raw_only and analyzed:
            title = "本次描述分析"
        st.markdown(
            '<div class="result-overview">'
            f'<div class="card-title">{title}</div>'
            f'<div class="card-muted">{_h(_public_patient_summary(result.get("patient_summary")) or "当前不会生成疾病方向。")}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown(_render_condition_cards(result), unsafe_allow_html=True)
        st.markdown(_render_disclaimer_footer(result), unsafe_allow_html=True)
        return
    if raw_only:
        st.caption("症状结构化未完成。本次直接按您的原文分析，已跳过依赖结构化症状的参考资料检索。")
    result_location = str(result.get("location") or "") or next(
        (
            str(record.get("city") or "")
            for record in st.session_state.diagnosis_records
            if record.get("type") == "diagnosis" and record.get("result") == result
        ),
        "",
    )
    result_html_row1 = (
        f"""
<div class="result-grid">
  <div class="glass-card">
  <div class="card-title">症状相关方向（不是确诊）</div>
    {_render_condition_cards(result)}
  </div>
</div>
        """
    )
    if hasattr(st, "html"):
        st.html(result_html_row1)
    else:
        st.markdown(result_html_row1, unsafe_allow_html=True)

    care_sections = (
        _render_lifestyle_detail(result)
        + _render_urgent_warning_section(result)
        + _render_specialist_cards(result, result_location)
        + f"""
<div class="glass-card">
  <div class="card-title">下一步处理建议</div>
  <div class="card-muted">保留就诊准备和可向医生确认的问题。</div>
  {_render_action_plan(result)}
</div>
        """
        + _render_disclaimer_footer(result)
    )
    if care_sections.strip():
        st.markdown(f'<div class="result-flow">{care_sections}</div>', unsafe_allow_html=True)

    references = _render_literature_section(result)
    if references.strip():
        st.markdown(f'<div class="result-flow">{references}</div>', unsafe_allow_html=True)


def render_chat() -> None:
    render_obsidian_controls(
        _current_account_email(), dict(ensure_local_knowledge().get("patient_profile", {})),
        list(ensure_local_knowledge().get("inquiry_records", [])), build_watch_health_context(),
        **_obsidian_remote_options(),
    )
    if "main_chat_memory" not in st.session_state:
        st.session_state.main_chat_memory = ConversationMemory(st.session_state, max_turns=40, session_id="main_chat")
    if "main_chat_flow" not in st.session_state:
        st.session_state.main_chat_flow = DiagnosticFlow()
    if "main_chat_router" not in st.session_state:
        st.session_state.main_chat_router = SmartRouter()
    if "main_chat_agent" not in st.session_state:
        st.session_state.main_chat_agent = MedicalQAAgent()

    memory = st.session_state.main_chat_memory
    flow = st.session_state.main_chat_flow
    router = st.session_state.main_chat_router
    qa = st.session_state.main_chat_agent
    sync_memory_with_local_knowledge(memory)
    city = current_location()
    memory.update_patient_info(location=city)
    _persist_chat_job(memory, city)

    with st.container(key="chat_shell"):
        st.markdown(
            f"""
<div class="page-head" style="margin-bottom:.3rem;">
  <div>
    <div class="page-eyebrow">CONTEXTUAL CARE</div>
    <h2>交互对话</h2>
    <div class="sub">结合健康档案、本地知识与联网资料，解答检查、药物和健康问题。当前地区：{_h(city)}。</div>
  </div>
  <div class="status-pill">上下文已接入账号健康档案</div>
</div>
            """,
            unsafe_allow_html=True,
        )

        if not memory.messages:
            st.markdown(
                '<div class="chat-welcome">'
                '<div class="chat-welcome-mark" aria-hidden="true">+</div>'
                '<h3>今天，有什么想聊聊？</h3>'
                '<p>从一个身体感受、一份检查报告，或一个健康问题开始。</p>'
                '</div>',
                unsafe_allow_html=True,
            )

        # 图片上传（检查报告/药品照片）
        chat_images = st.file_uploader(
            "上传图片（可选）", type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True, key="chat_img_upload",
            help="支持 PNG、JPEG、WebP；每次最多 4 张，每张不超过 10 MB。"
        )
        chat_image_bytes: List[bytes] = []
        chat_image_names: List[str] = []
        chat_image_error = ""
        if chat_images:
            try:
                chat_image_bytes, chat_image_names = validate_image_uploads(chat_images)
            except UploadValidationError as exc:
                chat_image_error = str(exc)
                st.error(chat_image_error)

        for msg in memory.messages[-10:]:
            avatar = "user" if msg.role == MessageRole.USER else "assistant"
            with st.chat_message(avatar):
                st.markdown(msg.content)
                imgs = msg.metadata.get("images")
                if imgs:
                    cols = st.columns(min(len(imgs), 4))
                    for i, (name, _b64) in enumerate(imgs):
                        with cols[i % 4]:
                            st.caption(f"附件：{name}")
                _render_saved_attachments(
                    msg.metadata.get("attachment_ids", []),
                    key_prefix=f"chat_attachment_{msg.timestamp.isoformat()}_{avatar}",
                )
                dx = msg.metadata.get("diagnostic")
                displayable_doctors = [
                    doc for doc in ((dx or {}).get("doctors", []) or [])
                    if isinstance(doc, dict) and _is_displayable_hospital_recommendation(doc)
                ]
                if dx and displayable_doctors:
                    with st.expander("查看诊断与推荐"):
                        for item in dx.get("diseases", [])[:2]:
                            st.markdown(f"**{item.get('name')}**")
                        for doc in displayable_doctors[:2]:
                            line = _recommendation_markdown_line(doc, city)
                            if line:
                                st.markdown(line)

        chat_job = st.session_state.get("chat_job")
        if isinstance(chat_job, dict) and chat_job.get("status") in ("running", "error"):
            partial = str(chat_job.get("partial") or "")
            if chat_job.get("status") == "running" and partial:
                partial += "▌"
            with st.chat_message("assistant"):
                st.markdown(_render_job_stream(chat_job, "CCare 正在处理", answer=partial))
            _autorefresh_if_running(chat_job)

        prompt = st.chat_input("输入问题，例如：我这个情况需要做什么检查？")
        if prompt:
            if chat_image_error:
                st.error(chat_image_error)
                return
            if _is_job_running(st.session_state.get("chat_job")):
                st.warning("当前还有一个问题正在后台生成回答，请稍等完成后再发送。")
                st.rerun()
            _img_bytes = chat_image_bytes
            _img_names = chat_image_names
            attachment_ids = _archive_account_images(_img_bytes, _img_names)
            memory.add_user_message(
                prompt, images=list(zip(_img_names, ["..."] * len(_img_names))) if _img_names else None,
                attachment_ids=attachment_ids,
            )
            _save_account_memory()
            worker_memory = ConversationMemory(SimpleNamespace(), max_turns=40)
            worker_memory.restore_state(memory.export_state())
            job = _new_background_job("chat", {
                "prompt": prompt,
                "city": city,
                "image_names": _img_names,
                "images": _img_bytes,
                "attachment_ids": attachment_ids,
                "health_context": build_watch_health_context(),
            })
            job["initial_patient_info"] = deepcopy(worker_memory.patient_info)
            st.session_state.chat_job = job
            _job_append(job, "🟢", "任务启动", f"已收到问题，附件 {len(_img_names)} 个")

            def _run_chat_job(job_ref: Dict[str, object]) -> None:
                try:
                    payload = job_ref.get("payload", {}) if isinstance(job_ref.get("payload"), dict) else {}
                    question = str(payload.get("prompt") or "")
                    images = list(payload.get("images") or [])
                    _job_append(job_ref, "🧭", "问题分类", "调用 SmartRouter.classify")
                    intent = router.classify(question, worker_memory)
                    intent_label = {
                        IntentType.SYMPTOM_DESCRIPTION: "症状描述",
                        IntentType.GREETING: "问候",
                        IntentType.FOLLOW_UP: "追问",
                        IntentType.GENERAL_MEDICAL: "医学问答",
                    }.get(intent, "医学问答")
                    _job_append(job_ref, "🏷️", "分类完成", f"识别为：{intent_label}")

                    if intent == IntentType.SYMPTOM_DESCRIPTION:
                        _job_append(job_ref, "🩺", "诊断流程", "调用 DiagnosticFlow.process 并透传多智能体事件")
                        response = flow.process(
                            question,
                            location=city or "未提供地区",
                            memory=worker_memory,
                            images=images or None,
                            health_context=payload.get("health_context", {}),
                            progress_callback=lambda icon, step, msg: _job_append(job_ref, icon, step, msg),
                        )
                    elif intent == IntentType.GREETING:
                        _job_append(job_ref, "💬", "直接回复", "问候消息无需检索知识库")
                        response = QAResponse(
                            content="你好，我在。可以把检查报告或药品照片发给我，我来帮你分析。",
                            intent_type=IntentType.GREETING,
                        )
                    else:
                        accumulated = ""
                        answer_sources = []
                        _job_append(job_ref, "🔎", "问答流程", "进入 MedicalQAAgent.answer_stream")
                        for item in qa.answer_stream(question, worker_memory, images=images or None):
                            if isinstance(item, str):
                                _job_append(job_ref, "⚙️", "执行事件", item)
                            elif isinstance(item, dict) and item.get("type") == "token":
                                accumulated += str(item.get("text") or "")
                                job_ref["partial"] = accumulated
                            elif isinstance(item, dict) and item.get("type") == "sources":
                                answer_sources = list(item.get("sources") or [])
                        if not accumulated.strip():
                            _job_append(job_ref, "↩️", "问答回退", "流式生成未返回正文，调用非流式 answer")
                            response = qa.answer(question, worker_memory, images=images or None)
                            job_ref["partial"] = response.content
                        else:
                            response = QAResponse(
                                content=accumulated, intent_type=IntentType.GENERAL_MEDICAL,
                                sources=answer_sources,
                            )

                    job_ref["partial"] = response.content
                    job_ref["conversation_state"] = worker_memory.export_state()
                    _job_append(job_ref, "✅", "回答生成", "回答已完成并等待写入对话")
                    _finish_job(job_ref, result=response)
                except Exception as exc:
                    _finish_job(job_ref, error=str(exc))

            thread = threading.Thread(target=copy_context().run, args=(_run_chat_job, job), daemon=True)
            job["thread"] = thread
            thread.start()
            st.rerun()


def render_settings() -> None:
    with st.container(key="settings_page"):
        st.html('<div class="page-head"><h2>设置</h2></div>')
        st.subheader("连接手表", anchor=False)
        render_mobile_sync_status()


@st.fragment(run_every=3.0)
def render_mobile_sync_status() -> None:
    bridge = MOBILE_SYNC_BRIDGE
    if bridge.get("disabled"):
        st.info("当前环境未启用手表同步服务。")
        return

    server = _mobile_sync_server()
    owner_key = _current_sync_owner()
    server_status = (
        server.receiver_status(owner_key, include_devices=True)
        if server is not None and owner_key
        else {}
    )
    realtime_connections = int(server_status.get("realtimeConnections", 0) or 0)
    connected_devices = server_status.get("connectedDevices", [])
    if not isinstance(connected_devices, list):
        connected_devices = []

    if bridge.get("running"):
        server_url = local_lan_address(int(bridge.get("port", 8765)))
        public_sync_url = bool(os.getenv("CCARE_SYNC_PUBLIC_URL", "").strip())
        st.success("实时同步服务已就绪。请在移动端填写下方服务地址和设备绑定码。")
        st.markdown("**同步服务地址**")
        st.code(server_url, language=None, wrap_lines=True)
        if public_sync_url:
            st.caption("所有用户使用同一个 HTTPS 同步地址，健康数据按登录账号隔离。")
        else:
            st.caption(
                "当前为本地测试地址。正式部署时由管理员配置统一的 HTTPS 同步域名，"
                "用户无需填写电脑局域网地址。"
            )
        st.markdown("**自定义设备绑定码**")
        has_custom_code = bool(server is not None and owner_key and server.has_custom_pairing_code(owner_key))
        if has_custom_code:
            st.success("当前使用自定义绑定码。")
            st.caption("请在手机端填写你设置的绑定码；忘记时可在下方重新设置。")
        _restore_custom_pairing_input(owner_key)
        with st.form("custom_pairing_code_form", clear_on_submit=False, border=False):
            st.text_input(
                "自定义绑定码", type="password", key="sync_custom_pairing_input", max_chars=64,
                help="16–64 位，包含字母和数字，可使用连字符 - 和下划线 _；区分大小写。",
            )
            st.form_submit_button(
                "保存自定义绑定码",
                disabled=server is None or not bool(owner_key),
                on_click=_save_current_custom_pairing_code,
            )
        pairing_notice = st.session_state.get("sync_pairing_notice")
        if isinstance(pairing_notice, tuple) and len(pairing_notice) == 2:
            notice_level, notice_text = pairing_notice
            if notice_level == "success":
                st.success(str(notice_text))
            else:
                st.error(str(notice_text))

        st.divider()
        st.subheader("设备与同步状态", anchor=False)
        if realtime_connections:
            st.success(f"网络通道已连接：{realtime_connections} 台设备在线")
        else:
            st.info("当前没有在线设备，正在等待移动端建立配对连接。")

        if connected_devices:
            st.markdown("**已连接设备**")
            device_cards: List[str] = []
            for raw_device in connected_devices:
                device = raw_device if isinstance(raw_device, dict) else {}
                manufacturer = str(device.get("manufacturer") or "").strip()
                model = str(device.get("model") or "待识别设备").strip()
                if manufacturer and manufacturer.casefold() not in model.casefold():
                    display_name = f"{manufacturer} {model}"
                else:
                    display_name = model or manufacturer or "待识别设备"
                os_version = str(device.get("osVersion") or "系统版本未上报").strip()
                app_version = str(device.get("appVersion") or "App 版本未上报").strip()
                connected_at = device.get("connectedAt", 0)
                try:
                    connected_text = datetime.fromtimestamp(
                        float(connected_at) / 1000
                    ).strftime("%Y-%m-%d %H:%M:%S")
                except (TypeError, ValueError, OSError):
                    connected_text = "连接时间未知"
                has_device_snapshot = bool(device.get("hasSnapshot"))
                state_class = "" if has_device_snapshot else " waiting"
                state_text = "数据已接收" if has_device_snapshot else "等待运动数据"
                device_cards.append(
                    f"""
<div class="sync-device-card">
  <div>
    <div class="sync-device-name">{_h(display_name)}</div>
    <div class="sync-device-meta">{_h(os_version)} · CCare Watch {_h(app_version)}</div>
    <div class="sync-device-time">连接于 {_h(connected_text)}</div>
  </div>
  <div class="sync-device-state{state_class}">{_h(state_text)}</div>
</div>
                        """
                )
            st.markdown(
                '<div class="sync-device-list">' + "".join(device_cards) + "</div>",
                unsafe_allow_html=True,
            )
    else:
        st.error(f"同步接收服务启动失败：{bridge.get('error') or '未知错误'}")
        st.caption("请检查同步服务配置或联系系统管理员。")

    snapshot = load_mobile_snapshot()
    if snapshot:
        synced_at = snapshot.get("updatedAt", 0)
        try:
            synced_text = datetime.fromtimestamp(float(synced_at) / 1000).strftime("%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError, OSError):
            synced_text = "时间未知"
        st.success(f"已通过当前设备配对收到运动数据（{synced_text}），agent 问答和病情诊断将使用这份活动背景。")
    elif bridge.get("running") and realtime_connections:
        st.info(
            "设备网络连接已建立，但尚未收到运动数据。连接成功只表示传输通道可用；"
            "请在移动端首页完成 HUAWEI Health 授权并执行一次数据同步。"
        )
    elif bridge.get("running"):
        st.info("尚未收到运动数据。请先连接移动端，并在移动端首页完成健康数据同步。")

    if bridge.get("running"):
        st.caption("连接状态和运动数据每 3 秒自动刷新。")
        if st.button("刷新连接状态和数据", key="refresh_ccare_watch_snapshot"):
            st.rerun(scope="app")

    if server is not None and owner_key:
        st.divider()
        st.subheader("我的同步数据权利", anchor=False)
        export_payload = {
            "schemaVersion": 1,
            "exportedAt": int(time.time() * 1000),
            "retentionDays": 30,
            "latestSnapshot": snapshot,
            "history": load_mobile_snapshot_history(),
        }
        export_bytes = json.dumps(
            export_payload,
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8")
        if st.download_button(
            "导出我的同步数据",
            data=export_bytes,
            file_name="ccare-synced-health-data.json",
            mime="application/json",
            key="export_synced_health_data",
        ):
            _record_sync_user_audit("synced_personal_data_exported")

        delete_confirmed = st.checkbox(
            "我确认删除当前账号的全部同步健康数据，并使现有手机配对失效",
            key="sync_delete_confirm",
        )
        if st.button(
            "删除我的同步数据",
            key="delete_synced_health_data",
            disabled=not delete_confirmed,
        ):
            try:
                server.delete_user_data(owner_key)
            except OSError:
                st.error("删除已完成，但审计记录写入失败，请联系管理员核查存储。")
            else:
                _clear_watch_session_data()
                st.success("当前账号的同步快照和历史已删除，旧配对码已失效。")
                st.rerun()


def _history_series(records: List[Dict[str, object]], key: str, divisor: float = 1.0) -> List[float]:
    values: List[float] = []
    for record in records:
        metrics = record.get("metrics", {})
        data = metrics if isinstance(metrics, dict) else {}
        raw = data.get(key, 0)
        value = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else 0.0
        values.append(max(0.0, value) / divisor)
    return values


def render_health_history_module(focus: str) -> None:
    history = load_mobile_snapshot_history()[-30:]
    chart_config = {
        "步数": {"key": "steps", "unit": "步", "divisor": 1.0, "precision": 0, "color": "#67e8f9", "fill": "rgba(103,232,249,.11)"},
        "距离与海拔": {"key": "distanceMeters", "unit": "km", "divisor": 1000.0, "precision": 2, "color": "#7dd3fc", "fill": "rgba(125,211,252,.11)"},
        "热量": {"key": "calories", "unit": "kcal", "divisor": 1.0, "precision": 0, "color": "#f7b88b", "fill": "rgba(247,184,139,.11)"},
        "中高强度": {"key": "moderateHighIntensityMinutes", "unit": "分钟", "divisor": 1.0, "precision": 0, "color": "#c4a7ff", "fill": "rgba(196,167,255,.11)"},
        "活动小时": {"key": "activeHours", "unit": "小时", "divisor": 1.0, "precision": 0, "color": "#7dd3fc", "fill": "rgba(125,211,252,.11)"},
        "日常活动": {"key": "dailyActivityMinutes", "unit": "分钟", "divisor": 1.0, "precision": 0, "color": "#67e8f9", "fill": "rgba(103,232,249,.11)"},
        "锻炼记录": {"key": "workoutRecords", "unit": "条", "divisor": 1.0, "precision": 0, "color": "#f7b88b", "fill": "rgba(247,184,139,.11)"},
    }
    selected = chart_config.get(focus, chart_config["步数"])

    def value_text(value: float) -> str:
        precision = int(selected["precision"])
        return f"{value:,.{precision}f} {selected['unit']}"

    with st.container(key="health_history_module"):
        st.markdown(
            f"""
<div id="health-history-anchor" class="health-history-head">
  <div>
    <div class="health-history-title">{_h(focus)}历史记录</div>
    <div class="health-history-subtitle">按日期归档当前配对设备同步的真实运动数据。</div>
  </div>
  <div class="health-history-range">最近 30 个同步日</div>
</div>
            """,
            unsafe_allow_html=True,
        )
        if not history:
            st.info(f"尚无{focus}历史数据。手机 App 首次同步后，这里将开始生成真实趋势图。")
        else:
            dates = [datetime.strptime(str(record["date"]), "%Y-%m-%d") for record in history]
            values = _history_series(history, str(selected["key"]), float(selected["divisor"]))
            latest_value = values[-1]
            average_value = sum(values) / len(values)
            peak_index = max(range(len(values)), key=values.__getitem__)
            peak_day = dates[peak_index].strftime("%m月%d日")

            st.markdown(
                f"""
<div class="health-history-kpis">
  <div class="health-history-kpi"><div class="label">记录天数</div><div class="value">{len(history)} 天</div></div>
  <div class="health-history-kpi"><div class="label">最新数值</div><div class="value">{_h(value_text(latest_value))}</div></div>
  <div class="health-history-kpi"><div class="label">日均数值</div><div class="value">{_h(value_text(average_value))}</div></div>
  <div class="health-history-kpi"><div class="label">最高值日期</div><div class="value">{_h(peak_day)}</div></div>
</div>
                """,
                unsafe_allow_html=True,
            )

            number_format = ",.0f" if int(selected["precision"]) == 0 else ".2f"
            figure = go.Figure(
                go.Scatter(
                    x=dates,
                    y=values,
                    name=focus,
                    mode="lines+markers",
                    line={"color": selected["color"], "width": 3},
                    marker={"color": selected["color"], "size": 8, "line": {"color": "#071722", "width": 1.5}},
                    fill="tozeroy",
                    fillcolor=selected["fill"],
                    hovertemplate=f"%{{x|%m月%d日}}<br>{focus} %{{y:{number_format}}} {selected['unit']}<extra></extra>",
                )
            )
            figure.update_layout(
                height=390,
                margin={"l": 26, "r": 18, "t": 24, "b": 38},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(4,20,31,.36)",
                font={"color": "#b9d7e3", "family": "Inter, sans-serif", "size": 11},
                hoverlabel={"bgcolor": "#071722", "bordercolor": "#315a6b", "font": {"color": "#f5fdff"}},
                showlegend=False,
                hovermode="x unified",
            )
            figure.update_xaxes(
                tickformat="%m/%d",
                gridcolor="rgba(143,193,212,.08)",
                linecolor="rgba(143,193,212,.16)",
                fixedrange=True,
            )
            figure.update_yaxes(
                title=str(selected["unit"]),
                rangemode="tozero",
                gridcolor="rgba(143,193,212,.10)",
                zerolinecolor="rgba(143,193,212,.16)",
                fixedrange=True,
            )
            st.plotly_chart(
                figure,
                use_container_width=True,
                config={"displayModeBar": False, "responsive": True, "scrollZoom": False},
            )
            if len(history) == 1:
                st.caption("当前仅有 1 个同步日，后续每天同步后折线会自动延伸。")
            else:
                st.caption(f"最近记录：{dates[-1].strftime('%Y年%m月%d日')} · 数据来自 CCare Watch 局域网同步")

def _render_health_body(focus: str) -> None:
    metrics = current_health_metrics()
    marker_layout = {
        "活动小时": {"x": 22, "y": 22, "side": "left", "color": "#2f8493", "key": "active_hours"},
        "热量": {"x": 20, "y": 42, "side": "left", "color": "#c78e77", "key": "calories"},
        "日常活动": {"x": 20, "y": 62, "side": "left", "color": "#64aeb3", "key": "daily_activity"},
        "距离与海拔": {"x": 22, "y": 82, "side": "left", "color": "#718aa5", "key": "distance_altitude"},
        "锻炼记录": {"x": 78, "y": 27, "side": "right", "color": "#c78e77", "key": "workouts"},
        "中高强度": {"x": 80, "y": 51, "side": "right", "color": "#718aa5", "key": "moderate"},
        "步数": {"x": 78, "y": 75, "side": "right", "color": "#2f8493", "key": "steps"},
    }
    mobile_x = {"left": 19, "right": 81}
    metrics_payload = [
        {
            "name": name,
            "body": meta["body"],
            "value": meta["value"],
            "note": meta["note"],
            "x": marker_layout[name]["x"],
            "y": marker_layout[name]["y"],
            "side": marker_layout[name]["side"],
            "color": marker_layout[name]["color"],
            "active": name == focus,
        }
        for name, meta in metrics.items()
    ]
    metrics_json = json.dumps(metrics_payload, ensure_ascii=False)
    body_tag = f'<img class="body-image" src="{BODY_URI}" style="{BODY_MASK_STYLE}" alt="body hologram" />' if BODY_URI else """
<svg class="body-fallback" viewBox="0 0 120 280" xmlns="http://www.w3.org/2000/svg">
  <ellipse cx="60" cy="24" rx="20" ry="22" fill="none" stroke="rgba(125,211,252,.62)" stroke-width="1.8"/>
  <rect x="36" y="58" width="48" height="82" rx="12" fill="none" stroke="rgba(125,211,252,.55)" stroke-width="1.8"/>
  <line x1="24" y1="76" x2="96" y2="76" stroke="rgba(125,211,252,.45)" stroke-width="1.8"/>
  <line x1="46" y1="140" x2="40" y2="252" stroke="rgba(125,211,252,.48)" stroke-width="1.8"/>
  <line x1="74" y1="140" x2="80" y2="252" stroke="rgba(125,211,252,.48)" stroke-width="1.8"/>
</svg>
"""
    map_container = st.container(key="health_body_map")
    with map_container:
        components.html(
        f"""
<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
     background: transparent;
     color: #17394b;
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }}
  .stage {{
    position: relative;
    height: 100%;
    border-radius: 18px;
    overflow: hidden;
     box-shadow: inset 0 0 0 1px #e1e7e4;
     background: #f8faf7;
  }}
  .stage::before {{
    content: "";
    position: absolute;
    inset: 0;
    background: radial-gradient(ellipse at center, #e8f0e4, transparent 65%);
  }}
  .body-image {{
    position: absolute;
    left: 50%;
    top: 50%;
    height: min(92%, 82vw);
    transform: translate(-50%, -50%);
     filter: saturate(.68) hue-rotate(-35deg) brightness(1.08);
     mix-blend-mode: multiply;
     opacity: .78;
    z-index: 2;
    pointer-events: none;
  }}
  .body-fallback {{
    position: absolute;
    left: 50%;
    top: 50%;
    height: min(88%, 82vw);
    transform: translate(-50%, -50%);
     filter: saturate(.68) hue-rotate(-35deg) brightness(1.08);
    z-index: 2;
  }}
  .map-title {{
    position: absolute;
    left: 24px;
    top: 20px;
    z-index: 5;
     color: #17394b;
    font-size: 14px;
    font-weight: 900;
    letter-spacing: .04em;
  }}
   .map-title span {{ display:block; margin-top:4px; color:#64808c; font-size:11px; font-weight:650; letter-spacing:0; }}
  .metric-marker {{
    position: absolute;
    display: flex;
    flex-direction: column;
    justify-content: center;
    z-index: 5;
    left: var(--x);
    top: var(--y);
    transform: translate(-50%, -50%);
    width: 154px;
    height: 80px;
     border: 1px solid #dce5dc;
    border-radius: 14px;
    padding: 11px 13px 10px;
     color: #17394b;
    text-decoration: none;
    font: inherit;
    text-align: left;
    cursor: pointer;
    pointer-events: none;
     background: #ffffff;
     box-shadow: 0 3px 10px rgba(37,54,49,.035);
    transition: transform .18s ease, border-color .18s ease, background .18s ease;
  }}
  .metric-marker:hover, .metric-marker.active {{
    border-color: #87ac94;
     background: #eef5ed;
  }}
  .metric-marker::before {{
    content: "";
    position: absolute;
    top: 50%;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--accent);
    transform: translateY(-50%);
  }}
  .metric-marker[data-side="left"]::before {{ right: -5px; }}
  .metric-marker[data-side="right"]::before {{ left: -5px; }}
  .marker-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }}
   .marker-label {{ color:#526759; font-size:11px; font-weight:500; white-space:nowrap; }}
  .marker-arrow {{ color:var(--accent); font-size:13px; font-weight:900; line-height:1; }}
   .marker-value {{ margin-top:5px; color:#2c4535; font-size:18px; font-weight:600; line-height:1.1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  .marker-history {{
    margin-top:6px;
     color:rgba(75,111,123,.72);
    font-size:9px;
    font-weight:750;
    letter-spacing:.03em;
  }}
  @media (max-width: 760px) {{
    .map-title {{ left: 16px; top: 16px; }}
    .metric-marker {{ width:108px; height:62px; padding:7px 8px; }}
    .metric-marker[data-side="left"] {{ left:{mobile_x['left']}%; }}
    .metric-marker[data-side="right"] {{ left:{mobile_x['right']}%; }}
    .marker-label {{ font-size:9px; }}
    .marker-arrow {{ font-size:10px; }}
    .marker-value {{ margin-top:3px; font-size:12px; }}
    .marker-history {{ margin-top:3px; font-size:8px; }}
  }}
</style>
</head>
<body>
  <section class="stage">
    <div class="map-title">人体运动数据映射<span>点击人物周围的数据卡查看对应历史记录</span></div>
    {body_tag}
    <div id="markers"></div>
  </section>
<script>
const metrics = {metrics_json};
const markers = document.getElementById('markers');
function esc(value) {{
  return String(value).replace(/[&<>"']/g, ch => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}}[ch]));
}}
markers.innerHTML = metrics.map(item => `
  <div class="metric-marker ${{item.active ? 'active' : ''}}" data-focus="${{esc(item.name)}}" data-side="${{esc(item.side)}}"
    aria-label="查看${{esc(item.name)}}历史记录"
    style="--x:${{Number(item.x)}}%;--y:${{Number(item.y)}}%;--accent:${{esc(item.color)}}">
    <div class="marker-head"><span class="marker-label">${{esc(item.name)}}</span><span class="marker-arrow">↗</span></div>
    <div class="marker-value">${{esc(item.value)}}</div>
    <div class="marker-history">查看历史记录</div>
  </div>
`).join('');
</script>
</body>
</html>
        """,
        height=480,
        scrolling=False,
    )

    position_rules = "\n".join(
        f'div.st-key-health_metric_{layout["key"]} {{ left:{layout["x"]}%; top:{layout["y"]}%; }}'
        for layout in marker_layout.values()
    )
    mobile_rules = "\n".join(
        f'div.st-key-health_metric_{layout["key"]} {{ left:{mobile_x[layout["side"]]}%; }}'
        for layout in marker_layout.values()
    )
    with map_container:
        st.markdown(
            f"""
<style id="health-map-marker-positions">
{position_rules}
@container health-map (max-width: 760px) {{
  {mobile_rules}
}}
</style>
            """,
            unsafe_allow_html=True,
        )
        for name, meta in metrics.items():
            marker_key = marker_layout[name]["key"]
            if st.button(
                f"{name} {meta['value']} 查看历史记录",
                key=f"health_metric_{marker_key}",
                use_container_width=True,
            ):
                st.session_state.health_focus = name
                st.session_state.health_view = "history"
                st.rerun()


def _start_exercise_analysis_job(payload: Dict[str, object], fingerprint: str) -> Dict[str, object]:
    current_job = st.session_state.get("exercise_analysis_job")
    if _is_job_running(current_job):
        return current_job

    job = _new_background_job(
        "exercise-analysis",
        {"exercise_data": payload, "fingerprint": fingerprint},
    )
    st.session_state.exercise_analysis_job = job
    _job_append(job, "🟢", "任务启动", "已提交手表健康数据分析任务")

    def _run_exercise_analysis(job_ref: Dict[str, object]) -> None:
        try:
            job_payload = job_ref.get("payload", {})
            exercise_data = job_payload.get("exercise_data", {}) if isinstance(job_payload, dict) else {}
            safe_payload = exercise_data if isinstance(exercise_data, dict) else {}
            _job_append(job_ref, "📊", "手表数据整理", f"核对最近 {safe_payload.get('periodDays', 30)} 天的有效记录")
            agent = WatchHealthAnalysisAgent()
            _job_append(job_ref, "🤖", "健康数据分析 Agent", "生成活动概览、趋势观察和数据质量解读")
            result = agent.analyze(safe_payload)
            _job_append(job_ref, "✅", "结果生成", "手表健康数据分析已完成")
            _finish_job(job_ref, result=result)
        except Exception as exc:
            _finish_job(job_ref, error=str(exc))

    thread = threading.Thread(target=_run_exercise_analysis, args=(job,), daemon=True)
    job["thread"] = thread
    thread.start()
    return job


def _persist_exercise_analysis_job() -> None:
    job = st.session_state.get("exercise_analysis_job")
    if not isinstance(job, dict) or job.get("persisted") or job.get("status") != "done":
        return
    payload = job.get("payload", {}) if isinstance(job.get("payload"), dict) else {}
    result = str(job.get("result") or "").strip()
    if result:
        st.session_state.exercise_analysis_result = result
        st.session_state.exercise_analysis_fingerprint = str(payload.get("fingerprint") or "")
    job["persisted"] = True


def render_exercise_analysis(payload: Dict[str, object]) -> None:
    with st.container(key="exercise_analysis_card"):
        st.markdown(
            """
<div class="card-title">Agent 深度解读</div>
<div class="card-muted">由手表健康数据分析 Agent 结合所选时段的记录生成个性化解读。</div>
            """,
            unsafe_allow_html=True,
        )
        if not st.session_state.get("exercise_ai_consent", False):
            st.warning(
                "运动 AI 分析可能把步数、距离、海拔、热量、活动时长和锻炼概要发送给"
                "管理员配置的大模型服务；不会发送邮箱地址、华为账号标识或运动轨迹坐标。"
                "你可以拒绝，且仍可查看和导出原始运动数据。"
            )
            ai_consent_checked = st.checkbox(
                "我同意本次登录会话使用上述运动汇总进行 AI 分析",
                key="exercise_ai_consent_checked",
            )
            if st.button(
                "同意并开始 AI 分析",
                key="exercise_ai_consent_action",
                type="primary",
                use_container_width=True,
                disabled=not ai_consent_checked,
            ):
                if not _record_sync_user_audit("exercise_ai_consent_granted"):
                    st.error("无法保存本次同意记录，运动数据未发送。请稍后重试。")
                    return
                st.session_state.exercise_ai_consent = True
                st.rerun()
            return

        fingerprint = exercise_analysis_fingerprint(payload)
        _persist_exercise_analysis_job()
        job = st.session_state.get("exercise_analysis_job")
        result = str(st.session_state.get("exercise_analysis_result") or "").strip()
        result_fingerprint = str(st.session_state.get("exercise_analysis_fingerprint") or "")
        has_current_result = bool(result and result_fingerprint == fingerprint)

        if _is_job_running(job):
            st.markdown(_render_job_stream(job, "手表健康数据 Agent 分析中"))
            _autorefresh_if_running(job)
            return

        if not result and not (isinstance(job, dict) and job.get("status") == "error"):
            job = _start_exercise_analysis_job(payload, fingerprint)
            st.markdown(_render_job_stream(job, "手表健康数据 Agent 分析中"))
            _autorefresh_if_running(job)
            return

        if isinstance(job, dict) and job.get("status") == "error":
            st.error(f"本次 Agent 分析未完成：{str(job.get('error') or '未知错误')}")

        if has_current_result:
            st.markdown(result)
            st.caption(f"分析对应同步时间：{payload.get('syncedAt') or '刚刚'}")
            action_label = "重新分析当前数据"
        elif result:
            st.info("数据或分析时段已变化，请更新解读。")
            with st.expander("查看上一份分析"):
                st.markdown(result)
            action_label = "更新当前时段分析"
        else:
            action_label = "重试 Agent 分析"

        if st.button(action_label, key="exercise_analysis_action", use_container_width=True):
            _start_exercise_analysis_job(payload, fingerprint)
            st.rerun()

        st.caption("分析不读取或推断未授权的心率、睡眠、压力、血氧和呼吸数据，不构成医疗诊断。")


@st.fragment(run_every=3.0)
def render_watch_analysis_screen() -> None:
    snapshot = load_mobile_snapshot()
    payload = build_exercise_analysis_payload(snapshot) if snapshot else {}
    status = "实时同步中" if is_realtime_device_connected() else ("最近同步" if snapshot else "等待设备同步")
    st.html(
        f"""
<div class="page-head watch-analysis-head">
  <div><div class="page-eyebrow">WATCH HEALTH INSIGHTS</div>
    <h2>手表数据分析</h2>
    <div class="sub">从每天的活动记录，读懂自己的变化。</div>
  </div>
  <div class="status-pill">{_h(status)}</div>
</div>
        """
    )
    if not snapshot or not payload.get("today"):
        st.html(
            """
<div class="watch-empty-state">
  <div class="watch-empty-icon" aria-hidden="true">◷</div>
  <div class="page-eyebrow">连接你的日常</div>
  <h3>让每一天的数据，成为了解自己的线索。</h3>
  <p>在 CCare Watch 中授权并同步运动数据后，这里会展示活动趋势、记录完整度和专属 Agent 解读。</p>
  <div class="watch-empty-steps"><span>01 · 完成健康授权</span><span>02 · 配对同步设备</span><span>03 · 查看数据分析</span></div>
</div>
            """
        )
        if st.button(
            "前往连接手表", key="watch_analysis_connect", type="primary",
        ):
            _set_active_module("设置")
            # Module routing and sidebar navigation live outside this fragment.
            st.rerun(scope="app")
        st.caption("仅分析已授权的运动数据；心率、睡眠和血氧等未接入指标不会显示。")
        return

    controls, selector = st.columns([1.4, 1])
    with controls:
        period = st.radio("分析时段", (7, 14, 30), format_func=lambda days: f"最近 {days} 天",
                          horizontal=True, key="watch_analysis_period")
    payload["periodDays"] = period
    report = WatchHealthAnalysisAgent.summarize(payload, period_days=period)
    statistics = report["statistics"]
    available_keys = [key for key in WATCH_METRICS if key in statistics or key in report["latest_metrics"]]
    with selector:
        metric_key = st.selectbox("趋势指标", available_keys,
                                  format_func=lambda key: WATCH_METRICS[key][0], key="watch_analysis_metric")

    def average_text(key: str, unit: str) -> str:
        stats = statistics.get(key)
        return f"{stats['average']:,.0f} <small>{unit}</small>" if stats else "--"

    latest_steps = report["latest_metrics"].get("steps")
    kpis = [
        ("最近同步步数", f"{latest_steps:,.0f} <small>步</small>" if latest_steps is not None else "--", report["snapshot_date"] or "日期未知"),
        ("记录日日均步数", average_text("steps", "步"), f"基于 {statistics.get('steps', {}).get('days', 0)} 个有效记录日"),
        ("记录日日均活动", average_text("dailyActivityMinutes", "分钟"), f"基于 {statistics.get('dailyActivityMinutes', {}).get('days', 0)} 个有效记录日"),
        ("同步覆盖", f"{report['quality']['recorded_days']} <small>/ {period} 天</small>", "缺失日期不计入均值"),
    ]
    st.html('<div class="watch-kpi-grid">' + "".join(
        f'<div class="watch-kpi"><span>{_h(label)}</span><strong>{value}</strong><small>{_h(note)}</small></div>'
        for label, value, note in kpis
    ) + '</div>')

    chart_col, agent_col = st.columns([1.7, 1])
    with chart_col, st.container(key="watch_trend_card"):
        label, unit, divisor = WATCH_METRICS[metric_key]
        st.markdown(f"#### {label}趋势")
        st.caption(f"{report['start_date']} 至 {report['end_date']} · 按日累计，空缺保留")
        stats = statistics.get(metric_key)
        if not stats:
            st.info("所选时段没有该指标的有效记录，可切换时间范围或继续同步。")
        else:
            day_values = {item["date"]: item.get(metric_key) for item in report["history"]}
            start = date.fromisoformat(report["start_date"])
            dates = [(start + timedelta(days=index)).isoformat() for index in range(period)]
            values = [day_values[day] / divisor if day_values.get(day) is not None else None for day in dates]
            figure = go.Figure(go.Scatter(
                x=dates, y=values, mode="lines+markers", name=label, connectgaps=False,
                line={"color": "#267568", "width": 3}, marker={"size": 7, "color": "#267568"},
                hovertemplate=f"%{{x}}<br>{label} %{{y:,.2f}} {unit}<extra></extra>",
            ))
            figure.update_layout(
                height=300, margin={"l": 12, "r": 12, "t": 16, "b": 20},
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#687772", "size": 12}, showlegend=False, hovermode="x unified",
            )
            figure.update_xaxes(type="date", tickformat="%m/%d", showgrid=False, fixedrange=True)
            figure.update_yaxes(title=unit, gridcolor="#e8eeeb", zeroline=False, fixedrange=True)
            st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False}, key="watch_trend_chart")
            precision = 2 if divisor == 1000 else 0
            st.caption(f"有效记录 {stats['days']} 天 · 日均 {stats['average'] / divisor:,.{precision}f} {unit} · "
                       f"最高 {stats['max'] / divisor:,.{precision}f} {unit}")

    with agent_col, st.container(key="watch_agent_card"):
        st.html("""
<div class="watch-agent-badge">CCare · 专属 Agent</div>
<h3 class="watch-agent-title">手表健康数据分析</h3>
<p class="watch-agent-desc">关注活动变化、记录质量与日常节奏。</p>
<div class="watch-agent-status"><i></i>基础分析已就绪</div>
        """)
        for observation in report["observations"]:
            st.markdown(observation)
        st.markdown("**接下来可以做**")
        st.write("在相近时段持续同步，并结合佩戴情况与自身感受观察变化，逐步建立个人活动基线。")
        st.caption("活动变化不能单独说明健康好坏，分析不构成医疗诊断。")

    with st.container(key="watch_quality_card"):
        st.markdown("#### 数据完整度")
        for issue in report["quality"]["issues"]:
            st.markdown(f"- {issue}")
        st.caption(f"最近同步：{payload.get('syncedAt') or '时间未知'} · 来源：CCare Watch")

    with st.expander("查看按日记录"):
        rows = []
        for item in reversed(report["history"]):
            row = {"日期": item["date"]}
            for key, (label, unit, divisor) in WATCH_METRICS.items():
                row[f"{label}（{unit}）"] = round(item[key] / divisor, 2) if key in item else None
            rows.append(row)
        if rows:
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.info("所选时段暂无按日记录。")
    render_exercise_analysis(payload)


def render_medical_ai_consent_gate() -> bool:
    """Require a separate sensitive-data/third-party consent before medical AI."""
    if st.session_state.get("medical_ai_consent", False):
        return True

    provider = str(
        os.getenv("CCARE_LLM_PROVIDER_NAME")
        or "管理员配置的大模型服务商"
    ).strip()
    processing_region = str(
        os.getenv("CCARE_LLM_PROCESSING_REGION")
        or "尚未在部署配置中公示"
    ).strip()
    with st.container(key="medical_ai_consent_card"):
        st.subheader("启用医疗辅助 AI 前请确认")
        st.warning(
            f"如你继续，系统会把你主动填写的症状、病史、用药、过敏、检查描述、"
            f"你选择上传的图片以及当前会话所需的已授权运动汇总，按最小必要范围发送给"
            f"{provider}生成本次结果。处理区域：{processing_region}。"
            "不会发送邮箱地址、华为账号令牌或运动轨迹坐标。"
        )
        st.caption(
            "这是敏感个人信息的单独同意。你可以拒绝并返回其他页面；AI 结果仅供信息整理，"
            "不构成诊断、处方或紧急救援。退出登录后本次同意自动失效。"
        )
        accepted = st.checkbox(
            "我已知悉上述接收方、数据范围和目的，并同意本次登录会话使用医疗辅助 AI",
            key="medical_ai_consent_checked",
        )
        if st.button(
            "同意并进入",
            key="medical_ai_consent_action",
            type="primary",
            disabled=not accepted,
        ):
            if not _record_sync_user_audit("medical_ai_consent_granted"):
                st.error("无法保存本次同意记录，数据未发送。请稍后重试。")
                return False
            st.session_state.medical_ai_consent = True
            st.rerun()
    return False


@st.fragment(run_every=3.0)
def render_health_screen() -> None:
    update_watch_knowledge()
    focus = st.session_state.health_focus
    view = st.session_state.get("health_view", "overview")
    has_data = is_watch_connected()
    realtime_connected = is_realtime_device_connected()
    if realtime_connected and has_data:
        status_text = "手机 App 已连接 · 运动数据已接收"
        sub_text = "每 3 秒刷新已配对设备推送的最新运动数据；未获授权的睡眠、心率、压力、呼吸等指标不会显示。"
    elif realtime_connected:
        status_text = "手机 App 已连接 · 等待运动数据"
        sub_text = "网络通道已经建立，但移动端尚未提交运动快照；请在移动端首页完成 HUAWEI Health 授权与同步。"
    elif has_data:
        status_text = "实时连接已断开 · 显示最近数据"
        sub_text = "当前展示本次接收会话的最近快照；请将 CCare Watch 返回前台以自动重连。"
    else:
        status_text = "等待 CCare Watch 实时连接"
        sub_text = ""

    if view == "history":
        st.markdown(
            f"""
<div class="page-head">
  <div>
    <div class="page-eyebrow">HEALTH HISTORY</div>
    <h2>{_h(focus)}历史数据</h2>
    <div class="sub">查看当前配对设备最近 30 个同步日的真实趋势记录。</div>
  </div>
  <div class="status-pill">{_h(status_text)}</div>
</div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("← 返回人体总览", key="back_health_overview"):
            st.session_state.health_view = "overview"
            st.rerun()
        st.write("")
        render_health_history_module(focus)
        return

    subtitle_html = f'<div class="sub">{_h(sub_text)}</div>' if sub_text else ""
    st.markdown(
        f"""
<div class="page-head health-overview-head">
  <div>
    <div class="page-eyebrow">LIVE HEALTH OVERVIEW</div>
    <h2>个人实时信息</h2>
    {subtitle_html}
  </div>
  <div class="status-pill">{_h(status_text)}</div>
</div>
        """,
        unsafe_allow_html=True,
        )

    _render_health_body(focus)


def render_records() -> None:
    kb = ensure_local_knowledge()
    profile = dict(kb.get("patient_profile", {}))
    records = st.session_state.get("diagnosis_records", []) or list(kb.get("inquiry_records", []))
    with st.container(key="records_shell"):
        st.markdown(
            """
<div class="page-head" style="margin-bottom:.3rem;">
  <div>
    <div class="page-eyebrow">PERSONAL HEALTH ARCHIVE</div>
    <h2>询问记录</h2>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )
        profile_items = []
        for key, label in [("age", "年龄"), ("gender", "性别"), ("location", "地区"), ("occupation", "职业"), ("weight", "体重"), ("height", "身高")]:
            if profile.get(key):
                profile_items.append(f'<span class="chip">{_h(label)}：{_h(profile[key])}</span>')
        st.markdown(
            f"""
<div class="knowledge-card">
  <div class="name">账号健康档案摘要</div>
  <div class="meta">当前显示 {len(records)} 条询问记录，{len(profile_items)} 项个人信息。</div>
  <div class="inline-metrics">{''.join(profile_items) or '<span class="chip">暂无个人信息</span>'}</div>
</div>
            """,
            unsafe_allow_html=True,
        )

        if not records:
            st.info("暂无询问记录。完成病情诊断后，记录会保存到当前账号，重新登录后可继续查看。")

        # ── 操作栏 ──
        export_data = json.dumps(records, ensure_ascii=False, indent=2, default=str)
        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.download_button(
                "📥 导出询问记录（JSON）",
                data=export_data,
                file_name=f"ccare_records_{datetime.now():%Y-%m-%d}.json",
                mime="application/json",
                use_container_width=True,
                disabled=not records,
            )
        with col_b:
            if st.button("🗑 删除账号询问记录", use_container_width=True, disabled=not records):
                if _clear_session_records():
                    st.success("已删除账号询问记录。个人档案和聊天记录保留。")
                    st.rerun()
        with st.expander("账号资料导出与删除"):
            st.download_button(
                "导出我的全部健康档案", data=json.dumps(_account_memory_snapshot(), ensure_ascii=False, indent=2),
                file_name="ccare-health-archive.json", mime="application/json", key="export_account_health_archive",
            )
            confirmed = st.checkbox("确认删除本账号已保存的个人档案、诊断、聊天、表单和检查附件", key="delete_account_health_confirm")
            if st.button("删除我的账号健康资料", key="delete_account_health_archive", disabled=not confirmed):
                if _delete_account_health_data():
                    st.rerun()
        for idx, record in enumerate(records, 1):
            result = record.get("result", {})
            diseases = result.get("potential_diagnoses", [])
            doctors = [
                doc for doc in (result.get("doctor_recommendations", []) or [])
                if isinstance(doc, dict) and _is_displayable_hospital_recommendation(doc)
            ]
            rec_type = record.get("type", "")
            type_badge = "🩺 诊断" if rec_type == "diagnosis" else ("💬 对话" if rec_type == "chat_diagnosis" else "")
            title = f"{idx}. {type_badge} {record.get('time')} · {record.get('city')} · {record.get('symptoms', '症状记录')}"
            with st.expander(title):
                _render_saved_attachments(record.get("attachment_ids", []), key_prefix=f"report_attachment_{record.get('id', idx)}")
                original = record.get("input", {})
                if isinstance(original, dict) and original.get("diagnosis_form"):
                    if st.button("基于这次记录继续分析", key=f"continue_report_{record.get('id', idx)}"):
                        _continue_diagnosis_record(record)
                        st.rerun()
                if result.get("patient_summary"):
                    st.markdown(f"**摘要**：{_public_patient_summary(result.get('patient_summary'))}")
                if diseases:
                    st.markdown("**可能病症与建议**")
                    for disease in diseases[:3]:
                        st.markdown(f"- **{disease.get('name')}** · {disease.get('department') or '未提供科室'}")
                        basis, _ = report_explanation(disease)
                        if basis:
                            st.text(basis)
                        advice = _condition_advice(disease, result)
                        for item in advice[:2]:
                            st.caption(item)
                if doctors:
                    st.markdown("**推荐就诊**")
                    for doc in doctors[:3]:
                        line = _recommendation_markdown_line(doc, str(record.get("city", "")))
                        if line:
                            st.markdown(line)
                next_steps = result.get("next_steps", [])
                if next_steps:
                    st.markdown("**下一步**")
                    for step in next_steps[:4]:
                        st.markdown(f"- {step}")
                # 文献引用
                lit_html = _render_literature_section(result)
                if lit_html.strip():
                    st.markdown(lit_html, unsafe_allow_html=True)
                # 生活建议详情
                life_html = _render_lifestyle_detail(result)
                if life_html.strip():
                    st.markdown(life_html, unsafe_allow_html=True)
                # 专家推荐
                spec_html = _render_specialist_cards(result)
                if spec_html.strip():
                    st.markdown(spec_html, unsafe_allow_html=True)
                # 免责声明
                disc_html = _render_disclaimer_footer(result)
                if disc_html.strip():
                    st.markdown(disc_html, unsafe_allow_html=True)
                # 每疾病额外证据
                if diseases:
                    for d in diseases[:2]:
                        refs = d.get("references", []) or []
                        sources = d.get("evidence_sources", []) or []
                        if refs or sources:
                            with st.expander(f"📖 {d.get('name', '')} · 参考来源与证据"):
                                if refs:
                                    st.markdown("**文献引用**")
                                    for r in refs[:2]:
                                        r_link = str(r.get("link", ""))
                                        r_text = f"[{r.get('title', '')}]({r_link})" if r_link.startswith("http") else r.get("title", "")
                                        st.markdown(f"- {r_text}")
                                if sources:
                                    st.markdown("**证据网页**")
                                    for s in sources[:2]:
                                        s_link = str(s.get("link", ""))
                                        s_text = f"[{s.get('title', '')}]({s_link})" if s_link.startswith("http") else s.get("title", "")
                                        st.markdown(f"- {s_text}")


legal_document = str(st.query_params.get("legal") or "").strip().lower()
if legal_document in {"service", "privacy"}:
    render_global_style(show_sidebar=False)
    render_legal_document(legal_document)
    st.stop()

if PRODUCTION_READINESS_ERRORS:
    render_global_style(show_sidebar=False)
    st.error("生产环境配置未通过安全与隐私门禁，服务已停止接收登录和健康数据。")
    for readiness_error in PRODUCTION_READINESS_ERRORS:
        st.markdown(f"- {_h(readiness_error)}")
    st.caption("管理员可运行 `python -m backend.production_readiness` 查看同一检查结果。")
    st.stop()

if not st.session_state.get("authenticated", False):
    render_global_style(show_sidebar=False)
    render_email_login()
    st.stop()

render_global_style(show_sidebar=True)
render_interface_style()
account_memory_ready = _restore_account_memory()
# Finalize completed jobs even when the user has moved to another module.
if account_memory_ready:
    _persist_diagnosis_job()
    if ConversationMemory.STATE_KEY in st.session_state:
        _persist_chat_job(ConversationMemory(st.session_state, max_turns=40), current_location())
active = sidebar_nav()

if not account_memory_ready and active in {"病情诊断", "交互对话", "询问记录"}:
    _render_account_memory_status()
    st.info("请先恢复账号资料，避免覆盖之前保存的内容。手表数据相关页面仍可使用。")
    st.stop()

if active == "仪表盘":
    render_dashboard()
elif active == "病情诊断":
    if render_medical_ai_consent_gate():
        render_diagnosis()
elif active == "交互对话":
    if render_medical_ai_consent_gate():
        render_chat()
elif active == "个人实时信息":
    render_health_screen()
elif active == "手表数据分析":
    render_watch_analysis_screen()
elif active == "设置":
    render_settings()
else:
    render_records()

_save_account_memory()
_render_account_memory_status()
