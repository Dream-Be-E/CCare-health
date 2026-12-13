from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional
from uuid import uuid4

from .config import BASE_DIR


_LOCK = Lock()
_DEFAULT_HISTORY_PATH = BASE_DIR / ".streamlit" / "inquiry_history.json"
_MAX_RECORDS = int(os.getenv("CCARE_INQUIRY_HISTORY_LIMIT", "50") or "50")


def _history_path() -> Path:
    configured = os.getenv("CCARE_INQUIRY_HISTORY_PATH", "").strip()
    if configured:
        return Path(configured)
    return _DEFAULT_HISTORY_PATH


def history_storage_path() -> Path:
    return _history_path()


def _read_records_unlocked(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def _write_records_unlocked(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def list_inquiry_records(limit: int = 20) -> List[Dict[str, Any]]:
    safe_limit = max(1, min(int(limit or 20), _MAX_RECORDS))
    with _LOCK:
        return _read_records_unlocked(_history_path())[:safe_limit]


def latest_inquiry_record() -> Optional[Dict[str, Any]]:
    records = list_inquiry_records(limit=1)
    return records[0] if records else None


def save_inquiry_record(record: Dict[str, Any]) -> Dict[str, Any]:
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    payload = dict(record)
    if not payload.get("id"):
        payload["id"] = uuid4().hex[:12]
    payload["updated_at"] = now
    payload.setdefault("created_at", now)

    with _LOCK:
        path = _history_path()
        records = _read_records_unlocked(path)
        records = [item for item in records if item.get("id") != payload["id"]]
        records.insert(0, payload)
        _write_records_unlocked(path, records[:_MAX_RECORDS])
    return payload


def clear_inquiry_records() -> None:
    with _LOCK:
        _write_records_unlocked(_history_path(), [])
