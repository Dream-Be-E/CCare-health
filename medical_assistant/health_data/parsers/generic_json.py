"""Generic JSON parser for health data.

Handles common JSON formats from wearable exports, health APIs, or manual data.
Supports auto-detection of nested array structures and flat record formats.
"""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from ...health_models import HealthBatch, HealthDataPoint, HealthMetricType, METRIC_UNITS
from .base import HealthDataParser
from .generic_csv import COLUMN_HEURISTICS, DATE_COLUMN_PATTERNS


class GenericJsonParser(HealthDataParser):
    """Parser for JSON-format health data.

    Auto-detects array-of-records vs nested-object structures.
    Supports Apple Health JSON exports, Google Fit JSON, and generic formats.
    """

    NAME = "通用 JSON 数据"
    EXTENSIONS = [".json"]

    # Keys that commonly wrap the data array
    ARRAY_KEYS = [
        "data", "metrics", "records", "points", "entries",
        "health_data", "datapoints", "readings", "measurements",
    ]

    def detect_format(self, raw_bytes: bytes, filename: str = "") -> bool:
        """Detect if the file is valid JSON."""
        ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
        if ext == "json":
            return True
        try:
            json.loads(raw_bytes.decode("utf-8", errors="ignore"))
            return True
        except (json.JSONDecodeError, UnicodeDecodeError):
            return False

    @classmethod
    def _find_array(cls, obj: Any) -> Optional[List[Dict[str, Any]]]:
        """Recursively find the first array of objects in a JSON structure."""
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            return obj
        if isinstance(obj, dict):
            for key in cls.ARRAY_KEYS:
                candidate = obj.get(key)
                if isinstance(candidate, list) and candidate and isinstance(candidate[0], dict):
                    return candidate
            for value in obj.values():
                if isinstance(value, list) and value and isinstance(value[0], dict):
                    return value
        return None

    @classmethod
    def _detect_date_key(cls, record: Dict[str, Any]) -> Optional[str]:
        """Find the most likely date/timestamp key in a record."""
        for key in record:
            key_lower = key.lower().replace(" ", "_")
            for pattern in DATE_COLUMN_PATTERNS:
                if pattern in key_lower:
                    return key
        return None

    @classmethod
    def _detect_metric_keys(
        cls,
        record: Dict[str, Any],
    ) -> Dict[str, HealthMetricType]:
        """Detect metric columns from a sample record."""
        metric_map: Dict[str, HealthMetricType] = {}
        for key in record:
            key_lower = key.lower().replace(" ", "_")
            value = record[key]
            if not isinstance(value, (int, float)):
                continue
            for col_pattern, metric_type in COLUMN_HEURISTICS.items():
                if col_pattern in key_lower:
                    metric_map[key] = metric_type
                    break
        return metric_map

    @classmethod
    def _parse_timestamp(cls, value: Any) -> Optional[datetime]:
        """Parse a timestamp from various possible formats."""
        if value is None:
            return None

        if isinstance(value, (int, float)):
            # Unix timestamp detection: seconds vs milliseconds
            if value > 1e12:
                return datetime.utcfromtimestamp(value / 1000.0)
            if value > 1e9:
                return datetime.utcfromtimestamp(value)
            return None

        text = str(value).strip()
        if not text:
            return None

        # ISO 8601
        try:
            return datetime.fromisoformat(text)
        except (ValueError, TypeError):
            pass

        # Common formats
        for fmt in [
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d",
            "%Y/%m/%d %H:%M:%S",
            "%Y/%m/%d",
            "%m/%d/%Y %H:%M:%S",
        ]:
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                continue

        return None

    @classmethod
    def sample_records(cls, raw_bytes: bytes, max_records: int = 3) -> List[Dict[str, Any]]:
        """Return a sample of records for UI preview."""
        try:
            obj = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
            arr = cls._find_array(obj)
            if arr:
                return arr[:max_records]
        except Exception:
            pass
        return []

    def parse(
        self,
        raw_data: bytes,
        filename: str = "",
        metric_filter: Optional[List[HealthMetricType]] = None,
        column_mapping: Optional[Dict[str, HealthMetricType]] = None,
        date_key: Optional[str] = None,
    ) -> HealthBatch:
        """Parse JSON health data into a HealthBatch."""
        self._clear_warnings()

        try:
            obj = json.loads(raw_data.decode("utf-8", errors="ignore"))
        except json.JSONDecodeError as exc:
            self._warn(f"JSON 解析失败: {exc}")
            return HealthBatch(points=[], source=filename or self.NAME)

        records = self._find_array(obj)
        if not records:
            self._warn("未能找到包含健康数据的数组结构。")
            return HealthBatch(points=[], source=filename or self.NAME)

        # Auto-detect or use provided mappings
        sample = records[0]
        effective_date_key = date_key or self._detect_date_key(sample)
        effective_mapping = dict(column_mapping or {})
        if not effective_mapping:
            effective_mapping = self._detect_metric_keys(sample)

        if not effective_date_key:
            self._warn("未能自动识别日期字段，请手动指定。")
        if not effective_mapping:
            self._warn("未能自动识别健康指标字段，请手动指定列映射。")
            return HealthBatch(points=[], source=filename or self.NAME)

        filter_set = set(metric_filter) if metric_filter else None
        points: List[HealthDataPoint] = []
        skipped = 0

        for record in records:
            timestamp = self._parse_timestamp(record.get(effective_date_key or ""))
            if timestamp is None:
                skipped += 1
                continue

            for key, metric_type in effective_mapping.items():
                if filter_set and metric_type not in filter_set:
                    continue
                raw_value = record.get(key)
                if raw_value is None:
                    continue
                value = self._safe_float(raw_value)
                if value is None:
                    continue
                points.append(
                    HealthDataPoint(
                        metric=metric_type,
                        value=value,
                        timestamp=timestamp,
                        source=filename or self.NAME,
                        unit=METRIC_UNITS.get(metric_type, ""),
                        metadata={"key": key},
                    )
                )

        if skipped:
            self._warn(f"跳过了 {skipped} 条无法解析日期的记录。")
        if not points:
            self._warn("未解析到任何有效数据点。")

        return HealthBatch(
            points=points,
            source=filename or self.NAME,
        )
