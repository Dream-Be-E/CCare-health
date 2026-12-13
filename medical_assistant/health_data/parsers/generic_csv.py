"""Generic CSV parser with interactive column mapping.

Handles arbitrary CSV files where the user maps columns to known health metric types.
Also includes built-in heuristics for common Chinese/English column names.
"""

import csv
import io
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from ...health_models import HealthBatch, HealthDataPoint, HealthMetricType, METRIC_UNITS
from .base import HealthDataParser


# Heuristic column-name → metric mapping.
# Keys are lowercased, stripped patterns that commonly appear in wearable exports.
COLUMN_HEURISTICS: Dict[str, HealthMetricType] = {
    # Chinese column names
    "心率": HealthMetricType.HEART_RATE,
    "静息心率": HealthMetricType.RESTING_HEART_RATE,
    "步数": HealthMetricType.STEPS,
    "睡眠时长": HealthMetricType.SLEEP_DURATION,
    "睡眠时间": HealthMetricType.SLEEP_DURATION,
    "睡眠质量": HealthMetricType.SLEEP_QUALITY,
    "睡眠评分": HealthMetricType.SLEEP_QUALITY,
    "血氧": HealthMetricType.SPO2,
    "血氧饱和度": HealthMetricType.SPO2,
    "运动时长": HealthMetricType.ACTIVITY,
    "活动时长": HealthMetricType.ACTIVITY,
    "运动": HealthMetricType.ACTIVITY,
    "心率变异性": HealthMetricType.HRV,
    "体温": HealthMetricType.BODY_TEMPERATURE,
    "收缩压": HealthMetricType.BLOOD_PRESSURE_SYSTOLIC,
    "舒张压": HealthMetricType.BLOOD_PRESSURE_DIASTOLIC,
    "卡路里": HealthMetricType.CALORIES,
    "热量": HealthMetricType.CALORIES,
    "距离": HealthMetricType.DISTANCE,
    "爬楼": HealthMetricType.FLOORS_CLIMBED,
    # English column names
    "heart_rate": HealthMetricType.HEART_RATE,
    "heartrate": HealthMetricType.HEART_RATE,
    "resting_heart_rate": HealthMetricType.RESTING_HEART_RATE,
    "steps": HealthMetricType.STEPS,
    "step_count": HealthMetricType.STEPS,
    "sleep": HealthMetricType.SLEEP_DURATION,
    "sleep_duration": HealthMetricType.SLEEP_DURATION,
    "sleep_score": HealthMetricType.SLEEP_QUALITY,
    "sleep_quality": HealthMetricType.SLEEP_QUALITY,
    "spo2": HealthMetricType.SPO2,
    "oxygen": HealthMetricType.SPO2,
    "blood_oxygen": HealthMetricType.SPO2,
    "activity": HealthMetricType.ACTIVITY,
    "exercise": HealthMetricType.ACTIVITY,
    "hrv": HealthMetricType.HRV,
    "sdnn": HealthMetricType.HRV,
    "temperature": HealthMetricType.BODY_TEMPERATURE,
    "body_temp": HealthMetricType.BODY_TEMPERATURE,
    "systolic": HealthMetricType.BLOOD_PRESSURE_SYSTOLIC,
    "diastolic": HealthMetricType.BLOOD_PRESSURE_DIASTOLIC,
    "calories": HealthMetricType.CALORIES,
    "kcal": HealthMetricType.CALORIES,
    "distance": HealthMetricType.DISTANCE,
    "floors": HealthMetricType.FLOORS_CLIMBED,
}

# Known date column name patterns
DATE_COLUMN_PATTERNS: List[str] = [
    "日期", "时间", "date", "time", "timestamp", "datetime",
    "记录时间", "测量时间", "start_date", "end_date", "创建时间",
]


class GenericCsvParser(HealthDataParser):
    """Parser for generic CSV/TSV health data files.

    Supports:
    - Auto-detection of date columns and metric columns via heuristics
    - Manual column mapping via a list of (column_name, HealthMetricType) pairs
    - Multiple date format parsing
    - TSV (tab-separated) and semicolon-separated variants
    """

    NAME = "通用 CSV / Excel 导出"
    EXTENSIONS = [".csv", ".tsv", ".txt"]

    # Common date format patterns to try
    DATE_FORMATS = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%m/%d/%Y",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d-%m-%Y",
        "%Y年%m月%d日 %H:%M:%S",
        "%Y年%m月%d日 %H:%M",
        "%Y年%m月%d日",
        "%m月%d月%Y %H:%M",
        "%d-%b-%Y %H:%M:%S",
    ]

    def __init__(
        self,
        column_mapping: Optional[Dict[str, HealthMetricType]] = None,
        date_column: Optional[str] = None,
        delimiter: str = ",",
    ):
        super().__init__()
        self.column_mapping = column_mapping or {}
        self.date_column = date_column
        self.delimiter = delimiter

    def detect_format(self, raw_bytes: bytes, filename: str = "") -> bool:
        """Generic CSV parser accepts any text file; returns True as fallback."""
        ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
        if ext in {"csv", "tsv", "txt"}:
            return True
        # Try to parse first line as delimiter-separated text
        try:
            text = raw_bytes[:4096].decode("utf-8", errors="ignore")
            return "," in text or "\t" in text
        except Exception:
            return False

    @staticmethod
    def _detect_delimiter(raw_bytes: bytes) -> str:
        """Heuristically detect CSV delimiter."""
        text = raw_bytes[:4096].decode("utf-8", errors="ignore")
        first_line = text.split("\n")[0] if text else ""
        tabs = first_line.count("\t")
        commas = first_line.count(",")
        semicolons = first_line.count(";")
        if tabs > commas and tabs > semicolons:
            return "\t"
        if semicolons > commas:
            return ";"
        return ","

    @staticmethod
    def preview(raw_bytes: bytes, max_rows: int = 5) -> Tuple[List[str], List[List[str]]]:
        """Return (headers, sample_rows) for UI column mapping.

        Args:
            raw_bytes: The raw file bytes.
            max_rows: Number of data rows to return.

        Returns:
            Tuple of (header list, list of row lists).
        """
        delimiter = GenericCsvParser._detect_delimiter(raw_bytes)
        text = raw_bytes.decode("utf-8", errors="ignore")
        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        rows = list(reader)
        if not rows:
            return [], []
        headers = [str(h).strip() for h in rows[0]]
        sample = [[str(c).strip() for c in row] for row in rows[1 : 1 + max_rows]]
        return headers, sample

    @classmethod
    def auto_detect_columns(
        cls,
        headers: List[str],
    ) -> Tuple[Optional[str], Dict[str, HealthMetricType]]:
        """Auto-detect date column and metric columns from headers.

        Args:
            headers: List of column name strings.

        Returns:
            Tuple of (date_column_name or None, {column_name: HealthMetricType}).
        """
        date_col = None
        metric_map: Dict[str, HealthMetricType] = {}

        for header in headers:
            h = str(header).strip()
            if not h:
                continue
            h_lower = h.lower().replace(" ", "_").replace("-", "_")

            # Check date patterns first
            if date_col is None:
                for pattern in DATE_COLUMN_PATTERNS:
                    if pattern in h_lower:
                        date_col = h
                        break

            # Check metric heuristics
            for key, metric in COLUMN_HEURISTICS.items():
                clean_key = key.lower().replace(" ", "_")
                if clean_key in h_lower or h_lower == clean_key:
                    if h not in metric_map:
                        metric_map[h] = metric
                    break

        return date_col, metric_map

    @classmethod
    def _parse_datetime(cls, value: str) -> Optional[datetime]:
        """Try to parse a datetime string with multiple formats."""
        value = str(value).strip()
        if not value:
            return None

        # Try ISO 8601 first
        for fmt in cls.DATE_FORMATS:
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                continue

        # Try ISO 8601 with timezone
        try:
            return datetime.fromisoformat(value)
        except (ValueError, TypeError):
            pass

        return None

    def parse(
        self,
        raw_data: bytes,
        filename: str = "",
        metric_filter: Optional[List[HealthMetricType]] = None,
        column_mapping: Optional[Dict[str, HealthMetricType]] = None,
        date_column: Optional[str] = None,
    ) -> HealthBatch:
        """Parse CSV health data into a HealthBatch."""
        self._clear_warnings()

        # Determine delimiter
        if not self.delimiter or self.delimiter == ",":
            self.delimiter = self._detect_delimiter(raw_data)

        text = raw_data.decode("utf-8", errors="ignore")
        reader = csv.DictReader(io.StringIO(text), delimiter=self.delimiter)

        if not reader.fieldnames:
            self._warn("CSV 文件为空或无法识别表头。")
            return HealthBatch(points=[], source=filename or self.NAME)

        headers = [str(h).strip() for h in reader.fieldnames]

        # Auto-detect or use provided mappings
        effective_mapping = dict(column_mapping or self.column_mapping)
        effective_date_col = date_column or self.date_column

        if not effective_mapping or not effective_date_col:
            auto_date, auto_metrics = self.auto_detect_columns(headers)
            if not effective_date_col:
                effective_date_col = auto_date
            for col, metric in auto_metrics.items():
                if col not in effective_mapping:
                    effective_mapping[col] = metric

        if not effective_date_col:
            self._warn("未能自动识别日期列，请手动指定。")

        if not effective_mapping:
            self._warn("未能自动识别健康指标列，请手动指定列映射。")
            return HealthBatch(points=[], source=filename or self.NAME)

        # Build filter set
        filter_set = set(metric_filter) if metric_filter else None

        points: List[HealthDataPoint] = []
        skipped_rows = 0

        for row_idx, row in enumerate(reader):
            # Parse date
            date_str = (
                row.get(effective_date_col or "", "")
                if effective_date_col
                else ""
            )
            timestamp = self._parse_datetime(date_str)
            if timestamp is None:
                skipped_rows += 1
                continue

            # Parse metrics
            for col_name, metric_type in effective_mapping.items():
                if filter_set and metric_type not in filter_set:
                    continue

                raw_value = row.get(col_name, "").strip()
                if not raw_value:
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
                        metadata={"column": col_name, "row": row_idx + 2},
                    )
                )

        if skipped_rows:
            self._warn(f"跳过了 {skipped_rows} 行无法解析日期的数据。")

        if not points:
            self._warn("未解析到任何有效数据点，请检查列映射和日期格式。")

        return HealthBatch(
            points=points,
            source=filename or self.NAME,
        )
