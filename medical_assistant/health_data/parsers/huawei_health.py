"""Huawei Health CSV export parser.

Huawei Health app exports CSV files with Chinese column headers.
Common columns include: 日期, 时间, 心率, 步数, 睡眠时长, 血氧, etc.

This parser extends GenericCsvParser with Huawei-specific column name patterns.
"""

from typing import Dict, List

from ...health_models import HealthMetricType
from .generic_csv import COLUMN_HEURISTICS, GenericCsvParser


# Huawei-specific column name overrides and additions
HUAWEI_COLUMN_MAP: Dict[str, HealthMetricType] = {
    # Huawei Chinese headers
    "心率(bpm)": HealthMetricType.HEART_RATE,
    "平均心率": HealthMetricType.HEART_RATE,
    "静息心率": HealthMetricType.RESTING_HEART_RATE,
    "安静心率": HealthMetricType.RESTING_HEART_RATE,
    "步数(步)": HealthMetricType.STEPS,
    "总步数": HealthMetricType.STEPS,
    "睡眠得分": HealthMetricType.SLEEP_QUALITY,
    "睡眠评分": HealthMetricType.SLEEP_QUALITY,
    "总睡眠时间": HealthMetricType.SLEEP_DURATION,
    "深睡时间": HealthMetricType.SLEEP_DURATION,
    "睡眠时长(分钟)": HealthMetricType.SLEEP_DURATION,
    "血氧饱和度(%)": HealthMetricType.SPO2,
    "血氧": HealthMetricType.SPO2,
    "运动时间": HealthMetricType.ACTIVITY,
    "运动时长": HealthMetricType.ACTIVITY,
    "中高强度运动时间": HealthMetricType.ACTIVITY,
    "热量(kcal)": HealthMetricType.CALORIES,
    "卡路里": HealthMetricType.CALORIES,
    "距离(km)": HealthMetricType.DISTANCE,
    "距离(米)": HealthMetricType.DISTANCE,
    "爬楼层数": HealthMetricType.FLOORS_CLIMBED,
    "体温(℃)": HealthMetricType.BODY_TEMPERATURE,
    "收缩压": HealthMetricType.BLOOD_PRESSURE_SYSTOLIC,
    "舒张压": HealthMetricType.BLOOD_PRESSURE_DIASTOLIC,
    "压力指数": HealthMetricType.STRESS,
    # Huawei English headers
    "heart_rate": HealthMetricType.HEART_RATE,
    "avg_heart_rate": HealthMetricType.HEART_RATE,
    "resting_heart_rate": HealthMetricType.RESTING_HEART_RATE,
    "steps": HealthMetricType.STEPS,
    "sleep_score": HealthMetricType.SLEEP_QUALITY,
    "total_sleep": HealthMetricType.SLEEP_DURATION,
    "deep_sleep": HealthMetricType.SLEEP_DURATION,
    "spo2": HealthMetricType.SPO2,
    "blood_oxygen": HealthMetricType.SPO2,
    "exercise_time": HealthMetricType.ACTIVITY,
    "calories": HealthMetricType.CALORIES,
    "distance": HealthMetricType.DISTANCE,
    "floors": HealthMetricType.FLOORS_CLIMBED,
    "temperature": HealthMetricType.BODY_TEMPERATURE,
    "systolic": HealthMetricType.BLOOD_PRESSURE_SYSTOLIC,
    "diastolic": HealthMetricType.BLOOD_PRESSURE_DIASTOLIC,
    "stress": HealthMetricType.STRESS,
}

# Huawei date column names
HUAWEI_DATE_COLUMNS = [
    "日期", "时间", "记录日期", "测量时间", "date", "time", "datetime",
    "日期时间", "记录时间", "开始时间", "结束时间",
]


class HuaweiHealthParser(GenericCsvParser):
    """Parser for Huawei Health app CSV exports.

    Extends the generic CSV parser with Huawei-specific column name
    heuristics and date format handling.
    """

    NAME = "华为运动健康 导出 (CSV)"
    EXTENSIONS = [".csv", ".tsv", ".txt"]

    def __init__(self):
        super().__init__()
        # Pre-populate column mapping with Huawei-specific patterns
        combined = dict(COLUMN_HEURISTICS)
        combined.update(HUAWEI_COLUMN_MAP)
        self._huawei_heuristics = combined

    def detect_format(self, raw_bytes: bytes, filename: str = "") -> bool:
        """Detect Huawei format by checking for known column patterns."""
        filename_lower = filename.lower()
        # Filename hints
        huawei_hints = ["huawei", "华为", "honor", "荣耀", "health_data", "运动健康"]
        if any(hint in filename_lower for hint in huawei_hints):
            return True

        # Content sniff: check first few rows for Huawei column names
        try:
            text = raw_bytes[:4096].decode("utf-8", errors="ignore")
            first_line = text.split("\n")[0] if text else ""
            huawei_columns = ["心率", "步数", "睡眠得分", "血氧饱和度", "中高强度"]
            found = sum(1 for col in huawei_columns if col in first_line)
            return found >= 2
        except Exception:
            return False

    @classmethod
    def auto_detect_columns(cls, headers: List[str]):
        """Enhanced column detection with Huawei-specific patterns."""
        date_col, metric_map = super().auto_detect_columns(headers)

        # Huawei-specific date column detection
        if date_col is None:
            for header in headers:
                h = str(header).strip()
                for pattern in HUAWEI_DATE_COLUMNS:
                    if pattern in h.lower().replace(" ", "_"):
                        date_col = h
                        break
                if date_col:
                    break

        # Add Huawei-specific metric mappings
        for header in headers:
            h = str(header).strip()
            h_lower = h.lower().replace(" ", "_").replace("(", "").replace(")", "")
            if h in metric_map:
                continue
            if h in HUAWEI_COLUMN_MAP:
                metric_map[h] = HUAWEI_COLUMN_MAP[h]
            elif h_lower in {k.lower().replace(" ", "_") for k in HUAWEI_COLUMN_MAP}:
                for k, v in HUAWEI_COLUMN_MAP.items():
                    if k.lower().replace(" ", "_") == h_lower:
                        metric_map[h] = v
                        break

        return date_col, metric_map
