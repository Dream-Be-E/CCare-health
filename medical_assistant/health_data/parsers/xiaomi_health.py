"""Xiaomi Wear / Mi Fit / Zepp Life CSV export parser.

Xiaomi health data can be exported from:
- Mi Fitness (小米运动健康) app
- Zepp Life (formerly Mi Fit) app
- Third-party sync tools

Column headers vary by app version, but commonly include Chinese headers
like: 日期, 心率, 步数, 睡眠, 血氧, etc.
"""

from typing import Dict, List

from ...health_models import HealthMetricType
from .generic_csv import GenericCsvParser


# Xiaomi-specific column name patterns
XIAOMI_COLUMN_MAP: Dict[str, HealthMetricType] = {
    # Mi Fitness Chinese
    "心率(次/分钟)": HealthMetricType.HEART_RATE,
    "平均心率(次/分钟)": HealthMetricType.HEART_RATE,
    "静息心率(次/分钟)": HealthMetricType.RESTING_HEART_RATE,
    "步数(步)": HealthMetricType.STEPS,
    "总步数": HealthMetricType.STEPS,
    "睡眠评分": HealthMetricType.SLEEP_QUALITY,
    "睡眠质量": HealthMetricType.SLEEP_QUALITY,
    "总睡眠时长": HealthMetricType.SLEEP_DURATION,
    "深睡时长": HealthMetricType.SLEEP_DURATION,
    "浅睡时长": HealthMetricType.SLEEP_DURATION,
    "血氧(%)": HealthMetricType.SPO2,
    "血氧饱和度": HealthMetricType.SPO2,
    "运动时长": HealthMetricType.ACTIVITY,
    "活动时长": HealthMetricType.ACTIVITY,
    "消耗(千卡)": HealthMetricType.CALORIES,
    "卡路里": HealthMetricType.CALORIES,
    "距离(米)": HealthMetricType.DISTANCE,
    "距离(公里)": HealthMetricType.DISTANCE,
    "爬楼(层)": HealthMetricType.FLOORS_CLIMBED,
    "体温": HealthMetricType.BODY_TEMPERATURE,
    "收缩压": HealthMetricType.BLOOD_PRESSURE_SYSTOLIC,
    "舒张压": HealthMetricType.BLOOD_PRESSURE_DIASTOLIC,
    "压力": HealthMetricType.HRV,
    "压力值": HealthMetricType.HRV,
    # Zepp Life Chinese
    "心率(bpm)": HealthMetricType.HEART_RATE,
    "步数": HealthMetricType.STEPS,
    "睡眠分数": HealthMetricType.SLEEP_QUALITY,
    "睡眠时长": HealthMetricType.SLEEP_DURATION,
    "血氧饱和度(%)": HealthMetricType.SPO2,
    "运动": HealthMetricType.ACTIVITY,
    "卡路里(kcal)": HealthMetricType.CALORIES,
    # Xiaomi-specific PAI
    "pai": HealthMetricType.ACTIVITY,  # Personal Activity Intelligence → mapped to activity
}

XIAOMI_DATE_COLUMNS = [
    "日期", "时间", "记录日期", "测量日期", "date", "time",
    "年月日", "创建日期", "数据日期",
]


class XiaomiHealthParser(GenericCsvParser):
    """Parser for Xiaomi Wear / Mi Fit / Zepp Life CSV exports."""

    NAME = "小米穿戴 导出 (CSV)"
    EXTENSIONS = [".csv", ".tsv", ".txt"]

    def detect_format(self, raw_bytes: bytes, filename: str = "") -> bool:
        """Detect Xiaomi format by filename hints or column patterns."""
        filename_lower = filename.lower()
        xiaomi_hints = [
            "xiaomi", "小米", "mi_fit", "mifit", "zepp",
            "mi_health", "mihealth", "穿戴", "运动健康",
        ]
        if any(hint in filename_lower for hint in xiaomi_hints):
            return True

        # Content sniff
        try:
            text = raw_bytes[:4096].decode("utf-8", errors="ignore")
            first_line = text.split("\n")[0] if text else ""
            xiaomi_columns = ["心率", "步数", "睡眠", "血氧", "pai", "PAI"]
            found = sum(1 for col in xiaomi_columns if col.lower() in first_line.lower())
            return found >= 2
        except Exception:
            return False

    @classmethod
    def auto_detect_columns(cls, headers: List[str]):
        """Enhanced detection with Xiaomi-specific column names."""
        date_col, metric_map = super().auto_detect_columns(headers)

        # Xiaomi-specific date detection
        if date_col is None:
            for header in headers:
                h = str(header).strip()
                for pattern in XIAOMI_DATE_COLUMNS:
                    if pattern in h.lower().replace(" ", "_"):
                        date_col = h
                        break
                if date_col:
                    break

        # Add Xiaomi-specific metric mappings
        for header in headers:
            h = str(header).strip()
            h_lower = h.lower().replace(" ", "_").replace("(", "").replace(")", "")
            if h in metric_map:
                continue
            # Check Xiaomi-specific
            if h in XIAOMI_COLUMN_MAP:
                metric_map[h] = XIAOMI_COLUMN_MAP[h]
            else:
                for k, v in XIAOMI_COLUMN_MAP.items():
                    clean_k = k.lower().replace(" ", "_").replace("(", "").replace(")", "")
                    if h_lower == clean_k:
                        metric_map[h] = v
                        break

        return date_col, metric_map
