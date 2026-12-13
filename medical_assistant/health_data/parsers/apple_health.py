"""Apple Health XML export parser.

Apple Health exports data as a large XML file (often 100-500MB for multi-year data).
This parser uses lxml.etree.iterparse() for streaming, memory-efficient parsing.

Apple Health type identifier mapping:
- HKQuantityTypeIdentifierHeartRate → HEART_RATE
- HKQuantityTypeIdentifierRestingHeartRate → RESTING_HEART_RATE
- HKQuantityTypeIdentifierStepCount → STEPS
- HKQuantityTypeIdentifierOxygenSaturation → SPO2
- HKQuantityTypeIdentifierSleepAnalysis → SLEEP_DURATION
- etc.
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional
from xml.etree.ElementTree import iterparse

from ...health_models import HealthBatch, HealthDataPoint, HealthMetricType, METRIC_UNITS
from .base import HealthDataParser

logger = logging.getLogger(__name__)

# Mapping from Apple Health type identifier to HealthMetricType
APPLE_TYPE_MAP: Dict[str, HealthMetricType] = {
    "HKQuantityTypeIdentifierHeartRate": HealthMetricType.HEART_RATE,
    "HKQuantityTypeIdentifierRestingHeartRate": HealthMetricType.RESTING_HEART_RATE,
    "HKQuantityTypeIdentifierWalkingHeartRateAverage": HealthMetricType.HEART_RATE,
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": HealthMetricType.HRV,
    "HKQuantityTypeIdentifierStepCount": HealthMetricType.STEPS,
    "HKQuantityTypeIdentifierOxygenSaturation": HealthMetricType.SPO2,
    "HKQuantityTypeIdentifierBodyTemperature": HealthMetricType.BODY_TEMPERATURE,
    "HKQuantityTypeIdentifierActiveEnergyBurned": HealthMetricType.CALORIES,
    "HKQuantityTypeIdentifierDistanceWalkingRunning": HealthMetricType.DISTANCE,
    "HKQuantityTypeIdentifierFlightsClimbed": HealthMetricType.FLOORS_CLIMBED,
    "HKQuantityTypeIdentifierBloodPressureSystolic": HealthMetricType.BLOOD_PRESSURE_SYSTOLIC,
    "HKQuantityTypeIdentifierBloodPressureDiastolic": HealthMetricType.BLOOD_PRESSURE_DIASTOLIC,
    "HKCategoryTypeIdentifierSleepAnalysis": HealthMetricType.SLEEP_DURATION,
    "HKQuantityTypeIdentifierAppleExerciseTime": HealthMetricType.ACTIVITY,
}

class AppleHealthParser(HealthDataParser):
    """Streaming parser for Apple Health Export XML.

    Uses two-pass strategy:
    1. First scan: collect Record elements for quantity types (heart rate, steps, etc.)
    2. Sleep is computed from SleepAnalysis interval durations.
    """

    NAME = "Apple Health 导出 (XML)"
    EXTENSIONS = [".xml"]

    # XML namespace used by Apple Health
    NS = ""

    # Default: only import data from the last 12 months
    DEFAULT_MONTHS_BACK = 12

    def __init__(self, max_months_back: int = DEFAULT_MONTHS_BACK):
        super().__init__()
        self.max_months_back = max_months_back

    def detect_format(self, raw_bytes: bytes, filename: str = "") -> bool:
        """Detect Apple Health XML by checking the root element."""
        ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
        if ext == "xml":
            # Quick sniff: look for HealthData element in the first few KB
            head = raw_bytes[:4096].decode("utf-8", errors="ignore")
            return "HealthData" in head or "ExportDate" in head
        return False

    @staticmethod
    def _parse_apple_date(date_str: str) -> Optional[datetime]:
        """Parse Apple Health date strings (ISO 8601 with timezone)."""
        if not date_str:
            return None
        try:
            # Strip timezone suffix for simplicity
            ts = date_str.strip()
            if ts.endswith("Z"):
                ts = ts[:-1]
            # Try parsing with/without fractional seconds
            for fmt in [
                "%Y-%m-%d %H:%M:%S.%f",
                "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M:%S.%f",
                "%Y-%m-%dT%H:%M:%S",
            ]:
                try:
                    return datetime.strptime(ts, fmt)
                except ValueError:
                    continue
            return datetime.fromisoformat(date_str)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _classify_sample_type(type_attr: str) -> Optional[HealthMetricType]:
        """Map Apple Health type identifier to HealthMetricType."""
        # Strip potential prefix/suffix variations
        clean = type_attr.strip()
        if clean in APPLE_TYPE_MAP:
            return APPLE_TYPE_MAP[clean]
        # Try partial match
        for apple_type, metric_type in APPLE_TYPE_MAP.items():
            if apple_type in clean:
                return metric_type
        return None

    def parse(
        self,
        raw_data: bytes,
        filename: str = "",
        metric_filter: Optional[List[HealthMetricType]] = None,
    ) -> HealthBatch:
        """Parse Apple Health XML using streaming iterparse."""
        self._clear_warnings()

        filter_set = set(metric_filter) if metric_filter else None
        cutoff_date = None
        if self.max_months_back > 0:
            from datetime import timedelta
            cutoff_date = datetime.utcnow() - timedelta(days=self.max_months_back * 30)

        points: List[HealthDataPoint] = []
        skipped_count = 0

        try:
            # iterparse yields (event, element) tuples
            context = iterparse(
                raw_data,
                events=("start", "end"),
            )

            # Track depth for efficient parsing of large files
            current_path: List[str] = []

            for event, elem in context:
                tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag

                if event == "start":
                    current_path.append(tag)
                elif event == "end":
                    if current_path:
                        current_path.pop()

                    if tag == "Record":
                        type_attr = elem.get("type", "")
                        metric_type = self._classify_sample_type(type_attr)

                        if metric_type is None:
                            elem.clear()
                            continue

                        if filter_set and metric_type not in filter_set:
                            elem.clear()
                            continue

                        # Parse date
                        start_date_str = elem.get("startDate", "")
                        end_date_str = elem.get("endDate", "")
                        timestamp = self._parse_apple_date(start_date_str)

                        if timestamp is None:
                            skipped_count += 1
                            elem.clear()
                            continue

                        if cutoff_date and timestamp < cutoff_date:
                            skipped_count += 1
                            elem.clear()
                            continue

                        # Parse value
                        value_str = elem.get("value", "")
                        unit_str = elem.get("unit", "")

                        # Handle sleep analysis (it's a category, not quantity)
                        if "SleepAnalysis" in type_attr:
                            end_ts = self._parse_apple_date(end_date_str)
                            if end_ts:
                                duration_minutes = (end_ts - timestamp).total_seconds() / 60.0
                                if 0 < duration_minutes < 1440:  # sanity check: < 24h
                                    points.append(
                                        HealthDataPoint(
                                            metric=HealthMetricType.SLEEP_DURATION,
                                            value=round(duration_minutes, 1),
                                            timestamp=timestamp,
                                            source=f"Apple Health ({filename or 'export'})",
                                            unit="分钟",
                                            metadata={
                                                "type": type_attr,
                                                "start": start_date_str,
                                                "end": end_date_str,
                                            },
                                        )
                                    )
                            elem.clear()
                            continue

                        value = self._safe_float(value_str)
                        if value is None:
                            elem.clear()
                            continue

                        # Map units
                        metric_unit = METRIC_UNITS.get(metric_type, unit_str)

                        points.append(
                            HealthDataPoint(
                                metric=metric_type,
                                value=round(value, 2),
                                timestamp=timestamp,
                                source=f"Apple Health ({filename or 'export'})",
                                unit=metric_unit,
                                metadata={
                                    "apple_type": type_attr,
                                    "apple_unit": unit_str,
                                    "start_date": start_date_str,
                                    "end_date": end_date_str,
                                },
                            )
                        )

                    # Free memory: clear processed elements
                    elem.clear()

        except Exception as exc:
            self._warn(f"XML 解析过程中出错: {exc}")
            logger.warning("Apple Health XML parse error: %s", exc)

        if skipped_count:
            self._warn(
                f"跳过了 {skipped_count} 条超出日期范围或无法解析的记录 "
                f"（仅导入最近 {self.max_months_back} 个月数据）"
            )

        if not points:
            self._warn(
                "未能从 Apple Health XML 中解析到任何健康数据。"
                "请确认文件是有效的 Apple Health 导出文件（通常名为 export.xml）。"
            )

        return HealthBatch(
            points=points,
            source=f"Apple Health ({filename or 'export'})",
        )
