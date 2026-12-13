"""Health data models for wearable device metrics.

Defines Pydantic models for health metric data points, batches, and summaries.
All models follow the existing project convention established in models.py.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


class HealthMetricType(str, Enum):
    """Supported health metric types from wearable devices."""

    HEART_RATE = "heart_rate"  # bpm
    RESTING_HEART_RATE = "resting_heart_rate"  # bpm
    STEPS = "steps"  # count
    SLEEP_DURATION = "sleep_duration"  # minutes
    SLEEP_QUALITY = "sleep_quality"  # 0-100 score or categorical
    STRESS = "stress"  # 0-100 score
    SPO2 = "spo2"  # percentage (%)
    ACTIVITY = "activity"  # minutes or kcal
    HRV = "hrv"  # ms (SDNN)
    BODY_TEMPERATURE = "body_temperature"  # Celsius
    ECG = "ecg"  # waveform (stored in metadata)
    BLOOD_PRESSURE_SYSTOLIC = "blood_pressure_systolic"  # mmHg
    BLOOD_PRESSURE_DIASTOLIC = "blood_pressure_diastolic"  # mmHg
    CALORIES = "calories"  # kcal
    DISTANCE = "distance"  # meters
    FLOORS_CLIMBED = "floors_climbed"  # count


# Human-readable labels for each metric type
METRIC_LABELS: Dict[HealthMetricType, str] = {
    HealthMetricType.HEART_RATE: "心率 (bpm)",
    HealthMetricType.RESTING_HEART_RATE: "静息心率 (bpm)",
    HealthMetricType.STEPS: "步数",
    HealthMetricType.SLEEP_DURATION: "睡眠时长 (分钟)",
    HealthMetricType.SLEEP_QUALITY: "睡眠质量",
    HealthMetricType.STRESS: "压力指数",
    HealthMetricType.SPO2: "血氧饱和度 (%)",
    HealthMetricType.ACTIVITY: "活动量 (分钟)",
    HealthMetricType.HRV: "心率变异性 (ms)",
    HealthMetricType.BODY_TEMPERATURE: "体温 (°C)",
    HealthMetricType.ECG: "心电图",
    HealthMetricType.BLOOD_PRESSURE_SYSTOLIC: "收缩压 (mmHg)",
    HealthMetricType.BLOOD_PRESSURE_DIASTOLIC: "舒张压 (mmHg)",
    HealthMetricType.CALORIES: "卡路里 (kcal)",
    HealthMetricType.DISTANCE: "距离 (米)",
    HealthMetricType.FLOORS_CLIMBED: "爬楼层数",
}

# Default units for each metric type
METRIC_UNITS: Dict[HealthMetricType, str] = {
    HealthMetricType.HEART_RATE: "bpm",
    HealthMetricType.RESTING_HEART_RATE: "bpm",
    HealthMetricType.STEPS: "步",
    HealthMetricType.SLEEP_DURATION: "分钟",
    HealthMetricType.SLEEP_QUALITY: "分",
    HealthMetricType.STRESS: "分",
    HealthMetricType.SPO2: "%",
    HealthMetricType.ACTIVITY: "分钟",
    HealthMetricType.HRV: "ms",
    HealthMetricType.BODY_TEMPERATURE: "°C",
    HealthMetricType.ECG: "mV",
    HealthMetricType.BLOOD_PRESSURE_SYSTOLIC: "mmHg",
    HealthMetricType.BLOOD_PRESSURE_DIASTOLIC: "mmHg",
    HealthMetricType.CALORIES: "kcal",
    HealthMetricType.DISTANCE: "m",
    HealthMetricType.FLOORS_CLIMBED: "层",
}

# Normal reference ranges for healthy adults (for visual context)
METRIC_REFERENCE_RANGES: Dict[HealthMetricType, Tuple[float, float]] = {
    HealthMetricType.HEART_RATE: (60, 100),
    HealthMetricType.RESTING_HEART_RATE: (60, 100),
    HealthMetricType.SPO2: (95, 100),
    HealthMetricType.STRESS: (0, 60),
    HealthMetricType.HRV: (20, 100),
    HealthMetricType.BODY_TEMPERATURE: (36.1, 37.2),
    HealthMetricType.BLOOD_PRESSURE_SYSTOLIC: (90, 120),
    HealthMetricType.BLOOD_PRESSURE_DIASTOLIC: (60, 80),
}

# Groupings for related metrics
METRIC_GROUPS: Dict[str, List[HealthMetricType]] = {
    "心血管": [
        HealthMetricType.HEART_RATE,
        HealthMetricType.RESTING_HEART_RATE,
        HealthMetricType.HRV,
        HealthMetricType.BLOOD_PRESSURE_SYSTOLIC,
        HealthMetricType.BLOOD_PRESSURE_DIASTOLIC,
        HealthMetricType.ECG,
    ],
    "活动": [
        HealthMetricType.STEPS,
        HealthMetricType.ACTIVITY,
        HealthMetricType.CALORIES,
        HealthMetricType.DISTANCE,
        HealthMetricType.FLOORS_CLIMBED,
    ],
    "睡眠": [
        HealthMetricType.SLEEP_DURATION,
        HealthMetricType.SLEEP_QUALITY,
    ],
    "压力与恢复": [
        HealthMetricType.STRESS,
        HealthMetricType.HRV,
    ],
    "呼吸与体温": [
        HealthMetricType.SPO2,
        HealthMetricType.BODY_TEMPERATURE,
    ],
}


class HealthDataPoint(BaseModel):
    """A single health metric reading at a point in time."""

    metric: HealthMetricType
    value: float
    timestamp: datetime
    source: str = ""  # e.g. "Apple Watch Series 8", "Huawei Band 7"
    unit: str = ""  # e.g. "bpm", "steps", "%"
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        """Set default unit from metric type if not provided."""
        if not self.unit:
            self.unit = METRIC_UNITS.get(self.metric, "")

    @property
    def label(self) -> str:
        return METRIC_LABELS.get(self.metric, self.metric.value)


class HealthBatch(BaseModel):
    """A collection of health data points from one import session."""

    points: List[HealthDataPoint]
    source: str
    import_time: datetime = Field(default_factory=datetime.utcnow)
    date_range: Tuple[Optional[datetime], Optional[datetime]] = (None, None)

    def model_post_init(self, __context: Any) -> None:
        """Compute date range from points if not explicitly set."""
        if self.date_range == (None, None) and self.points:
            timestamps = [p.timestamp for p in self.points]
            self.date_range = (min(timestamps), max(timestamps))

    @property
    def metric_types(self) -> List[HealthMetricType]:
        """Return unique metric types in this batch."""
        return list({point.metric for point in self.points})

    @property
    def point_count(self) -> int:
        return len(self.points)

    def filter_by_metric(self, metric: HealthMetricType) -> List[HealthDataPoint]:
        """Return all points for a given metric, sorted by timestamp."""
        return sorted(
            [p for p in self.points if p.metric == metric],
            key=lambda p: p.timestamp,
        )

    def filter_by_date_range(
        self,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> List[HealthDataPoint]:
        """Return points within the given date range, sorted by timestamp."""
        filtered = self.points
        if start:
            filtered = [p for p in filtered if p.timestamp >= start]
        if end:
            filtered = [p for p in filtered if p.timestamp <= end]
        return sorted(filtered, key=lambda p: p.timestamp)


class HealthSummary(BaseModel):
    """Pre-computed summary statistics for a metric over a date range."""

    metric: HealthMetricType
    date_range: Tuple[datetime, datetime]
    min_value: float
    max_value: float
    avg_value: float
    median_value: float
    latest_value: Optional[float] = None
    data_point_count: int = 0

    @property
    def label(self) -> str:
        return METRIC_LABELS.get(self.metric, self.metric.value)

    @property
    def unit(self) -> str:
        return METRIC_UNITS.get(self.metric, "")

    @property
    def reference_range(self) -> Optional[Tuple[float, float]]:
        return METRIC_REFERENCE_RANGES.get(self.metric)

    @property
    def trend(self) -> str:
        """Determine trend direction: rising, falling, or stable."""
        if self.latest_value is None or self.data_point_count < 2:
            return "stable"
        delta = self.latest_value - self.avg_value
        threshold = self.avg_value * 0.05  # 5% change threshold
        if delta > threshold:
            return "rising"
        if delta < -threshold:
            return "falling"
        return "stable"

    @property
    def is_in_normal_range(self) -> Optional[bool]:
        """Check if the latest value is within the normal reference range."""
        ref = self.reference_range
        if ref is None or self.latest_value is None:
            return None
        low, high = ref
        return low <= self.latest_value <= high
