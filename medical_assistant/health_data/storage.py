"""Session-state backed storage for imported health data.

Manages health data batches in Streamlit's st.session_state with size caps,
deduplication, and cleanup.
"""

import logging
from datetime import datetime
from typing import List, Optional

from ..health_models import HealthBatch, HealthDataPoint, HealthMetricType, HealthSummary

logger = logging.getLogger(__name__)

# Maximum data points stored per metric (to avoid session_state bloat)
DEFAULT_MAX_POINTS_PER_METRIC = 10_000
# Session state key prefix
STORAGE_KEY = "health_data_storage"


class HealthDataStorage:
    """Manages imported health data in Streamlit session state.

    Usage:
        storage = HealthDataStorage(st.session_state)
        storage.add_batch(batch)
        heart_rate_points = storage.get_points(HealthMetricType.HEART_RATE)
        summary = storage.summarize(HealthMetricType.HEART_RATE)
    """

    def __init__(
        self,
        session_state: object,
        max_points_per_metric: int = DEFAULT_MAX_POINTS_PER_METRIC,
    ):
        self._state = session_state
        self._max_points = max_points_per_metric
        self._init_state()

    def _init_state(self) -> None:
        """Initialize the storage dict in session state if not present."""
        if not hasattr(self._state, STORAGE_KEY):
            setattr(self._state, STORAGE_KEY, {
                "batches": [],  # List[HealthBatch]
                "total_points": 0,
                "last_import": None,
            })

    @property
    def _data(self) -> dict:
        """Access the underlying session state dict."""
        if not hasattr(self._state, STORAGE_KEY):
            self._init_state()
        return getattr(self._state, STORAGE_KEY)

    @property
    def batches(self) -> List[HealthBatch]:
        """All imported health data batches."""
        return list(self._data.get("batches", []))

    @property
    def total_points(self) -> int:
        return self._data.get("total_points", 0)

    @property
    def last_import_time(self) -> Optional[datetime]:
        return self._data.get("last_import")

    @property
    def is_empty(self) -> bool:
        return len(self.batches) == 0

    @property
    def available_metrics(self) -> List[HealthMetricType]:
        """All unique metric types across all batches."""
        metrics: set = set()
        for batch in self.batches:
            metrics.update(batch.metric_types)
        return sorted(metrics, key=lambda m: m.value)

    @property
    def date_range(self) -> tuple:
        """Overall date range across all batches."""
        all_dates: List[datetime] = []
        for batch in self.batches:
            start, end = batch.date_range
            if start:
                all_dates.append(start)
            if end:
                all_dates.append(end)
        if not all_dates:
            return (None, None)
        return (min(all_dates), max(all_dates))

    def add_batch(self, batch: HealthBatch) -> int:
        """Add a new health data batch.

        Automatically enforces per-metric point cap by trimming oldest points.
        Returns the number of points actually added.
        """
        if not batch.points:
            return 0

        # Enforce per-metric cap
        capped_points: List[HealthDataPoint] = []
        for metric in batch.metric_types:
            metric_points = self.get_points(metric)
            new_points = batch.filter_by_metric(metric)
            combined = sorted(metric_points + new_points, key=lambda p: p.timestamp)
            if len(combined) > self._max_points:
                # Keep most recent points
                combined = combined[-self._max_points:]
                logger.info(
                    "Trimmed %s points to %s cap",
                    metric.value,
                    self._max_points,
                )
            capped_points.extend(combined)

        # Rebuild batch with capped and deduplicated points
        capped_batch = HealthBatch(
            points=capped_points,
            source=batch.source,
            import_time=batch.import_time,
        )

        # Check for duplicate source batches and replace
        data = self._data
        batches_list = list(data.get("batches", []))
        batches_list = [
            b for b in batches_list if b.source != capped_batch.source
        ]
        batches_list.append(capped_batch)

        total = sum(b.point_count for b in batches_list)
        data["batches"] = batches_list
        data["total_points"] = total
        data["last_import"] = datetime.utcnow()

        return capped_batch.point_count

    def get_points(
        self,
        metric: Optional[HealthMetricType] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> List[HealthDataPoint]:
        """Get all data points, optionally filtered by metric and date range."""
        points: List[HealthDataPoint] = []
        for batch in self.batches:
            if metric:
                batch_points = batch.filter_by_metric(metric)
            else:
                batch_points = list(batch.points)

            if start:
                batch_points = [p for p in batch_points if p.timestamp >= start]
            if end:
                batch_points = [p for p in batch_points if p.timestamp <= end]

            points.extend(batch_points)

        return sorted(points, key=lambda p: p.timestamp)

    def get_latest_point(self, metric: HealthMetricType) -> Optional[HealthDataPoint]:
        """Get the most recent data point for a given metric."""
        all_points = self.get_points(metric)
        return all_points[-1] if all_points else None

    def summarize(
        self,
        metric: HealthMetricType,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> Optional[HealthSummary]:
        """Compute summary statistics for a metric over a date range."""
        import statistics

        points = self.get_points(metric, start, end)
        if not points:
            return None

        values = [p.value for p in points]
        timestamps = [p.timestamp for p in points]

        return HealthSummary(
            metric=metric,
            date_range=(min(timestamps), max(timestamps)),
            min_value=min(values),
            max_value=max(values),
            avg_value=round(statistics.mean(values), 2),
            median_value=round(statistics.median(values), 2),
            latest_value=values[-1],
            data_point_count=len(points),
        )

    def get_all_summaries(self) -> List[HealthSummary]:
        """Compute summaries for all available metrics."""
        summaries: List[HealthSummary] = []
        for metric in self.available_metrics:
            summary = self.summarize(metric)
            if summary:
                summaries.append(summary)
        return summaries

    def clear(self) -> None:
        """Remove all stored health data."""
        self._data["batches"] = []
        self._data["total_points"] = 0
        self._data["last_import"] = None

    def remove_batch(self, source: str) -> bool:
        """Remove a specific batch by source name."""
        data = self._data
        original_count = len(data.get("batches", []))
        data["batches"] = [
            b for b in data.get("batches", []) if b.source != source
        ]
        if len(data["batches"]) < original_count:
            data["total_points"] = sum(b.point_count for b in data["batches"])
            return True
        return False
