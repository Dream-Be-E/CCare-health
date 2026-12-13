"""Abstract base class for health data parsers."""

from abc import ABC, abstractmethod
from typing import List, Optional

from ...health_models import HealthBatch, HealthMetricType


class HealthDataParser(ABC):
    """Abstract parser for wearable device health data exports.

    Each device/vendor subclass implements format detection and parsing.
    """

    # Human-readable name shown in the UI source selector
    NAME: str = "Generic Parser"

    # File extensions this parser can handle (for UI filtering)
    EXTENSIONS: List[str] = [".csv", ".json"]

    def __init__(self) -> None:
        self._warnings: List[str] = []

    @property
    def warnings(self) -> List[str]:
        """Warnings collected during the last parse operation."""
        return list(self._warnings)

    def _clear_warnings(self) -> None:
        self._warnings.clear()

    def _warn(self, message: str) -> None:
        self._warnings.append(message)

    @abstractmethod
    def detect_format(self, raw_bytes: bytes, filename: str = "") -> bool:
        """Return True if this parser can handle the given data.

        Args:
            raw_bytes: First chunk of the file (for format sniffing).
            filename: Original filename, useful for extension-based detection.
        """
        ...

    @abstractmethod
    def parse(
        self,
        raw_data: bytes,
        filename: str = "",
        metric_filter: Optional[List[HealthMetricType]] = None,
    ) -> HealthBatch:
        """Parse raw file bytes into a HealthBatch.

        Args:
            raw_data: Full file contents as bytes.
            filename: Original filename for context.
            metric_filter: If set, only return points for these metric types.

        Returns:
            HealthBatch containing parsed data points.
        """
        ...

    @staticmethod
    def _safe_float(value: object) -> Optional[float]:
        """Try to convert a value to float, returning None on failure."""
        if value is None:
            return None
        try:
            return float(str(value).strip())
        except (ValueError, TypeError):
            return None

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.NAME})"
