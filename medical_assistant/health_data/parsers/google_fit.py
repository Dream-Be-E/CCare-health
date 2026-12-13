"""Google Fit REST API client for importing cloud-synced health data.

Uses OAuth 2.0 Web Application flow. Requires:
- GOOGLE_FIT_CLIENT_ID and GOOGLE_FIT_CLIENT_SECRET in .env
- A Google Cloud Project with Fitness API enabled
- OAuth consent screen configured with redirect URI

Data is pulled from:
- users.dataSources.datasets.get for each data type
- users.sessions.list for sleep sessions
"""

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from ...health_models import HealthBatch, HealthDataPoint, HealthMetricType, METRIC_UNITS
from .base import HealthDataParser

logger = logging.getLogger(__name__)

# Google Fit data type → HealthMetricType mapping
GOOGLE_FIT_TYPE_MAP: Dict[str, HealthMetricType] = {
    "com.google.heart_rate.bpm": HealthMetricType.HEART_RATE,
    "com.google.heart_rate.bpm:resting": HealthMetricType.RESTING_HEART_RATE,
    "com.google.step_count.delta": HealthMetricType.STEPS,
    "com.google.step_count.cumulative": HealthMetricType.STEPS,
    "com.google.oxygen_saturation": HealthMetricType.SPO2,
    "com.google.blood_pressure": HealthMetricType.BLOOD_PRESSURE_SYSTOLIC,
    "com.google.body.temperature": HealthMetricType.BODY_TEMPERATURE,
    "com.google.calories.expended": HealthMetricType.CALORIES,
    "com.google.distance.delta": HealthMetricType.DISTANCE,
    "com.google.active_minutes": HealthMetricType.ACTIVITY,
    "com.google.activity.segment": HealthMetricType.ACTIVITY,
    "com.google.heart_rate.variability": HealthMetricType.HRV,
    "com.google.floor.change": HealthMetricType.FLOORS_CLIMBED,
    "com.google.sleep.segment": HealthMetricType.SLEEP_DURATION,
}

# Google Fit REST API base URL
FITNESS_API_BASE = "https://www.googleapis.com/fitness/v1"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
OAUTH_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"

# Default data scope
FITNESS_SCOPES = [
    "https://www.googleapis.com/auth/fitness.activity.read",
    "https://www.googleapis.com/auth/fitness.heart_rate.read",
    "https://www.googleapis.com/auth/fitness.sleep.read",
    "https://www.googleapis.com/auth/fitness.body.read",
    "https://www.googleapis.com/auth/fitness.blood_pressure.read",
    "https://www.googleapis.com/auth/fitness.oxygen_saturation.read",
    "https://www.googleapis.com/auth/fitness.body_temperature.read",
]


def get_google_fit_credentials() -> Tuple[str, str]:
    """Get Google Fit OAuth credentials from environment variables.

    Returns:
        Tuple of (client_id, client_secret).
    """
    client_id = os.getenv("GOOGLE_FIT_CLIENT_ID", "").strip()
    client_secret = os.getenv("GOOGLE_FIT_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        # Also check Streamlit secrets if available
        try:
            import streamlit as st
            client_id = st.secrets.get("GOOGLE_FIT_CLIENT_ID", client_id)
            client_secret = st.secrets.get("GOOGLE_FIT_CLIENT_SECRET", client_secret)
        except Exception:
            pass
    return client_id, client_secret


def build_oauth_url(redirect_uri: str, client_id: str) -> str:
    """Build the Google OAuth 2.0 authorization URL.

    Args:
        redirect_uri: The OAuth redirect URI (e.g., http://localhost:8501).
        client_id: Google Cloud project client ID.

    Returns:
        Full authorization URL to redirect the user to.
    """
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(FITNESS_SCOPES),
        "access_type": "offline",
        "prompt": "consent",
    }
    return f"{OAUTH_AUTH_URL}?{urlencode(params)}"


def exchange_code_for_token(
    code: str,
    redirect_uri: str,
    client_id: str,
    client_secret: str,
) -> Optional[Dict[str, Any]]:
    """Exchange OAuth authorization code for access/refresh tokens.

    Returns:
        Token response dict or None on failure.
    """
    payload = {
        "code": code,
        "client_id": client_id,
        "client_secret": client_secret,
        "redirect_uri": redirect_uri,
        "grant_type": "authorization_code",
    }

    try:
        data = urlencode(payload).encode("utf-8")
        req = Request(OAUTH_TOKEN_URL, data=data, method="POST")
        req.add_header("Content-Type", "application/x-www-form-urlencoded")
        with urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        logger.warning("OAuth token exchange failed: %s", exc)
        return None


def refresh_access_token(
    refresh_token: str,
    client_id: str,
    client_secret: str,
) -> Optional[str]:
    """Refresh an expired access token.

    Returns:
        New access token string or None on failure.
    """
    payload = {
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": refresh_token,
        "grant_type": "refresh_token",
    }

    try:
        data = urlencode(payload).encode("utf-8")
        req = Request(OAUTH_TOKEN_URL, data=data, method="POST")
        req.add_header("Content-Type", "application/x-www-form-urlencoded")
        with urlopen(req, timeout=15) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result.get("access_token")
    except Exception as exc:
        logger.warning("Token refresh failed: %s", exc)
        return None


class GoogleFitParser(HealthDataParser):
    """Google Fit REST API data importer.

    Uses OAuth 2.0 to pull health data from the user's Google Fit account.
    Data types pulled: heart rate, steps, sleep, SpO2, activity, calories,
    blood pressure, body temperature, HRV.
    """

    NAME = "Google Fit 云端同步"
    EXTENSIONS = []  # Not file-based

    def __init__(
        self,
        access_token: str = "",
        days_back: int = 30,
    ):
        super().__init__()
        self.access_token = access_token
        self.days_back = days_back

    def detect_format(self, raw_bytes: bytes, filename: str = "") -> bool:
        """Google Fit is not file-based; format detection doesn't apply."""
        return False

    def parse(
        self,
        raw_data: bytes = b"",
        filename: str = "",
        metric_filter: Optional[List[HealthMetricType]] = None,
    ) -> HealthBatch:
        """API-based import — raw_data is ignored.

        Args:
            raw_data: Ignored (API-based).
            filename: Ignored.
            metric_filter: Optional metric types to restrict import.

        Returns:
            HealthBatch with data from Google Fit.
        """
        self._clear_warnings()

        if not self.access_token:
            self._warn("未提供 Google Fit 访问令牌，请先完成 OAuth 授权。")
            return HealthBatch(points=[], source=self.NAME)

        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(days=self.days_back)

        # Convert to nanosecond Unix timestamps (Google Fit convention)
        start_ns = int(start_time.timestamp() * 1e9)
        end_ns = int(end_time.timestamp() * 1e9)

        filter_set = set(metric_filter) if metric_filter else None
        all_points: List[HealthDataPoint] = []

        for data_type, metric_type in GOOGLE_FIT_TYPE_MAP.items():
            if filter_set and metric_type not in filter_set:
                continue

            try:
                points = self._fetch_data_type(data_type, metric_type, start_ns, end_ns)
                all_points.extend(points)
            except Exception as exc:
                logger.warning("Google Fit fetch failed for %s: %s", data_type, exc)
                self._warn(f"获取 {metric_type.value} 数据失败: {exc}")

        # Also fetch sleep sessions
        if not filter_set or HealthMetricType.SLEEP_DURATION in filter_set:
            try:
                sleep_points = self._fetch_sleep_sessions(start_ns, end_ns)
                all_points.extend(sleep_points)
            except Exception as exc:
                logger.warning("Google Fit sleep fetch failed: %s", exc)

        if not all_points:
            self._warn("未能从 Google Fit 获取到任何数据。请检查授权范围和数据同步状态。")

        return HealthBatch(
            points=all_points,
            source=self.NAME,
        )

    def _fetch_data_type(
        self,
        data_type: str,
        metric_type: HealthMetricType,
        start_ns: int,
        end_ns: int,
    ) -> List[HealthDataPoint]:
        """Fetch a specific data type from Google Fit REST API.

        Uses the aggregate API endpoint for cleaner data.
        """
        body = {
            "aggregateBy": [{"dataTypeName": data_type}],
            "bucketByTime": {"durationMillis": 3600000},  # 1-hour buckets
            "startTimeMillis": start_ns // 1_000_000,
            "endTimeMillis": end_ns // 1_000_000,
        }

        req = Request(
            f"{FITNESS_API_BASE}/users/me/dataset:aggregate",
            data=json.dumps(body).encode("utf-8"),
            method="POST",
        )
        req.add_header("Authorization", f"Bearer {self.access_token}")
        req.add_header("Content-Type", "application/json")

        with urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read().decode("utf-8"))

        points: List[HealthDataPoint] = []
        unit = METRIC_UNITS.get(metric_type, "")

        for bucket in result.get("bucket", []):
            bucket_start_ms = int(bucket.get("startTimeMillis", 0))
            ts = datetime.fromtimestamp(bucket_start_ms / 1000.0, tz=timezone.utc)

            for dataset in bucket.get("dataset", []):
                for point in dataset.get("point", []):
                    values = point.get("value", [])
                    if not values:
                        continue

                    # Take the first (or average) fpVal or intVal
                    fp_vals = [v.get("fpVal") for v in values if "fpVal" in v]
                    int_vals = [v.get("intVal") for v in values if "intVal" in v]

                    if fp_vals:
                        value = sum(fp_vals) / len(fp_vals)
                    elif int_vals:
                        value = float(sum(int_vals) / len(int_vals))
                    else:
                        continue

                    points.append(
                        HealthDataPoint(
                            metric=metric_type,
                            value=round(value, 2),
                            timestamp=ts,
                            source=self.NAME,
                            unit=unit,
                            metadata={
                                "data_type": data_type,
                                "bucket_start": bucket_start_ms,
                            },
                        )
                    )

        return points

    def _fetch_sleep_sessions(
        self,
        start_ns: int,
        end_ns: int,
    ) -> List[HealthDataPoint]:
        """Fetch sleep session data from Google Fit."""
        url = (
            f"{FITNESS_API_BASE}/users/me/sessions"
            f"?startTime={start_ns // 1_000_000}000000"
            f"&endTime={end_ns // 1_000_000}000000"
            f"&activityType=72"  # 72 = sleep
        )

        req = Request(url)
        req.add_header("Authorization", f"Bearer {self.access_token}")

        with urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read().decode("utf-8"))

        points: List[HealthDataPoint] = []
        for session in result.get("session", []):
            start_ms = int(session.get("startTimeMillis", 0))
            end_ms = int(session.get("endTimeMillis", 0))
            duration_minutes = (end_ms - start_ms) / 60000.0

            if 0 < duration_minutes < 1440:
                ts = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc)
                points.append(
                    HealthDataPoint(
                        metric=HealthMetricType.SLEEP_DURATION,
                        value=round(duration_minutes, 1),
                        timestamp=ts,
                        source=self.NAME,
                        unit="分钟",
                        metadata={
                            "session_id": session.get("id", ""),
                            "activity_type": "sleep",
                        },
                    )
                )

        return points

    @staticmethod
    def get_auth_url(redirect_uri: str) -> Optional[str]:
        """Get the OAuth authorization URL to present to the user."""
        client_id, _ = get_google_fit_credentials()
        if not client_id:
            return None
        return build_oauth_url(redirect_uri, client_id)

    @classmethod
    def complete_auth(cls, code: str, redirect_uri: str) -> Optional[Dict[str, Any]]:
        """Complete OAuth flow by exchanging code for tokens.

        Returns:
            Token dict with access_token, refresh_token, expires_in, or None.
        """
        client_id, client_secret = get_google_fit_credentials()
        if not client_id or not client_secret:
            return None
        return exchange_code_for_token(code, redirect_uri, client_id, client_secret)
