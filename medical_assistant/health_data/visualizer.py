"""Health data visualization factory using Plotly.

Generates time-series charts, summary stat cards, and trend analysis
for Streamlit rendering. All chart functions return plotly.graph_objects.Figure
objects suitable for st.plotly_chart().
"""

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from ..health_models import (
    METRIC_LABELS,
    METRIC_REFERENCE_RANGES,
    HealthDataPoint,
    HealthMetricType,
    HealthSummary,
)
from ..llm_client import TongyiLLMClient

logger = logging.getLogger(__name__)

# Color palette for charts
COLORS = {
    "primary": "#1f77b4",
    "secondary": "#ff7f0e",
    "tertiary": "#2ca02c",
    "danger": "#d62728",
    "warning": "#ffc107",
    "normal_range": "rgba(46, 204, 113, 0.15)",
    "grid": "#e8e8e8",
    "text": "#333333",
}

# Chart config per metric type
CHART_CONFIG: Dict[HealthMetricType, Dict[str, Any]] = {
    HealthMetricType.HEART_RATE: {
        "title": "心率变化趋势",
        "y_label": "心率 (bpm)",
        "color": COLORS["danger"],
    },
    HealthMetricType.RESTING_HEART_RATE: {
        "title": "静息心率趋势",
        "y_label": "静息心率 (bpm)",
        "color": COLORS["primary"],
    },
    HealthMetricType.STEPS: {
        "title": "每日步数",
        "y_label": "步数",
        "color": COLORS["primary"],
    },
    HealthMetricType.SLEEP_DURATION: {
        "title": "睡眠时长趋势",
        "y_label": "睡眠时长 (分钟)",
        "color": COLORS["tertiary"],
    },
    HealthMetricType.STRESS: {
        "title": "压力指数趋势",
        "y_label": "压力指数 (0-100)",
        "color": COLORS["warning"],
    },
    HealthMetricType.SPO2: {
        "title": "血氧饱和度趋势",
        "y_label": "SpO₂ (%)",
        "color": COLORS["primary"],
    },
    HealthMetricType.HRV: {
        "title": "心率变异性趋势",
        "y_label": "HRV (ms)",
        "color": COLORS["secondary"],
    },
    HealthMetricType.BODY_TEMPERATURE: {
        "title": "体温变化趋势",
        "y_label": "体温 (°C)",
        "color": COLORS["danger"],
    },
    HealthMetricType.BLOOD_PRESSURE_SYSTOLIC: {
        "title": "收缩压趋势",
        "y_label": "收缩压 (mmHg)",
        "color": COLORS["danger"],
    },
    HealthMetricType.BLOOD_PRESSURE_DIASTOLIC: {
        "title": "舒张压趋势",
        "y_label": "舒张压 (mmHg)",
        "color": COLORS["primary"],
    },
    HealthMetricType.ACTIVITY: {
        "title": "活动量趋势",
        "y_label": "活动时长 (分钟)",
        "color": COLORS["secondary"],
    },
    HealthMetricType.CALORIES: {
        "title": "卡路里消耗趋势",
        "y_label": "卡路里 (kcal)",
        "color": COLORS["secondary"],
    },
}


def _get_chart_config(metric: HealthMetricType) -> Dict[str, Any]:
    """Get chart config for a metric type, with sensible defaults."""
    return CHART_CONFIG.get(
        metric,
        {
            "title": METRIC_LABELS.get(metric, metric.value),
            "y_label": METRIC_LABELS.get(metric, metric.value),
            "color": COLORS["primary"],
        },
    )


def create_metric_chart(
    points: List[HealthDataPoint],
    metric: HealthMetricType,
    title: Optional[str] = None,
    height: int = 400,
    show_reference_range: bool = True,
) -> Any:
    """Create an interactive time-series line chart for a single health metric.

    Args:
        points: List of HealthDataPoint for a single metric type.
        metric: The metric type being plotted.
        title: Optional chart title override.
        height: Chart height in pixels.
        show_reference_range: Whether to show the normal reference range band.

    Returns:
        plotly.graph_objects.Figure or None if plotly is unavailable.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        logger.warning("Plotly is not installed; cannot create charts.")
        return None

    if not points:
        return None

    config = _get_chart_config(metric)
    timestamps = [p.timestamp for p in points]
    values = [p.value for p in points]

    fig = go.Figure()

    # Main trace — line + markers
    fig.add_trace(
        go.Scatter(
            x=timestamps,
            y=values,
            mode="lines+markers",
            name=config["title"],
            line={"color": config["color"], "width": 2},
            marker={"size": 4, "color": config["color"]},
            hovertemplate=(
                f"<b>{config['title']}</b><br>"
                f"日期: %{{x|%Y-%m-%d %H:%M}}<br>"
                f"数值: %{{y:.1f}}<br>"
                "<extra></extra>"
            ),
        )
    )

    # Reference range band
    if show_reference_range:
        ref_range = METRIC_REFERENCE_RANGES.get(metric)
        if ref_range:
            low, high = ref_range
            fig.add_hrect(
                y0=low,
                y1=high,
                fillcolor=COLORS["normal_range"],
                line_width=0,
                name=f"正常范围 ({low}-{high})",
            )

    # Layout
    fig.update_layout(
        title={
            "text": title or config["title"],
            "font": {"size": 16, "color": COLORS["text"]},
        },
        xaxis_title="日期",
        yaxis_title=config["y_label"],
        height=height,
        hovermode="x unified",
        template="plotly_white",
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        xaxis={
            "gridcolor": COLORS["grid"],
            "showgrid": True,
        },
        yaxis={
            "gridcolor": COLORS["grid"],
            "showgrid": True,
        },
    )

    # Add range slider for zooming
    fig.update_xaxes(rangeslider_visible=False)

    return fig


def create_multi_metric_chart(
    metric_points_map: Dict[HealthMetricType, List[HealthDataPoint]],
    title: str = "多指标对比",
    height: int = 450,
) -> Any:
    """Create a chart overlaying multiple health metrics for comparison.

    Args:
        metric_points_map: Dict mapping metric types to their data points.
        title: Chart title.
        height: Chart height in pixels.

    Returns:
        plotly.graph_objects.Figure or None.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None

    fig = go.Figure()

    for metric, points in metric_points_map.items():
        if not points:
            continue
        timestamps = [p.timestamp for p in points]
        values = [p.value for p in points]

        fig.add_trace(
            go.Scatter(
                x=timestamps,
                y=values,
                mode="lines+markers",
                name=METRIC_LABELS.get(metric, metric.value),
                line={"width": 2},
                marker={"size": 3},
                hovertemplate=(
                    f"<b>{METRIC_LABELS.get(metric, metric.value)}</b><br>"
                    f"日期: %{{x|%Y-%m-%d}}<br>"
                    f"数值: %{{y:.1f}}<br>"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title={"text": title, "font": {"size": 16}},
        xaxis_title="日期",
        yaxis_title="数值",
        height=height,
        hovermode="x unified",
        template="plotly_white",
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )

    return fig


def create_summary_card_data(
    summary: HealthSummary,
) -> Dict[str, Any]:
    """Generate Streamlit st.metric compatible data from a HealthSummary.

    Returns a dict with keys: label, value, delta, delta_color, help_text.
    """
    if summary.latest_value is None:
        return {}

    trend_label = {"rising": "↑ 上升", "falling": "↓ 下降", "stable": "→ 平稳"}
    delta_label = trend_label.get(summary.trend, "")

    # Determine delta color: rising heart rate is bad, rising steps is good
    positive_rising = {
        HealthMetricType.STEPS,
        HealthMetricType.SLEEP_DURATION,
        HealthMetricType.SLEEP_QUALITY,
        HealthMetricType.HRV,
        HealthMetricType.ACTIVITY,
        HealthMetricType.CALORIES,
        HealthMetricType.DISTANCE,
    }
    if summary.trend == "rising":
        delta_color = "normal" if summary.metric in positive_rising else "inverse"
    elif summary.trend == "falling":
        delta_color = "inverse" if summary.metric in positive_rising else "normal"
    else:
        delta_color = "off"

    help_parts = [
        f"数据点数: {summary.data_point_count}",
        f"范围: {summary.min_value:.1f} - {summary.max_value:.1f}",
        f"平均值: {summary.avg_value:.1f}",
        f"中位数: {summary.median_value:.1f}",
    ]
    if summary.reference_range:
        low, high = summary.reference_range
        help_parts.append(f"正常范围: {low} - {high}")
    if summary.is_in_normal_range is not None:
        status = "✅ 在正常范围内" if summary.is_in_normal_range else "⚠️ 超出正常范围"
        help_parts.append(status)

    return {
        "label": summary.label,
        "value": f"{summary.latest_value:.1f} {summary.unit}",
        "delta": delta_label,
        "delta_color": delta_color,
        "help": "  |  ".join(help_parts),
    }


def generate_trend_analysis(
    summaries: List[HealthSummary],
    llm_client: Optional[TongyiLLMClient] = None,
) -> str:
    """Generate a plain-language trend analysis using LLM.

    Args:
        summaries: List of HealthSummary objects for all available metrics.
        llm_client: Optional LLM client for generating narrative analysis.

    Returns:
        A human-readable trend analysis string in Chinese.
    """
    if not summaries:
        return "暂无足够数据生成趋势分析。"

    # Build a statistical summary for each metric
    stat_lines: List[str] = []
    for s in summaries:
        line = (
            f"{s.label}: 平均值 {s.avg_value:.1f} {s.unit}, "
            f"范围 {s.min_value:.1f}-{s.max_value:.1f}, "
            f"趋势 {s.trend}"
        )
        if s.is_in_normal_range is not None:
            line += f", {'正常' if s.is_in_normal_range else '异常'}"
        stat_lines.append(line)

    stats_text = "\n".join(stat_lines)

    if llm_client and llm_client.enabled:
        analysis = llm_client.chat(
            system_prompt=(
                "你是健康数据分析助手。请根据用户提供的健康指标统计数据，"
                "用 2-4 句中文总结健康趋势，指出值得关注的指标，并给出简要建议。"
                "语气温和、专业，末尾附加'以上分析仅供参考，不构成医疗建议。'"
                "不要编造不存在的数据。"
            ),
            user_prompt=(
                f"以下是从可穿戴设备导入的健康数据统计摘要：\n{stats_text}\n\n"
                "请基于以上数据，给出简洁的趋势分析和健康提示。"
            ),
            temperature=0.4,
            max_tokens=300,
        )
        if analysis:
            return analysis

    # Local fallback analysis
    parts: List[str] = ["## 📊 健康数据趋势概览\n"]
    abnormal_metrics: List[str] = []
    for s in summaries:
        if s.is_in_normal_range is False:
            abnormal_metrics.append(f"- **{s.label}** 超出正常范围（当前 {s.latest_value:.1f} {s.unit}）")
        elif s.trend in ("rising", "falling") and s.metric in {
        HealthMetricType.HEART_RATE,
        HealthMetricType.STRESS,
        HealthMetricType.BLOOD_PRESSURE_SYSTOLIC,
            HealthMetricType.BLOOD_PRESSURE_DIASTOLIC,
            HealthMetricType.BODY_TEMPERATURE,
        }:
            abnormal_metrics.append(
                f"- **{s.label}** 呈{'上升' if s.trend == 'rising' else '下降'}趋势"
            )

    if abnormal_metrics:
        parts.append("### ⚠️ 需关注的指标")
        parts.extend(abnormal_metrics)
        parts.append("")
    else:
        parts.append("各健康指标均在正常范围内，趋势平稳。✅")
        parts.append("")

    parts.append(f"_基于 {len(summaries)} 项指标的分析，仅供参考。_")
    return "\n".join(parts)


def get_sample_health_data() -> Tuple[List[HealthDataPoint], HealthMetricType]:
    """Generate synthetic sample health data for demo/testing.

    Returns:
        Tuple of (points list, primary metric type).
    """
    import random

    random.seed(42)
    metric = HealthMetricType.HEART_RATE
    base_time = datetime.utcnow().replace(minute=0, second=0, microsecond=0)

    points: List[HealthDataPoint] = []
    base_hr = 72
    for i in range(168):  # 7 days of hourly data
        ts = base_time - timedelta(hours=168 - i)
        # Add daily circadian rhythm + noise
        hour_of_day = ts.hour
        circadian_offset = -5 * abs(hour_of_day - 12) / 12  # lower at night
        noise = random.gauss(0, 3)
        hr = base_hr + circadian_offset + noise
        points.append(
            HealthDataPoint(
                metric=metric,
                value=round(hr, 1),
                timestamp=ts,
                source="Demo Data",
                unit="bpm",
            )
        )

    return points, metric
