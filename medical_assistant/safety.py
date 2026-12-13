"""Deterministic safety and data-quality gates for the health assistant.

The language model may help explain evidence, but it must not decide whether a
potential emergency is safe to wait.  This module therefore contains the
small, auditable rules that run before the diagnostic workflow and the input
sanitisation used for wearable data.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from .text_utils import normalize_text


TRIAGE_EMERGENCY = "emergency"
TRIAGE_URGENT = "urgent"
TRIAGE_ROUTINE = "routine"
TRIAGE_INSUFFICIENT = "insufficient"
SAFETY_VERSION = "deterministic-triage-v2-output-gate-v1"


@dataclass(frozen=True)
class TriageAssessment:
    """The deterministic result of the pre-flight safety screen."""

    level: str
    matched_flags: Tuple[str, ...] = ()
    action: str = ""
    explanation: str = ""

    @property
    def is_emergency(self) -> bool:
        return self.level == TRIAGE_EMERGENCY


# Keep phrases specific enough to avoid turning ordinary descriptions into an
# emergency.  Longer phrases are evaluated first by ``assess_text``.
RED_FLAG_PHRASES: Tuple[str, ...] = (
    "呼吸停止", "无法呼吸", "呼吸困难", "喘不上气", "喘不过气", "气不够用", "口唇发紫", "紫绀",
    "胸痛", "胸口压榨", "胸口像被石头压住", "胸口像压着石头", "濒死感", "意识丧失", "失去意识", "昏迷", "抽搐",
    "单侧肢体无力", "一侧肢体无力", "肢体瘫痪", "偏瘫", "言语不清", "失语",
    "面口歪斜", "突发失明", "视物成双", "雷击样头痛", "突发最严重头痛",
    "呕血", "咳血", "黑便", "便血", "大出血", "止不住的血",
    "严重外伤", "颈部僵硬伴高热", "高热不退伴意识", "持续高热伴意识",
    "过敏休克", "喉头水肿", "严重过敏伴呼吸", "中毒", "疑似中毒",
    "自杀", "自残", "不想活了", "伤害自己",
)

_NEGATION_WORDS: Tuple[str, ...] = (
    "没有", "无", "否认", "未见", "未出现", "不伴", "并无", "没发现", "未有", "不是", "不像", "并未",
)
_PUNCTUATION = "，。；、,.!?！？:：\n"
_CLAUSE_BOUNDARY = rf"[{re.escape(_PUNCTUATION)}]|但是|不过|然而|可是|而且|并且|但|却"
_VAGUE_INPUT = re.compile(
    r"^(?:我|本人|最近|今天|现在|这几天|感觉|觉得|有点|有些|很|一直|身体|身上|全身|就是|还是|都|特别|非常|太|不太|不舒服|舒服|不适|难受|不对劲|不正常|不好|帮我看看|怎么办|请问|啊|呀|了|的|\s|[，。！？!?])+$"
)


def _is_negated(text: str, start: int) -> bool:
    """Return whether a phrase is negated in the short preceding Chinese span."""

    prefix = text[max(0, start - 10):start]
    # A negation must be in the same short clause.  This prevents a preceding
    # sentence such as “没有胸痛。现在呼吸困难” from suppressing the latter.
    prefix = re.split(_CLAUSE_BOUNDARY, prefix)[-1]
    return any(re.search(rf"{re.escape(word)}[^，。；、,.!?！？:：]{{0,5}}$", prefix) for word in _NEGATION_WORDS)


def is_symptom_negated(text: str, start: int) -> bool:
    # Keep single-character negation local to symptom extraction and matching.
    # Emergency screening uses its own rules for phrases such as “喘不上气”.
    return text[:start].rstrip().endswith(("不", "没", "未")) or _is_negated(text, start)


def symptom_is_present(text: str, symptom: str) -> bool:
    text = normalize_text(text)
    symptom = normalize_text(symptom)
    return bool(symptom) and any(
        not is_symptom_negated(text, match.start())
        for match in re.finditer(re.escape(symptom), text)
    )


def find_red_flags(values: Iterable[object]) -> List[str]:
    """Extract non-negated emergency phrases from symptom/history text."""

    text = "；".join(str(value or "").strip() for value in values if str(value or "").strip())
    if not text:
        return []
    found: List[str] = []
    for phrase in sorted(RED_FLAG_PHRASES, key=len, reverse=True):
        for match in re.finditer(re.escape(phrase), text):
            if not _is_negated(text, match.start()):
                found.append(phrase)
                break
    return list(dict.fromkeys(found))


def assess_text(values: Iterable[object], *, age: int | None = None, gender: str = "") -> TriageAssessment:
    """Run the emergency gate before any LLM, web search or disease ranking."""

    cleaned = [str(value or "").strip() for value in values if str(value or "").strip()]
    flags = find_red_flags(cleaned)
    if flags:
        return TriageAssessment(
            level=TRIAGE_EMERGENCY,
            matched_flags=tuple(flags),
            action="检测到需要立即线下评估的危险信号。请立即拨打 120 或前往最近的急诊，不要等待 AI 继续分析，也不要自行开药或驾车前往。",
            explanation="安全规则命中了急症关键词；系统已停止疾病推断和普通生活建议。",
        )
    text = " ".join(cleaned)
    if not text or len(text) < 4 or _VAGUE_INPUT.fullmatch(text):
        return TriageAssessment(
            level=TRIAGE_INSUFFICIENT,
            action="当前症状信息不足，先补充部位、起病时间、持续时间、严重程度和伴随症状。",
            explanation="信息不足时不生成疾病方向，避免把缺失信息误当作正常。",
        )
    return TriageAssessment(
        level=TRIAGE_ROUTINE,
        action="当前未命中规则化急症信号；仍需结合查体、检查和医生判断。",
        explanation="这是风险分层，不是排除急症或疾病的证明。",
    )


EXERCISE_METRIC_LIMITS: Dict[str, Tuple[float, float]] = {
    "steps": (0.0, 200_000.0),
    "distanceMeters": (0.0, 500_000.0),
    "climbedMeters": (0.0, 100_000.0),
    "altitudeMeters": (-500.0, 10_000.0),
    "calories": (0.0, 20_000.0),
    "moderateHighIntensityMinutes": (0.0, 1_440.0),
    "activeHours": (0.0, 24.0),
    "dailyActivityMinutes": (0.0, 1_440.0),
    "workoutRecords": (0.0, 100.0),
}


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def sanitize_health_context(raw: Mapping[str, Any] | None) -> Dict[str, Any]:
    """Normalize a wearable snapshot without inventing missing measurements.

    Only explicitly received, allow-listed metrics are returned.  The result
    carries freshness and limitation metadata so downstream prompts can state
    exactly what was and was not observed.
    """

    source = str((raw or {}).get("source") or "").strip()[:120]
    updated_raw = (raw or {}).get("updatedAt", (raw or {}).get("updated_at"))
    updated_ms = _finite_number(updated_raw)
    if updated_ms is None and isinstance(updated_raw, str) and updated_raw.strip():
        # Accept ISO-8601 timestamps at API boundaries, but keep the internal
        # representation in epoch milliseconds so freshness checks are uniform.
        try:
            parsed = datetime.fromisoformat(updated_raw.strip().replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            updated_ms = parsed.timestamp() * 1000
        except (TypeError, ValueError, OverflowError, OSError):
            updated_ms = None
    issues: List[str] = []
    metrics: Dict[str, float] = {}
    raw_metrics = (raw or {}).get("metrics", {})
    if not isinstance(raw_metrics, Mapping):
        raw_metrics = {}
        issues.append("metrics 不是对象，已忽略")
    for key in raw_metrics:
        if key not in EXERCISE_METRIC_LIMITS:
            issues.append(f"{key} 不是当前允许的运动指标，已忽略")
    for key, (low, high) in EXERCISE_METRIC_LIMITS.items():
        if key not in raw_metrics:
            continue
        value = _finite_number(raw_metrics.get(key))
        if value is None:
            issues.append(f"{key} 不是有限数字，已忽略")
            continue
        if not low <= value <= high:
            issues.append(f"{key} 超出允许范围，已忽略")
            continue
        metrics[key] = round(value, 2)

    synced_at = ""
    freshness_hours: float | None = None
    future_timestamp = False
    if updated_ms is not None and updated_ms > 0:
        try:
            updated_dt = datetime.fromtimestamp(updated_ms / 1000, tz=timezone.utc)
            synced_at = updated_dt.isoformat()
            freshness_hours = (datetime.now(timezone.utc) - updated_dt).total_seconds() / 3600
            if freshness_hours > 48:
                issues.append("运动数据超过 48 小时未同步，仅作为历史背景")
            if freshness_hours < 0:
                issues.append("同步时间晚于当前时间，已标记为异常")
                future_timestamp = True
        except (OverflowError, OSError, ValueError):
            issues.append("updatedAt 无法解析")
    elif raw:
        issues.append("缺少有效同步时间")

    history: List[Dict[str, Any]] = []
    raw_history = (raw or {}).get("history", [])
    if isinstance(raw_history, Sequence) and not isinstance(raw_history, (str, bytes, bytearray)):
        for item in list(raw_history)[-30:]:
            if not isinstance(item, Mapping):
                continue
            clean: Dict[str, Any] = {"date": str(item.get("date") or "")[:20]}
            item_metrics = item.get("metrics") if isinstance(item.get("metrics"), Mapping) else item
            for key, limits in EXERCISE_METRIC_LIMITS.items():
                value = _finite_number(item_metrics.get(key))
                if value is not None and limits[0] <= value <= limits[1]:
                    clean[key] = round(value, 2)
            if len(clean) > 1:
                history.append(clean)

    limitations = [
        "当前仅使用经过授权的运动指标汇总，不包含心率、血压、血氧、睡眠、心电图或实验室检查。",
        "运动数据只能作为背景趋势，不能用于确诊、排除急症或替代查体。",
    ]
    if not metrics:
        status = "missing"
        issues.append("没有可用的运动指标")
    elif any("超出" in item or "不是有限" in item for item in issues):
        status = "partial"
    elif freshness_hours is not None and freshness_hours > 48:
        status = "stale"
    elif future_timestamp:
        status = "partial"
    else:
        status = "ok"
    return {
        "source": source or "未标注设备",
        "updated_at": synced_at,
        "updatedAt": int(updated_ms) if updated_ms is not None and updated_ms > 0 else 0,
        "metrics": metrics,
        "history": history,
        "workouts": list((raw or {}).get("workouts", []))[:30] if isinstance((raw or {}).get("workouts", []), list) else [],
        "quality": {
            "status": status,
            "issues": list(dict.fromkeys(issues)),
            "freshness_hours": round(freshness_hours, 1) if freshness_hours is not None else None,
            "history_days": len(history),
            "covered_metrics": sorted(metrics),
        },
        "limitations": limitations,
    }


def health_context_summary(context: Mapping[str, Any] | None) -> str:
    """Create a conservative prompt fragment from an already sanitised context."""

    data = context if isinstance(context, Mapping) else {}
    metrics = data.get("metrics", {})
    quality = data.get("quality", {})
    if not isinstance(metrics, Mapping) or not metrics:
        return ""
    labels = {
        "steps": "步数",
        "distanceMeters": "距离(米)",
        "calories": "活动热量(kcal)",
        "moderateHighIntensityMinutes": "中高强度分钟",
        "activeHours": "活动小时",
        "dailyActivityMinutes": "日常活动分钟",
        "workoutRecords": "锻炼记录数",
    }
    values = "；".join(f"{labels.get(key, key)}={value}" for key, value in metrics.items())
    status = str(quality.get("status") or "unknown")
    days = int(quality.get("history_days") or 0)
    return (
        f"已授权运动背景（来源：{data.get('source') or '未标注设备'}；质量状态：{status}；历史同步日：{days}）：{values}。"
        "该背景只能用于讨论活动趋势，不能作为诊断证据，不能用于确诊或据此排除急症。"
    )
