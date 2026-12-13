"""Relate authorized watch activity summaries to a patient's symptom report.

The agent reports observations and questions for follow-up. Activity changes
cannot establish when symptoms began or support a disease diagnosis.
"""

from __future__ import annotations

from statistics import median
from typing import Any, Dict, Mapping

from ..safety import sanitize_health_context


METRIC_LABELS = {
    "steps": ("步数", "步"),
    "distanceMeters": ("距离", "米"),
    "calories": ("活动热量", "千卡"),
    "climbedMeters": ("爬高", "米"),
    "altitudeMeters": ("海拔", "米"),
    "moderateHighIntensityMinutes": ("中高强度活动", "分钟"),
    "dailyActivityMinutes": ("日常活动", "分钟"),
    "activeHours": ("活动小时", "小时"),
    "workoutRecords": ("锻炼记录", "次"),
}


class WatchSymptomCorrelationAgent:
    """Produce a bounded, evidence-linked activity and symptom assessment."""

    def analyze(
        self,
        symptoms: str,
        health_context: Mapping[str, Any] | None,
        diagnosis_result: Mapping[str, Any] | None = None,
    ) -> Dict[str, Any]:
        context = sanitize_health_context(health_context)
        metrics = context["metrics"]
        quality = context["quality"]
        result: Dict[str, Any] = {
            "agent": "手表数据与症状关联 Agent",
            "symptoms": str(symptoms or "").strip()[:240],
            "synced_at": context["updated_at"],
            "observations": [],
            "interpretation": "",
            "follow_up": "",
            "limitations": [
                "运动汇总无法确定症状发生时间、原因或疾病诊断，也不能排除急症。",
                "当前未接入心率、血压、血氧、睡眠、心电图或实验室检查。",
            ],
        }
        if not metrics:
            result["interpretation"] = "尚无可用的手表运动数据，无法与本次症状作关联分析。"
            result["follow_up"] = "如需补充活动背景，请先在手表 App 完成授权和同步。"
            return result

        observations = result["observations"]
        for key, (label, unit) in METRIC_LABELS.items():
            if key in metrics:
                observations.append(f"最近同步：{label} {metrics[key]:g} {unit}")
            if len(observations) >= 4:
                break

        history = context["history"]
        step_history = [
            (str(day.get("date") or ""), float(day["steps"]))
            for day in history
            if "steps" in day
        ]
        if len(step_history) >= 4:
            latest_date, latest_steps = step_history[-1]
            baseline_days = step_history[-8:-1]
            baseline = median(value for _, value in baseline_days)
            if baseline > 0:
                change = (latest_steps - baseline) / baseline * 100
                direction = "低" if change < 0 else "高"
                observations.append(
                    f"{latest_date or '最近同步日'}步数 {latest_steps:g} 步，"
                    f"比此前 {len(baseline_days)} 个同步日的中位数 {baseline:g} 步"
                    f"{direction}约 {abs(change):.0f}%"
                )
                result["interpretation"] = (
                    "近期活动量出现变化。只有在确认症状起始时间与活动变化的先后关系后，"
                    "才能把它作为就诊时的背景线索；目前无法判断两者是否相关。"
                    if abs(change) >= 30 else
                    "最近同步日的步数与此前记录可作活动背景对照；"
                    "目前缺少症状发生时间，无法判断两者是否相关。"
                )

        if not result["interpretation"]:
            result["interpretation"] = (
                "已取得运动汇总，但可比较的历史步数不足；"
                "目前无法判断活动变化与症状是否同时发生。"
            )

        candidates = []
        if isinstance(diagnosis_result, Mapping):
            raw_candidates = diagnosis_result.get("potential_diagnoses")
            for item in (raw_candidates if isinstance(raw_candidates, list) else [])[:3]:
                if isinstance(item, Mapping) and item.get("name"):
                    candidates.append(str(item["name"]).strip()[:80])
        if candidates:
            result["limitations"].append(
                "主报告中的症状相关方向（" + "、".join(candidates) + "）"
                "来自问诊分析；上述运动数据不能验证这些方向。"
            )

        activity_trigger = any(word in str(symptoms or "") for word in ("运动", "活动", "走路", "步行", "爬楼", "锻炼"))
        result["follow_up"] = (
            "向医生说明症状开始或加重的日期，以及活动量变化发生在症状之前还是之后；"
            "同时说明是否因不适主动减少了运动。"
            + ("你提到了活动场景，可记录不适是在活动中出现、活动后出现，还是休息时也存在。" if activity_trigger else "")
        )
        if quality["status"] == "stale":
            result["limitations"].append("运动数据超过 48 小时未同步，仅反映较早的活动情况。")
        elif quality["status"] == "partial":
            result["limitations"].append("部分运动数据异常或不完整，请核对同步记录。")
        return result
