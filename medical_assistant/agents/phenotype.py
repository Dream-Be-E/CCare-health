import json
import logging
import math
import re
import socket
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextvars import copy_context
from typing import Any, Dict, List, Optional

from ..config import PHENOTYPE_TIMEOUT_SECONDS
from ..llm_client import TongyiLLMClient
from ..models import PhenotypeProfile
from ..prompts import PHENOTYPE_SYSTEM_PROMPT
from ..safety import is_symptom_negated
from ..symptom_evidence import (
    SYMPTOM_ALIASES, current_clauses, negative_clauses, original_symptoms, supports_symptom, symptom_topics,
)
from ..text_utils import deduplicate, translate_medical_terms


logger = logging.getLogger(__name__)
# A socket timeout alone cannot bound DNS resolution or a slowly trickling body.
# Share a bounded pool and never wait for a late reply when leaving extract().
_EXTRACTIONS = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ccare-phenotype")


class PhenotypeExtractionAgent:
    """Validate AI extraction against the original input, without promoting dictionary hits."""

    SYMPTOM_PATTERNS = SYMPTOM_ALIASES
    SYSTEM_PROMPT = PHENOTYPE_SYSTEM_PROMPT
    TIMELINE_PATTERN = re.compile(
        r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{4}年\d{1,2}月\d{1,2}日|\d{1,2}月\d{1,2}日|"
        r"(?:近|最近)?[零一二两三四五六七八九十百半\d]+\s*(?:分钟|小时|天|周|个月|月|年)|"
        r"昨晚|昨天|今天|今晨|今早|近期|突然|反复|间断|夜间加重|夜间明显"
    )
    TEMPERATURE_PATTERN = re.compile(
        r"(?:(?:最高体温|体温|发热|发烧|高热|低热)\s*(?:为|是|[:：])?\s*(\d{2}(?:\.\d+)?)\s*(?:°c|℃|度)?|"
        r"(\d{2}(?:\.\d+)?)\s*(?:°c|℃|度))", re.IGNORECASE,
    )

    def __init__(
        self, llm_client: Optional[TongyiLLMClient] = None, *,
        timeout_seconds: float = PHENOTYPE_TIMEOUT_SECONDS,
    ):
        self.llm_client = llm_client
        self.timeout_seconds = timeout_seconds if math.isfinite(timeout_seconds) and timeout_seconds > 0 else 8.0

    @classmethod
    def _measurements(cls, clauses: List[str]) -> List[str]:
        temperatures = []
        for clause in clauses:
            for match in cls.TEMPERATURE_PATTERN.finditer(clause):
                value = match.group(1) or match.group(2)
                if not is_symptom_negated(clause, match.start()) and 34 <= float(value) <= 43:
                    temperatures.append(f"体温 {value}℃")
        return deduplicate(temperatures)

    @staticmethod
    def _age_term(age: object) -> str:
        try:
            age_number = int(age)
        except (TypeError, ValueError):
            return ""
        if age_number <= 17:
            return "adolescent"
        if age_number >= 65:
            return "older adult"
        return "adult"

    @classmethod
    def _timeline_terms(cls, timeline: List[str]) -> List[str]:
        joined = " ".join(timeline)
        terms: List[str] = []
        if re.search(r"(\d+)\s*(小时|天|周)", joined):
            terms.append("acute")
        if any(token in joined for token in ("反复", "间断")):
            terms.append("recurrent")
        if any(token in joined for token in ("数月", "数年", "长期", "持续")):
            terms.append("persistent")
        return deduplicate(terms)

    @classmethod
    def _information_gaps(cls, profile: PhenotypeProfile) -> List[str]:
        gaps: List[str] = []
        primary = set(profile.primary_symptoms)
        negative_text = " ".join(profile.negative_findings)

        if not profile.timeline:
            gaps.append("未说明主要症状持续时间或起病时间。")
        if not profile.severity and "发热" not in primary:
            gaps.append("未说明症状严重程度或对日常活动的影响。")
        if "发热" in primary and not any(cls.TEMPERATURE_PATTERN.search(item) for item in profile.severity + profile.timeline):
            gaps.append("发热已提及，但未提供体温范围或最高体温。")
        if "咳嗽" in primary and not any(token in negative_text for token in ("咽痛", "鼻塞", "气促", "呼吸困难")):
            gaps.append("是否伴有咽痛、鼻塞、气促等其他症状？")
        if {"咳嗽", "发热"} & primary and not profile.exposure_context:
            gaps.append("是否接触过感染者或近期参加过聚集活动？")
        if "食欲下降" in primary and not any(token in " ".join(profile.associated_symptoms) for token in ("体重下降", "口渴", "多饮", "多尿")):
            gaps.append("食欲下降已提及，但未补充体重变化、饮水量或尿量变化。")
        return deduplicate(gaps)

    @classmethod
    def _structured_summary(cls, profile: PhenotypeProfile) -> str:
        parts: List[str] = []
        if profile.primary_symptoms:
            parts.append(f"主要表现为{('、'.join(profile.primary_symptoms))}")
        if profile.associated_symptoms:
            parts.append(f"伴随线索包括{('、'.join(profile.associated_symptoms[:4]))}")
        # 去重：如果 timeline/severity 片段和 primary_symptoms 中的文本高度重叠，跳过
        primary_text = " ".join(profile.primary_symptoms + profile.associated_symptoms)
        if profile.timeline:
            deduped_timeline = [
                t for t in profile.timeline[:3]
                if t not in primary_text
            ]
            if deduped_timeline:
                parts.append(f"病程线索：{('；'.join(deduped_timeline))}")
        if profile.severity:
            deduped_severity = [
                s for s in profile.severity[:3]
                if s not in primary_text
            ]
            if deduped_severity:
                parts.append(f"严重程度：{('；'.join(deduped_severity))}")
        if profile.negative_findings:
            parts.append(f"阴性线索：{('；'.join(profile.negative_findings[:3]))}")
        if profile.exposure_context:
            parts.append(f"暴露或诱因：{('；'.join(profile.exposure_context[:2]))}")
        return "；".join(parts) if parts else "当前仅获得有限症状表型线索。"

    @staticmethod
    def _extract_json(text: str) -> Optional[Dict[str, Any]]:
        compact = str(text or "").strip()
        if not compact:
            return None
        try:
            parsed = json.loads(compact)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]*\}", compact)
            if not match:
                return None
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None

    def _llm_extract(
        self, patient_state: Dict[str, object], checkup_images: Optional[List[bytes]] = None,
    ) -> Optional[PhenotypeProfile]:
        raw_history = patient_state.get("raw_medical_history") or patient_state.get("medical_history") or []
        user_prompt = (
            f"患者年龄：{patient_state.get('age')}，性别：{patient_state.get('gender_label', patient_state.get('gender'))}。\n"
            f"本次症状描述原文：{original_symptoms(patient_state)}\n"
            f"既往病史（仅供区分背景）：{raw_history}\n"
        )
        options = dict(
            system_prompt=self.SYSTEM_PROMPT, temperature=0.1, max_tokens=520,
            single_attempt_timeout=self.timeout_seconds,
        )
        if checkup_images and hasattr(self.llm_client, "chat_multimodal"):
            text = self.llm_client.chat_multimodal(user_text=user_prompt, images=checkup_images, **options)
        else:
            text = self.llm_client.chat(user_prompt=user_prompt, reasoning_effort="low", **options)
        payload = self._extract_json(text or "")
        if not payload:
            return None
        # Ignore model-provided summaries, status, questions and search queries.
        fields = ("primary_symptoms", "associated_symptoms", "timeline", "severity", "body_regions",
                  "aggravating_factors", "relieving_factors", "exposure_context")
        return PhenotypeProfile(**{key: payload[key] for key in fields if key in payload})

    def _request_profile(
        self, patient_state: Dict[str, object], checkup_images: Optional[List[bytes]],
    ) -> tuple[Optional[PhenotypeProfile], str]:
        if not self.llm_client or not self.llm_client.enabled:
            return None, "unavailable"
        future = _EXTRACTIONS.submit(
            copy_context().run, self._llm_extract, dict(patient_state), checkup_images,
        )
        try:
            profile = future.result(timeout=self.timeout_seconds)
            return (profile, "") if profile else (None, "invalid_response")
        except (FutureTimeout, TimeoutError, socket.timeout):
            future.cancel()
            return None, "timeout"
        except ValueError:
            return None, "invalid_response"
        except Exception as exc:
            if isinstance(getattr(exc, "reason", None), (TimeoutError, socket.timeout)):
                return None, "timeout"
            logger.warning("Symptom extraction unavailable (%s)", type(exc).__name__)
            return None, "unavailable"

    def extract(self, patient_state: Dict[str, object], checkup_images: Optional[List[bytes]] = None) -> PhenotypeProfile:
        clauses = current_clauses(original_symptoms(patient_state))
        draft, reason = self._request_profile(patient_state, checkup_images)
        # Only literal dates, durations, readings and denials survive an outage.
        profile = PhenotypeProfile(
            timeline=deduplicate([m.group() for text in clauses for m in self.TIMELINE_PATTERN.finditer(text)]),
            severity=self._measurements(clauses),
            negative_findings=negative_clauses(clauses),
        )
        if draft:
            profile.primary_symptoms = deduplicate([
                value for value in draft.primary_symptoms if supports_symptom(clauses, value)
            ])
            profile.associated_symptoms = deduplicate([
                value for value in draft.associated_symptoms
                if value not in profile.primary_symptoms and supports_symptom(clauses, value)
            ])

        if draft is None or not (profile.primary_symptoms or profile.associated_symptoms):
            profile.extraction_status = "raw_only"
            profile.extraction_reason = reason or "no_supported_symptoms"
            profile.structured_summary = "症状结构化未完成，请直接依据本次描述原文分析。"
            profile.information_gaps = ["请核对本次症状、发生时间及伴随表现。"]
            logger.info("Symptom extraction using original text reason=%s", profile.extraction_reason)
        else:
            profile.extraction_status = "validated"
            for field in ("timeline", "severity", "body_regions", "aggravating_factors",
                          "relieving_factors", "exposure_context"):
                # Auxiliary fields must be verbatim, never invented observations.
                spans = [value for value in getattr(draft, field) if value and any(
                    not is_symptom_negated(clause, match.start())
                    for clause in clauses for match in re.finditer(re.escape(value), clause)
                )]
                setattr(profile, field, deduplicate([*getattr(profile, field), *spans]))
            topics = symptom_topics(profile.primary_symptoms + profile.associated_symptoms[:3])
            terms = translate_medical_terms(topics)
            profile.trial_query_terms = deduplicate(terms + self._timeline_terms(profile.timeline))
            age_term = self._age_term(patient_state.get("age"))
            profile.literature_query_terms = profile.trial_query_terms + ([age_term] if age_term else [])
            profile.structured_summary = self._structured_summary(profile)
            profile.information_gaps = self._information_gaps(profile)
        if checkup_images:
            profile.information_gaps.append("检查图片中的发现尚未确认，请核对并补充文字检查结果。")
        return profile
