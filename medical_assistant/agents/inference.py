import logging
from typing import Callable, Dict, List, Optional, Tuple

from ..text_utils import deduplicate, normalize_text
from ..tools import BaiduWebSearchTool, SymptomCauseLookupTool
from ..tools.symptom_cause import CandidateStatus, SymptomCauseCandidate
from ..safety import symptom_is_present
from ..symptom_evidence import current_clauses, original_symptoms, supports_symptom


logger = logging.getLogger(__name__)


def probability_to_confidence(probability: float) -> str:
    if probability >= 0.7:
        return "高"
    if probability >= 0.45:
        return "中"
    return "低"


class DiseaseInferenceAgent:
    def __init__(
        self,
        disease_kb: Dict[str, Dict[str, object]],
        symptom_cause_tool: Optional[SymptomCauseLookupTool] = None,
        web_search_tool: Optional[BaiduWebSearchTool] = None,
    ):
        self.disease_kb = disease_kb
        self.symptom_cause_tool = symptom_cause_tool
        self.web_search_tool = web_search_tool

    @staticmethod
    def _age_bonus(age: int, age_range: Tuple[int, int]) -> float:
        min_age, max_age = age_range
        if min_age <= age <= max_age:
            return 0.06
        if abs(age - min_age) <= 8 or abs(age - max_age) <= 8:
            return 0.02
        return 0.0

    @staticmethod
    def _compact_terms(terms: List[str]) -> List[str]:
        unique_terms = deduplicate([str(term) for term in terms if str(term).strip()])
        return [
            term
            for term in unique_terms
            if not any(
                term != other and symptom_is_present(other, term)
                for other in unique_terms
            )
        ]

    @staticmethod
    def _match_symptoms(input_terms: List[str], profile_terms: List[str]) -> List[str]:
        matched = [term for term in profile_terms if supports_symptom(input_terms, term)]
        return DiseaseInferenceAgent._compact_terms(matched)

    @staticmethod
    def _has_any_token(symptom_terms: List[str], tokens: Tuple[str, ...]) -> bool:
        return any(supports_symptom(symptom_terms, token) for token in tokens)

    @staticmethod
    def _has_asthma_support(symptom_terms: List[str], matched_symptoms: Optional[List[str]] = None) -> bool:
        combined_terms = list(symptom_terms) + list(matched_symptoms or [])
        asthma_tokens = (
            "喘息",
            "气短",
            "胸闷",
            "呼吸困难",
            "夜间咳嗽",
            "夜间加重",
            "反复发作",
        )
        return DiseaseInferenceAgent._has_any_token(combined_terms, asthma_tokens)

    @staticmethod
    def _is_candidate_plausible(candidate: Dict[str, object], symptom_terms: List[str]) -> bool:
        disease_name = str(candidate.get("disease_name", ""))
        source = str(candidate.get("source", ""))
        matched_symptoms = [str(item) for item in candidate.get("matched_symptoms", []) if str(item).strip()]
        matched_history = [str(item) for item in candidate.get("matched_history", []) if str(item).strip()]

        if "knowledge_base" not in source and not matched_symptoms and not matched_history:
            return False

        disease_name_lower = disease_name.lower()
        if "哮喘" in disease_name or "asthma" in disease_name_lower:
            if not DiseaseInferenceAgent._has_asthma_support(symptom_terms, matched_symptoms):
                return False
            if DiseaseInferenceAgent._has_any_token(symptom_terms, ("发热", "发烧", "高热", "fever")) and len(matched_symptoms) < 2:
                return False

        return True

    def _canonical_disease_name(self, candidate_name: str) -> str:
        candidate_token = normalize_text(candidate_name)
        if not candidate_token:
            return candidate_name

        for disease_name in self.disease_kb:
            disease_token = normalize_text(disease_name)
            if disease_token == candidate_token or disease_token in candidate_token or candidate_token in disease_token:
                return disease_name

        return candidate_name

    def _select_fallback(self, symptoms: List[str]) -> str:
        """当所有推理路径均未产生候选时返回一个安全的兜底疾病名。
        知识库缺失或没有匹配时也不猜测具体疾病。"""
        if "症状待进一步评估" in self.disease_kb:
            return "症状待进一步评估"

        return "症状待进一步评估"

    @staticmethod
    def _is_injury_context(symptoms: List[str]) -> bool:
        symptom_text = " ".join(normalize_text(item) for item in symptoms)
        injury_tokens = (
            "拉伤",
            "扭伤",
            "运动",
            "健身",
            "手臂",
            "腕部",
            "关节",
            "不能提重物",
            "负重",
            "旋转",
            "小角度",
            "摆动障碍",
            "活动受限",
            "筋痛",
            "握力",
            "握拳",
            "麻木",
        )
        return any(token in symptom_text for token in injury_tokens)

    @staticmethod
    def _filter_implausible_candidates(
        candidates: List[Dict[str, object]],
        symptom_terms: List[str],
    ) -> List[Dict[str, object]]:
        plausibility_filtered = [
            candidate for candidate in candidates if DiseaseInferenceAgent._is_candidate_plausible(candidate, symptom_terms)
        ]
        candidates = plausibility_filtered

        if not DiseaseInferenceAgent._is_injury_context(symptom_terms):
            return candidates

        filtered: List[Dict[str, object]] = []
        for candidate in candidates:
            disease_name = str(candidate.get("disease_name", ""))
            has_match = bool(candidate.get("matched_symptoms") or candidate.get("matched_history"))
            if disease_name == "高血压" and not has_match:
                continue
            filtered.append(candidate)

        return filtered

    def _rank_from_kb(
        self,
        symptom_terms: List[str],
        history: set,
        age: int,
        gender: str,
    ) -> List[Dict[str, object]]:
        candidates: List[Dict[str, object]] = []

        for disease_name, profile in self.disease_kb.items():
            profile_symptoms = [str(item) for item in profile["symptoms"]]
            profile_risks = set(profile["risk_factors"])

            matched_symptoms = self._match_symptoms(symptom_terms, profile_symptoms)
            matched_history = sorted(history & profile_risks)

            if not matched_symptoms and not matched_history:
                continue

            symptom_ratio = len(matched_symptoms) / max(len(profile_symptoms), 1)
            history_ratio = len(matched_history) / max(len(profile_risks), 1)

            probability = 0.12 + (0.62 * symptom_ratio) + (0.2 * history_ratio)
            probability += self._age_bonus(age, profile["age_range"])

            if gender in profile["gender_risk"]:
                probability += 0.03
            if len(matched_symptoms) >= 3:
                probability += 0.05

            probability = round(min(probability, 0.92), 4)
            if probability < 0.2:
                continue

            candidate = {
                "disease_name": disease_name,
                "probability": probability,
                "matched_symptoms": matched_symptoms,
                "matched_history": matched_history,
                "department": str(profile.get("department", "全科医学科")),
                "diagnostic_tests": [
                    str(t).strip()
                    for t in profile.get("diagnostic_tests", [])
                    if str(t).strip()
                ],
                "source": "knowledge_base",
                "tool_rationale": "",
                "tool_evidence": [],
                "warning_signs": [],
            }
            if self._is_candidate_plausible(candidate, symptom_terms):
                candidates.append(candidate)

        return candidates

    def _build_search_query(self, patient_state: Dict[str, object], symptom_terms: List[str]) -> str:
        # 只取症状关键词（最多 3 个），精简查询以提高搜索引擎召回质量
        core = symptom_terms[:3] if symptom_terms else ["身体不适"]
        return " ".join(core) + " 病因 鉴别诊断"

    def _rank_from_search(
        self,
        patient_state: Dict[str, object],
        symptom_terms: List[str],
    ) -> List[Dict[str, object]]:
        if not self.web_search_tool or not self.web_search_tool.enabled:
            return []

        query = self._build_search_query(patient_state, symptom_terms)
        search_results = self.web_search_tool.search(query, top_k=6)
        if not search_results:
            return []

        candidates: List[Dict[str, object]] = []
        for disease_name, profile in self.disease_kb.items():
            disease_token = normalize_text(disease_name)
            profile_symptoms = [str(item) for item in profile["symptoms"]]
            matched_symptoms = self._match_symptoms(symptom_terms, profile_symptoms)
            evidence: List[str] = []
            disease_hits = 0
            symptom_hits = 0

            for result in search_results:
                haystack = normalize_text(f"{result.title} {result.snippet}")
                if not haystack:
                    continue

                matched_in_result = False
                if disease_token and disease_token in haystack:
                    disease_hits += 1
                    matched_in_result = True

                local_symptom_hits = sum(
                    1
                    for term in matched_symptoms
                    if normalize_text(term) and normalize_text(term) in haystack
                )
                if local_symptom_hits:
                    symptom_hits += local_symptom_hits
                    matched_in_result = True

                if matched_in_result:
                    evidence.append(result.as_evidence())

            score = (0.22 * min(disease_hits, 2)) + (0.06 * min(symptom_hits, 3))
            if matched_symptoms:
                score += 0.08

            if score < 0.24 and not (disease_hits and matched_symptoms):
                continue

            candidate = {
                "disease_name": disease_name,
                "probability": round(min(0.82, 0.24 + score), 4),
                "matched_symptoms": matched_symptoms,
                "matched_history": [],
                "department": str(profile.get("department", "全科医学科")),
                "diagnostic_tests": [
                    str(t).strip()
                    for t in profile.get("diagnostic_tests", [])
                    if str(t).strip()
                ],
                "source": "web_search",
                "tool_rationale": f"网页搜索结果与 {disease_name} 及相关症状有交叉命中。",
                "tool_evidence": deduplicate(evidence)[:3],
                "warning_signs": [],
            }
            if self._is_candidate_plausible(candidate, symptom_terms):
                candidates.append(candidate)

        return sorted(candidates, key=lambda item: float(item["probability"]), reverse=True)

    def _tool_candidates(
        self, tool_causes: List[SymptomCauseCandidate], symptom_terms: List[str]
    ) -> List[Dict[str, object]]:
        candidates: List[Dict[str, object]] = []
        for cause in tool_causes:
            disease_name = self._canonical_disease_name(cause.name)
            profile = self.disease_kb.get(disease_name, {})
            matched_symptoms = self._match_symptoms(
                symptom_terms,
                deduplicate(cause.matched_symptoms + [str(item) for item in profile.get("symptoms", [])]),
            )

            probability = cause.likelihood
            if disease_name in self.disease_kb:
                probability = min(0.9, probability + 0.04)

            candidate = {
                "disease_name": disease_name,
                "probability": round(probability, 4),
                "matched_symptoms": matched_symptoms,
                "matched_history": [],
                "department": cause.department or str(profile.get("department", "全科医学科")),
                "diagnostic_tests": cause.diagnostic_tests or [
                    str(t).strip()
                    for t in profile.get("diagnostic_tests", [])
                    if str(t).strip()
                ],
                "source": cause.source,
                "tool_rationale": cause.rationale,
                "tool_evidence": cause.evidence,
                "warning_signs": cause.warning_signs,
            }
            if self._is_candidate_plausible(candidate, symptom_terms):
                candidates.append(candidate)

        return candidates

    @staticmethod
    def _merge_candidates(candidates: List[Dict[str, object]]) -> List[Dict[str, object]]:
        merged: Dict[str, Dict[str, object]] = {}

        for candidate in candidates:
            disease_name = str(candidate["disease_name"])
            key = normalize_text(disease_name)
            if key not in merged:
                merged[key] = {**candidate}
                continue

            current = merged[key]
            # LLM/tool 路径优先：保留其疾病名、department、rationale
            current_src = str(current.get("source", ""))
            cand_src = str(candidate.get("source", ""))
            prefer_candidate = (
                "llm" in cand_src or "tool" in cand_src
            ) and not ("llm" in current_src or "tool" in current_src)
            if prefer_candidate:
                current["disease_name"] = candidate["disease_name"]
                current["department"] = candidate.get("department", current.get("department"))
                current["tool_rationale"] = candidate.get("tool_rationale", current.get("tool_rationale"))
                current["diagnostic_tests"] = candidate.get("diagnostic_tests", current.get("diagnostic_tests", []))

            current["probability"] = round(
                min(0.94, max(float(current["probability"]), float(candidate["probability"])) + 0.02),
                4,
            )
            current["matched_symptoms"] = DiseaseInferenceAgent._compact_terms(
                list(current.get("matched_symptoms", [])) + list(candidate.get("matched_symptoms", []))
            )
            current["matched_history"] = deduplicate(
                list(current.get("matched_history", [])) + list(candidate.get("matched_history", []))
            )
            current["tool_evidence"] = deduplicate(
                list(current.get("tool_evidence", [])) + list(candidate.get("tool_evidence", []))
            )
            current["warning_signs"] = deduplicate(
                list(current.get("warning_signs", [])) + list(candidate.get("warning_signs", []))
            )
            if not current.get("tool_rationale") and candidate.get("tool_rationale"):
                current["tool_rationale"] = candidate["tool_rationale"]
            # 合并 source 标记
            sources = set(str(current.get("source", "")).split("+"))
            sources.update(str(candidate.get("source", "")).split("+"))
            sources.discard("")
            current["source"] = "+".join(sorted(sources))

        # 排序：LLM/tool 来源优先，然后按概率
        def _sort_key(item: Dict[str, object]) -> float:
            prob = float(item.get("probability", 0))
            src = str(item.get("source", ""))
            boost = 0.12 if ("llm" in src or "tool" in src) else 0.0
            return prob + boost

        return sorted(merged.values(), key=_sort_key, reverse=True)

    @staticmethod
    def _collect_symptom_terms(
        patient_state: Dict[str, object],
        phenotype_profile: Optional[Dict[str, object]] = None,
    ) -> List[str]:
        # Derived symptoms and severity must never be independent support.
        return current_clauses(original_symptoms(patient_state))

    def rank(
        self,
        patient_state: Dict[str, object],
        phenotype_profile: Optional[Dict[str, object]] = None,
    ) -> List[Dict[str, object]]:
        candidates, _ = self.rank_with_status(patient_state, phenotype_profile)
        return candidates

    def rank_with_status(
        self,
        patient_state: Dict[str, object],
        phenotype_profile: Optional[Dict[str, object]] = None,
        on_candidates: Optional[Callable[[List[Dict[str, object]]], None]] = None,
    ) -> Tuple[List[Dict[str, object]], CandidateStatus]:
        symptom_terms = self._collect_symptom_terms(patient_state, phenotype_profile)
        history = set(patient_state["medical_history"])
        age = int(patient_state["age"])
        gender = str(patient_state["gender"])

        kb_candidates = self._rank_from_kb(symptom_terms, history, age, gender)

        def ranked(causes: List[SymptomCauseCandidate]) -> List[Dict[str, object]]:
            merged = self._merge_candidates(self._tool_candidates(causes, symptom_terms) + kb_candidates)
            return self._filter_implausible_candidates(merged, symptom_terms)[:3]

        def preview(causes: List[SymptomCauseCandidate]) -> None:
            if on_candidates:
                on_candidates(ranked(causes))

        causes, status = [], CandidateStatus.MODEL_UNAVAILABLE
        if self.symptom_cause_tool:
            try:
                options = {"on_candidates": preview} if on_candidates else {}
                causes, status = self.symptom_cause_tool.query_with_status(patient_state, **options)
            except Exception as exc:
                logger.warning("Symptom cause lookup tool failed: %s", type(exc).__name__)
                preview([])
        candidates = ranked(causes)

        if candidates:
            return candidates, CandidateStatus.MATCHED
        if kb_candidates or status == CandidateStatus.MATCHED:
            status = CandidateStatus.NO_SUPPORTED_CANDIDATES
        return [], status
