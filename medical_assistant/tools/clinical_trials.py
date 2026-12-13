import logging
import os
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

import requests

from ..models import PhenotypeProfile, TrialOpportunity
from ..text_utils import deduplicate


logger = logging.getLogger(__name__)


class ClinicalTrialsSearchTool:
    V2_API_URL = "https://clinicaltrials.gov/api/v2/studies"

    def __init__(self, timeout_seconds: int = 15):
        self.timeout_seconds = timeout_seconds
        self.enabled = os.getenv("ENABLE_CLINICAL_TRIAL_SEARCH", "1") != "0"
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json",
        })

    def _fetch_json(self, url: str) -> Dict[str, Any]:
        resp = self._session.get(url, timeout=self.timeout_seconds)
        resp.raise_for_status()
        return resp.json()

    @staticmethod
    def _string(value: Any) -> str:
        if isinstance(value, list):
            value = value[0] if value else ""
        return str(value or "").strip()

    @staticmethod
    def _list(values: Any) -> List[str]:
        if isinstance(values, list):
            return [str(item).strip() for item in values if str(item or "").strip()]
        if isinstance(values, str) and values.strip():
            return [values.strip()]
        return []

    @staticmethod
    def _query_terms(profile: PhenotypeProfile) -> List[str]:
        return [str(term).strip() for term in (profile.trial_query_terms or profile.literature_query_terms) if str(term).strip()]

    def _build_query_text(self, profile: PhenotypeProfile) -> str:
        query_terms = self._query_terms(profile)
        if not query_terms:
            return ""
        weak_terms = {"adult", "adolescent", "older adult", "acute", "persistent", "recurrent"}
        if all(term in weak_terms for term in query_terms):
            return ""
        return " AND ".join(query_terms[:3])

    @staticmethod
    def _phase_label(phases: Any) -> str:
        if isinstance(phases, list):
            joined = " / ".join(str(item).strip() for item in phases if str(item).strip())
            return joined or "未说明"
        return str(phases or "未说明").strip()

    @staticmethod
    def _location_labels(locations: List[Dict[str, Any]]) -> List[str]:
        labels: List[str] = []
        for location in locations[:3]:
            facility = str(location.get("facility") or "").strip()
            city = str(location.get("city") or "").strip()
            state = str(location.get("state") or "").strip()
            country = str(location.get("country") or "").strip()
            label = " / ".join(part for part in (facility, city, state, country) if part)
            if label:
                labels.append(label)
        return deduplicate(labels)

    def _why_relevant(self, profile: PhenotypeProfile, condition: str) -> str:
        symptom_hint = "、".join(profile.primary_symptoms[:3]) or "当前症状表型"
        if condition:
            return f"该研究与“{symptom_hint}”相关表型或相近条件有关，可作为后续就医咨询时进一步了解的试验机会。"
        return f"该研究与“{symptom_hint}”相关表型较接近，可作为后续咨询时的补充资源。"

    def _parse_v2_study(self, study: Dict[str, Any], profile: PhenotypeProfile) -> Optional[TrialOpportunity]:
        protocol = study.get("protocolSection", {}) if isinstance(study, dict) else {}
        identification = protocol.get("identificationModule", {}) if isinstance(protocol, dict) else {}
        status_module = protocol.get("statusModule", {}) if isinstance(protocol, dict) else {}
        condition_module = protocol.get("conditionsModule", {}) if isinstance(protocol, dict) else {}
        design_module = protocol.get("designModule", {}) if isinstance(protocol, dict) else {}
        description_module = protocol.get("descriptionModule", {}) if isinstance(protocol, dict) else {}
        locations_module = protocol.get("contactsLocationsModule", {}) if isinstance(protocol, dict) else {}

        title = str(identification.get("briefTitle") or "").strip()
        nct_id = str(identification.get("nctId") or "").strip()
        if not title:
            return None

        condition = ", ".join(self._list(condition_module.get("conditions"))[:2])
        summary = str(description_module.get("briefSummary") or description_module.get("detailedDescription") or "").strip()
        locations = self._location_labels(locations_module.get("locations") or [])
        status = str(status_module.get("overallStatus") or "").strip()
        phase = self._phase_label(design_module.get("phases"))

        return TrialOpportunity(
            title=title,
            nct_id=nct_id,
            status=status or "未知",
            phase=phase,
            condition=condition,
            locations=locations,
            summary=summary[:260],
            why_relevant=self._why_relevant(profile, condition),
            link=f"https://clinicaltrials.gov/study/{nct_id}" if nct_id else "https://clinicaltrials.gov/",
        )

    def _search_v2(self, profile: PhenotypeProfile, top_k: int) -> List[TrialOpportunity]:
        query_text = self._build_query_text(profile)
        if not query_text:
            return []

        params = {
            "query.term": query_text,
            "pageSize": max(top_k, 5),
            "format": "json",
            "filter.overallStatus": "RECRUITING,NOT_YET_RECRUITING",
        }
        payload = self._fetch_json(f"{self.V2_API_URL}?{urlencode(params)}")
        studies = payload.get("studies", []) if isinstance(payload, dict) else []

        opportunities: List[TrialOpportunity] = []
        for study in studies:
            opportunity = self._parse_v2_study(study, profile)
            if not opportunity:
                continue
            opportunities.append(opportunity)
            if len(opportunities) >= top_k:
                break
        return opportunities

    @staticmethod
    def _deduplicate(opportunities: List[TrialOpportunity]) -> List[TrialOpportunity]:
        output: List[TrialOpportunity] = []
        seen = set()
        for opportunity in opportunities:
            key = (opportunity.nct_id or opportunity.link or opportunity.title).strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            output.append(opportunity)
        return output

    def search(
        self,
        profile: PhenotypeProfile,
        location: str = "",
        top_k: int = 3,
    ) -> List[TrialOpportunity]:
        if not self.enabled:
            logger.debug("Clinical trial search is disabled.")
            return []

        try:
            opportunities = self._search_v2(profile, top_k)
        except Exception as exc:
            logger.warning("ClinicalTrials.gov v2 search failed: %s", exc)
            return []

        return self._deduplicate(opportunities)[:top_k]
