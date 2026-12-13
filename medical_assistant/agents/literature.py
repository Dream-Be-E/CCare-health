import json
import logging
import os
import re
from typing import Dict, List, Optional
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

from ..models import LiteratureReference, PhenotypeProfile


logger = logging.getLogger(__name__)


class PhenotypeLiteratureAgent:
    PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    PUBMED_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

    def __init__(self, timeout_seconds: int = 6):
        self.timeout_seconds = timeout_seconds
        self.enabled = os.getenv("ENABLE_ONLINE_LITERATURE_SEARCH", "1") != "0"

    def _fetch_json(self, url: str) -> Dict[str, object]:
        request = Request(url, headers={"User-Agent": "MedicalAssistant/2.6"})
        with urlopen(request, timeout=self.timeout_seconds) as response:
            body = response.read().decode("utf-8", errors="ignore")
        return json.loads(body)

    @staticmethod
    def _extract_year(text: str) -> str:
        matched = re.search(r"(19|20)\d{2}", str(text or ""))
        return matched.group(0) if matched else "未知"

    @staticmethod
    def _query_terms(profile: PhenotypeProfile) -> List[str]:
        terms = profile.literature_query_terms or profile.trial_query_terms or profile.primary_symptoms
        return [str(term).strip() for term in terms if str(term).strip()]

    def _build_query(self, profile: PhenotypeProfile) -> str:
        terms = self._query_terms(profile)
        if not terms:
            return ""
        weak_terms = {"adult", "adolescent", "older adult", "acute", "persistent", "recurrent"}
        if all(term in weak_terms for term in terms):
            return ""

        symptom_terms = [f'"{term}"[Title/Abstract]' for term in terms[:4]]
        joined = " AND ".join(symptom_terms[:2]) if len(symptom_terms) >= 2 else symptom_terms[0]
        if len(symptom_terms) > 2:
            joined = f"({joined}) AND ({' OR '.join(symptom_terms[2:])})"

        return (
            f"({joined}) AND "
            "(guideline[Title/Abstract] OR review[Title/Abstract] OR systematic review[Title/Abstract])"
        )

    # 中文症状 → 英文 MeSH 词映射（常见症状）
    _SYMPTOM_MESH: Dict[str, str] = {
        "头痛": "headache", "头疼": "headache", "头晕": "dizziness",
        "胸痛": "chest pain", "胸闷": "chest tightness", "心悸": "palpitations",
        "腹痛": "abdominal pain", "腹泻": "diarrhea", "便秘": "constipation",
        "恶心": "nausea", "呕吐": "vomiting", "发热": "fever", "发烧": "fever",
        "咳嗽": "cough", "喘息": "wheezing", "气短": "dyspnea",
        "乏力": "fatigue", "失眠": "insomnia",
        "畏光": "photophobia", "视物模糊": "blurred vision",
    }

    def search(
        self, profile: PhenotypeProfile, top_k: int = 3,
        disease_names: Optional[List[str]] = None,
    ) -> List[LiteratureReference]:
        if not self.enabled:
            logger.debug("Phenotype literature search is disabled.")
            return []

        # ── 优先用疾病名，否则用症状 MeSH 映射 ──
        if disease_names:
            terms = [str(t).strip() for t in disease_names[:2] if str(t).strip()]
            query_parts = [f'"{t}"[Title/Abstract]' for t in terms if t]
            if query_parts:
                query = f"({' OR '.join(query_parts)}) AND (diagnosis[Title/Abstract] OR management[Title/Abstract] OR guideline[Title/Abstract])"
                phenotype_hint = "、".join(disease_names[:3])
            else:
                query = ""
        else:
            mesh_terms = []
            for s in profile.primary_symptoms[:4]:
                mesh = self._SYMPTOM_MESH.get(str(s).strip(), "")
                mesh_terms.append(f'"{mesh}"[Title/Abstract]' if mesh else f'"{s}"[Title/Abstract]')
            if len(mesh_terms) >= 2:
                query = f"({' AND '.join(mesh_terms[:2])}) AND (diagnosis[Title/Abstract] OR guideline[Title/Abstract] OR clinical[Title/Abstract])"
            elif mesh_terms:
                query = f"{mesh_terms[0]} AND (diagnosis[Title/Abstract] OR guideline[Title/Abstract])"
            else:
                query = self._build_query(profile)
            phenotype_hint = "、".join(profile.primary_symptoms[:3]) or "当前症状表型"
        if not query:
            return []

        # ── 收集症状关键词用于相关性过滤 ──
        symptom_kws = set()
        for s in profile.primary_symptoms[:4]:
            symptom_kws.add(str(s).strip().lower())
            mesh = self._SYMPTOM_MESH.get(str(s).strip(), "")
            if mesh:
                symptom_kws.add(mesh.lower())

        try:
            retmax = max(top_k, 5)
            esearch_url = (
                f"{self.PUBMED_ESEARCH_URL}?db=pubmed&retmode=json&sort=relevance&retmax={retmax}"
                f"&term={quote_plus(query)}"
            )
            esearch_data = self._fetch_json(esearch_url)
            id_list = (
                esearch_data.get("esearchresult", {}).get("idlist", [])
                if isinstance(esearch_data, dict)
                else []
            )
            if not id_list:
                return []

            selected_ids = id_list[:retmax]
            esummary_url = (
                f"{self.PUBMED_ESUMMARY_URL}?db=pubmed&retmode=json&id={','.join(selected_ids)}"
            )
            esummary_data = self._fetch_json(esummary_url)
            summary_result = esummary_data.get("result", {}) if isinstance(esummary_data, dict) else {}

            references: List[LiteratureReference] = []

            for pmid in selected_ids:
                item = summary_result.get(pmid, {}) if isinstance(summary_result, dict) else {}
                title = str(item.get("title", "")).strip()
                if not title:
                    continue
                # ── 相关性过滤：标题或期刊名中不含症状关键词的跳过 ──
                title_lower = title.lower()
                if symptom_kws and not any(
                    kw in title_lower for kw in symptom_kws
                ):
                    continue

                journal = str(item.get("fulljournalname") or item.get("source") or "PubMed").strip()
                year = self._extract_year(str(item.get("pubdate", "")))
                references.append(
                    LiteratureReference(
                        title=title,
                        source=f"PubMed | {journal}",
                        year=year,
                        link=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                        excerpt=f"基于“{phenotype_hint}”等表型线索检索到的相关文献（PMID: {pmid}），可作为后续就医沟通参考。",
                    )
                )
                if len(references) >= top_k:
                    break

            return deduplicate_references(references)
        except Exception as exc:
            logger.warning("Phenotype literature search failed: %s", exc)
            return []


def deduplicate_references(references: List[LiteratureReference]) -> List[LiteratureReference]:
    output: List[LiteratureReference] = []
    seen = set()
    for reference in references:
        key = str(reference.link or "").strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        output.append(reference)
    return output
