import json
import logging
import os
import re
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

from ..models import EvidenceSource, LiteratureReference
from ..text_utils import deduplicate, normalize_text
from ..tools import BaiduWebSearchTool, WebSearchResult


logger = logging.getLogger(__name__)


class OnlineLiteratureSearchAgent:
    PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    PUBMED_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

    DISEASE_QUERY_MAP = {
        "2型糖尿病": "type 2 diabetes",
        "高血压": "hypertension",
        "支气管哮喘": "bronchial asthma",
        "流行性感冒": "influenza",
        "冠心病": "coronary artery disease",
        "运动性软组织损伤": "sports soft tissue injury wrist sprain tendon ligament strain",
        "症状待进一步评估": "undifferentiated symptoms primary care assessment",
    }

    def __init__(self, timeout_seconds: int = 6):
        self.timeout_seconds = timeout_seconds
        self.enabled = os.getenv("ENABLE_ONLINE_LITERATURE_SEARCH", "1") != "0"

    def _build_query(self, disease_name: str, query_terms: List[str]) -> str:
        disease_term = self.DISEASE_QUERY_MAP.get(disease_name, disease_name)
        english_terms = [term.strip() for term in query_terms if term and term.isascii()][:3]

        if english_terms:
            term_block = " OR ".join([f'"{term}"[Title/Abstract]' for term in english_terms])
            return f'("{disease_term}"[Title/Abstract]) AND ({term_block})'

        return f'("{disease_term}"[Title/Abstract]) AND (guideline[Title/Abstract] OR review[Title/Abstract])'

    def _fetch_json(self, url: str) -> Dict[str, object]:
        request = Request(url, headers={"User-Agent": "MedicalAssistant/2.5"})
        with urlopen(request, timeout=self.timeout_seconds) as response:
            body = response.read().decode("utf-8", errors="ignore")
        return json.loads(body)

    @staticmethod
    def _extract_year(text: str) -> str:
        matched = re.search(r"(19|20)\d{2}", str(text or ""))
        return matched.group(0) if matched else "未知"

    def search(self, disease_name: str, query_terms: List[str], top_k: int = 2) -> List[LiteratureReference]:
        if not self.enabled:
            logger.debug("Online literature search is disabled.")
            return []

        try:
            query = self._build_query(disease_name, query_terms)
            retmax = max(top_k, 5)
            esearch_url = (
                f"{self.PUBMED_ESEARCH_URL}?db=pubmed&retmode=json&sort=relevance&retmax={retmax}"
                f"&term={quote_plus(query)}"
            )
            esearch_data = self._fetch_json(esearch_url)
            id_list = esearch_data.get("esearchresult", {}).get("idlist", [])
            if not id_list:
                return []

            selected_ids = id_list[:retmax]
            ids_text = ",".join(selected_ids)
            esummary_url = f"{self.PUBMED_ESUMMARY_URL}?db=pubmed&retmode=json&id={ids_text}"
            esummary_data = self._fetch_json(esummary_url)
            summary_result = esummary_data.get("result", {})

            references: List[LiteratureReference] = []
            for pmid in selected_ids:
                item = summary_result.get(pmid, {})
                title = str(item.get("title", "")).strip()
                if not title:
                    continue

                source = str(item.get("fulljournalname") or item.get("source") or "PubMed")
                pubdate = str(item.get("pubdate", ""))
                year = self._extract_year(pubdate)

                references.append(
                    LiteratureReference(
                        title=title,
                        source=f"PubMed | {source}",
                        year=year,
                        link=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                        excerpt=f"实时检索结果（PMID: {pmid}），建议结合全文与临床指南综合判断。",
                    )
                )
                if len(references) >= top_k:
                    break

            return references
        except Exception as exc:
            logger.warning(
                "Online literature search failed for disease=%s; falling back to local evidence: %s",
                disease_name,
                exc,
            )
            return []


class RAGRetrieverAgent:
    LITERATURE_HINTS = (
        "pubmed",
        "pmid",
        "doi",
        "journal",
        "systematic review",
        "meta-analysis",
        "randomized",
        "ncbi.nlm.nih.gov",
        "ahajournals.org",
        "sciencedirect.com",
        "springer.com",
        "thelancet.com",
        "nejm.org",
        "jamanetwork.com",
        "bmj.com",
        "mdpi.com",
    )
    LOW_VALUE_HINTS = (
        "baike.baidu.com",
        "zhidao.baidu.com",
        "zhihu.com",
        "tieba.baidu.com",
        "百家号",
        "论坛",
        "问答",
        "贴吧",
        "百科",
    )
    AUTHORITY_DOMAIN_SCORES = {
        "nhc.gov.cn": 8,
        "gov.cn": 7,
        "who.int": 8,
        "cma.org.cn": 7,
        "cdschina.org.cn": 7,
        "news.cn": 6,
        "people.com.cn": 6,
        "cctv.com": 6,
        "cnr.cn": 5,
        ".edu.cn": 5,
        ".edu": 4,
        "hospital": 4,
        "health": 3,
    }
    AUTHORITY_TITLE_HINTS = {
        "专家": 3,
        "教授": 3,
        "主任": 3,
        "讲座": 4,
        "公开课": 4,
        "直播": 3,
        "视频": 3,
        "新闻": 3,
        "发布会": 4,
        "科普": 3,
        "指南": 3,
        "共识": 3,
        "解读": 3,
        "卫健委": 4,
        "医院": 2,
        "健康中国": 4,
    }

    def __init__(
        self,
        disease_kb: Dict[str, Dict[str, object]],
        web_search_tool: Optional[BaiduWebSearchTool] = None,
    ):
        self.disease_kb = disease_kb
        self.online_search_agent = OnlineLiteratureSearchAgent()
        self.web_search_tool = web_search_tool

    @staticmethod
    def _score_text(text: str, query_terms: List[str]) -> int:
        normalized = normalize_text(text)
        score = 0
        for term in query_terms:
            token = normalize_text(term)
            if token and token in normalized:
                score += 1
        return score

    @staticmethod
    def _web_reference(result: WebSearchResult) -> LiteratureReference:
        return LiteratureReference(
            title=result.title or "网页搜索结果",
            source=f"{result.provider or 'Web Search'} | {result.display_link or 'web'}",
            year="实时",
            link=result.link,
            excerpt=result.snippet or "网页搜索摘要",
        )

    @staticmethod
    def _merge_references(
        references: List[LiteratureReference],
        top_k: int,
    ) -> List[LiteratureReference]:
        output: List[LiteratureReference] = []
        seen = set()
        for reference in references:
            link = str(reference.link or "").strip()
            if not link or link == "#":
                continue
            key = link.lower()
            if key in seen:
                continue
            seen.add(key)
            output.append(reference)
            if len(output) >= top_k:
                break
        return output

    @staticmethod
    def _merge_evidence_sources(
        sources: List[EvidenceSource],
        top_k: int,
    ) -> List[EvidenceSource]:
        output: List[EvidenceSource] = []
        seen = set()
        for source in sources:
            link = str(source.link or "").strip()
            if not link or link == "#":
                continue
            key = link.lower()
            if key in seen:
                continue
            seen.add(key)
            output.append(source)
            if len(output) >= top_k:
                break
        return output

    @staticmethod
    def _limited_evidence_statement(
        disease_name: str,
        context: Optional[Dict[str, object]],
    ) -> str:
        matched_symptoms = [str(item) for item in (context or {}).get("matched_symptoms", []) if str(item).strip()]
        matched_history = [str(item) for item in (context or {}).get("matched_history", []) if str(item).strip()]

        clues = matched_symptoms[:2] + matched_history[:1]
        if clues:
            return (
                f"当前与{disease_name}方向直接相关的线索主要是：{'、'.join(clues)}；"
                "但缺少更具特异性的伴随症状、病程信息或检查结果。"
            )
        return f"当前与{disease_name}方向的直接证据仍然有限，需补充病程、伴随症状和检查结果。"

    def _build_web_query(self, disease_name: str, query_terms: List[str]) -> str:
        joined_terms = " ".join(str(term).strip() for term in query_terms[:4] if str(term).strip())
        return f"{disease_name} {joined_terms} 指南 症状 就医"

    def _build_evidence_query(self, disease_name: str, query_terms: List[str]) -> str:
        joined_terms = " ".join(str(term).strip() for term in query_terms[:3] if str(term).strip())
        return f"{disease_name} {joined_terms} 专家 讲座 视频 新闻 科普 指南 解读"

    @classmethod
    def _is_literature_like(cls, result: WebSearchResult) -> bool:
        haystack = f"{result.title} {result.display_link} {result.link}".lower()
        return any(hint in haystack for hint in cls.LITERATURE_HINTS)

    @classmethod
    def _is_low_value_result(cls, result: WebSearchResult) -> bool:
        haystack = f"{result.title} {result.display_link} {result.link}".lower()
        return any(hint in haystack for hint in cls.LOW_VALUE_HINTS)

    @classmethod
    def _authority_score(cls, result: WebSearchResult) -> int:
        title = str(result.title or "")
        haystack = f"{title} {result.display_link} {result.link}".lower()
        score = 0

        for hint, weight in cls.AUTHORITY_DOMAIN_SCORES.items():
            if hint in haystack:
                score += weight

        for hint, weight in cls.AUTHORITY_TITLE_HINTS.items():
            if hint in title:
                score += weight

        if result.display_link and result.display_link != "web":
            score += 1
        if cls._is_literature_like(result):
            score -= 8
        if cls._is_low_value_result(result):
            score -= 6

        return score

    @staticmethod
    def _classify_evidence_source(result: WebSearchResult) -> str:
        title = str(result.title or "")
        haystack = f"{title} {result.display_link}".lower()
        if any(token in title for token in ("讲座", "公开课", "直播", "访谈")):
            return "专家讲座"
        if "视频" in title or "video" in haystack:
            return "视频解读"
        if any(token in title for token in ("新闻", "发布会", "通报")):
            return "新闻消息"
        if any(token in title for token in ("指南", "共识", "解读")):
            return "指南解读"
        if any(token in title for token in ("专家", "教授", "主任", "医生", "科普")):
            return "专家科普"
        return "权威网页"

    def _evidence_source_from_web(self, result: WebSearchResult) -> EvidenceSource:
        return EvidenceSource(
            title=result.title or "权威消息来源",
            source=result.display_link or "web",
            link=result.link,
            excerpt=result.snippet or "可用于辅助理解该疾病方向的权威网页内容。",
            category=self._classify_evidence_source(result),
        )

    def _retrieve_evidence_sources(
        self,
        disease_name: str,
        query_terms: List[str],
        top_k: int,
    ) -> List[EvidenceSource]:
        if not self.web_search_tool or not self.web_search_tool.enabled:
            return []

        results = self.web_search_tool.search(self._build_evidence_query(disease_name, query_terms), top_k=max(top_k * 3, 6))
        if not results:
            return []

        preferred: List[Tuple[int, WebSearchResult]] = []
        fallback: List[Tuple[int, WebSearchResult]] = []
        for result in results:
            score = self._authority_score(result)
            if self._is_literature_like(result):
                continue
            if score >= 6:
                preferred.append((score, result))
            elif score >= 2:
                fallback.append((score, result))

        ranked_results = preferred or fallback
        ranked_results.sort(key=lambda item: item[0], reverse=True)
        sources = [self._evidence_source_from_web(result) for _, result in ranked_results]
        return self._merge_evidence_sources(sources, top_k=max(top_k, 2))

    @staticmethod
    def _evidence_snippets(sources: List[EvidenceSource], limit: int = 2) -> List[str]:
        snippets: List[str] = []
        for source in sources[:limit]:
            excerpt = str(source.excerpt or "").strip()
            title = str(source.title or "").strip()
            category = str(source.category or "").strip()
            if excerpt:
                snippets.append(f"{category}：{excerpt}")
            elif title:
                snippets.append(f"{category}：{title}")
        return snippets

    def _retrieve_external(
        self,
        disease_name: str,
        query_terms: List[str],
        context: Optional[Dict[str, object]],
        top_k: int,
    ) -> Tuple[List[str], List[EvidenceSource], List[LiteratureReference]]:
        evidence: List[str] = []
        if context:
            evidence.extend([str(item) for item in context.get("tool_evidence", []) if str(item).strip()])
            rationale = str(context.get("tool_rationale") or "").strip()
            if rationale:
                evidence.insert(0, rationale)

        evidence_sources = self._retrieve_evidence_sources(disease_name, query_terms, top_k)
        evidence = deduplicate(evidence + self._evidence_snippets(evidence_sources))
        if not evidence:
            evidence = [f"{disease_name} 当前主要来自症状原因工具或权威网页线索，建议线下进一步评估。"]

        online_refs = self.online_search_agent.search(disease_name, query_terms, top_k=max(top_k, 2))
        references = self._merge_references(online_refs, top_k=max(top_k, 2))
        return evidence[: max(top_k, 2)], evidence_sources, references

    def retrieve(
        self,
        disease_name: str,
        query_terms: List[str],
        top_k: int = 2,
        context: Optional[Dict[str, object]] = None,
    ) -> Tuple[List[str], List[EvidenceSource], List[LiteratureReference]]:
        profile = self.disease_kb.get(disease_name)
        if not profile:
            return self._retrieve_external(disease_name, query_terms, context, top_k)

        scored_evidence = []
        for evidence in profile["evidence_pool"]:
            score = self._score_text(evidence, query_terms)
            scored_evidence.append((score, evidence))
        scored_evidence.sort(key=lambda item: item[0], reverse=True)
        selected_evidence = [item[1] for item in scored_evidence if item[0] > 0][:top_k]

        tool_evidence: List[str] = []
        if context:
            tool_evidence = [str(item) for item in context.get("tool_evidence", []) if str(item).strip()]
            selected_evidence = deduplicate(tool_evidence + selected_evidence)

        if not selected_evidence:
            selected_evidence = [self._limited_evidence_statement(disease_name, context)]

        evidence_sources = self._retrieve_evidence_sources(disease_name, query_terms, top_k)
        if evidence_sources:
            selected_evidence = deduplicate(tool_evidence + self._evidence_snippets(evidence_sources) + selected_evidence)

        online_refs = self.online_search_agent.search(disease_name, query_terms, top_k=top_k)

        scored_refs = []
        for reference in profile["references"]:
            text = f"{reference['title']} {reference['excerpt']}"
            score = self._score_text(text, query_terms)
            scored_refs.append((score, reference))
        scored_refs.sort(key=lambda item: item[0], reverse=True)

        local_refs = [LiteratureReference(**item[1]) for item in scored_refs[:top_k]]
        if not local_refs:
            local_refs = [LiteratureReference(**reference) for reference in profile["references"][:top_k]]

        references: List[LiteratureReference] = []
        references.extend(online_refs)
        references.extend(local_refs)

        merged_refs = self._merge_references(references, top_k=max(top_k, 2))
        return selected_evidence[: max(top_k, 3)], evidence_sources, merged_refs
