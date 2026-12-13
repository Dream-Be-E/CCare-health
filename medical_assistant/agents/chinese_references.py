"""Chinese-language references for diagnostic reports."""

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import List, Mapping
from urllib.parse import urljoin, urlsplit

import requests

from ..config import get_tongyi_config
from ..models import LiteratureReference, PhenotypeProfile
from ..symptom_evidence import SYMPTOM_TOPICS, symptom_topics
from ..text_utils import normalize_text
from ..tools.web_search import BaiduWebSearchTool, WebSearchResult
from .literature import deduplicate_references


logger = logging.getLogger(__name__)

_PUBLISHERS = {
    "medjournals.cn": "中华医学期刊网",
    "yiigle.com": "中华医学期刊全文数据库",
    "cma.org.cn": "中华医学会",
    "nhc.gov.cn": "国家卫生健康委员会",
    "chinacdc.cn": "中国疾病预防控制中心",
    "pumch.cn": "北京协和医院",
    "zpwz.net": "中国普通外科杂志",
    "xuebao.smmu.edu.cn": "海军军医大学学报",
    "io.ctdm.org.cn": "临床指南全文",
    "drugs.dxy.cn": "丁香园用药助手",
    "guide.medlive.cn": "医脉通",
    "mayoclinic.org": "妙佑医疗国际",
    "msdmanuals.cn": "默沙东诊疗手册",
    "news.cn": "新华网",
    "people.com.cn": "人民网",
    "cctv.com": "央视网",
    "gov.cn": "政府网站",
}
_CHINESE_TEXT = re.compile(r"[\u3400-\u9fff].*[\u3400-\u9fff]")

_LOCAL_REFERENCES = {
    "咳嗽": (
        LiteratureReference(
            title="中国咳嗽基层诊疗与管理指南（2024年）",
            source="中华全科医师杂志",
            year="2024",
            link="https://io.ctdm.org.cn/upload/ueditor/file/20260225/1772009704299062998.pdf",
            excerpt="面向成人咳嗽的基层诊疗指南，涵盖不同病程的常见病因、评估和转诊。",
        ),
        LiteratureReference(
            title="半夜咳、运动咳、出门咳、在家也要咳……小心是咳嗽变异性哮喘→",
            source="中国疾病预防控制中心 · 首都之窗",
            year="2025",
            link="https://www.beijing.gov.cn/fuwu/bmfw/jhsyfwzdzx/2025qmjk/jbyf/202508/t20250819_4177089.html",
            excerpt="介绍咳嗽变异性哮喘的常见表现、诱发因素以及医生可能安排的检查。",
        ),
        LiteratureReference(
            title="带您认识慢性咳嗽",
            source="北京市中医药管理局",
            year="2023",
            link="https://zyj.beijing.gov.cn/sy/whkp/202307/t20230726_3207421.html",
            excerpt="介绍慢性咳嗽的常见病因，包括上气道咳嗽综合征（又称鼻后滴流综合征）。",
        ),
    ),
    "头痛": (LiteratureReference(
        title="天坛科普——头痛-影响人生活质量的凶手",
        source="北京天坛医院 · 北京市卫生健康委员会",
        year="2025",
        link="https://wjw.beijing.gov.cn/bmfw_20143/jkzs/jksh/202508/t20250804_4165552.html",
        excerpt="介绍原发性和继发性头痛的常见类型，以及就医评估的考虑。",
    ),),
    "头晕": (LiteratureReference(
        title="〖清华长庚科普〗头晕≠眩晕：四步理清头绪，识别四种关键“晕”",
        source="北京清华长庚医院 · 北京市卫生健康委员会",
        year="2026",
        link="https://wjw.beijing.gov.cn/bmfw_20143/jkzs/jksh/202601/t20260127_4468552.html",
        excerpt="介绍头晕和眩晕的常见感觉，以及问诊时可以描述的症状特点。",
    ),),
    "腹泻": (LiteratureReference(
        title="〖清华长庚科普〗腹泻关键防脱水",
        source="北京清华长庚医院 · 北京市卫生健康委员会",
        year="2024",
        link="https://wjw.beijing.gov.cn/bmfw_20143/jkzs/jksh/202409/t20240910_3806296.html",
        excerpt="介绍腹泻时脱水的常见表现，以及需要就医评估的情况。",
    ),),
}


def _publisher(link: str) -> str:
    if re.search(r"[\s\\]", link):
        return ""
    try:
        url = urlsplit(link)
        host = url.hostname or ""
        if (
            url.scheme not in ("http", "https")
            or url.username is not None
            or url.port not in (None, 80, 443)
            or not url.path.strip("/")
            or "ceshi" in host.split(".")
        ):
            return ""
    except ValueError:
        return ""
    for domain, name in _PUBLISHERS.items():
        if host == domain or host.endswith(f".{domain}"):
            return f"{name}（{host}）" if domain == "gov.cn" else name
    return ""


def _source_opens(link: str) -> bool:
    # A publisher may return HTTP 200 for an error or sign-in page.
    try:
        for _ in range(3):
            if not _publisher(link):
                return False
            with requests.get(
                link,
                headers={"User-Agent": "Mozilla/5.0"},
                stream=True,
                allow_redirects=False,
                timeout=(3, 5),
            ) as response:
                if response.is_redirect:
                    link = urljoin(link, response.headers["Location"])
                    continue
                if not response.ok:
                    return False
                prefix = bytearray()
                for chunk in response.iter_content(chunk_size=4096):
                    prefix.extend(chunk)
                    if prefix.startswith(b"%PDF-"):
                        return True
                    if len(prefix) >= 24576 or b"</title" in prefix.lower():
                        break
                encoding = response.encoding
                if not encoding or encoding.lower() == "iso-8859-1":
                    encoding = "utf-8"
                html = prefix.decode(encoding, errors="replace")
                title = re.search(r"<title[^>]*>([^<]+)", html, re.IGNORECASE)
                return bool(
                    title and _CHINESE_TEXT.search(title.group(1))
                    and not re.search(r"err page|页面不存在|访问异常|页面错误|访问受限|登录页", title.group(1), re.IGNORECASE)
                )
    except (requests.RequestException, LookupError, ValueError):
        return False
    return False


def _reachable_results(results: List[WebSearchResult]) -> List[WebSearchResult]:
    by_url = {}
    for result in results:
        by_url.setdefault(result.link, result)
    candidates = list(by_url.values())[:6]
    if not candidates:
        return []
    with ThreadPoolExecutor(max_workers=min(6, len(candidates))) as executor:
        checks = executor.map(_source_opens, (result.link for result in candidates))
        unique = {}
        for result, opens in zip(candidates, checks):
            if opens:
                title = normalize_text(result.title.split(" - ", 1)[0])
                unique.setdefault(title, result)
        return list(unique.values())


def _dashscope_sources(topics: List[str]) -> List[WebSearchResult]:
    config = get_tongyi_config()
    api = urlsplit(config.api_url)
    if not config.api_key or api.scheme != "https" or api.hostname not in {
        "dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com", "dashscope-us.aliyuncs.com",
    }:
        return []
    prompt = (
        f"{' '.join(topics)} 中文医学期刊 诊疗指南 综述 健康科普。"
        "查找有中文标题的文章，优先中华医学会期刊、国内公立医院、国家及地方卫生健康委的来源。"
    )
    try:
        response = requests.post(
            f"https://{api.hostname}/api/v1/services/aigc/text-generation/generation",
            headers={"Authorization": f"Bearer {config.api_key}"},
            json={
                "model": "qwen-plus",
                "input": {"messages": [{"role": "user", "content": prompt}]},
                "parameters": {
                    "max_tokens": 48,
                    "result_format": "message",
                    "enable_thinking": False,
                    "enable_search": True,
                    "search_options": {
                        "forced_search": True, "enable_source": True, "search_strategy": "max",
                    },
                },
            },
            timeout=(3, 10),
            allow_redirects=False,
        )
        response.raise_for_status()
        entries = response.json()["output"]["search_info"]["search_results"]
    except (requests.RequestException, ValueError, KeyError, TypeError):
        logger.info("DashScope returned no usable Chinese reference metadata")
        return []
    if not isinstance(entries, list):
        return []
    # Only cite the provider's search metadata. Its generated text is not evidence.
    return [
        WebSearchResult(str(item["title"]).strip(), str(item["url"]).strip(), "")
        for item in entries if isinstance(item, dict) and item.get("title") and item.get("url")
    ]


def _local_references(topics: List[str]) -> List[LiteratureReference]:
    return [
        reference.model_copy()
        for topic in topics
        for reference in _LOCAL_REFERENCES.get(topic, ())
    ]


def chinese_references_for_report(report: Mapping[str, object]) -> List[dict]:
    """Use Chinese references from the report or recover local matches for old reports."""
    refs = report.get("literature_references")
    if not isinstance(refs, list) or not refs:
        return []
    chinese_refs = [
        ref for ref in refs
        if isinstance(ref, dict)
        and _CHINESE_TEXT.search(str(ref.get("title") or ""))
        and _publisher(str(ref.get("link") or ""))
    ]
    if chinese_refs:
        return chinese_refs

    profile = report.get("phenotype_profile")
    if not isinstance(profile, dict):
        return []
    symptoms = profile.get("primary_symptoms")
    if not isinstance(symptoms, list):
        return []
    return [reference.model_dump() for reference in _local_references(symptom_topics(symptoms))]


class ChineseMedicalReferenceAgent:
    def __init__(self, web_search_tool: BaiduWebSearchTool):
        self.web_search_tool = web_search_tool
        self.enabled = os.getenv("ENABLE_ONLINE_LITERATURE_SEARCH", "1") != "0"

    def search(self, profile: PhenotypeProfile, top_k: int = 3) -> List[LiteratureReference]:
        if not self.enabled or top_k <= 0:
            return []
        topics = symptom_topics(profile.primary_symptoms + profile.associated_symptoms)[:3]
        if not topics:
            return []
        references = _local_references(topics)
        if len(references) >= top_k or not self.web_search_tool.enabled:
            return references[:top_k]

        keywords = {
            term for term, symptom in SYMPTOM_TOPICS.items()
            if symptom in topics and _CHINESE_TEXT.search(term)
        }
        if "手腕痛" in topics:
            keywords.update(("手腕", "腕部", "腕关节"))

        def relevant(result: WebSearchResult) -> bool:
            return bool(
                _publisher(result.link)
                and _CHINESE_TEXT.search(result.title)
                and any(term in result.title for term in keywords)
            )

        query = " ".join([*topics, "医学", "指南"])
        results = _reachable_results(self.web_search_tool.search(query, top_k=10, accept_result=relevant))
        if len(results) + len(references) < top_k:
            results.extend(_reachable_results([result for result in _dashscope_sources(topics) if relevant(result)]))
        references.extend(
            LiteratureReference(
                title=result.title,
                source=_publisher(result.link),
                year="",
                link=result.link,
                excerpt=f"检索摘要 · {result.snippet}" if _CHINESE_TEXT.search(result.snippet) else "",
            )
            for result in results
        )
        return deduplicate_references(references)[:top_k]
