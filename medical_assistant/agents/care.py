import html
import json
import logging
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from ..llm_client import TongyiLLMClient
from ..models import DiseasePrediction, DoctorRecommendation
from ..text_utils import normalize_text
from ..tools import BaiduWebSearchTool
from ..tools.web_search import WebSearchResult


logger = logging.getLogger(__name__)


class CareRecommendationAgent:

    def __init__(
        self,
        web_search_tool: Optional[BaiduWebSearchTool] = None,
        llm_client: Optional[TongyiLLMClient] = None,
    ):
        self.web_search_tool = web_search_tool
        self.llm_client = llm_client
        self._fetch_cache: Dict[str, str] = {}
        self._official_domain_cache: Dict[str, Set[str]] = {}
        # 本地医院数据库（预置 + 自学习）
        from ..hospital_db import get_hospital_db
        self.hospital_db = get_hospital_db()

    @staticmethod
    def _city_label(location: str) -> str:
        cleaned = str(location or "").strip()
        if not cleaned or cleaned == "未提供地区":
            return "当地"
        return cleaned if cleaned.endswith("市") else f"{cleaned}市"

    @staticmethod
    def _clean_disease_name(name: str) -> str:
        cleaned = re.sub(r"[（(][^）)]*[）)]", "", name)
        cleaned = re.sub(r"[A-Za-z\-]+", "", cleaned)
        cleaned = re.sub(r"\s+", "", cleaned)
        return cleaned.strip() or name

    @staticmethod
    def _prediction_department(prediction: DiseasePrediction) -> str:
        d = str(getattr(prediction, "department", "") or "").strip()
        return d

    _NO_VISIT_DEPARTMENT_TOKENS = (
        "无需就诊", "不需就诊", "无需就医", "不需就医", "无需门诊",
        "观察即可", "非医疗", "不适用", "无对应科室",
    )

    @classmethod
    def _should_skip_care_recommendation(
        cls,
        prediction: DiseasePrediction,
        department: str,
    ) -> bool:
        haystack = " ".join(
            str(item or "")
            for item in (
                department,
                getattr(prediction, "disease_name", ""),
                getattr(prediction, "rationale", ""),
                getattr(prediction, "source", ""),
            )
        )
        return any(token in haystack for token in cls._NO_VISIT_DEPARTMENT_TOKENS)

    @staticmethod
    def _extract_json(text: str) -> Optional[Any]:
        compact = str(text or "").strip()
        if not compact:
            return None
        try:
            return json.loads(compact)
        except json.JSONDecodeError:
            pass
        m = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", compact)
        if not m:
            return None
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            return None

    # ══════════════════════════════════════════════════════════
    # 搜索：只用于发现医院/官方科室页面；具体医生姓名不能来自搜索摘要或第三方平台。
    # ══════════════════════════════════════════════════════════

    # —— 允许的医疗信息源域名模式（白名单） ——
    _ALLOWED_DOMAIN_PATTERNS = (
        ".gov.cn",           # 政府/卫健委
        ".edu.cn",           # 医学院
        ".org.cn",           # 学会/协会
        ".cn",               # 仅作为候选；后续仍需医院域名归属和正文双重核验
        "haodf.com",         # 好大夫在线
        "guahao.com",        # 微医/挂号网
        "91160.com",         # 就医160
        "yygh.com",          # 挂号平台
        "youlai.cn",         # 有来医生
        "chunyuyisheng.com", # 春雨医生
        "dxy.cn",            # 丁香园
        "dxy.com",           # 丁香园
        "mayoclinic",        # Mayo Clinic
        "nhs.uk",            # 英国NHS
        "who.int",           # 世界卫生组织
        "msdmanuals",        # MSD手册
        "hospital",          # 含 hospital 的域名（公立/私立医院常用）
        "yy.com",            # 医院域名后缀
    )

    # —— 明确不应作为医院官网来源的域名 ——
    _BLOCKED_DOMAINS = (
        "baidu.com", "bing.com", "google.com", "sogou.com", "so.com",
        "zhihu.com", "wikipedia.org", "qq.com", "sina.com",
        "sina.com.cn", "163.com", "sohu.com", "toutiao.com",
        "thepaper.cn", "weibo.com", "douyin.com",
    )

    @classmethod
    def _is_allowed_medical_source(cls, url: str) -> bool:
        """检查 URL 是否属于允许的医疗信息源（医院官网/挂号平台/卫健委/官方医疗机构）。"""
        parsed = urllib.parse.urlparse(str(url or ""))
        if parsed.scheme not in {"http", "https"}:
            return False
        domain = cls._domain_from_url(url)
        if not domain or "." not in domain:
            return False
        # 黑名单拦截
        if any(domain == d or domain.endswith(f".{d}") for d in cls._BLOCKED_DOMAINS):
            return False
        # 白名单匹配
        return any(pattern in domain for pattern in cls._ALLOWED_DOMAIN_PATTERNS)

    _GENERIC_DOCTOR_NAMES = {"", "门诊接诊团队", "门诊团队"}

    _TRUSTED_AUTHORITY_DOMAIN_SUFFIXES = (".gov.cn", ".edu.cn")

    _KNOWN_HOSPITAL_HOMEPAGES = {
        "河北医科大学第二医院": "https://www.hb2h.com/",
        "河北省人民医院": "https://www.hbpphosp.cn/",
    }

    _KNOWN_DEPARTMENT_PAGES = {
        ("河北医科大学第二医院", "神经内科"): (
            "https://www.hb2h.com/ksdh/nk/sjnk.htm",
        ),
    }

    _HBPPHOSP_LABEL_IDS = (9, 10, 3, 19, 1, 4)

    @staticmethod
    def _domain_from_url(url: str) -> str:
        try:
            host = urllib.parse.urlparse(str(url or "")).netloc.lower()
        except ValueError:
            return ""
        if "@" in host:
            host = host.rsplit("@", 1)[-1]
        if ":" in host:
            host = host.split(":", 1)[0]
        return host[4:] if host.startswith("www.") else host

    @staticmethod
    def _page_to_plain_text(raw: str) -> str:
        """Convert fetched HTML to bounded, readable text for verification/extraction."""
        value = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", " ", str(raw or ""), flags=re.I)
        value = re.sub(r"<style\b[^>]*>[\s\S]*?</style>", " ", value, flags=re.I)
        value = re.sub(r"<!--.*?-->", " ", value, flags=re.S)
        value = re.sub(r"<[^>]+>", " ", value)
        return re.sub(r"\s+", " ", html.unescape(value)).strip()

    @classmethod
    def _is_authority_source(cls, url: str) -> bool:
        domain = cls._domain_from_url(url)
        return any(domain.endswith(suffix) for suffix in cls._TRUSTED_AUTHORITY_DOMAIN_SUFFIXES)

    @classmethod
    def _is_official_candidate_url(cls, url: str) -> bool:
        """Check whether a URL may enter the stricter ownership/body checks."""
        if cls._is_allowed_medical_source(url):
            return True
        domain = cls._domain_from_url(url)
        known_domains = {
            cls._domain_from_url(homepage)
            for homepage in cls._KNOWN_HOSPITAL_HOMEPAGES.values()
        }
        return bool(domain and domain in known_domains)

    def _domain_belongs_to_hospital(self, domain: str, hospital: str) -> bool:
        """验证候选域名是否属于目标医院。

        通过抓取首页的 <title> 和 meta description 来交叉确认医院名。
        结果会缓存在 _fetch_cache 中。
        """
        # 白名单直通
        known_homepage = self._KNOWN_HOSPITAL_HOMEPAGES.get(hospital, "")
        if known_homepage and self._domain_from_url(known_homepage) == domain:
            return True

        homepage_url = f"https://{domain}/"
        text = self._fetch_url_text(homepage_url, timeout=3.0, max_bytes=65536)
        if not text:
            return False

        # 提取 <title>
        title_match = re.search(r"<title[^>]*>(.*?)</title>", text, re.I | re.S)
        title = title_match.group(1).strip() if title_match else ""
        # 解码常见 HTML 实体
        title = title.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
        title = title.replace("&#x27;", "'").replace("&quot;", "\"")

        # 提取 meta description
        desc_match = re.search(
            r'<meta[^>]+name=["\']description["\'][^>]+content=["\']([^"\']+)',
            text, re.I,
        )
        meta_desc = desc_match.group(1).strip() if desc_match else ""

        haystack = f"{title} {meta_desc}"

        # 医院核心名（去"医院"尾部做模糊匹配，兼容"石家庄市人民医院·建华院区"）
        hospital_core = hospital.rstrip("医院")
        hospital_full = hospital

        return hospital_core in haystack or hospital_full in haystack

    def _verified_hospital_page(
        self,
        url: str,
        hospital: str,
        department: str,
        city: str = "",
    ) -> Tuple[str, str]:
        """Verify a recommendation against page content and return source label/text.

        Search snippets are never evidence.  A hospital-owned page must first pass
        domain ownership verification; government and medical-university pages are
        accepted as authority sources.  In both cases the fetched body must name the
        hospital and target department.  The city is cross-checked when supplied.
        """
        if not self._is_official_candidate_url(url):
            return "", ""
        domain = self._domain_from_url(url)
        is_authority = self._is_authority_source(url)
        if not domain or (not is_authority and not self._domain_belongs_to_hospital(domain, hospital)):
            return "", ""
        raw_page = self._fetch_url_text(url)
        page_text = self._page_to_plain_text(raw_page)
        if not page_text:
            return "", ""
        normalized_page = normalize_text(page_text)
        hospital_core = normalize_text(hospital.rstrip("医院"))
        if hospital_core not in normalized_page and normalize_text(hospital) not in normalized_page:
            return "", ""
        department_tokens = [
            normalize_text(token)
            for token in re.split(r"[/、或]", department)
            if len(normalize_text(token)) >= 2
        ]
        if not department_tokens or not any(token in normalized_page for token in department_tokens):
            return "", ""
        city_core = normalize_text(str(city or "").removesuffix("市"))
        if city_core and city_core != "当地" and city_core not in normalized_page:
            if is_authority:
                return "", ""
            homepage_text = self._page_to_plain_text(
                self._fetch_url_text(f"https://{domain}/", timeout=3.0, max_bytes=131072)
            )
            if city_core not in normalize_text(homepage_text):
                return "", ""
        source = "政府/医学院页面核验" if is_authority else "医院官方页面核验"
        return source, page_text

    def _official_page_confirms_hospital_department(
        self, url: str, hospital: str, department: str
    ) -> bool:
        """Compatibility predicate backed by full page-body verification."""
        source, _page_text = self._verified_hospital_page(url, hospital, department)
        return bool(source)

    @staticmethod
    def _same_or_subdomain(url: str, domain: str) -> bool:
        candidate = CareRecommendationAgent._domain_from_url(url)
        domain = str(domain or "").lower().removeprefix("www.")
        return bool(candidate and domain and (candidate == domain or candidate.endswith(f".{domain}")))

    @staticmethod
    def _recommendation_copy(
        rec: DoctorRecommendation, updates: Dict[str, str]
    ) -> DoctorRecommendation:
        if hasattr(rec, "model_copy"):
            return rec.model_copy(update=updates)
        return rec.copy(update=updates)

    @staticmethod
    def _recommendation_key(rec: DoctorRecommendation) -> Tuple[str, str, str]:
        return (rec.hospital_name, rec.department, rec.expert_name)

    @classmethod
    def _is_generic_doctor_name(cls, name: str) -> bool:
        cleaned = str(name or "").strip()
        if cleaned in cls._GENERIC_DOCTOR_NAMES:
            return True
        return any(token in cleaned for token in ("门诊", "团队", "分诊", "待确认", "网页搜索", "本地"))

    @staticmethod
    def _append_reason(reason: str, suffix: str) -> str:
        base = str(reason or "").strip()
        if suffix in base:
            return base
        return f"{base}{suffix}" if base else suffix

    def _fetch_url_text(
        self,
        url: str,
        *,
        data: Optional[bytes] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 5.0,
        max_bytes: int = 1_000_000,
    ) -> str:
        cache_key = f"{'POST' if data else 'GET'} {url} {data!r}"
        if cache_key in self._fetch_cache:
            return self._fetch_cache[cache_key]

        request_headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/125.0 Safari/537.36"
            ),
        }
        if headers:
            request_headers.update(headers)

        try:
            request = urllib.request.Request(
                url,
                data=data,
                headers=request_headers,
                method="POST" if data else "GET",
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read(max_bytes)
                content_type = response.headers.get("Content-Type", "")
            charset_match = re.search(r"charset=([\w-]+)", content_type, re.I)
            charset = charset_match.group(1) if charset_match else "utf-8"
            text = payload.decode(charset, errors="ignore")
        except Exception as exc:
            logger.debug("Official source fetch failed for %s: %s", url, exc)
            text = ""

        self._fetch_cache[cache_key] = text
        return text

    @staticmethod
    def _text_confirms_doctor(
        text: str, hospital: str, department: str, doctor_name: str
    ) -> bool:
        """验证页面内容是否确认了医生-科室-医院的三方关联。"""
        normalized = re.sub(r"\s+", "", str(text or ""))
        if not doctor_name or doctor_name not in normalized:
            return False
        if department and department not in normalized:
            return False
        # 医院名也必须出现在页面中（去"医院"尾部做模糊匹配）
        hospital_core = hospital.rstrip("医院")
        if hospital_core not in normalized and hospital not in normalized:
            return False
        return True

    def _hbpphosp_department_id(self, department: str) -> str:
        for label_id in self._HBPPHOSP_LABEL_IDS:
            url = f"https://www.hbpphosp.cn/jk/index/departmentAll?labelId={label_id}"
            raw = self._fetch_url_text(url)
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            for item in data.get("data", []) or []:
                if str(item.get("name", "")).strip() == department:
                    return str(item.get("departmentId", "")).strip()
        return ""

    def _hbpphosp_official_api_source(
        self, hospital: str, department: str, doctor_name: str
    ) -> str:
        if hospital != "河北省人民医院":
            return ""

        department_id = self._hbpphosp_department_id(department)
        if not department_id:
            return ""

        payload = urllib.parse.urlencode(
            {
                "sendGroup": "4",
                "depId": department_id,
                "pageNum": "1",
                "pageSize": "99999",
            }
        ).encode("utf-8")
        raw = self._fetch_url_text(
            "https://www.hbpphosp.cn/jk/index/getIndexExpert",
            data=payload,
            headers={"Content-Type": "application/x-www-form-urlencoded; charset=UTF-8"},
        )
        if not raw:
            return ""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return ""

        for item in (data.get("data", {}) or {}).get("list", []) or []:
            if str(item.get("name", "")).strip() != doctor_name:
                continue
            expert_id = str(item.get("expertid", "")).strip()
            if expert_id:
                return f"https://www.hbpphosp.cn/expertInfo.html?eid={expert_id}&pid=15"
            return "https://www.hbpphosp.cn/expertList.html?pid=15"
        return ""

    def _known_official_department_page_source(
        self, hospital: str, department: str, doctor_name: str
    ) -> str:
        for url in self._KNOWN_DEPARTMENT_PAGES.get((hospital, department), ()):
            text = self._fetch_url_text(url)
            if self._text_confirms_doctor(text, hospital, department, doctor_name):
                return url
        return ""

    def _official_domains_for_hospital(
        self,
        hospital: str,
        candidate_url: str,
        search_context: str,
    ) -> Set[str]:
        domains: Set[str] = set(self._official_domain_cache.get(hospital, set()))

        homepage = self._KNOWN_HOSPITAL_HOMEPAGES.get(hospital, "")
        if homepage:
            domains.add(self._domain_from_url(homepage))

        # 候选 URL：验证域名归属后才加入
        if self._is_official_candidate_url(candidate_url):
            domain = self._domain_from_url(candidate_url)
            if self._domain_belongs_to_hospital(domain, hospital):
                domains.add(domain)
            else:
                logger.info(
                    "Domain %s rejected (not owned by %s) from candidate_url",
                    domain, hospital,
                )

        # 搜索上下文中的链接：验证域名归属后才加入
        for block in re.split(r"\n---\n", search_context or ""):
            if hospital not in block:
                continue
            for url in re.findall(r"https?://\S+", block):
                if not self._is_official_candidate_url(url):
                    continue
                domain = self._domain_from_url(url)
                if domain in domains:
                    continue
                if self._domain_belongs_to_hospital(domain, hospital):
                    domains.add(domain)
                else:
                    logger.info(
                        "Domain %s rejected (not owned by %s) from search context",
                        domain, hospital,
                    )

        # 搜索 "{医院} 官网"：验证域名归属后才加入
        if hospital not in self._official_domain_cache and self.web_search_tool and self.web_search_tool.enabled:
            try:
                for result in self.web_search_tool.search(f"{hospital} 官网", top_k=3):
                    snippet = f"{result.title} {result.snippet}"
                    if hospital not in snippet:
                        continue
                    if not self._is_official_candidate_url(result.link):
                        continue
                    domain = self._domain_from_url(result.link)
                    if domain in domains:
                        continue
                    if self._domain_belongs_to_hospital(domain, hospital):
                        domains.add(domain)
                    else:
                        logger.info(
                            "Domain %s rejected (not owned by %s) from web search",
                            domain, hospital,
                        )
            except Exception as exc:
                logger.debug("Official domain search failed for %s: %s", hospital, exc)

        domains.discard("")
        self._official_domain_cache[hospital] = set(domains)
        return domains

    def _official_web_source(
        self, rec: DoctorRecommendation, search_context: str
    ) -> str:
        hospital = rec.hospital_name
        department = rec.department
        doctor_name = rec.expert_name
        domains = self._official_domains_for_hospital(
            hospital, rec.official_website, search_context
        )

        if self._is_official_candidate_url(rec.official_website):
            page_text = self._fetch_url_text(rec.official_website)
            if self._text_confirms_doctor(page_text, hospital, department, doctor_name):
                return rec.official_website

        if not self.web_search_tool or not self.web_search_tool.enabled:
            return ""

        query = f"{hospital} {department} {doctor_name}"
        for domain in list(domains)[:4]:
            try:
                results = self.web_search_tool.search(
                    query,
                    top_k=3,
                    site_restrict=domain,
                )
            except Exception as exc:
                logger.debug(
                    "Official doctor search failed for %s/%s: %s",
                    hospital,
                    doctor_name,
                    exc,
                )
                continue

            for result in results:
                if not self._same_or_subdomain(result.link, domain):
                    continue
                page_text = self._fetch_url_text(result.link)
                if self._text_confirms_doctor(page_text, hospital, department, doctor_name):
                    return result.link
        return ""

    def _official_doctor_source(
        self, rec: DoctorRecommendation, search_context: str
    ) -> str:
        if self._is_generic_doctor_name(rec.expert_name):
            return rec.official_website

        source = self._hbpphosp_official_api_source(
            rec.hospital_name, rec.department, rec.expert_name
        )
        if source:
            return source

        source = self._known_official_department_page_source(
            rec.hospital_name, rec.department, rec.expert_name
        )
        if source:
            return source

        return self._official_web_source(rec, search_context)

    def _enforce_official_doctor_verification(
        self,
        recommendations: List[DoctorRecommendation],
        search_context: str,
    ) -> List[DoctorRecommendation]:
        verified: List[DoctorRecommendation] = []
        for rec in recommendations:
            if self._is_generic_doctor_name(rec.expert_name):
                verified.append(rec)
                continue

            official_source = self._official_doctor_source(rec, search_context)
            if official_source:
                reason = self._append_reason(
                    rec.recommendation_reason,
                    "医生姓名已通过医院官网/官方接口二次验证。",
                )
                verified.append(
                    self._recommendation_copy(
                        rec,
                        {
                            "official_website": official_source,
                            "recommendation_reason": reason,
                        },
                    )
                )
            else:
                logger.info(
                    "CareAgent omitted unverified doctor %s at %s/%s",
                    rec.expert_name,
                    rec.hospital_name,
                    rec.department,
                )
        return verified

    # —— 常见医院关键词（用于搜索时提取医院名）——
    _HOSPITAL_NAME_PATTERN = re.compile(r"([^\s\n,，\[\]【】]{3,18}医院)")

    @staticmethod
    def _build_hospital_queries(
        city_core: str,
        department: str,
    ) -> List[Tuple[str, str]]:
        """根据城市和科室构造搜索 query 列表。

        Returns: [(query, label), ...]
          - label: 结果来源标记
        """
        queries: List[Tuple[str, str]] = []

        # 第1组：通用搜索 —— 发现本地医院
        queries.append((f"{city_core} {department} 医院", "通用搜索"))
        queries.append((f"{city_core} {department} 官方", "通用搜索"))
        # 第2组：细化科室变体（骨科常见细分，匹配大多数科室场景）
        if "骨科" in department or "手外" in department or "运动医学" in department:
            for variant in ("骨科", "手外科", "运动医学科", "关节外科"):
                if variant not in department:
                    queries.append((f"{city_core} {department} {variant} 医院", "科室变体"))

        # 去重保持顺序
        seen = set()
        unique: List[Tuple[str, str]] = []
        for q, label in queries:
            key = normalize_text(q)
            if key not in seen:
                seen.add(key)
                unique.append((q, label))
        return unique

    @staticmethod
    def _build_hospital_detail_queries(
        hospital: str,
        department: str,
    ) -> List[Tuple[str, str]]:
        """针对已知医院名构造精确搜索 query。

        Returns: [(query, label), ...]
        """
        queries: List[Tuple[str, str]] = []
        hospital_short = hospital.removesuffix("医院")

        # 科室页
        queries.append((f"{hospital} {department} 官网 科室", "医院科室页"))
        queries.append((f"{hospital} {department} 专家", "医院科室页"))
        # 官网入口
        queries.append((f"{hospital_short} 官网", "医院官网入口"))
        # 挂号平台
        if "骨科" in department or "手外" in department:
            queries.append((f"{hospital} 骨科 挂号", "挂号平台"))

        seen = set()
        unique: List[Tuple[str, str]] = []
        for q, label in queries:
            key = normalize_text(q)
            if key not in seen:
                seen.add(key)
                unique.append((q, label))
        return unique

    def _search_snippets(
        self, city: str, department: str, disease_name: str
    ) -> Tuple[str, bool]:
        """结构化医院搜索：先搜医院 → 再查科室细页 → 补挂号平台。

        只保留满足条件的来源：医院官网/科室页/挂号平台/卫健委或官方医疗机构页面。

        Returns: (搜索结果文本, 是否有官方来源)。
        """
        if not self.web_search_tool or not self.web_search_tool.enabled:
            return "", False

        city_core = city.removesuffix("市")
        all_lines: List[str] = []
        has_official = False
        seen_hospitals: Set[str] = set()
        seen_urls: Set[str] = set()

        def _collect(result: "WebSearchResult", label: str) -> bool:
            """添加一条搜索结果，返回 True 如果是官方来源。"""
            nonlocal has_official
            url = result.link
            if url in seen_urls:
                return False
            seen_urls.add(url)

            is_allowed = self._is_allowed_medical_source(url)
            if not is_allowed:
                return False

            snippet = f"{result.title} {result.snippet}"
            all_lines.append(f"[{label}] {result.title}\n{result.snippet[:300]}\n{url}")

            # 提取医院名
            for m in self._HOSPITAL_NAME_PATTERN.finditer(snippet):
                seen_hospitals.add(m.group(1))

            # 是否为高信任来源（医院官网/卫健委/医学院）
            domain = self._domain_from_url(url)
            if any(pattern in domain for pattern in (".gov.cn", ".edu.cn", "hospital", "yy.com")):
                has_official = True

            return True

        # ── 第1步：科室层面搜索，发现本地医院 ──
        for query, label in self._build_hospital_queries(city_core, department):
            try:
                results = self.web_search_tool.search(query, top_k=4)
            except Exception:
                continue
            for r in results:
                snippet = f"{r.title} {r.snippet}"
                # 城市名必须出现在结果中
                if city_core not in snippet and city not in snippet:
                    continue
                _collect(r, label)

        # ── 第2步：对已发现的医院做精确搜索 ──
        for hospital in list(seen_hospitals)[:5]:
            for query, label in self._build_hospital_detail_queries(hospital, department):
                try:
                    results = self.web_search_tool.search(query, top_k=2)
                except Exception:
                    continue
                for r in results:
                    _collect(r, label)

        # ── 第3步：挂号平台补充（无论是否已发现医院）──
        queries_booking = [
            f"{city_core} {department} 挂号",
            f"{city_core} {department} 预约",
        ]
        for query in queries_booking:
            try:
                results = self.web_search_tool.search(query, top_k=2)
            except Exception:
                continue
            for r in results:
                snippet = f"{r.title} {r.snippet}"
                if city_core not in snippet and city not in snippet:
                    continue
                _collect(r, "挂号平台")

        # ── 第4步：卫健委/官方医疗机构页面 ──
        query_gov = f"{city_core} {department} site:gov.cn"
        try:
            results = self.web_search_tool.search(query_gov, top_k=2)
        except Exception:
            results = []
        for r in results:
            _collect(r, "卫健委/官方")

        search_context = "\n---\n".join(all_lines[:20]) if all_lines else ""
        logger.info(
            "CareAgent search: city=%s dept=%s hospitals_found=%s lines=%s official=%s",
            city, department, len(seen_hospitals), len(all_lines), has_official,
        )
        return search_context, has_official

    # ══════════════════════════════════════════════════════════
    # LLM 结构化提取（不是生成，是提取）
    # ══════════════════════════════════════════════════════════

    @staticmethod
    def _search_context_blocks(search_context: str) -> List[Tuple[str, str]]:
        """Return ``(title, url)`` pairs without treating snippets as evidence."""
        blocks: List[Tuple[str, str]] = []
        for raw_block in re.split(r"\n---\n", str(search_context or "")):
            lines = [line.strip() for line in raw_block.splitlines() if line.strip()]
            if len(lines) < 2:
                continue
            url = next((line for line in reversed(lines) if line.startswith(("http://", "https://"))), "")
            if not url:
                continue
            title = re.sub(r"^\[[^]]+\]\s*", "", lines[0]).strip()
            blocks.append((title, url))
        return blocks

    def _extract_official_doctors(
        self,
        hospital_rec: DoctorRecommendation,
        page_text: str,
    ) -> List[DoctorRecommendation]:
        """Extract named doctors only from the already verified official page body."""
        if not self.llm_client or not getattr(self.llm_client, "enabled", False):
            return []
        if len(page_text) < 20:
            return []
        prompt = (
            f"医院：{hospital_rec.hospital_name}\n科室：{hospital_rec.department}\n"
            "下面是已核验的医院官网或政府/医学院页面正文。"
            "只提取正文中明确属于该医院该科室的医生姓名和职称；不要推测或补全。"
            "若没有明确医生信息，返回 {\"doctors\": []}。最多返回2人。\n"
            "输出格式：{\"doctors\":[{\"name\":\"\",\"title\":\"\"}]}\n\n"
            f"网页正文：\n{page_text[:12000]}"
        )
        try:
            raw = self.llm_client.chat(
                system_prompt="你是严格的信息抽取器，只能复制给定官方网页正文中的事实。",
                user_prompt=prompt,
                temperature=0.0,
                max_tokens=300,
            )
            data = self._extract_json(raw or "")
            items = data.get("doctors", []) if isinstance(data, dict) else []
        except Exception as exc:
            logger.debug("Official doctor extraction failed: %s", exc)
            return []

        extracted: List[DoctorRecommendation] = []
        compact_page = re.sub(r"\s+", "", page_text)
        for item in items[:2] if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            title = str(item.get("title", "")).strip()
            if self._is_generic_doctor_name(name) or not re.fullmatch(r"[\u3400-\u9fff·]{2,8}", name):
                continue
            name_pos = compact_page.find(name)
            if name_pos < 0:
                continue
            if title:
                nearby = compact_page[max(0, name_pos - 120): name_pos + len(name) + 120]
                if title not in nearby:
                    title = ""
            extracted.append(
                self._recommendation_copy(
                    hospital_rec,
                    {
                        "expert_name": name,
                        "title": title,
                        "recommendation_reason": self._append_reason(
                            hospital_rec.recommendation_reason,
                            "医生姓名来自同一证据页正文。",
                        ),
                        "verification_scope": "hospital_department_doctor",
                    },
                )
            )
        return extracted

    def _extract_verified_recommendations(
        self,
        city: str,
        department: str,
        disease_name: str,
        search_context: str,
    ) -> List[DoctorRecommendation]:
        """Build recommendations from fetched trusted pages, never from snippets alone."""
        blocks = self._search_context_blocks(search_context)
        city_core = city.removesuffix("市")
        city_linked_hospitals: List[str] = []
        for raw_block in re.split(r"\n---\n", str(search_context or "")):
            if city_core not in raw_block and city not in raw_block:
                continue
            for match in self._HOSPITAL_NAME_PATTERN.finditer(raw_block):
                hospital = match.group(1).strip("：:、，,。；;（）()")
                if hospital not in city_linked_hospitals:
                    city_linked_hospitals.append(hospital)

        verified: List[DoctorRecommendation] = []
        used_hospitals: Set[str] = set()
        for hospital in city_linked_hospitals[:6]:
            hospital_only_rec: Optional[DoctorRecommendation] = None
            named_doctors: List[DoctorRecommendation] = []
            for title, url in blocks:
                source, page_text = self._verified_hospital_page(
                    url, hospital, department, city
                )
                if not source:
                    continue
                timestamp = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
                hospital_rec = DoctorRecommendation(
                    expert_name="",
                    title="",
                    department=department,
                    hospital_name=hospital,
                    clinic_address="",
                    appointment_method="请通过证据页或医院官方渠道查询实时排班并预约。",
                    contact_info="",
                    recommendation_reason=(
                        f"{city}与{department}均已在可信页面正文中核验；"
                        f"与“{disease_name}”相关的就诊方向为{department}。"
                        "本结果表示可核验的就诊资源，不代表医院医疗质量排名。"
                    ),
                    official_website=url,
                    information_source=source,
                    evidence_url=url,
                    evidence_title=title or f"{hospital}{department}页面",
                    verified_at=timestamp,
                    verification_scope="hospital_department",
                )
                if hospital_only_rec is None:
                    hospital_only_rec = hospital_rec
                named_doctors = self._extract_official_doctors(hospital_rec, page_text)
                if named_doctors:
                    break
            if named_doctors or hospital_only_rec is not None:
                verified.extend(named_doctors or [hospital_only_rec])
                used_hospitals.add(hospital)
            if len(used_hospitals) >= 3:
                break
        return verified

    # ══════════════════════════════════════════════════════════
    # 主入口
    # ══════════════════════════════════════════════════════════

    def recommend(
        self, location: str, predictions: List[DiseasePrediction]
    ) -> List[DoctorRecommendation]:
        city = self._city_label(location)
        recommendations: List[DoctorRecommendation] = []
        seen = set()

        # 按科室去重
        dept_diseases: List[Tuple[str, List[str]]] = []
        seen_depts = set()
        for p in predictions[:3]:
            d = self._prediction_department(p)
            if not d:
                logger.info(
                    "CareAgent omitted recommendation without explicit department disease=%s",
                    getattr(p, "disease_name", ""),
                )
                continue
            if self._should_skip_care_recommendation(p, d):
                logger.info(
                    "CareAgent skipped non-visit recommendation disease=%s department=%s",
                    getattr(p, "disease_name", ""),
                    d,
                )
                continue
            if d not in seen_depts:
                seen_depts.add(d)
                dept_diseases.append((d, []))
            for dept, names in dept_diseases:
                if dept == d:
                    names.append(p.disease_name)
                    break

        # Search independently by department. Keep source verification and
        # cache writes ordered so concurrent searches cannot affect ranking.
        with ThreadPoolExecutor(max_workers=3) as executor:
            searches = {
                department: executor.submit(copy_context().run, self._search_snippets, city, department, names[0])
                for department, names in dept_diseases
            }

        for department, disease_names in dept_diseases:
            disease_hint = "、".join(disease_names[:2])

            # ── 第1优先级：本地医院数据库 ──
            local_recs = self.hospital_db.lookup(city, department)
            local_hospitals: Set[str] = set()
            for r in local_recs:
                evidence_url = r.evidence_url or r.official_website
                source, page_text = self._verified_hospital_page(
                    evidence_url, r.hospital_name, r.department, city
                )
                if not source:
                    logger.info(
                        "CareAgent omitted stale/unverified local cache %s/%s",
                        r.hospital_name,
                        r.department,
                    )
                    continue
                verified_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
                verified_rec = self._recommendation_copy(
                    r,
                    {
                        "information_source": source,
                        "evidence_url": evidence_url,
                        "evidence_title": r.evidence_title or f"{r.hospital_name}{r.department}页面",
                        "verified_at": verified_at,
                        "verification_scope": "hospital_department",
                    },
                )
                candidates = self._extract_official_doctors(verified_rec, page_text) or [verified_rec]
                for candidate in candidates:
                    key = self._recommendation_key(candidate)
                    if key not in seen:
                        seen.add(key)
                        recommendations.append(candidate)
                        local_hospitals.add(candidate.hospital_name)
            if local_recs:
                logger.info(
                    "CareAgent: local DB matched %d hospitals for %s/%s",
                    len(local_recs), city, department,
                )

            # ── 第2优先级：网页搜索补充 ──
            snippets, _ = searches[department].result()

            if not snippets.strip():
                continue

            # 只接受经医院官方页面核验的结构化提取结果。
            llm_recs = self._extract_verified_recommendations(
                city, department, disease_hint, snippets,
            )
            if llm_recs:
                llm_recs = self._enforce_official_doctor_verification(
                    llm_recs, snippets,
                )
                for r in llm_recs:
                    key = self._recommendation_key(r)
                    if key not in seen:
                        seen.add(key)
                        recommendations.append(r)
                    # 搜索结果自动入库（自学习）
                    self.hospital_db.cache_search_result(
                        hospital_name=r.hospital_name,
                        city=city,
                        department=r.department,
                        website=r.official_website,
                        phone=r.phone,
                        public_account=r.public_account,
                        source_label=r.information_source,
                        evidence_url=r.evidence_url,
                        evidence_title=r.evidence_title,
                        verified_at=r.verified_at,
                    )
                continue

        return recommendations
