import html
import importlib.util
import json
import logging
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from ..config import BaiduSearchConfig, get_baidu_search_config
from ..runtime_trace import log_agent_action, log_detail
from ..text_utils import deduplicate, normalize_text


logger = logging.getLogger(__name__)

_DEFAULT_USER_AGENT = "CCareWatch/0.1"
_PROVIDER_ORDER = ["brave", "tavily", "searxng", "duckduckgo", "bing"]


@dataclass
class WebSearchResult:
    title: str
    link: str
    snippet: str
    display_link: str = ""
    query: str = ""
    provider: str = "web_search"

    def as_evidence(self) -> str:
        source = self.display_link or self.link
        parts = [self.title.strip()]
        if self.snippet.strip():
            parts.append(self.snippet.strip())
        if source:
            parts.append(source)
        return " | ".join(part for part in parts if part)


@dataclass(frozen=True)
class WebSearchSettings:
    provider: str
    api_key: str
    base_url: str
    max_results: int
    timeout: int
    proxy: str
    user_agent: str
    search_region: str

    @classmethod
    def from_env(cls, legacy_config: BaiduSearchConfig) -> "WebSearchSettings":
        return cls(
            provider=os.getenv("CCODER_WEB_SEARCH_PROVIDER", "auto").strip().lower() or "auto",
            api_key=os.getenv("CCODER_WEB_SEARCH_API_KEY", "").strip(),
            base_url=os.getenv("CCODER_WEB_SEARCH_BASE_URL", os.getenv("SEARXNG_BASE_URL", "")).strip(),
            max_results=max(1, min(10, int(os.getenv("CCODER_WEB_MAX_RESULTS", str(legacy_config.default_results)) or "5"))),
            timeout=max(3, min(120, int(os.getenv("CCODER_WEB_TIMEOUT", str(legacy_config.timeout_seconds)) or "8"))),
            proxy=os.getenv("CCODER_WEB_PROXY", "").strip(),
            user_agent=os.getenv("CCODER_WEB_USER_AGENT", "").strip() or _DEFAULT_USER_AGENT,
            search_region=os.getenv("CCODER_WEB_SEARCH_REGION", "auto").strip() or "auto",
        )


def _clean_text(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", html.unescape(value or ""))
    return re.sub(r"\s+", " ", value).strip()


def _display_link(link: str) -> str:
    try:
        return urllib.parse.urlparse(link).netloc or link
    except Exception:
        return link


def _provider_api_key(provider: str, settings: WebSearchSettings) -> str:
    env_names = {
        "brave": "BRAVE_API_KEY",
        "tavily": "TAVILY_API_KEY",
    }
    return settings.api_key or os.getenv(env_names.get(provider, ""), "").strip()


def _provider_available(provider: str, settings: WebSearchSettings) -> bool:
    if provider == "brave":
        return bool(_provider_api_key("brave", settings))
    if provider == "tavily":
        return bool(_provider_api_key("tavily", settings))
    if provider == "searxng":
        return bool(settings.base_url)
    if provider == "duckduckgo":
        return importlib.util.find_spec("ddgs") is not None
    return provider == "bing"


def _provider_chain(settings: WebSearchSettings) -> List[str]:
    configured = settings.provider or "auto"
    if configured not in {"auto", *_PROVIDER_ORDER}:
        return [configured]
    candidates = _PROVIDER_ORDER if configured == "auto" else [configured, *_PROVIDER_ORDER]
    return list(
        dict.fromkeys(
            provider for provider in candidates if _provider_available(provider, settings)
        )
    )


def _search_region(query: str, settings: WebSearchSettings) -> str:
    if settings.search_region.lower() != "auto":
        return settings.search_region
    return "cn-zh" if re.search(r"[\u3400-\u9fff]", query) else "wt-wt"


def _localized_query(query: str, settings: WebSearchSettings) -> str:
    if _search_region(query, settings) == "cn-zh" and "中国" not in query:
        return f"{query} 中国"
    return query


def _request_bytes(url: str, settings: WebSearchSettings, headers: Optional[Dict[str, str]] = None) -> bytes:
    opener = urllib.request.build_opener()
    if settings.proxy:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": settings.proxy, "https": settings.proxy})
        )
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": settings.user_agent,
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            **(headers or {}),
        },
    )
    with opener.open(request, timeout=settings.timeout) as response:
        return response.read()


def _request_json(
    url: str,
    settings: WebSearchSettings,
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    data = None
    request_headers = {"Accept": "application/json", **(headers or {})}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_headers["Content-Type"] = "application/json"

    opener = urllib.request.build_opener()
    if settings.proxy:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": settings.proxy, "https": settings.proxy})
        )
    request = urllib.request.Request(
        url,
        data=data,
        headers={"User-Agent": settings.user_agent, **request_headers},
    )
    with opener.open(request, timeout=settings.timeout) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def _normalize_result(item: Dict[str, Any]) -> Dict[str, str]:
    return {
        "title": _clean_text(str(item.get("title", ""))),
        "url": str(item.get("url", item.get("href", ""))).strip(),
        "snippet": _clean_text(str(item.get("snippet", item.get("description", item.get("content", ""))))),
        "source": _clean_text(str(item.get("source", ""))),
    }


def _parse_rss(payload: bytes, limit: int) -> List[Dict[str, str]]:
    root = ET.fromstring(payload)
    results: List[Dict[str, str]] = []
    for item in root.findall("./channel/item"):
        source_node = item.find("source")
        normalized = _normalize_result(
            {
                "title": item.findtext("title", ""),
                "url": item.findtext("link", ""),
                "snippet": item.findtext("description", ""),
                "source": source_node.text if source_node is not None else "",
            }
        )
        if normalized["title"] and normalized["url"]:
            results.append(normalized)
        if len(results) >= limit:
            break
    return results


def _with_site_restrict(query: str, site_restrict: str) -> str:
    domain = str(site_restrict or "").strip()
    if not domain:
        return query
    domain = domain.removeprefix("http://").removeprefix("https://").split("/")[0]
    return f"{query} site:{domain}" if domain else query


def _search_bing(query: str, limit: int, settings: WebSearchSettings) -> List[Dict[str, str]]:
    url = (
        "https://www.bing.com/search?format=rss&mkt=zh-CN&cc=cn&q="
        + urllib.parse.quote_plus(_localized_query(query, settings))
    )
    return _parse_rss(_request_bytes(url, settings), limit)


def _search_duckduckgo(query: str, limit: int, settings: WebSearchSettings) -> List[Dict[str, str]]:
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise RuntimeError('DuckDuckGo search requires the "ddgs" package') from exc

    search = DDGS(proxy=settings.proxy or None, timeout=settings.timeout)
    raw_results = search.text(
        _localized_query(query, settings),
        region=_search_region(query, settings),
        max_results=limit,
    )
    results: List[Dict[str, str]] = []
    for item in raw_results or []:
        normalized = _normalize_result(
            {
                "title": item.get("title", ""),
                "url": item.get("url", item.get("href", "")),
                "snippet": item.get("body", item.get("content", "")),
                "source": item.get("source", "DuckDuckGo"),
            }
        )
        if normalized["title"] and normalized["url"]:
            results.append(normalized)
        if len(results) >= limit:
            break
    return results


def _search_brave(query: str, limit: int, settings: WebSearchSettings) -> List[Dict[str, str]]:
    params = {
        "q": query,
        "count": str(limit),
    }
    url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode(params)
    data = _request_json(
        url,
        settings,
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": _provider_api_key("brave", settings),
        },
    )
    return [
        _normalize_result(item)
        for item in data.get("web", {}).get("results", [])[:limit]
        if isinstance(item, dict)
    ]


def _search_tavily(query: str, limit: int, settings: WebSearchSettings) -> List[Dict[str, str]]:
    payload = {
        "api_key": _provider_api_key("tavily", settings),
        "query": query,
        "max_results": limit,
        "topic": "general",
        "include_answer": False,
        "include_raw_content": False,
    }
    data = _request_json("https://api.tavily.com/search", settings, payload=payload)
    return [
        _normalize_result(item)
        for item in data.get("results", [])[:limit]
        if isinstance(item, dict)
    ]


def _search_searxng(query: str, limit: int, settings: WebSearchSettings) -> List[Dict[str, str]]:
    params = {
        "q": query,
        "format": "json",
        "categories": "general",
    }
    url = settings.base_url.rstrip("/") + "/search?" + urllib.parse.urlencode(params)
    data = _request_json(url, settings)
    return [
        _normalize_result(item)
        for item in data.get("results", [])[:limit]
        if isinstance(item, dict)
    ]


class BaiduWebSearchTool:
    """CCoder-style configurable web search tool.

    The class name is kept for backward compatibility with existing CCare agents.
    Internally it no longer scrapes Baidu; it uses the CCoder provider chain:
    Brave, Tavily, SearXNG, DuckDuckGo, then Bing RSS fallback.
    """

    name = "web_search"
    description = "联网检索中文网页，为症状病因、疾病方向和本地医院建议补充可核验线索。"
    parameters: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "检索关键词，应包含主要症状、地区或需要核验的医学问题。",
            },
            "top_k": {
                "type": "integer",
                "description": "返回结果数量，范围 1-10。",
                "minimum": 1,
                "maximum": 10,
            },
            "site_restrict": {
                "type": "string",
                "description": "可选站点限制，例如 hospital.com 或 gov.cn。",
            },
        },
        "required": ["query"],
    }

    def __init__(self, config: Optional[BaiduSearchConfig] = None):
        self.config = config or get_baidu_search_config()

    @property
    def settings(self) -> WebSearchSettings:
        return WebSearchSettings.from_env(self.config)

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def provider_chain(self) -> List[str]:
        return _provider_chain(self.settings)

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        site_restrict: str = "",
        *,
        accept_result: Optional[Callable[[WebSearchResult], bool]] = None,
    ) -> List[WebSearchResult]:
        query_text = _with_site_restrict(str(query or "").strip(), site_restrict)
        if not query_text:
            return []
        if not self.enabled:
            logger.debug("Web search is disabled.")
            return []

        settings = self.settings
        result_limit = max(1, min(10, int(top_k or settings.max_results)))
        searchers = {
            "bing": _search_bing,
            "duckduckgo": _search_duckduckgo,
            "brave": _search_brave,
            "tavily": _search_tavily,
            "searxng": _search_searxng,
        }

        attempt_notes: List[str] = []
        for provider in _provider_chain(settings):
            searcher = searchers.get(provider)
            if searcher is None:
                attempt_notes.append(f"{provider} unavailable")
                continue
            try:
                log_agent_action("WebSearchTool", provider, query_text[:80])
                raw_results = searcher(query_text, result_limit, settings)
            except Exception as exc:
                attempt_notes.append(f"{provider} failed: {exc}")
                logger.warning("Web search provider=%s failed for query=%s: %s", provider, query_text, exc)
                continue

            results = self._to_results(raw_results, query_text, provider, result_limit)
            if accept_result is not None:
                results = [result for result in results if accept_result(result)]
            if results:
                preview = deduplicate([result.title for result in results[:2] if result.title])
                if preview:
                    log_detail(f"网页结果({provider}): {'；'.join(preview)}")
                logger.info("Web search provider=%s returned %s results for query=%s", provider, len(results), query_text)
                return results
            attempt_notes.append(f"{provider} returned no results")

        logger.warning(
            "No web search results for query=%s; attempted=%s",
            query_text,
            "; ".join(attempt_notes) or "none",
        )
        return []

    # ── 中文查询通用词：需要从相关性检查中排除 ──
    _QUERY_STOP_WORDS = {
        "可能", "原因", "常见", "疾病", "病因", "症状", "相关", "什么", "怎么",
        "如何", "治疗", "检查", "诊断", "建议", "注意", "应该", "需要", "该",
        "和", "的", "了", "是", "在", "有", "不", "也", "都", "很", "吗", "呢",
        "中国", "百度", "搜索", "查询", "1", "2", "3", "4", "5",
    }

    @classmethod
    def _extract_query_keywords(cls, query: str) -> List[str]:
        """从查询中提取有意义的关键词，排除通用词。"""
        tokens = re.split(r"[\s,，、；;]+", str(query or "").strip())
        keywords: List[str] = []
        for token in tokens:
            stripped = token.strip()
            if not stripped or stripped in cls._QUERY_STOP_WORDS:
                continue
            if len(stripped) <= 1:
                continue
            keywords.append(stripped)
        return keywords

    @classmethod
    def _result_relevant(cls, result: Dict[str, str], keywords: List[str]) -> bool:
        """结果标题或摘要中至少命中一个查询关键词。"""
        if not keywords:
            return True
        haystack = normalize_text(
            f"{result.get('title', '')} {result.get('snippet', '')}"
        )
        if not haystack:
            return False
        return any(
            normalize_text(keyword) and normalize_text(keyword) in haystack
            for keyword in keywords
        )

    @staticmethod
    def _to_results(
        raw_results: List[Dict[str, str]],
        query: str,
        provider: str,
        limit: int,
    ) -> List[WebSearchResult]:
        deduped: List[WebSearchResult] = []
        seen = set()
        for item in raw_results:
            title = item.get("title", "").strip()
            link = item.get("url", "").strip()
            snippet = item.get("snippet", "").strip()
            key = (link or title).lower()
            if not title or not link or key in seen:
                continue
            seen.add(key)
            deduped.append(
                WebSearchResult(
                    title=title,
                    link=link,
                    snippet=snippet[:280],
                    display_link=_display_link(link),
                    query=query,
                    provider=provider,
                )
            )
            if len(deduped) >= limit:
                break

        # ── 相关性过滤：仅保留命中查询关键词的结果 ──
        keywords = BaiduWebSearchTool._extract_query_keywords(query)
        if keywords and len(deduped) > 1:
            relevant = [
                r for r in deduped
                if BaiduWebSearchTool._result_relevant(
                    {"title": r.title, "snippet": r.snippet}, keywords
                )
            ]
            if relevant:
                return relevant[:limit]
            # 全被过滤则保留原始结果（避免返回空列表）

        return deduped

    def snippets(
        self,
        query: str,
        top_k: Optional[int] = None,
        site_restrict: str = "",
    ) -> List[str]:
        return [item.as_evidence() for item in self.search(query, top_k=top_k, site_restrict=site_restrict)]

    def schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def execute(
        self,
        query: str,
        top_k: Optional[int] = None,
        site_restrict: str = "",
    ) -> str:
        results = self.search(query, top_k=top_k, site_restrict=site_restrict)
        payload = {
            "enabled": self.enabled,
            "provider_chain": self.provider_chain,
            "query": query,
            "results": [
                {
                    "title": item.title,
                    "link": item.link,
                    "snippet": item.snippet,
                    "display_link": item.display_link,
                    "provider": item.provider,
                }
                for item in results
            ],
        }
        return json.dumps(payload, ensure_ascii=False)


# Backward-compatible aliases so existing call sites continue to work.
WebSearchTool = BaiduWebSearchTool
GoogleProgrammableSearchTool = BaiduWebSearchTool
