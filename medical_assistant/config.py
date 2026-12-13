import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"

DEFAULT_TONGYI_API_URL = (
    "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
)
DEFAULT_TONGYI_MODEL = "qwen-plus"
DEFAULT_BAIDU_SEARCH_URL = "https://www.baidu.com/s"


def load_env_file(env_path: Path = ENV_FILE) -> None:
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _normalize_api_url(value: Optional[str]) -> str:
    """Accept plain endpoints and links copied from formatted setup instructions."""
    endpoint = str(value or "").strip().strip("\"'`").strip()
    markdown = re.fullmatch(r"\[[^\]\r\n]*\]\((https?://[^\s()]+)\)", endpoint)
    if markdown:
        endpoint = markdown.group(1)
    return endpoint or DEFAULT_TONGYI_API_URL


load_env_file()


LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

TONGYI_API_KEY = str(os.getenv("LLM_API_KEY", "")).strip()
TONGYI_API_URL = _normalize_api_url(os.getenv("LLM_BASE_URL", DEFAULT_TONGYI_API_URL))
TONGYI_MODEL = str(os.getenv("LLM_MODEL", DEFAULT_TONGYI_MODEL)).strip() or DEFAULT_TONGYI_MODEL
TONGYI_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2") or "0.2")
TONGYI_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT", "45") or "45")
try:
    PHENOTYPE_TIMEOUT_SECONDS = float(os.getenv("CCARE_PHENOTYPE_TIMEOUT_SECONDS", "8"))
except ValueError:
    PHENOTYPE_TIMEOUT_SECONDS = 8.0
TONGYI_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2") or "2")
TONGYI_INITIAL_RETRY_DELAY = float(
    os.getenv("LLM_INITIAL_RETRY_DELAY", "1.0") or "1.0"
)
TONGYI_MAX_RETRY_DELAY = float(
    os.getenv("LLM_MAX_RETRY_DELAY", "60.0") or "60.0"
)
ENABLE_WEB_SEARCH = os.getenv("ENABLE_WEB_SEARCH", "1") != "0"
BAIDU_SEARCH_URL = str(
    os.getenv("BAIDU_SEARCH_URL", DEFAULT_BAIDU_SEARCH_URL)
).strip()
BAIDU_SEARCH_TIMEOUT_SECONDS = int(os.getenv("BAIDU_SEARCH_TIMEOUT_SECONDS", "8") or "8")
BAIDU_SEARCH_DEFAULT_RESULTS = int(os.getenv("BAIDU_SEARCH_DEFAULT_RESULTS", "4") or "4")


@dataclass(frozen=True)
class TongyiConfig:
    api_key: str
    api_url: str
    model: str
    timeout_seconds: int = 12
    temperature: float = 0.2
    max_retries: int = 3
    initial_retry_delay: float = 1.0
    max_retry_delay: float = 60.0

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)


def get_tongyi_config(
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
    model: Optional[str] = None,
    timeout_seconds: Optional[int] = None,
    temperature: Optional[float] = None,
    max_retries: Optional[int] = None,
    initial_retry_delay: Optional[float] = None,
    max_retry_delay: Optional[float] = None,
) -> TongyiConfig:
    return TongyiConfig(
        api_key=str(api_key if api_key is not None else TONGYI_API_KEY).strip(),
        api_url=_normalize_api_url(api_url if api_url is not None else TONGYI_API_URL),
        model=str(model if model is not None else TONGYI_MODEL).strip() or DEFAULT_TONGYI_MODEL,
        timeout_seconds=timeout_seconds if timeout_seconds is not None else TONGYI_TIMEOUT_SECONDS,
        temperature=temperature if temperature is not None else TONGYI_TEMPERATURE,
        max_retries=max_retries if max_retries is not None else TONGYI_MAX_RETRIES,
        initial_retry_delay=initial_retry_delay if initial_retry_delay is not None else TONGYI_INITIAL_RETRY_DELAY,
        max_retry_delay=max_retry_delay if max_retry_delay is not None else TONGYI_MAX_RETRY_DELAY,
    )


@dataclass(frozen=True)
class BaiduSearchConfig:
    enabled_flag: bool
    search_url: str
    timeout_seconds: int = 8
    default_results: int = 4

    @property
    def enabled(self) -> bool:
        return self.enabled_flag and bool(self.search_url)


def get_baidu_search_config(
    enabled: Optional[bool] = None,
    search_url: Optional[str] = None,
    timeout_seconds: Optional[int] = None,
    default_results: Optional[int] = None,
) -> BaiduSearchConfig:
    return BaiduSearchConfig(
        enabled_flag=ENABLE_WEB_SEARCH if enabled is None else bool(enabled),
        search_url=str(search_url if search_url is not None else BAIDU_SEARCH_URL).strip(),
        timeout_seconds=max(
            3,
            int(
                BAIDU_SEARCH_TIMEOUT_SECONDS
                if timeout_seconds is None
                else timeout_seconds
            ),
        ),
        default_results=max(
            1,
            min(
                10,
                int(
                    BAIDU_SEARCH_DEFAULT_RESULTS
                    if default_results is None
                    else default_results
                ),
            ),
        ),
    )
