import base64
import json
import logging
import time
from typing import Any, Dict, Generator, List, Optional
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from .config import get_tongyi_config

logger = logging.getLogger(__name__)

class TongyiLLMClient:
    """Tongyi (DashScope) OpenAI-compatible client with safe fallback and retry."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: int = 60,
    ):
        config = get_tongyi_config(
            api_key=api_key,
            api_url=base_url,
            model=model,
            timeout_seconds=timeout_seconds,
        )
        self.api_key = config.api_key
        self.model = config.model
        self.base_url = config.api_url
        # Auto-append /chat/completions if missing
        if not self.base_url.rstrip("/").endswith("/chat/completions"):
            self.base_url = self.base_url.rstrip("/") + "/chat/completions"
        self.timeout_seconds = max(config.timeout_seconds, 30)
        self.enabled = config.enabled
        # Retry config
        self.default_temperature = config.temperature
        self.max_retries = config.max_retries
        self.initial_retry_delay = config.initial_retry_delay
        self.max_retry_delay = config.max_retry_delay

    @staticmethod
    def _normalize_content(content: Any) -> str:
        if isinstance(content, str):
            return content.strip()

        # Some compatible providers may return structured blocks.
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(part.strip() for part in parts if part and part.strip())

        return str(content or "").strip()

    def _send_request(
        self, payload: Dict[str, Any], *, single_attempt_timeout: Optional[float] = None
    ) -> Optional[str]:
        """Send a JSON payload to the LLM endpoint with retry + exponential backoff.

        Returns the normalized text content on success, or None if all retries fail.
        """
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        delay = self.initial_retry_delay

        # Extraction has its own budget. Never mutate the shared client's limits.
        retries = self.max_retries if single_attempt_timeout is None else 0
        timeout = self.timeout_seconds if single_attempt_timeout is None else single_attempt_timeout
        for attempt in range(1, retries + 2):
            try:
                request = Request(
                    self.base_url,
                    data=body,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urlopen(request, timeout=timeout) as response:
                    raw = response.read().decode("utf-8", errors="ignore")
                data = json.loads(raw)

                choices = data.get("choices", [])
                if not choices:
                    logger.warning(
                        "Tongyi LLM returned empty choices (attempt %d/%d)",
                        attempt,
                        retries + 1,
                    )
                    return None

                message = choices[0].get("message", {})
                content = self._normalize_content(message.get("content", ""))
                return content if content else None

            except Exception as exc:
                if single_attempt_timeout is not None:
                    raise
                if attempt > retries:
                    logger.warning(
                        "Tongyi LLM request failed after %d attempts; "
                        "falling back to local reasoning: %s",
                        attempt,
                        exc,
                    )
                    # Surface to stderr so Streamlit terminal can capture it
                    import sys
                    print(
                        f"[CCare LLM] 请求失败 (已重试{attempt}次): {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                    return None

                logger.info(
                    "Tongyi LLM attempt %d/%d failed (retrying in %.1fs): %s",
                    attempt,
                    self.max_retries + 1,
                    delay,
                    exc,
                )
                time.sleep(delay)
                delay = min(delay * 2, self.max_retry_delay)

        return None

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = 420,
        *,
        reasoning_effort: Optional[str] = None,
        single_attempt_timeout: Optional[float] = None,
    ) -> Optional[str]:
        if not self.enabled:
            logger.debug("Tongyi LLM is disabled because no API key is configured.")
            import sys
            print(
                "[CCare LLM] 未启用：未配置 LLM_API_KEY 环境变量，使用本地兜底推理。",
                file=sys.stderr,
            )
            return None

        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": (
                temperature
                if temperature is not None
                else self.default_temperature
            ),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if (
            reasoning_effort is not None
            and self.model.casefold().removeprefix("zhipu/") == "glm-5.4"
            and urlsplit(self.base_url).hostname == "dashscope.aliyuncs.com"
        ):
            payload["reasoning_effort"] = reasoning_effort

        if single_attempt_timeout is not None:
            return self._send_request(payload, single_attempt_timeout=single_attempt_timeout)
        return self._send_request(payload)

    def chat_multimodal(
        self,
        system_prompt: str,
        user_text: str,
        images: Optional[List[bytes]] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 520,
        *,
        single_attempt_timeout: Optional[float] = None,
    ) -> Optional[str]:
        """Send a multimodal request with optional images (Qwen-VL / DashScope).

        Images are encoded as base64 data URIs inline in the user message content array.
        Falls back to plain chat() if no images are provided.
        """
        if not self.enabled:
            return None

        if not images:
            return self.chat(
                system_prompt=system_prompt,
                user_prompt=user_text,
                temperature=temperature,
                max_tokens=max_tokens,
                single_attempt_timeout=single_attempt_timeout,
            )

        # Build OpenAI-compatible vision content array
        content_parts: List[Dict[str, Any]] = [
            {"type": "text", "text": user_text},
        ]
        for img_bytes in images:
            b64 = base64.b64encode(img_bytes).decode("ascii")
            # Detect MIME type from magic bytes
            if img_bytes[:4] == b"\x89PNG":
                mime = "image/png"
            elif img_bytes[:2] == b"\xff\xd8":
                mime = "image/jpeg"
            elif img_bytes[:4] == b"RIFF":
                mime = "image/webp"
            else:
                mime = "image/png"  # fallback
            content_parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            })

        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": (
                temperature
                if temperature is not None
                else self.default_temperature
            ),
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content_parts},
            ],
        }

        if single_attempt_timeout is not None:
            return self._send_request(payload, single_attempt_timeout=single_attempt_timeout)
        return self._send_request(payload)

    def chat_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = 420,
    ) -> Generator[str, None, None]:
        """Streaming chat — yields tokens as they arrive via SSE.

        Falls back to chunked pseudo-streaming if the API doesn't support SSE.
        """
        if not self.enabled:
            return

        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": (
                temperature
                if temperature is not None
                else self.default_temperature
            ),
            "stream": True,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        delay = self.initial_retry_delay

        for attempt in range(1, self.max_retries + 2):
            received_token = False
            try:
                request = Request(
                    self.base_url,
                    data=body,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream",
                    },
                    method="POST",
                )
                with urlopen(request, timeout=self.timeout_seconds) as response:
                    # Some compatible endpoints ignore stream=True and return
                    # one ordinary completion. Reuse it without a second call.
                    if "application/json" in getattr(response, "headers", {}).get("Content-Type", ""):
                        choices = json.load(response).get("choices") or []
                        if choices:
                            content = self._normalize_content(choices[0].get("message", {}).get("content"))
                            if content:
                                yield content
                                return
                        break
                    for line_bytes in response:
                        line = line_bytes.decode("utf-8", errors="ignore").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_part = line[len("data:"):].strip()
                        if data_part == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_part)
                            choices = chunk.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                token = delta.get("content", "")
                                if isinstance(token, list):
                                    token = "".join(
                                        str(item.get("text", ""))
                                        for item in token
                                        if isinstance(item, dict) and item.get("type") == "text"
                                    )
                                elif not isinstance(token, str):
                                    token = str(token or "")
                                if token:
                                    received_token = True
                                    yield token
                        except json.JSONDecodeError:
                            continue
                if received_token:
                    return  # success — stream completed
                logger.warning(
                    "Tongyi streaming response contained no SSE content; "
                    "falling back to a non-streaming request"
                )
                break

            except Exception as exc:
                # Retrying after delivery would append a second answer to a
                # partial one. The caller owns discarding that preview.
                if received_token:
                    raise
                if attempt > self.max_retries:
                    logger.warning(
                        "Tongyi streaming failed after %d attempts: %s",
                        attempt,
                        exc,
                    )
                    break
                logger.info(
                    "Tongyi streaming attempt %d/%d failed (retrying in %.1fs): %s",
                    attempt,
                    self.max_retries + 1,
                    delay,
                    exc,
                )
                time.sleep(delay)
                delay = min(delay * 2, self.max_retry_delay)

        # Fallback: non-streaming → yield text in chunks (pseudo-streaming)
        fallback_payload = dict(payload)
        fallback_payload["stream"] = False
        full_text = self._send_request(fallback_payload)
        if full_text:
            chunk_size = 12
            for i in range(0, len(full_text), chunk_size):
                yield full_text[i : i + chunk_size]
