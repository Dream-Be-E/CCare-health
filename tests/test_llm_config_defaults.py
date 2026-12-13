import runpy

import pytest

from medical_assistant import config
from medical_assistant.llm_client import TongyiLLMClient


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_deployment_model_settings_use_documented_defaults(monkeypatch, value):
    monkeypatch.setenv("LLM_BASE_URL", value)
    monkeypatch.setenv("LLM_MODEL", value)
    loaded = runpy.run_path(config.__file__)
    settings = loaded["get_tongyi_config"]()
    assert settings.api_url == config.DEFAULT_TONGYI_API_URL
    assert settings.model == config.DEFAULT_TONGYI_MODEL


def test_explicit_empty_endpoint_uses_a_complete_default_url():
    client = TongyiLLMClient(api_key="synthetic-test-key", base_url="", model="")
    assert client.base_url == config.DEFAULT_TONGYI_API_URL
    assert client.model == config.DEFAULT_TONGYI_MODEL


def test_custom_provider_endpoint_and_model_are_preserved(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://provider.example.invalid/v1")
    monkeypatch.setenv("LLM_MODEL", "custom-model")
    loaded = runpy.run_path(config.__file__)
    settings = loaded["get_tongyi_config"]()
    assert settings.api_url == "https://provider.example.invalid/v1"
    assert settings.model == "custom-model"


@pytest.mark.parametrize(("options", "expected"), [
    ({}, 420),
    ({"max_tokens": 64}, 64),
    ({"max_tokens": None}, None),
])
def test_chat_can_leave_token_budget_to_the_provider(monkeypatch, options, expected):
    client = TongyiLLMClient(api_key="synthetic-test-key")
    payloads = []
    monkeypatch.setattr(client, "_send_request", payloads.append)

    client.chat("system", "user", **options)

    payload, = payloads
    if expected is None:
        assert "max_tokens" not in payload
    else:
        assert payload["max_tokens"] == expected


@pytest.mark.parametrize(("model", "url", "supported"), [
    ("glm-5.4", config.DEFAULT_TONGYI_API_URL, True),
    ("ZHIPU/GLM-5.4", config.DEFAULT_TONGYI_API_URL, True),
    ("qwen-plus", config.DEFAULT_TONGYI_API_URL, False),
    ("glm-5.4", "https://provider.example.invalid/v1", False),
])
def test_auxiliary_effort_is_sent_only_to_compatible_provider(monkeypatch, model, url, supported):
    client = TongyiLLMClient(api_key="synthetic-test-key", model=model, base_url=url)
    payloads = []
    monkeypatch.setattr(client, "_send_request", payloads.append)

    client.chat("system", "auxiliary", reasoning_effort="low")
    client.chat("system", "candidates", max_tokens=None)

    auxiliary, candidates = payloads
    assert auxiliary.get("reasoning_effort") == ("low" if supported else None)
    assert "reasoning_effort" not in candidates
    assert "max_tokens" not in candidates


@pytest.mark.parametrize("value", [
    "[API endpoint](https://dashscope.aliyuncs.com/compatible-mode/v1/)",
    "[https://dashscope.aliyuncs.com/compatible-mode/v1/](https://dashscope.aliyuncs.com/compatible-mode/v1/)",
    "'https://dashscope.aliyuncs.com/compatible-mode/v1/'",
])
def test_formatted_endpoint_from_deployment_instructions_is_normalized(monkeypatch, value):
    monkeypatch.setenv("LLM_BASE_URL", value)
    loaded = runpy.run_path(config.__file__)
    settings = loaded["get_tongyi_config"]()
    assert settings.api_url == "https://dashscope.aliyuncs.com/compatible-mode/v1/"
    client = TongyiLLMClient(api_key="synthetic-test-key", base_url=value)
    assert client.base_url == config.DEFAULT_TONGYI_API_URL
