"""Fail-closed checks for a public CCare deployment."""

from __future__ import annotations

import os
from pathlib import Path
from collections.abc import Mapping
from urllib.parse import urlparse


PLACEHOLDER_MARKERS = (
    "replace_with",
    "your_",
    "example.com",
    "待配置",
)


def _value(env: Mapping[str, str], key: str) -> str:
    return str(env.get(key, "") or "").strip()


def _is_placeholder(value: str) -> bool:
    lowered = value.casefold()
    return not value or any(marker in lowered for marker in PLACEHOLDER_MARKERS)


def _is_https_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme == "https" and bool(parsed.netloc)


def production_readiness_errors(
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Return safe configuration errors; never include secret values."""
    values = os.environ if env is None else env
    if _value(values, "CCARE_ENV").casefold() not in {"production", "prod"}:
        return []

    errors: list[str] = []

    auth_secret = _value(values, "CCARE_AUTH_SECRET")
    if len(auth_secret) < 32 or _is_placeholder(auth_secret):
        errors.append("CCARE_AUTH_SECRET 必须是至少 32 字符的生产随机密钥")

    email_webhook_url = _value(values, "CCARE_EMAIL_WEBHOOK_URL")
    email_webhook_token = _value(values, "CCARE_EMAIL_WEBHOOK_TOKEN")
    smtp_fields = {
        "CCARE_EMAIL_SMTP_HOST": "SMTP 主机",
        "CCARE_EMAIL_SMTP_USERNAME": "SMTP 用户名",
        "CCARE_EMAIL_SMTP_PASSWORD": "SMTP 密码或授权码",
        "CCARE_EMAIL_FROM": "发件人地址",
    }
    smtp_configured = all(not _is_placeholder(_value(values, key)) for key in smtp_fields)
    webhook_configured = (
        _is_https_url(email_webhook_url)
        and not _is_placeholder(email_webhook_url)
        and not _is_placeholder(email_webhook_token)
    )
    if not (webhook_configured or smtp_configured):
        errors.append(
            "必须配置真实邮件发送服务：CCARE_EMAIL_WEBHOOK_URL/TOKEN 或完整 SMTP 配置"
        )

    url_fields = {
        "SUPABASE_URL": "Supabase 验证码数据库地址",
        "CCARE_PRIVACY_POLICY_URL": "隐私政策地址",
        "CCARE_USER_AGREEMENT_URL": "用户协议地址",
        "CCARE_AUDIT_WEBHOOK_URL": "授权审计持久化接口",
    }
    for key, label in url_fields.items():
        value = _value(values, key)
        if not _is_https_url(value) or _is_placeholder(value):
            errors.append(f"{key} 必须配置为真实 HTTPS {label}")

    sync_enabled = values.get("CCARE_SYNC_ENABLED", "0").strip().casefold() not in {
        "0",
        "false",
        "no",
        "off",
    }
    if sync_enabled:
        sync_secret = _value(values, "CCARE_SYNC_TOKEN")
        if len(sync_secret) < 32 or _is_placeholder(sync_secret):
            errors.append("启用手机同步时 CCARE_SYNC_TOKEN 必须是至少 32 字符的生产随机密钥")
        sync_public_url = _value(values, "CCARE_SYNC_PUBLIC_URL")
        if not _is_https_url(sync_public_url) or _is_placeholder(sync_public_url):
            errors.append("启用手机同步时 CCARE_SYNC_PUBLIC_URL 必须配置为真实 HTTPS 地址")

    if _value(values, "CCARE_OBSIDIAN_TRANSPORT").casefold() == "bridge":
        if not sync_enabled:
            errors.append("Obsidian 远程连接需要启用同进程同步接收服务")
        public = urlparse(_value(values, "CCARE_SYNC_PUBLIC_URL"))
        if (public.scheme != "https" or not public.hostname or public.username or public.password
                or public.path not in {"", "/"} or public.query or public.fragment):
            errors.append("Obsidian 远程连接需要 HTTPS 服务器根地址")

    required_metadata = {
        "SUPABASE_SERVICE_ROLE_KEY": "Supabase 服务端密钥",
        "CCARE_AUDIT_WEBHOOK_TOKEN": "授权审计接口鉴权令牌",
        "CCARE_DEVELOPER_NAME": "开发者法定主体名称",
        "CCARE_PRIVACY_CONTACT": "隐私权利联系邮箱",
        "CCARE_DATA_REGION": "健康数据处理/存储区域",
    }
    for key, label in required_metadata.items():
        if _is_placeholder(_value(values, key)):
            errors.append(f"{key} 必须配置真实{label}")

    privacy_contact = _value(values, "CCARE_PRIVACY_CONTACT")
    if privacy_contact and "@" not in privacy_contact:
        errors.append("CCARE_PRIVACY_CONTACT 必须是可用的联系邮箱")

    cross_border = _value(values, "CCARE_CROSS_BORDER_TRANSFER")
    if cross_border not in {"0", "false", "no", "off"}:
        errors.append(
            "当前版本未实现个人信息跨境传输的单独同意；"
            "CCARE_CROSS_BORDER_TRANSFER 必须显式设为 0"
        )

    llm_key = _value(values, "LLM_API_KEY")
    if llm_key and not _is_placeholder(llm_key):
        llm_url = _value(values, "LLM_BASE_URL")
        if not _is_https_url(llm_url) or _is_placeholder(llm_url):
            errors.append("启用大模型时 LLM_BASE_URL 必须是真实 HTTPS 地址")
        for key, label in {
            "CCARE_LLM_PROVIDER_NAME": "大模型服务商名称",
            "CCARE_LLM_PROCESSING_REGION": "大模型处理区域",
        }.items():
            if _is_placeholder(_value(values, key)):
                errors.append(f"启用大模型时 {key} 必须配置{label}")
        llm_privacy_url = _value(values, "CCARE_LLM_PRIVACY_URL")
        if not _is_https_url(llm_privacy_url) or _is_placeholder(llm_privacy_url):
            errors.append("启用大模型时 CCARE_LLM_PRIVACY_URL 必须配置真实 HTTPS 地址")

    return errors


def main() -> None:
    # Loading a local .env here makes the documented preflight command behave
    # the same way as app.py. Cloud platforms still inject real environment
    # variables, which take precedence because load_dotenv does not override.
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    except ImportError:
        pass
    errors = production_readiness_errors()
    if errors:
        print("CCare production readiness: FAILED")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print("CCare production readiness: PASSED")


if __name__ == "__main__":
    main()
