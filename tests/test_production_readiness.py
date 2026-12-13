from backend.production_readiness import production_readiness_errors


def valid_environment() -> dict[str, str]:
    return {
        "CCARE_ENV": "production",
        "CCARE_AUTH_SECRET": "a" * 40,
        "SUPABASE_URL": "https://project.supabase.co",
        "SUPABASE_SERVICE_ROLE_KEY": "supabase-server-secret",
        "CCARE_SYNC_ENABLED": "1",
        "CCARE_SYNC_TOKEN": "b" * 40,
        "CCARE_EMAIL_WEBHOOK_URL": "https://email.vendor.cn/send",
        "CCARE_EMAIL_WEBHOOK_TOKEN": "email-secret",
        "CCARE_SYNC_PUBLIC_URL": "https://health.ccare.cn",
        "CCARE_PRIVACY_POLICY_URL": "https://health.ccare.cn/?legal=privacy",
        "CCARE_USER_AGREEMENT_URL": "https://health.ccare.cn/?legal=service",
        "CCARE_AUDIT_WEBHOOK_URL": "https://audit.ccare.cn/events",
        "CCARE_AUDIT_WEBHOOK_TOKEN": "audit-secret",
        "CCARE_DEVELOPER_NAME": "示例健康科技有限公司",
        "CCARE_PRIVACY_CONTACT": "privacy@ccare.cn",
        "CCARE_DATA_REGION": "中国大陆-上海",
        "CCARE_CROSS_BORDER_TRANSFER": "0",
    }


def test_development_environment_is_not_blocked() -> None:
    assert production_readiness_errors({"CCARE_ENV": "development"}) == []


def test_complete_production_environment_passes() -> None:
    assert production_readiness_errors(valid_environment()) == []


def test_production_requires_email_delivery_configuration() -> None:
    env = valid_environment()
    env.pop("CCARE_EMAIL_WEBHOOK_URL")
    env.pop("CCARE_EMAIL_WEBHOOK_TOKEN")

    errors = production_readiness_errors(env)

    assert any("邮件发送服务" in error for error in errors)


def test_production_accepts_complete_smtp_configuration() -> None:
    env = valid_environment()
    env.pop("CCARE_EMAIL_WEBHOOK_URL")
    env.pop("CCARE_EMAIL_WEBHOOK_TOKEN")
    env.update(
        {
            "CCARE_EMAIL_SMTP_HOST": "smtp.mail.example.cn",
            "CCARE_EMAIL_SMTP_USERNAME": "no-reply@example.cn",
            "CCARE_EMAIL_SMTP_PASSWORD": "app-password",
            "CCARE_EMAIL_FROM": "CCare <no-reply@example.cn>",
        }
    )

    assert production_readiness_errors(env) == []


def test_disabled_mobile_sync_does_not_require_public_endpoint_or_secret() -> None:
    env = valid_environment()
    env["CCARE_SYNC_ENABLED"] = "0"
    env.pop("CCARE_SYNC_TOKEN")
    env.pop("CCARE_SYNC_PUBLIC_URL")

    assert production_readiness_errors(env) == []


def test_public_deployment_rejects_cross_border_and_placeholders() -> None:
    env = valid_environment()
    env["CCARE_CROSS_BORDER_TRANSFER"] = "1"
    env["CCARE_DEVELOPER_NAME"] = "your_legal_name"
    errors = production_readiness_errors(env)
    assert any("跨境" in error for error in errors)
    assert any("CCARE_DEVELOPER_NAME" in error for error in errors)


def test_enabled_llm_requires_provider_disclosure() -> None:
    env = valid_environment()
    env["LLM_API_KEY"] = "live-key"
    env["LLM_BASE_URL"] = "http://model.example.net"
    errors = production_readiness_errors(env)
    assert any("LLM_BASE_URL" in error for error in errors)
    assert any("CCARE_LLM_PROVIDER_NAME" in error for error in errors)
    assert any("CCARE_LLM_PROCESSING_REGION" in error for error in errors)
    assert any("CCARE_LLM_PRIVACY_URL" in error for error in errors)
