from types import SimpleNamespace

from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.local_script_runner import LocalScriptRunner

from backend.supabase_auth_store import VerificationConsumption, VerificationIssue


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def test_unconfigured_web_image_shows_login_without_collecting_credentials(monkeypatch):
    monkeypatch.setenv("CCARE_ENV", "development")
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "")
    app = AppTest.from_file("app.py").run(timeout=30)
    assert not app.exception
    assert app.text_input(key="auth_email_input").disabled
    assert app.text_input(key="auth_code_input").disabled
    assert _button(app, "验证并登录").disabled
    assert _button(app, "获取验证码").disabled
    assert any("DEPLOYMENT.md" in item.value for item in app.info)


def test_email_code_login_unlocks_the_application(monkeypatch) -> None:
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    delivered = {}
    stored = {}
    runners = []
    verification_attempts = []
    status_paths = []
    audit_events = []

    class CapturingRunner(LocalScriptRunner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            runners.append(self)

    monkeypatch.setattr("streamlit.testing.v1.app_test.LocalScriptRunner", CapturingRunner)

    class FakeStore:
        def issue(self, *, email, challenge_id, code_digest, **_kwargs):
            # The form and sending status must reach the browser before any network I/O.
            paths = [(tuple(msg.metadata.delta_path), msg.delta.new_element) for msg in runners[-1].forward_msgs()
                     if msg.HasField("delta") and msg.delta.HasField("new_element")]
            login = next(path for path, element in paths if element.button.label == "验证并登录")
            status = next(path for path, element in paths if "正在向邮箱发送验证码" in element.alert.body)
            consent = next(path for path, element in paths if element.checkbox.label == "同意服务协议与隐私保护指引")
            assert login < status < consent
            status_paths.append(status)
            stored.update(email=email, challenge_id=challenge_id, code_digest=code_digest)
            return VerificationIssue("ok")

        def consume(self, *, challenge_id, email, code_digest):
            alerts = [
                (tuple(msg.metadata.delta_path), msg.delta.new_element.alert.body)
                for msg in runners[-1].forward_msgs()
                if msg.HasField("delta") and msg.delta.new_element.HasField("alert")
            ]
            assert alerts == [(status_paths[-1], "正在校验验证码，请稍候…")]
            verification_attempts.append(challenge_id)
            if (
                challenge_id == stored.get("challenge_id")
                and email == stored.get("email")
                and code_digest == stored.get("code_digest")
            ):
                return VerificationConsumption("verified")
            return VerificationConsumption("incorrect", 4)

        def latest_challenge_id(self, *, email):
            return stored.get("challenge_id", "") if email == stored.get("email") else ""

        def delete_challenge(self, *, challenge_id):
            if challenge_id == stored.get("challenge_id"):
                stored.clear()

    def fake_deliver(_service, email, code, email_reference) -> None:
        delivered["email"] = email
        delivered["code"] = code
        delivered["reference"] = email_reference

    monkeypatch.setenv("CCARE_EMAIL_WEBHOOK_URL", "")
    monkeypatch.setenv("CCARE_EMAIL_SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("CCARE_EMAIL_SMTP_USERNAME", "no-reply@example.com")
    monkeypatch.setenv("CCARE_EMAIL_SMTP_PASSWORD", "test-only")
    monkeypatch.setenv("CCARE_EMAIL_FROM", "no-reply@example.com")
    monkeypatch.setattr("backend.email_auth.EmailAuthService._deliver", fake_deliver)
    monkeypatch.setattr("backend.email_auth.SupabaseAuthStore", FakeStore)
    monkeypatch.setattr(
        "backend.mobile_sync_server.persist_consent_audit", lambda event, _path: audit_events.append(event)
    )
    app = AppTest.from_file("app.py")
    app.run(timeout=30)

    assert len(app.get("iframe")) == 1
    assert "你的个人健康中枢" not in "\n".join(
        str(item.value) for item in app.markdown
    )
    assert app.text_input(key="auth_email_input")
    assert app.text_input(key="auth_code_input")
    assert _button(app, "获取验证码")
    assert _button(app, "获取验证码").disabled is False
    assert app.checkbox(key="auth_terms_accepted")
    login_button = _button(app, "验证并登录")
    assert login_button.proto.is_form_submitter
    assert _button(app, "获取验证码").proto.form_id == login_button.proto.form_id
    assert app.text_input(key="auth_email_input").proto.form_id == login_button.proto.form_id
    assert app.text_input(key="auth_code_input").proto.form_id == login_button.proto.form_id
    assert app.checkbox(key="auth_terms_accepted").proto.form_id == login_button.proto.form_id
    legal_text = "\n".join(str(item.value) for item in app.markdown)
    assert "验证并登录即表示你已阅读并同意" in legal_text
    assert 'href="?legal=service"' in legal_text
    assert 'href="?legal=privacy"' in legal_text

    app.text_input(key="auth_email_input").set_value("user@example.com")
    _button(app, "获取验证码").click().run(timeout=30)

    assert delivered["email"] == "user@example.com"
    assert len(delivered["code"]) == 6
    assert delivered["reference"]
    sent_message = "验证码已发送至 us***@example.com，5 分钟内有效。"
    assert [item.value for item in app.success] == [sent_message]
    assert not list(app.info)

    app.text_input(key="auth_code_input").set_value(delivered["code"])
    _button(app, "验证并登录").click().run(timeout=30)
    assert any("请先勾选" in item.value for item in app.warning)
    assert not verification_attempts
    assert not list(app.success)
    app.checkbox(key="auth_terms_accepted").check()
    app.text_input(key="auth_email_input").set_value("other@example.com")
    _button(app, "验证并登录").click().run(timeout=30)
    assert [item.value for item in app.error] == ["请先获取验证码"]
    assert not list(app.success)
    app.text_input(key="auth_email_input").set_value("user@example.com")
    wrong_code = "000001" if delivered["code"] == "000000" else "000000"
    app.text_input(key="auth_code_input").set_value(wrong_code)
    _button(app, "验证并登录").click().run(timeout=30)
    assert any("验证码错误" in item.value for item in app.error)
    assert not list(app.info)
    assert not list(app.success)

    # A live session can still hold a delivery produced by the older auth module.
    recipient, delivery, sent_at = app.session_state["auth_pending_delivery"]
    legacy_delivery = SimpleNamespace(
        challenge_id=delivery.challenge_id,
        expires_in_seconds=delivery.expires_in_seconds,
        retry_after_seconds=delivery.retry_after_seconds,
    )
    app.session_state["auth_pending_delivery"] = (recipient, legacy_delivery, sent_at)
    app.run(timeout=30)
    assert not list(app.exception)
    assert [item.value for item in app.success] == [sent_message]

    app.text_input(key="auth_code_input").set_value(delivered["code"])
    _button(app, "验证并登录").click().run(timeout=30)

    assert not list(app.exception)
    assert "Remove user-specific state" not in "\n".join(str(item.value) for item in app.markdown)
    assert app.session_state["authenticated"] is True
    assert app.session_state["auth_email"] == "user@example.com"
    assert app.session_state["active_module"] == "仪表盘"
    assert _button(app, "仪表盘")
    assert [event["event"] for event in audit_events] == ["privacy_consent_accepted"]

    # Start with an authenticated state for navigation assertions. AppTest keeps
    # stale pre-rerun widgets after the login transition in some Streamlit
    # versions, which otherwise makes subsequent clicks target removed inputs.
    signed_in = AppTest.from_file("app.py")
    signed_in.session_state["authenticated"] = True
    signed_in.session_state["auth_email"] = "user@example.com"
    signed_in.session_state["auth_user_key"] = "a" * 20
    signed_in.session_state["auth_terms_accepted"] = True
    signed_in.run(timeout=30)

    assert _button(signed_in, "仪表盘")
    labels = [button.label for button in signed_in.button]
    for module in ("个人实时信息", "病情诊断", "交互对话", "询问记录"):
        assert labels.count(module) == 1

    _button(signed_in, "个人实时信息").click().run(timeout=30)
    assert signed_in.session_state["active_module"] == "个人实时信息"
    info_text = "\n".join(str(item.value) for item in signed_in.info)
    assert "收到 CCare Watch 的运动数据后，Agent 会在这里生成分析。" not in info_text

    _button(signed_in, "退出登录").click().run(timeout=30)

    assert signed_in.session_state["authenticated"] is False
    assert signed_in.text_input(key="auth_email_input")
    assert signed_in.checkbox(key="auth_terms_accepted").value is False
    assert "Remove user-specific state" not in "\n".join(str(item.value) for item in signed_in.markdown)
