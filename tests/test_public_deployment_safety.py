from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_health_records_are_not_bridged_through_url_parameters() -> None:
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")

    assert "localStorage" not in app_source
    assert 'st.query_params.get("_lr")' not in app_source
    assert "_render_localstorage_loader" not in app_source


def test_collapsed_sidebar_keeps_a_visible_reopen_control() -> None:
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")

    assert '[data-testid="stExpandSidebarButton"]' in app_source
    assert "pointer-events: auto !important" in app_source
    assert "z-index: 1000001 !important" in app_source


def test_sidebar_starts_collapsed_on_the_login_page() -> None:
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")

    assert 'initial_sidebar_state="collapsed"' in app_source


def test_container_keeps_streamlit_request_protections_enabled(monkeypatch) -> None:
    from backend import web_entrypoint

    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert 'CMD ["python", "-m", "backend.web_entrypoint"]' in dockerfile
    monkeypatch.setenv("CCARE_ENV", "development")
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    monkeypatch.setenv("PORT", "8099")
    invoked = []
    monkeypatch.setattr(web_entrypoint.cli, "main", lambda **kw: invoked.extend(kw["args"]))
    web_entrypoint.main()
    assert invoked[:2] == ["run", "app.py"]
    assert "--server.port=8099" in invoked
    assert "--server.enableCORS=true" in invoked
    assert "--server.enableXsrfProtection=true" in invoked


def test_container_refuses_incomplete_production_config(monkeypatch):
    import pytest
    from backend import web_entrypoint

    monkeypatch.setenv("CCARE_ENV", "production")
    monkeypatch.setenv("CCARE_AUTH_SECRET", "")
    monkeypatch.setattr(web_entrypoint.cli, "main", lambda **kw: pytest.fail("unexpected startup"))
    with pytest.raises(SystemExit, match="CCARE_AUTH_SECRET"):
        web_entrypoint.main()


def test_web_build_excludes_android_signing_material() -> None:
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")

    assert "CCareWatch/" in dockerignore
    assert "**/*.jks" in dockerignore
    assert "**/keystore.properties" in dockerignore
    assert "**/agconnect-services.json" in dockerignore
