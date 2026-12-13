from pathlib import Path

import pytest

from backend.prepare_streamlit_frontend import FAVICON, prepare_streamlit_frontend


@pytest.mark.parametrize("favicon_href", ["./favicon.png", "/favicon.png"])
def test_entry_page_uses_ccare_icon_and_hides_only_startup_ui(
    tmp_path: Path, favicon_href: str
) -> None:
    index = tmp_path / "index.html"
    bundle = '<script type="module" src="./static/js/index.js"></script>'
    index.write_text(
        f'<head><link rel="shortcut icon" href="{favicon_href}">'
        f"<title>Streamlit</title>{bundle}</head><body><div id=\"root\"></div></body>",
        encoding="utf-8",
    )

    prepare_streamlit_frontend(tmp_path)

    page = index.read_text(encoding="utf-8")
    head, _, body = page.partition("</head>")
    assert '<link rel="shortcut icon" href="./ccare-favicon.png">' in head
    assert "<title>CCare Assistant</title>" in head
    assert 'id="ccare-startup"' in head
    assert '[data-testid="stAppSkeleton"]' in head
    assert bundle in head
    assert body == '<body><div id="root"></div></body>'
    assert (tmp_path / "ccare-favicon.png").read_bytes() == FAVICON.read_bytes()
    assert (tmp_path / "favicon.png").read_bytes() == FAVICON.read_bytes()

    prepare_streamlit_frontend(tmp_path)
    assert index.read_text(encoding="utf-8") == page
