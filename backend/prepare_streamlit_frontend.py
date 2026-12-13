"""Prepare the HTML that Streamlit serves before running app.py."""

from pathlib import Path
import re


FAVICON = Path(__file__).resolve().parents[1] / "assets" / "ccare-favicon.png"
STARTUP_STYLE = """<style id="ccare-startup">
  html { background-color: #f6f7f8; color-scheme: light; }
  [data-testid="stAppSkeleton"],
  [data-testid="stStatusWidget"]:has([data-testid="stStatusWidgetRunningIcon"]) {
    display: none !important;
  }
</style>"""


def prepare_streamlit_frontend(static_dir: Path) -> None:
    index = static_dir / "index.html"
    page = index.read_text(encoding="utf-8")
    icon_href = f'href="./{FAVICON.name}"'
    page = re.sub(r'href="(?:\./|/)?favicon\.png"', icon_href, page)
    page = page.replace("<title>Streamlit</title>", "<title>CCare Assistant</title>")
    head, closing_tag, body = page.partition("</head>")
    if icon_href not in head or not closing_tag:
        raise ValueError("Unrecognized Streamlit entry HTML")

    head = re.sub(r'<style id="ccare-startup">.*?</style>', "", head, flags=re.DOTALL)
    page = f"{head.rstrip()}\n  {STARTUP_STYLE}\n  {closing_tag}{body}"

    icon = FAVICON.read_bytes()
    (static_dir / FAVICON.name).write_bytes(icon)
    (static_dir / "favicon.png").write_bytes(icon)
    index.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    from streamlit.file_util import get_static_dir

    prepare_streamlit_frontend(Path(get_static_dir()))
