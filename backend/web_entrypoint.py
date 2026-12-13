"""Start Streamlit and the mobile receiver in the same process."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from streamlit.web import cli

from .production_readiness import production_readiness_errors


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    errors = production_readiness_errors()
    if errors:
        raise SystemExit("CCare production readiness: FAILED\n" + "\n".join(errors))

    sync_enabled = os.getenv("CCARE_SYNC_ENABLED", "0").strip().casefold() not in {
        "0", "false", "no", "off",
    }
    if sync_enabled:
        from .mobile_sync_server import (
            PAIRING_GENERATION_PATH,
            ensure_background_server,
            load_or_create_pairing_code,
        )

        runtime_dir = PAIRING_GENERATION_PATH.parent
        runtime_dir.mkdir(parents=True, exist_ok=True)
        if not os.access(runtime_dir, os.W_OK):
            raise SystemExit(f"CCare runtime directory is not writable: {runtime_dir}")
        host = os.getenv("CCARE_SYNC_HOST", "0.0.0.0").strip() or "0.0.0.0"
        port = int(os.getenv("CCARE_SYNC_PORT", "8765"))
        if not 1 <= port <= 65535:
            raise SystemExit("CCARE_SYNC_PORT must be between 1 and 65535")
        ensure_background_server(host, port, load_or_create_pairing_code())

    cli.main(
        args=[
            "run", "app.py",
            "--server.address=0.0.0.0",
            f"--server.port={os.getenv('PORT', '8080')}",
            "--server.headless=true",
            "--server.enableCORS=true",
            "--server.enableXsrfProtection=true",
            "--server.fileWatcherType=none",
        ],
        standalone_mode=False,
    )


if __name__ == "__main__":
    main()
