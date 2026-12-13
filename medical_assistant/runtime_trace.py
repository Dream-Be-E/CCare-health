import logging
import socket
import sys
from typing import Optional, Tuple


LOGGER_NAME = "ccare"
SEPARATOR = "=" * 60


def configure_runtime_logger(level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s - rarepath - %(levelname)s - %(message)s")
        )
        logger.addHandler(handler)

    return logger


def get_runtime_logger() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        return configure_runtime_logger()
    return logger


def _cli_flag_value(flag: str, default: str) -> str:
    prefix = f"{flag}="
    for index, arg in enumerate(sys.argv):
        if arg == flag and index + 1 < len(sys.argv):
            return str(sys.argv[index + 1]).strip()
        if arg.startswith(prefix):
            return str(arg.split("=", 1)[1]).strip()
    return default


def _lan_ip() -> str:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("8.8.8.8", 80))
        return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        probe.close()


def detect_bind_urls() -> Tuple[str, Optional[str]]:
    host = _cli_flag_value("--host", "127.0.0.1") or "127.0.0.1"
    port = _cli_flag_value("--port", "8000") or "8000"

    if host in {"0.0.0.0", "::"}:
        local_url = f"http://127.0.0.1:{port}"
        network_url = f"http://{_lan_ip()}:{port}"
        return local_url, network_url

    if host in {"127.0.0.1", "localhost"}:
        return f"http://{host}:{port}", None

    return f"http://{host}:{port}", f"http://{host}:{port}"


def _console_line(text: str = "") -> None:
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        # Windows GBK encoding fallback — strip non-ASCII
        safe = text.encode("ascii", errors="replace").decode("ascii")
        print(safe, flush=True)


def show_startup_banner(app_name: str = "Medical Assistant AI") -> None:
    local_url, network_url = detect_bind_urls()

    _console_line("")
    _console_line(f"🩺 {app_name} - 正在启动综合诊断流程...")
    _console_line(SEPARATOR)
    _console_line(f"Local URL  : {local_url}")
    if network_url and network_url != local_url:
        _console_line(f"Network URL: {network_url}")
    _console_line(SEPARATOR)


def announce_step(step_no: int, title: str, icon: str = "📋") -> None:
    _console_line("")
    _console_line(f"{icon} 第 {step_no} 步: {title}")


def log_agent_action(agent: str, action: str, detail: Optional[str] = None) -> None:
    message = f"Agent: {agent} | 动作: {action}"
    if detail:
        message = f"{message} | {detail}"
    get_runtime_logger().info(message)


def log_detail(detail: str, prefix: str = "└─") -> None:
    _console_line(f"   {prefix} {detail}")


def announce_completion(summary: str) -> None:
    _console_line("")
    _console_line(SEPARATOR)
    _console_line(f"✅ {summary}")
    _console_line(SEPARATOR)
