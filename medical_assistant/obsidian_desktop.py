"""Run on the Obsidian computer: outbound HTTPS only, no listening port.

    python -m medical_assistant.obsidian_desktop --pair downloaded-config.json
    python -m medical_assistant.obsidian_desktop
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import secrets
import threading
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from backend.obsidian_bridge import ALLOWED_OPERATIONS, MAX_MESSAGE_BYTES, TOKEN_RE
from .tools.obsidian import ObsidianError, ObsidianVaultTool


CONFIG_PATH = Path(__file__).absolute().parents[1] / "runtime" / "obsidian-bridge.json"
logger = logging.getLogger(__name__)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def validate_config(config: dict) -> dict:
    if not isinstance(config, dict):
        raise ValueError("连接配置格式无效")
    endpoint = config.get("server", "")
    if not isinstance(endpoint, str):
        raise ValueError("服务器地址无效")
    url = urlsplit(endpoint)
    local_test = url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost", "::1"}
    if ((url.scheme != "https" and not local_test) or not url.hostname
            or url.username or url.password or url.query or url.fragment or url.path not in {"", "/"}):
        raise ValueError("远程连接必须使用 HTTPS 服务器根地址")
    token = config.get("token")
    match = TOKEN_RE.fullmatch(token) if isinstance(token, str) else None
    if not match or config.get("account_key") != match.group(2):
        raise ValueError("连接凭证与账号标识不一致")
    return {"server": endpoint.rstrip("/"), "token": token, "account_key": match.group(2)}


class DesktopConnector:
    def __init__(self, config: dict, tool: ObsidianVaultTool | None = None):
        self.config = validate_config(config)
        self.tool = tool or ObsidianVaultTool()
        if self.tool.config.root != "CCare":
            raise ValueError("远程连接仅支持 CCare 专用目录")
        self.client_id = secrets.token_hex(16)
        self.opener = build_opener(ProxyHandler({}), NoRedirect())
        self.stop = threading.Event()

    def post(self, endpoint: str, payload: dict) -> dict:
        payload = dict(payload, client_id=self.client_id)
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(data) > MAX_MESSAGE_BYTES:
            raise ValueError("连接消息过大")
        request = Request(self.config["server"] + endpoint, data=data, method="POST", headers={
            "Authorization": "Bearer " + self.config["token"], "Content-Type": "application/json",
        })
        with self.opener.open(request, timeout=30) as response:
            raw = response.read(MAX_MESSAGE_BYTES + 1)
        if len(raw) > MAX_MESSAGE_BYTES:
            raise ValueError("服务器返回内容过大")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("服务器返回格式异常")
        return result

    def _allowed_path(self, path: str, *, folder=False, write=False) -> str:
        path = self.tool._scoped(path)
        private = self.tool.path("个人/" + self.config["account_key"])
        medical = self.tool.path("医学知识")
        if write:
            # Remote writes cannot create medical facts, delete notes, target
            # arbitrary files or overwrite user-managed notes.
            if (path == private + "/网页健康摘要.md"
                    or re.fullmatch(re.escape(private) + r"/问询记录/[a-f0-9]{24}\.md", path)):
                return path
        else:
            if ((folder and path in {private, medical}) or path.startswith(private + "/")
                    or path.startswith(medical + "/")):
                return path
        raise ObsidianError("远程操作超出已授权的账号目录")

    def execute(self, request: dict) -> dict:
        try:
            if not isinstance(request, dict) or request.get("operation") not in ALLOWED_OPERATIONS:
                raise ValueError("unsupported")
            op = request["operation"]
            args = request.get("arguments")
            if not isinstance(args, dict):
                raise ValueError("invalid_arguments")
            if op == "status":
                result = self.tool.status()
            elif op == "medical_snapshot":
                paths = self.tool.list_notes(self.tool.path("医学知识"))
                if len(paths) > 100:
                    raise ValueError("too_many_notes")
                result = [{"path": p, "content": self.tool.read_note(self._allowed_path(p))} for p in paths]
            elif op == "list_notes":
                result = self.tool.list_notes(self._allowed_path(args.get("folder"), folder=True))
            elif op == "read_note":
                result = self.tool.read_note(self._allowed_path(args.get("path")))
            elif op == "search_notes":
                query, limit = args.get("query"), args.get("limit", 5)
                if not isinstance(query, str) or type(limit) is not int or not 1 <= limit <= 10:
                    raise ValueError("invalid_search")
                result = self.tool.search_notes(query[:500], self._allowed_path(args.get("folder"), folder=True), limit)
            else:
                path = self._allowed_path(args.get("path"), write=True)
                content, overwrite = args.get("content"), args.get("overwrite", False)
                if not isinstance(content, str) or type(overwrite) is not bool:
                    raise ValueError("invalid_content")
                if overwrite and not path.endswith("/网页健康摘要.md"):
                    raise ValueError("cannot_overwrite_archive")
                result = self.tool.write_note(path, content, overwrite=overwrite)
            reply = {"ok": True, "result": result}
            if len(json.dumps(reply, ensure_ascii=False, allow_nan=False).encode("utf-8")) > MAX_MESSAGE_BYTES:
                raise ValueError("result_too_large")
            return reply
        except (ObsidianError, ValueError, TypeError, KeyError):
            return {"ok": False, "error": "desktop_operation_rejected"}

    def run_once(self) -> None:
        message = self.post("/v1/obsidian/poll", {})
        request = message.get("request")
        if request is None:
            return
        if not isinstance(request, dict) or not re.fullmatch(r"[a-f0-9]{32}", str(request.get("id", ""))):
            raise ValueError("请求标识无效")
        reply = self.execute(request)
        # Results aren't retried or stored on disk: expired requests must not
        # replay an old write into a new session.
        self.post("/v1/obsidian/result", {"request_id": request["id"], "reply": reply})

    def run(self) -> None:
        print("Obsidian 连接程序已启动；保持此程序与 Obsidian 运行。按 Ctrl+C 停止。", flush=True)
        backoff = 1
        while not self.stop.is_set():
            try:
                self.run_once()
                backoff = 1
            except HTTPError as exc:
                if exc.code in {401, 403}:
                    print("连接凭证已失效，请在线上网页重新生成连接配置。", flush=True)
                    return
                logger.warning("服务器暂不可用，将自动重连")
                self.stop.wait(backoff)
                backoff = min(30, backoff * 2)
            except (URLError, OSError, ValueError):
                logger.warning("连接中断，将自动重连")
                self.stop.wait(backoff)
                backoff = min(30, backoff * 2)


def main():
    parser = argparse.ArgumentParser(description="将本机 Obsidian 连接到 CCare 线上账号")
    parser.add_argument("--pair", type=Path, help="网页下载的专用连接配置")
    args = parser.parse_args()
    if args.pair:
        config = validate_config(json.loads(args.pair.read_text(encoding="utf-8-sig")))
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(CONFIG_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(config, output)
        print("连接配置已保存到本机。", flush=True)
    if not CONFIG_PATH.is_file():
        parser.error("请先从线上网页下载连接配置，再使用 --pair 配对")
    connector = DesktopConnector(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    try:
        connector.run()
    except KeyboardInterrupt:
        connector.stop.set()


if __name__ == "__main__":
    main()
