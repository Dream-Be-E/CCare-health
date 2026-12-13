"""Bounded Obsidian tools. All vault I/O goes through the running application.

No note files, intermediate exports or Obsidian metadata databases are opened
by Python. The CLI is an application transport, not a shell for model output.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any


LOCAL_CONFIG = Path(__file__).absolute().parents[2] / "runtime" / "obsidian.json"


class ObsidianError(RuntimeError):
    """A public-safe connection error, without command arguments or note text."""


@dataclass(frozen=True)
class ObsidianConfig:
    enabled: bool = False
    vault: str = ""
    executable: str = ""
    root: str = "CCare"
    timeout: float = 15.0
    cache_seconds: float = 30.0

    @classmethod
    def load(cls) -> "ObsidianConfig":
        settings: dict[str, Any] = {}
        try:
            if LOCAL_CONFIG.is_file():
                value = json.loads(LOCAL_CONFIG.read_text(encoding="utf-8"))
                if isinstance(value, dict):
                    settings = value
        except (OSError, ValueError):
            pass

        def setting(env: str, key: str, default: Any) -> Any:
            return os.environ.get(env, settings.get(key, default))

        return cls(
            enabled=str(setting("CCARE_OBSIDIAN_ENABLED", "enabled", "0")).lower() in {"1", "true"},
            vault=str(setting("CCARE_OBSIDIAN_VAULT", "vault", "")).strip(),
            executable=str(setting("CCARE_OBSIDIAN_CLI", "executable", "")).strip(),
            root=str(setting("CCARE_OBSIDIAN_ROOT", "root", "CCare")).strip(),
            timeout=float(setting("CCARE_OBSIDIAN_TIMEOUT", "timeout", 15)),
            cache_seconds=max(0, float(setting("CCARE_OBSIDIAN_CACHE_SECONDS", "cache_seconds", 30))),
        )


class ObsidianVaultTool:
    """Explicit tools for one configured vault and its CCare subtree only."""

    MAX_NOTE_BYTES = 14_000
    MAX_READ_CHARS = 200_000

    def __init__(self, config: ObsidianConfig | None = None):
        self.config = config or ObsidianConfig.load()
        self._relative_path(self.config.root)

    @property
    def enabled(self) -> bool:
        return self.config.enabled and bool(self.config.vault)

    @staticmethod
    def _relative_path(path: str) -> str:
        if (not isinstance(path, str) or not path or "\\" in path
                or any(ord(c) < 32 for c in path) or any(c in path for c in ':*?"<>|')):
            raise ObsidianError("Obsidian 笔记路径无效")
        parsed = PurePosixPath(path)
        if parsed.is_absolute() or any(p in {"", ".", ".."} for p in path.split("/")):
            raise ObsidianError("Obsidian 笔记路径必须位于 CCare 目录内")
        return path

    def path(self, relative: str) -> str:
        return self._relative_path(f"{self.config.root}/{self._relative_path(relative)}")

    def _scoped(self, path: str) -> str:
        path = self._relative_path(path)
        if not path.startswith(self.config.root + "/"):
            raise ObsidianError("禁止访问 CCare 目录以外的笔记")
        return path

    def _run(self, command: str, *arguments: str) -> str:
        if not self.enabled:
            raise ObsidianError("尚未配置 Obsidian 知识库")
        executable = self.config.executable or shutil.which("Obsidian.com") or shutil.which("obsidian")
        if not executable:
            raise ObsidianError("找不到 Obsidian 命令行，请先在 Obsidian 设置中启用")
        if command not in {"files", "read", "search", "eval", "vault"}:
            raise ObsidianError("不支持的 Obsidian 操作")
        try:
            result = subprocess.run(
                [executable, f"vault={self.config.vault}", command, *arguments],
                shell=False, capture_output=True, encoding="utf-8", errors="replace",
                timeout=self.config.timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            raise ObsidianError("Obsidian 操作超时，请检查应用是否正常运行") from None
        except OSError:
            raise ObsidianError("无法启动 Obsidian 命令行，请检查本机连接配置") from None
        output = result.stdout.strip("\r\n")
        if command == "eval" and output.startswith("=> "):
            output = output[3:]
        if (result.returncode or re.search(r"(?mi)^Error:", output)
                or "unable to find Obsidian" in output):
            raise ObsidianError("Obsidian 操作未完成，请确认应用正在运行且目标库已打开")
        if len(output) > self.MAX_READ_CHARS:
            raise ObsidianError("Obsidian 返回内容超过读取上限")
        return output

    def status(self) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "connected": False, "message": "未启用 Obsidian"}
        try:
            name = self._run("vault", "info=name").strip()
            if name != self.config.vault:
                raise ObsidianError("Obsidian 返回的知识库与配置不一致")
            return {"enabled": True, "connected": True, "vault": name, "root": self.config.root}
        except ObsidianError as exc:
            return {"enabled": True, "connected": False, "message": str(exc)}

    def list_notes(self, folder: str) -> list[str]:
        folder = self._scoped(folder)
        output = self._run("files", f"folder={folder}", "ext=md")
        notes = []
        for line in output.splitlines():
            path = line.strip()
            if not path:
                continue
            self._scoped(path)
            if not path.startswith(folder + "/") or not path.endswith(".md"):
                raise ObsidianError("Obsidian 返回了目标目录以外的笔记")
            notes.append(path)
        return sorted(set(notes))

    def read_note(self, path: str) -> str:
        return self._run("read", f"path={self._scoped(path)}")

    def search_notes(self, query: str, folder: str, limit: int = 5) -> list[dict[str, str]]:
        """Search in a caller-selected scope; ignore any scope supplied in notes."""
        folder = self._scoped(folder)
        terms = re.findall(r"[\w\u4e00-\u9fff]+", str(query))[:8]
        if not terms:
            return []
        # Obsidian supports OR. Strip all search operators from the user input;
        # the path filter alone is not relied on as an authorization boundary.
        search = " OR ".join(f'"{term[:40]}"' for term in terms)
        output = self._run("search", f"query={search}", f"path={folder}",
                           f"limit={max(1, min(limit, 10))}", "format=json")
        try:
            paths = json.loads(output or "[]")
        except ValueError:
            raise ObsidianError("Obsidian 搜索结果格式异常") from None
        if not isinstance(paths, list):
            raise ObsidianError("Obsidian 搜索结果格式异常")
        results = []
        for item in paths[:max(1, min(limit, 10))]:
            path = item.get("path") if isinstance(item, dict) else item
            if not isinstance(path, str):
                continue
            self._scoped(path)
            if not path.startswith(folder + "/"):
                continue
            results.append({"path": path, "content": self.read_note(path)[:4000]})
        return results

    def write_note(self, path: str, content: str, *, overwrite: bool = False) -> str:
        """Have Obsidian's Vault API write the note, with no temporary file.

        A base64 data envelope preserves quotes, Unicode and literal backslashes
        across Windows command lines. User text is never JavaScript source.
        """
        path = self._scoped(path)
        if not path.endswith(".md"):
            raise ObsidianError("仅支持保存 Obsidian 笔记")
        if len(content.encode("utf-8")) > self.MAX_NOTE_BYTES:
            raise ObsidianError("笔记超过单次同步上限，请缩短内容")
        data = base64.b64encode(json.dumps(
            {"path": path, "content": content, "overwrite": overwrite},
            ensure_ascii=False,
        ).encode("utf-8")).decode("ascii")
        code = (
            "(async()=>{const d=JSON.parse(Buffer.from('" + data + "','base64').toString('utf8'));"
            "const f=app.vault.getAbstractFileByPath(d.path);"
            "if(f&&!d.overwrite)return JSON.stringify({status:'exists',path:d.path});"
            "const parts=d.path.split('/');parts.pop();let dir='';"
            "for(const p of parts){dir=dir?dir+'/'+p:p;"
            "if(!app.vault.getAbstractFileByPath(dir))await app.vault.createFolder(dir);}"
            "if(f)await app.vault.modify(f,d.content);else await app.vault.create(d.path,d.content);"
            "return JSON.stringify({status:'saved',path:d.path});})()"
        )
        output = self._run("eval", "code=" + code)
        try:
            reply = json.loads(output)
        except ValueError:
            raise ObsidianError("Obsidian 未确认笔记保存结果") from None
        if not isinstance(reply, dict) or reply.get("path") != path or reply.get("status") not in {"saved", "exists"}:
            raise ObsidianError("Obsidian 未确认笔记保存结果")
        return str(reply["status"])

    @staticmethod
    def account_key(account: str) -> str:
        if not isinstance(account, str) or not account.strip():
            raise ObsidianError("个人笔记需要已登录账号")
        return hashlib.sha256(account.strip().lower().encode("utf-8")).hexdigest()[:24]

    def account_folder(self, account: str) -> str:
        return self.path("个人/" + self.account_key(account))


@lru_cache(maxsize=1)
def _local_obsidian_tool() -> ObsidianVaultTool:
    return ObsidianVaultTool()


def get_obsidian_tool() -> ObsidianVaultTool:
    from .obsidian_remote import CURRENT_TOOL, remote_enabled
    current = CURRENT_TOOL.get()
    if current is not None:
        return current
    if remote_enabled():
        # A cloud request without a bound account must never use a local/global
        # vault or another session's desktop connection.
        return ObsidianVaultTool(ObsidianConfig(enabled=False))
    return _local_obsidian_tool()
