"""A web request's account-scoped Obsidian tool backed by the desktop relay."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
from typing import Any

from .obsidian import ObsidianConfig, ObsidianError, ObsidianVaultTool


CURRENT_TOOL = ContextVar("ccare_obsidian_tool", default=None)


def remote_enabled() -> bool:
    return os.getenv("CCARE_OBSIDIAN_TRANSPORT", "local").strip().lower() == "bridge"


@contextmanager
def use_obsidian_tool(tool):
    token = CURRENT_TOOL.set(tool)
    try:
        yield
    finally:
        CURRENT_TOOL.reset(token)


def bind_remote_account(broker, owner: str, account: str):
    tool = RemoteObsidianTool(broker, owner, account)
    CURRENT_TOOL.set(tool)
    return tool


class RemoteObsidianTool(ObsidianVaultTool):
    def __init__(self, broker, owner: str, account: str):
        self.broker = broker
        self.owner = owner
        self.account = account
        super().__init__(ObsidianConfig(enabled=True, vault="已绑定电脑的 Obsidian", root="CCare", timeout=25))

    @property
    def enabled(self) -> bool:
        return bool(self.broker and self.owner and self.account)

    @property
    def cache_identity(self):
        state = self.broker.connection(self.owner) if self.enabled else {}
        return ("bridge", id(self.broker), self.owner, state.get("online"), state.get("revision"), state.get("client"))

    def _call(self, operation: str, **arguments):
        from backend.obsidian_bridge import BridgeError
        if not self.enabled:
            raise ObsidianError("请登录并绑定本地 Obsidian 连接程序")
        try:
            return self.broker.call(self.owner, operation, arguments)
        except BridgeError:
            raise ObsidianError("电脑上的 Obsidian 连接程序离线或操作未完成，请检查电脑连接状态") from None

    def _run(self, *_args, **_kwargs):
        raise ObsidianError("远程连接只允许预定义笔记操作")

    def status(self) -> dict[str, Any]:
        try:
            result = self._call("status")
            if not isinstance(result, dict):
                raise ObsidianError("Obsidian 状态格式异常")
            return result
        except ObsidianError as exc:
            return {"enabled": self.enabled, "connected": False, "message": str(exc)}

    def medical_snapshot(self) -> list[dict[str, str]]:
        result = self._call("medical_snapshot")
        if not isinstance(result, list) or len(result) > 100:
            raise ObsidianError("Obsidian 医学知识返回格式异常")
        for note in result:
            if (not isinstance(note, dict) or not isinstance(note.get("path"), str)
                    or not isinstance(note.get("content"), str)
                    or not self._scoped(note["path"]).startswith(self.path("医学知识") + "/")):
                raise ObsidianError("Obsidian 医学知识返回范围异常")
        return result

    def _authorize(self, path: str, *, folder: bool = False, write: bool = False) -> str:
        path = self._scoped(path)
        private = self.account_folder(self.account)
        medical = self.path("医学知识")
        allowed = path == private if folder else False
        allowed = allowed or path.startswith(private + "/")
        if not write:
            allowed = allowed or (folder and path == medical) or path.startswith(medical + "/")
        if not allowed:
            raise ObsidianError("只能访问当前账号的个人笔记和医学知识目录")
        return path

    def list_notes(self, folder: str) -> list[str]:
        folder = self._authorize(folder, folder=True)
        result = self._call("list_notes", folder=folder)
        if not isinstance(result, list) or any(not isinstance(p, str) or not p.startswith(folder + "/") for p in result):
            raise ObsidianError("Obsidian 笔记列表范围异常")
        return [self._authorize(p) for p in result]

    def read_note(self, path: str) -> str:
        result = self._call("read_note", path=self._authorize(path))
        if not isinstance(result, str):
            raise ObsidianError("Obsidian 笔记内容格式异常")
        return result

    def search_notes(self, query: str, folder: str, limit: int = 5):
        return self._call("search_notes", query=str(query)[:500],
                          folder=self._authorize(folder, folder=True), limit=max(1, min(limit, 10)))

    def write_note(self, path: str, content: str, *, overwrite: bool = False) -> str:
        if len(content.encode("utf-8")) > self.MAX_NOTE_BYTES:
            raise ObsidianError("笔记超过单次同步上限")
        result = self._call("write_note", path=self._authorize(path, write=True),
                            content=content, overwrite=overwrite)
        if result not in {"saved", "exists"}:
            raise ObsidianError("Obsidian 未确认保存结果")
        return result
