"""Streamlit controls for the optional, account-scoped Obsidian archive."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from .obsidian_memory import save_personal_summary
from .tools.obsidian import ObsidianError, get_obsidian_tool
from .tools.obsidian_remote import bind_remote_account, remote_enabled


def clear_obsidian_session() -> None:
    for key in list(st.session_state):
        if key.startswith("obsidian_"):
            st.session_state.pop(key, None)


def personal_enabled(account: str) -> bool:
    return bool(account and st.session_state.get("obsidian_owner") == account
                and st.session_state.get("obsidian_personal_enabled"))


def sync_personal_if_enabled(account: str, profile: dict[str, Any],
                             records: list[dict[str, Any]], health_context: dict[str, Any]) -> None:
    if not personal_enabled(account):
        return
    try:
        path = save_personal_summary(account, profile, records, health_context)
        st.session_state.obsidian_save_message = "已保存到 Obsidian：" + path
        st.session_state.obsidian_save_error = ""
    except ObsidianError as exc:
        st.session_state.obsidian_save_error = str(exc) + "。本次摘要尚未保存，可在下方重试。"


def render_obsidian_controls(account: str, profile: dict[str, Any],
                              records: list[dict[str, Any]], health_context: dict[str, Any], *,
                              broker=None, owner: str = "", server_url: str = "") -> None:
    if remote_enabled():
        bind_remote_account(broker, owner, account)
    tool = get_obsidian_tool()
    if not tool.enabled:
        if remote_enabled():
            st.info("Obsidian 远程连接服务尚未就绪，请确认同步服务已启用。")
        return
    if st.session_state.get("obsidian_owner") != account:
        clear_obsidian_session()
        st.session_state.obsidian_owner = account
        st.session_state.obsidian_personal_enabled = False
    with st.expander("Obsidian 知识库", expanded=False):
        if remote_enabled():
            online = broker.connection(owner)["online"]
            st.caption("电脑连接在线" if online else "电脑尚未连接；需要在运行 Obsidian 的电脑启动连接程序。")
            if st.button("生成电脑连接配置", key="obsidian_pair"):
                token = broker.issue(owner, tool.account_key(account))
                st.session_state.obsidian_download_config = json.dumps({
                    "server": server_url, "token": token, "account_key": tool.account_key(account),
                }, ensure_ascii=False)
            if st.session_state.get("obsidian_download_config"):
                st.download_button("下载电脑连接配置", data=st.session_state.obsidian_download_config,
                                   file_name="ccare-obsidian-connection.json", mime="application/json", key="obsidian_pair_download")
                st.caption("把配置下载到你的电脑，在 CCare 项目目录运行以下命令。配置用于绑定当前账号，请妥善保管。")
                st.code('python -m medical_assistant.obsidian_desktop --pair "下载文件的完整路径"', language="powershell")
            if st.button("撤销电脑连接", key="obsidian_revoke"):
                broker.revoke(owner)
                st.session_state.pop("obsidian_download_config", None)
                st.success("已撤销原连接。重新连接时需要生成新的配置。")
        st.caption(f"资料存储位置：{tool.config.vault} / {tool.config.root}。")
        if st.button("检查连接和笔记", key="obsidian_refresh"):
            from .knowledge import DISEASE_KB
            status = tool.status()
            if status.get("connected"):
                knowledge = DISEASE_KB.refresh(force=True)
                if DISEASE_KB.last_error:
                    st.warning(DISEASE_KB.last_error)
                st.success(f"已连接，读取到 {len(knowledge)} 个医学知识条目。")
            else:
                st.warning(status.get("message", "无法连接 Obsidian"))
        was_enabled = personal_enabled(account)
        enabled = st.checkbox(
            "将我的健康资料与问询摘要归档到我的 Obsidian",
            value=was_enabled, key="obsidian_personal_choice",
            help="按登录账号分别保存，仅归档健康资料与问询摘要。关闭后停止自动保存，已归档的笔记仍保留。",
        )
        st.session_state.obsidian_personal_enabled = bool(enabled and account)
        clicked = st.button("保存当前资料与近期问询摘要", disabled=not enabled, key="obsidian_save")
        if clicked or (enabled and not was_enabled):
            sync_personal_if_enabled(account, profile, records, health_context)
        if st.session_state.get("obsidian_save_error"):
            st.warning(st.session_state.obsidian_save_error)
        elif st.session_state.get("obsidian_save_message"):
            st.caption(st.session_state.obsidian_save_message)
