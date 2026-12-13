# Obsidian 接入

Obsidian 用于存储医学笔记和归档经授权的个人健康资料。网页后端通过官方 CLI 调用正在运行的 Obsidian 读写笔记。问诊和医学问答基于本次输入、模型及可用的检索资料生成，日常回答流程无需连接 Obsidian。

## 本机配置

1. 使用支持 CLI 的 Obsidian 安装版本。下列示例中的库名和可执行文件请按实际环境填写。
2. 在 Obsidian 的“设置 → 通用”中启用命令行接口，保持应用运行。
3. 通过服务端环境变量配置，或使用不提交 Git 的 `runtime/obsidian.json`：

```json
{
  "enabled": true,
  "vault": "HealthNotes",
  "executable": "obsidian",
  "root": "CCare",
  "timeout": 15,
  "cache_seconds": 30
}
```

环境变量 `CCARE_OBSIDIAN_ENABLED`、`CCARE_OBSIDIAN_VAULT`、`CCARE_OBSIDIAN_CLI`、`CCARE_OBSIDIAN_ROOT`、`CCARE_OBSIDIAN_TIMEOUT`、`CCARE_OBSIDIAN_CACHE_SECONDS` 可覆盖本机配置。`vault` 填库名，不填路径，也不依赖当前活动库。

本地模式下，网页后端与 Obsidian 必须运行在同一台电脑。线上网页现已支持由电脑主动连接服务器的远程中继模式，见 [线上 Obsidian 接入](obsidian-remote.md)。不要把本机 CLI 路径复制到云端；应部署远程模式并在网页中绑定账号。

## 数据目录

- `CCare/医学知识/`：可在 Obsidian 中查阅和维护的医学资料。
- `CCare/个人/<账号哈希>/网页健康摘要.md`：经用户开启归档的个人资料、授权运动背景与近期症状摘要。
- `CCare/个人/<账号哈希>/问询记录/`：按稳定 ID 保存的问询摘要。AI 候选方向标注为未经临床确认，不会写进医学知识目录。
- `CCare/使用说明.md`：Obsidian 内的维护说明。

仓库不含个人笔记。`knowledge.py` 提供检查和读取笔记的入口。

## 在 Obsidian 维护医学条目

每条医学笔记包含以下属性，并保留 `ccare_kind: medical`：

```yaml
---
ccare_kind: medical
ccare_schema: 1
name: 条目名称
department: 对应科室
age_range: [0, 120]
gender_risk: []
references: []
---
```

正文使用固定二级标题：`常见症状`、`风险因素`、`检查项目`、`证据与说明`、`生活建议`、`危险信号`，每节用 `- 内容` 的项目列表。直接编辑正文列表就能更新对应字段。参考资料属性包含 `title`、`source`、`year`、`link`、`excerpt`，链接使用 HTTP(S)。

在问诊或聊天页展开“Obsidian 知识库”，点击“检查连接和笔记”可查看连接状态和可读条目数量。格式不正确的条目会跳过并提示。

## 个人资料与问询摘要

在网页的“Obsidian 知识库”中开启“将我的健康资料与问询摘要归档到我的 Obsidian”。开启时可以保存已有资料，之后完成的问询会自动归档。

个人目录由后端按登录账号隔离。归档内容包括健康资料和问询摘要。关闭后停止自动保存，已归档的副本可在 Obsidian 中管理。账号切换时清除网页上的归档开关状态。

保存失败时页面显示未保存状态，保留主问诊结果，并提供再次保存按钮。机器配置、知识条目和个人数据不会在测试中自动写入真实库。

## 验证

测试覆盖 CLI 错误、超时、字符和路径处理、账号隔离、笔记读写，以及 Obsidian 无可用条目时的症状分析和医学问答。

运行自动化测试时设置 `CCARE_OBSIDIAN_ENABLED=0`，测试使用内存中的假 CLI，避免写入真实个人知识库。

接口依据：[Obsidian CLI](https://obsidian.md/help/cli)、[Vault API](https://docs.obsidian.md/Plugins/Vault)。
