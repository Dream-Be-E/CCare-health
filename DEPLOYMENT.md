# CCare 网页部署指南

## 本地预览

```sh
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
curl -fsS http://127.0.0.1:8080/_stcore/health
```

健康接口返回 `ok` 表示 Streamlit 已经运行。请另外打开首页验证登录与账号资料功能。要改宿主机端口，在 `.env` 里设置 `CCARE_WEB_PORT=18080`。容器内仍使用 8080。

如果使用离线镜像包，先核对同名 SHA-256 校验文件，再执行 `docker load -i ccare-health-web-linux-amd64.tar.gz` 和 `docker compose up -d --no-build --wait`。镜像面向 Linux x86-64。在其他架构上建议从源码构建。

## 登录配置

把 `.env.example` 复制为 `.env`，保持文件仅部署人员可读。不要在 Dockerfile、构建参数、公开日志或 Git 提交中存放密钥。可用 `python -c "import secrets; print(secrets.token_urlsafe(48))"` 在本地生成随机密钥。

| 配置 | 用途 |
| --- | --- |
| `CCARE_AUTH_SECRET` | 使用至少 32 个随机字符，重建容器时沿用同一个值 |
| `SUPABASE_URL`、`SUPABASE_SERVICE_ROLE_KEY` | 仅供后端调用的项目地址与密钥。先按[数据库指南](docs/supabase-setup.md)执行三份 SQL |
| `CCARE_EMAIL_SMTP_HOST`、`CCARE_EMAIL_SMTP_PORT`、`CCARE_EMAIL_SMTP_USERNAME`、`CCARE_EMAIL_SMTP_PASSWORD`、`CCARE_EMAIL_FROM` | 使用已获授权的 SMTP 服务。587 端口启用 STARTTLS，465 端口设置 `CCARE_EMAIL_SMTP_USE_SSL=1` |
| `CCARE_EMAIL_WEBHOOK_URL`、`CCARE_EMAIL_WEBHOOK_TOKEN` | 可替代 SMTP。HTTPS 接口接收 Bearer 认证的 JSON POST，字段为 `email`、`code`、`purpose`、`expires_in_seconds`，接受投递后返回 2xx |

修改环境变量后执行 `docker compose up -d --force-recreate --wait`。单纯重启容器不会更新已有容器的环境变量。

## 可选服务

- **模型**　设置 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL`。默认模型为 `qwen-plus`。更换服务商时请同时更换地址和模型名，避免把密钥发往错误的端点。
- **检索**　可设置 `ENABLE_WEB_SEARCH=0` 和 `ENABLE_ONLINE_LITERATURE_SEARCH=0` 关闭对话的网络和文献检索。症状分析另有外部检索路径。这些开关不能保证离线运行。
- **手机同步**　设置 `CCARE_SYNC_ENABLED=1` 与独立的随机 `CCARE_SYNC_TOKEN`（至少 32 字符）。HTTPS 配置会把 `/v1/*` 转发给容器内部 8765 端口。不要直接将该端口发布到公网。应用只运行一个实例，配对和实时连接由同一进程管理。
- **笔记**　容器通过[桌面连接程序](docs/obsidian-remote.md)使用 Obsidian。直接运行 Python 的本机环境可参考[本地 CLI](docs/obsidian-integration.md)。

## HTTPS 部署

将自己的域名指向服务器，并确认 80、443 端口可用。在 `.env` 中配置 `CCARE_DOMAIN`（只填域名）、`CCARE_ENV=production`、登录配置和以下生产参数。

- 填写 `CCARE_DEVELOPER_NAME`、`CCARE_PRIVACY_CONTACT`、`CCARE_DATA_REGION`，按实际情况核实数据处理范围。当前版本要求 `CCARE_CROSS_BORDER_TRANSFER=0`。
- 将 `CCARE_PRIVACY_POLICY_URL`、`CCARE_USER_AGREEMENT_URL` 指向真实的 HTTPS 页面。内置路径为 `/?legal=privacy` 和 `/?legal=service`。
- 配置持久化授权审计接口 `CCARE_AUDIT_WEBHOOK_URL` 和 `CCARE_AUDIT_WEBHOOK_TOKEN`。
- 启用模型时，另需 `LLM_BASE_URL`（HTTPS）、`CCARE_LLM_PROVIDER_NAME`、`CCARE_LLM_PROCESSING_REGION` 和 `CCARE_LLM_PRIVACY_URL`。

```sh
docker compose -f compose.yaml -f compose.https.yaml config --quiet
docker compose -f compose.yaml -f compose.https.yaml build app
docker compose -f compose.yaml -f compose.https.yaml run --rm --no-deps app python -m backend.production_readiness
docker compose -f compose.yaml -f compose.https.yaml up -d --wait
```

HTTPS 配置强制使用生产模式，并根据 `CCARE_DOMAIN` 设置 `CCARE_SYNC_PUBLIC_URL`。缺少必要配置时应用拒绝启动。Caddy 在应用健康后启动，负责 HTTPS 和 WebSocket 转发。管理这一部署时始终使用相同的两个 `-f` 参数。

上线前用测试邮箱验证验证码投递、同一账号资料恢复、不同账号隔离和审计事件写入。启用同步时，普通 GET 请求访问 `/v1/realtime` 应返回 HTTP 426。对外开放前检查日志脱敏、限流、备份与恢复，并核对第三方数据处理方式。

## 持久化与排错

账号与健康资料保存在 Supabase。配对状态、医院目录缓存和本地审计文件位于 `/app/runtime` 对应的 Docker 卷。请分别备份数据库和卷。停止服务时保留卷，避免使用 `down -v`。若绑定宿主机目录，确保容器用户 UID 10001 可以写入。

使用 `docker compose logs --tail=80 app` 查看启动错误。对外分享日志前删除邮箱、令牌、用户标识和就诊信息。若只看到未配置提示，优先检查 Supabase 和邮件配置并重新创建容器。
