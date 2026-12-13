# CCare Health · 网页端

CCare 用一个网页整理健康档案、问询记录和已授权的运动数据。你可以在对话中补充症状与检查资料，查看参考来源，把需要进一步确认的问题带到就诊时。

**用途限制**　系统提供健康信息辅助，不能代替医生诊断、处方或急救服务。请使用虚构数据进行部署测试。

![CCare 在未配置登录服务时的本地预览](docs/preview.png)

## 用 Docker 预览

在仓库根目录执行以下命令。需要 Docker Engine 和 Docker Compose v2.24 或更高版本。

```sh
docker compose up -d --build --wait
```

打开 [本地网页](http://127.0.0.1:8080)。默认只监听宿主机回环地址。首次启动无需密钥，可以查看欢迎页、服务协议和隐私说明。未配置 Supabase 时登录按钮会禁用，页面会提示管理员完成配置。

如果已有发行版的离线镜像包，可跳过构建，直接运行以下命令。

```sh
docker load -i ccare-health-web-linux-amd64.tar.gz
docker run --rm -p 127.0.0.1:8080:8080 -v ccare-runtime:/app/runtime ccare-health:web
```

## 启用登录和问答

1. 将 `.env.example` 复制为 `.env`，设置独立随机的 `CCARE_AUTH_SECRET`。
2. 按 [Supabase 设置](docs/supabase-setup.md) 应用全部三份迁移，填写 `SUPABASE_URL`、`SUPABASE_SERVICE_ROLE_KEY`。
3. 配置 SMTP 或验证码邮件 Webhook。验证码只通过邮件发送。
4. 如需模型生成回答，填写 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL`。首次测试建议关闭外部检索。配置细节见 [部署指南](DEPLOYMENT.md)。
5. 执行 `docker compose up -d --force-recreate --wait` 使新配置生效。停止服务用 `docker compose down`。

## 功能与数据

| 功能 | 数据流向 |
| --- | --- |
| 邮箱登录、健康档案、问询记录 | 通过服务端访问 Supabase，保存账号、验证码摘要与用户资料 |
| 问答、症状整理和证据检索 | 可调用兼容 Chat Completions 的模型、网络搜索与文献接口 |
| 运动数据和趋势分析 | 可选的配对接收器读取授权数据，默认关闭 |
| [Obsidian 归档](docs/obsidian-remote.md) | 可选的桌面连接程序将授权内容写入用户自己的笔记库 |

本发行版包含网页、配套服务、静态资源、数据库迁移和测试。Android 工程、供应商配置、用户记录和密钥均不随镜像分发。对外提供服务前请阅读 [HTTPS 部署与生产检查](DEPLOYMENT.md#https-部署)。

## 开发与测试

在 Python 3.12 虚拟环境中，执行以下命令。

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8080
```

测试中的回环 HTTP 与 WebSocket 服务需要本机网络权限。请在无真实 `.env` 的独立目录运行测试。[离线评测](evaluation/README.md)使用合成病例，用于软件回归检查。

## 许可证

源码沿用 [MIT 许可证](LICENSE)。第三方依赖、数据与服务遵循各自的许可和使用条款。
