# Supabase 邮箱登录与健康档案

新部署请按文件名顺序执行 [migrations 目录](../supabase/migrations) 中的三份 SQL 文件。前两份用于邮箱验证，第三份用于健康档案。

前两份迁移会创建两张表及两项仅供服务器调用的数据库函数。

- `public.users`：已成功验证的 CCare 用户账号。
- `public.verification_codes`：短期验证码挑战，仅保存验证码的 HMAC-SHA256 摘要，不保存明文验证码。
- `issue_verification_code` 与 `consume_verification_code`：原子执行限流、验证码消费与用户创建，避免多实例登录时的竞态。

两张表均已启用 Row Level Security（RLS），并撤销浏览器 `anon`/`authenticated` 角色的直接读写权限。Python 后端通过部署在服务器侧的 Supabase service-role key 访问它们。请勿把该密钥放进浏览器、Git 仓库或截图。

## 创建项目

1. 登录 [Supabase Dashboard](https://supabase.com/dashboard)，选择 **New project**。
2. 选择与你计划的数据处理地区一致的区域，设置强数据库密码并创建项目。
3. 项目启动后，在本仓库根目录执行下面的迁移方式之一。

Supabase 云托管区域可能位于中国大陆以外。上线包含健康数据的版本前，请先确认实际数据地区与个人信息跨境处理要求；在此之前仅用虚构测试数据。

## 应用迁移

推荐使用 Supabase CLI，以便仓库中的 SQL 是唯一的数据库结构来源：

```powershell
npx supabase login
npx supabase link --project-ref <你的项目引用 ID>
npx supabase db push
```

项目引用 ID 在 Supabase Dashboard 的项目 URL 中可见。迁移成功后，Table Editor 应显示 `users` 和 `verification_codes` 两张表；Database → Functions 中应显示两个验证码函数。

若使用 Dashboard 的 SQL Editor，请依次执行 [创建账号表](../supabase/migrations/20260917000000_create_email_auth_tables.sql)、[添加验证码函数](../supabase/migrations/20260917000001_add_email_auth_functions.sql) 和 [添加健康档案](../supabase/migrations/20261027000000_add_health_state.sql)。

## 下一步需要的服务器环境变量

项目创建完成后，在 **Project Settings → API** 获取下列值，但不要把它们发到聊天、提交 Git 或放进前端：

```env
SUPABASE_URL=https://<project-ref>.supabase.co
SUPABASE_SERVICE_ROLE_KEY=<server-only secret>
```

`backend/email_auth.py` 已通过数据库函数写入、校验验证码，并在首次验证成功时创建或更新 `users`。

`SUPABASE_SERVICE_ROLE_KEY` 兼容新的 `sb_secret_...` Secret key 和旧的 `service_role` JWT。新的 Secret key 仅通过 `apikey` 请求头发送；旧 JWT 同时通过 `apikey` 和 `Authorization: Bearer` 发送。不要使用 `sb_publishable_...` 或 `anon` key，它们没有验证码数据库的访问权限。[Supabase API 密钥文档](https://supabase.com/docs/guides/getting-started/api-keys)

## 获取验证码失败时

- **地址无法解析 / NXDOMAIN**：从 Dashboard 的项目设置复制 Project URL，核对 `.env` 中的 `SUPABASE_URL`。项目显示 Paused 时点击 Resume，等待恢复为可用状态后再试；若地址正确且项目已恢复仍无法解析，请联系 Supabase 支持。[官方排查说明](https://supabase.com/docs/guides/troubleshooting/nxdomain-error-connecting-to-a-supabase-project)
- **访问被拒绝**：检查服务端密钥是否来自同一个项目、是否已被撤销，并确认没有误用公开密钥。
- **尚未初始化**：按顺序应用上面的两份 SQL 迁移，确认两张表和两个函数都存在。
- **连接超时 / 无法连接**：检查应用服务器到 Supabase 的网络连接及项目运行状态。

后台日志会记录失败操作、项目域名、HTTP 状态和数据库错误码，不记录邮箱、验证码或密钥。修改 `.env` 后需重启 Streamlit，使缓存的登录服务读取新配置。

## 健康资料持久化迁移

邮箱登录迁移完成后，还需应用 [`20261027000000_add_health_state.sql`](../supabase/migrations/20261027000000_add_health_state.sql)。使用 CLI 时仍执行 `npx supabase db push`；使用 SQL Editor 时，将该文件作为第三份迁移完整执行。只有此前两份验证码迁移时，登录可以正常工作，但健康资料的保存与恢复会明确提示管理员完成这份迁移。

该迁移新增 `public.user_health_state`，每个已验证账号保存一份 JSON 健康资料和递增版本。所属账号使用 `public.users.id` 的稳定 UUID；邮箱只由已认证的服务端会话传给数据库函数查询账号，不用可能随配置变化的设备配对标识作主键，也不会在保存资料时创建未经验证的用户。删除 `users` 中的账号会同时删除所属的健康资料。

`load_health_state` 和 `save_health_state` 仅授权 `service_role` 调用，使用现有的 `SUPABASE_URL` 和 `SUPABASE_SERVICE_ROLE_KEY`，无需新增密钥。健康资料表启用 RLS，没有浏览器访问策略，并撤销浏览器角色及服务角色的直接表访问权限；服务端通过数据库函数读写。不要把服务端密钥或这两个函数开放给浏览器，也不要使用前端自由填写的邮箱决定资料归属。

保存采用版本检查：首次载入一个已验证但尚无资料的账号，返回空资料、版本 `0`；保存成功后版本加一。如果另一网页已先保存，旧版本会收到冲突，必须重新载入、核对修改后再保存，不能自动覆盖较新的资料。数据库故障、超时和缺少迁移都会返回明确错误，不会被当成空档案。保存请求超时后也可能已经提交，应重新载入确认保存结果。

资料可包含个人档案、本次问诊草稿、已完成报告及聊天记录，具体字段由应用层控制。检查图片作为经过上传校验的 base64 附件保存在资料内，暂不创建公开存储桶。每个账号的整份资料上限为 **64 MiB**（包括附件编码后的大小），应用层和数据库均检查；超限时本次写入失败并保留上一版本，页面应提示用户减少附件或清理记录，不能静默丢弃附件。后续附件量增大时，可迁至私有对象存储并在资料中保存受控引用。

这份迁移提供持久保存与账号隔离。登录后载入资料与把历史信息用于本次诊断是两个步骤：恢复历史报告不等于将旧症状或旧 AI 结论自动作为本次事实。运行中的分析任务也不会仅凭这份资料快照在服务重启后自动继续。

迁移后可使用虚构的两个测试账号验证：同一账号换网页或重启应用仍可读回已保存资料；另一个账号读取不到这些资料；两个网页同时修改时旧版本收到冲突。数据库迁移本身不会把旧进程中已有的会话资料自动补录到数据库。
