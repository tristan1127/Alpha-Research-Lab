# 凭据风险与轮换

Phase 2 从当前源码移除了疑似明文的 TqSdk 登录凭据和 Tushare API token。这里记录路径和服务，未调用登录 API 或验证凭据有效性。

| 服务 | 基线中受影响的文件 | 人工处理 |
|---|---|---|
| TqSdk | `_test_tqsdk_login.py`、`download_pvc_5m.py`、`fetch_all_domestic_futures.py`、`fetch_rubber_data.py`、`fetch_rubber_full.py`、`verify_data_integrity.py`、`web/settings.py`、`web/data_sources/domestic_futures_source.py`、`web_settings.example.json` | 更换该账号密码，按服务商能力终止旧会话，检查账号活动。如密码在其他服务复用，也在那里更换。 |
| Tushare | `times.py` | 撤销或重新生成该 token，并更新使用它的本地任务。 |

本地六个原有可达提交均包含两类凭据的明文字面值：`42baf41c8495`、`4503f580d925`、`bf41b64c58e6`、`7f5ea4568e48`、`88d0b8055a7a`、`cb6fa416f111`。这些标识是 Git 提交号。旧提交、分支、克隆和缓存仍可能保有原值，应以服务端轮换为准。

TqSdk 使用进程环境中的 `TQSDK_USER` 与 `TQSDK_PASSWORD`，两者都需要配置。Tushare 历史实验只在缺少本地缓存、需要调用 Tushare 时要求 `TUSHARE_TOKEN`。从本机的秘密管理工具将值注入进程环境，或在运行 Web 服务时使用现有的不受 Git 跟踪的 `.env`。独立历史脚本读取进程环境，运行前需将变量导出到当前进程。示例环境文件仅声明空值。

Web 设置不再返回、接受或使用旧 TqSdk 字段。此次修改没有写入本地 `.env` 或 `web_settings.json`。后续正常保存 Web 设置时，已废弃的 TqSdk 字段不会被写回。本阶段没有改写 Git 历史或操作外部账号。
