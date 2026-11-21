# Phase 3 仓库稳定性与安全审查

基线为 GitHub `main` 的 `5cae397`。PR #3 的 head 为 `463a8f0`，共同祖先为 `cb6fa41`，两侧各推进 5 个和 2 个提交。三方合并模拟只报告 `HANDOFF.md` 内容冲突。V4 的 API 和日志代码未被 PR #3 直接修改，但它们依赖 PR #3 修改的设置与行情适配器，需要单独验证。 [原 Draft PR](https://github.com/tristan1127/Alpha-Research-Lab/pull/3)

## Web 与旧入口审查

| 范围 | 发现与处理 |
| --- | --- |
| Web 设置 | PR #3 移除了 TqSdk 的旧字段，AI Key、飞书 Webhook 和签名仍可由 V4 之前的默认 API 响应返回。Phase 3 让设置、配置与飞书端点的成功响应统一隐藏凭据。现有 V4 URL 和保存流程继续可用，读取飞书配置仍返回启用状态。旧 API 客户端需要改为只写入凭据。 |
| 账户凭据 | TqSdk 必须从进程环境获得 `TQSDK_USER` 和 `TQSDK_PASSWORD`，缺项时在加载 SDK 前返回配置提示。Tushare 仅在缺少原本地缓存时要求 `TUSHARE_TOKEN`。旧 Web 设置字段被忽略，正常保存时不再写回。环境示例只声明变量名。 |
| 日志与失败响应 | V4 Audit 已对历史日志使用字段白名单。Phase 3 进一步限制日志行数，用路由模板记录请求，省去异常文本、请求上下文、原始 traceback 和 Uvicorn 访问日志。HTTP 校验错误不返回原输入，飞书和 AI 分析失败显示固定提示或安全的状态码。既有本地日志文件由用户保管。 |
| 本机请求 | Web 增加回环 Host 和同源检查，沿用 launcher 支持的 `127.0.0.1`、`localhost` 和 `[::1]`。在浏览器中使用该回环地址打开 V4。 |
| 历史脚本 | 沿用原路径和数据输出路径，移植 TqSdk 工具及两个旧回测／策略工具的主函数入口保护。PR #3 的批量迁移涉及训练脚本互相导入、回测报告和交易 runner 路径约定，留待单独验证。 |

V4 静态资源、浏览器测试、研究核心、数据流水线、交易代码、Final Holdout 协议和根许可证与 `5cae397` 一致。修改后的旧工具仅验证可安全导入和凭据契约，实际行情、交易、训练与最终评估入口均未运行。

## 19 项历史失败

| 失败数 | 基线现象 | 判定 |
| ---: | --- | --- |
| 2 | `test_config.py` 预期单边成本 `0.0001` 和最少 `3000` 根 K 线 | 断言陈旧。现有配置文档为 `0.0003` 和 `300`，只更新测试。 |
| 4 | `test_e2e_pipeline.py` 的算子数、词表大小、VM 映射以及 `test_ops_ts.py` 的长度断言 | 断言陈旧。当前注册表为 65 个特征、62 个算子、127 个 token，检查注册视图和 VM token 覆盖。 |
| 4 | `test_features_extended.py`（2）、`test_feature_props.py`、`test_prop_features.py` 预期 20 列 | 断言陈旧。形状按词表特征数校验，保留原有限值与输入样本检查。 |
| 2 | `test_snapshot_restore.py` 要求存在 `qk_norm`，`test_prop_engine.py` 要求两个已停用的输出是张量 | 模型接口已变更。按当前实际 attention 参数和前向返回契约验证。快照单测仍采用既有的测试辅助函数。 |
| 6 | 训练时长、MT5 模拟取数、四项算子数值安全属性 | 测试设置陈旧。固定测试时钟、模拟 MT5 生命周期和缓存、按已声明的元数调用三元算子。 |
| 1 | `tests/smoke/test_config_fields.py::TestFeatureNamesSmoke::test_feature_names_length_matches_input_dim` | 真实一致性缺陷。旧 `Config.INPUT_DIM` 为 20，注册表与 `ModelConfig` 为 65。旧 `MT5DataManager.feat_tensor` 遇到 `ImportError` 时仍可能返回 20 列零占位张量。保留失败，后续验证旧入口兼容后，再处理配置与占位路径。 |

| 检查 | `5cae397` | Phase 3 |
| --- | --- | --- |
| 离线 Python 对照 | 330 通过、19 失败、4 排除 | 357 通过、1 失败、4 排除，失败属于原基线 |
| Chrome 157 / WebKit 26 | V4 已通过 | 两个引擎均通过现有 V4 模拟套件，覆盖六页、四种宽度及双语 |
| FastAPI 回环冒烟 | V4 已通过 | 使用隔离设置和模拟凭据，实测 favicon、Audit、历史日志摘要、设置保存、飞书状态及 422 输入脱敏 |

Python 对照使用 Python 3.11.18、隔离副本、干净进程环境及 Python socket 审计钩子。四项排除来自训练、离线端到端及 Holdout 拒绝路径。其余隔离检查使用合成数据，最终评估的显式开关未启用。 [V4 验收报告](ui-v4/verification.md)

## CI 方案

在 GitHub 托管的 Linux runner 上，以 `pull_request` 触发，只授予 `contents: read`，固定 Actions 提交号，浅检出并关闭 `persist-credentials`。准备阶段从受信的锁定输入构建 CPU 测试环境。将项目代码和测试留到断网执行阶段。测试环境不注入账号变量或 Actions secrets，不安装券商 SDK，不挂载用户配置、设备、真实数据、checkpoint 或实验目录。 [GitHub Actions 安全使用](https://docs.github.com/en/actions/reference/security/secure-use)

Python 和浏览器分别在预装依赖的临时容器中执行，使用 `docker run --network none`，为测试提供临时可写目录。浏览器沿用 `tests/browser/web-ui.cjs` 的拦截式 fixture，预装相应浏览器。可选的 FastAPI 冒烟也在容器内绑定回环地址，使用合成的设置和日志。只发布测试汇总，避免上传工作目录及原始日志。 [Docker 无网络驱动](https://docs.docker.com/engine/network/drivers/none/)

离线 Python 对照命令如下，保留真实失败的可见性。

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHON_DOTENV_DISABLED=1 \
python -m pytest -q tests/unit tests/property tests/smoke \
  --deselect=tests/unit/test_research_isolation.py::test_small_offline_cli_end_to_end \
  --deselect=tests/unit/test_research_web_training.py::test_web_worker_two_step_training_is_offline_and_isolated \
  --deselect=tests/unit/test_research_isolation.py::test_holdout_rejected_before_features_or_gradient \
  --deselect=tests/unit/test_research_isolation.py::test_ordinary_backtest_cannot_expose_unsealed_holdout
```

如果先启用必过检查，可用完整节点 ID 临时排除上表唯一已知缺陷，并用独立报告运行该节点。修复后恢复其必过地位。新增实际训练、交易、外部连接或留出集入口时，先检查其是否进入收集范围。本 PR 提交方案与验证结果，GitHub Actions 工作流尚未启用。

## 尚存风险与下一步

- 旧 Git 提交、克隆、缓存和本机日志可能仍持有历史凭据。请先在服务端轮换 TqSdk 密码、撤销或重发 Tushare token，并检查旧会话。此次审查未检查真实账户、原始本机日志或历史凭据有效性，也未执行历史清理。
- AI Key、飞书 Webhook 和签名仍由本地 `web_settings.json` 供进程使用。回环与浏览器同源检查限制访问范围，本机进程仍需依靠操作系统权限隔离。下一阶段可评估秘密存储、文件权限和设置写入的并发安全。
- 修复旧特征维度与零占位路径，完成临时 runner 的 CI 演练，再决定启用必过检查。批量移动历史入口前，单独核对 CLI、import 和产物路径。
