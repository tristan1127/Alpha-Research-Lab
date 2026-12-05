> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Phase 3 仓库稳定性与安全审查

基线为 GitHub `main` 的 `5cae397`。最终复核从 PR #6 的 `188437b` 开始。PR #3 的 head 为 `463a8f0`，共同祖先为 `cb6fa41`，两侧各推进 5 个和 2 个提交。三方合并模拟只报告 `HANDOFF.md` 内容冲突。V4 的 API 和日志代码未被 PR #3 直接修改，但它们依赖 PR #3 修改的设置与行情适配器，需要单独验证。 [原 Draft PR](https://github.com/tristan1127/Alpha-Research-Lab/pull/3)

## 安全与凭据审查

| 路径 | 最终复核结论 |
| --- | --- |
| TqSdk、Tushare | 已跟踪的接入点使用显式环境变量。TqSdk 配置缺项时不构建 SDK 会话。Tushare 使用现有缓存时不请求 token。当前源码检查未发现这两项服务的凭据字面值。旧 Web 字段由设置白名单移除。 |
| MT5 | 原 `mt5.initialize()` 可选择终端上一次使用的账户。本仓库的 Web 行情适配器、通用取数器、风险监视及历史 CLI 现统一要求 `MT5_LOGIN`、`MT5_PASSWORD`、`MT5_SERVER`，配置缺项或账号格式错误时在 SDK 调用前拒绝。SDK 失败只返回数值错误码。离线取数和行情、策略计算未改变。 [MT5 初始化文档](https://www.mql5.com/en/docs/python_metatrader5/mt5initialize_py) |
| AI 与飞书设置 | 配置和设置 API 省去凭据字段。AI Base URL 中的用户信息、查询和片段被拒绝，旧不合规值不返回给界面，用户需要输入合规端点。AI 通道检查只报告本机配置，已移除失败后自动尝试 QClaw 会话的行为。显式选择 QClaw 或 WorkBuddy 时继续使用既有会话。飞书端点只返回启用状态和安全错误提示。 |
| 配置落盘 | 读取恢复和保存共用原子替换，进程内串行处理。POSIX 新建或替换后为 `0600`，未写入的旧文件保留原权限。临时文件列入 Git 忽略。多进程同时写同一个设置文件仍缺少跨进程协调。 |
| 回环服务 | Host 接受 `127.0.0.1`、`localhost`、`[::1]` 和合法端口。同源比较兼容默认端口的显式与省略形式。旧 API 客户端继续可提交设置，但无法读回凭据值。 |
| 新日志 | HTTP 日志使用固定路由模板、方法、状态及异常类型，文件选择只记录事件。HTTP 校验、AI 和飞书失败不返回原输入或凭据相关异常。隔离冒烟的故意无效凭据未出现在响应及新日志中。 |
| 历史与运行产物日志 | Audit 仅显示白名单字段。旧本机原始日志、Git 历史及克隆仍可能保有凭据，本轮没有读取这些值。训练及回测的本地任务日志仍含工作进程原文，导出或分享前由所有者检查。 |

静态检查覆盖已跟踪源码和配置示例，验收只使用生成的配置。可选第三方依赖及宿主机本地会话未进行真实验证。飞书仍需在本地设置文件中保管 Webhook 和签名。AI 的现有匿名 Kilo 回退只在用户触发分析后使用，仍会传送构建的分析快照。 [zzshare 匿名配置说明](https://pypi.org/project/zzshare/)

## 18 项历史测试逐项复核

下表保留基线失败的测试名，便于与基线日志比对。检查覆盖及其边界均列在最后一列。

| # | 基线失败测试 | 原失败与新断言依据 | 覆盖保留 |
| ---: | --- | --- | --- |
| 1 | `test_config.py::test_cost_rate_equals_0001` | 旧期望 `0.0001` 仅覆盖价差。当前单边费用约定为手续费 `0.02%` 加滑点 `0.01%`，断言 `0.0003`。 | 是，仍精确检验默认费用。 |
| 2 | `test_config.py::test_min_bars_equals_100` | 旧断言写 `3000`。当前源码约定为 `300`，覆盖归一化窗口与走步验证余量。 | 是，仍精确检验默认门槛。 |
| 3 | `test_e2e_pipeline.py::test_operator_count` | 旧期望 66，实际发布的 `OPS_CONFIG` 为 62。 | 是，仍锁定算子数，增减会报错。 |
| 4 | `test_e2e_pipeline.py::test_vocab_size` | 旧期望 131 来自过时算子数。要求词表大小等于特征与算子视图之和。 | 是，相邻测试分别锁定 65 和 62，合计仍检验 127。 |
| 5 | `test_e2e_pipeline.py::test_op_map_size_is_66` | 旧数量与注册表不同。VM 算子键必须恰好覆盖词表规定的算子 token 区间。 | 是，比只计数更严格，可检出孔洞与越界。 |
| 6 | `test_features_extended.py::test_output_shape_default` | 固定 `3×20×50` 过时。要求 `3×词表特征数×50`。 | 是，仍检查完整形状及两个输入轴。 |
| 7 | `test_features_extended.py::test_feature_dim_equals_10` | 名称写 10、断言写 20。通道数应与 `FORMULA_VOCAB.feature_count` 一致。 | 是，仍独立检查特征轴。 |
| 8 | `test_ops_ts.py::test_ops_config_length_equals_22` | 旧断言写 28。现按有序注册表检验导出的算子名和元数。 | 是，覆盖顺序、名称、元数，算子总数另由流水线测试锁定。 |
| 9 | `test_snapshot_restore.py::test_qk_norm_params_match_snapshot_after_restore` | 生产模型已移除未使用的 `qk_norm`。改为要求实际 attention 输入投影先改变，恢复后与快照逐元素相等。 | 是，以当前模型验证张量恢复。沿用既有单测辅助流程，未执行训练循环中的重启分支。 |
| 10 | `test_training_time.py::test_record_and_summarize_session` | 固定过去的开始时间与系统现在比较，错误要求接近 0。改用时钟 fixture，检查 0 秒、60 秒及精确累计值。 | 是，可检出恒返零及累计错误。 |
| 11 | `test_data_props.py::test_property1_fetcher_returns_canonical_dataframe` | 未通过上下文打开模拟取数器，导致脱离预期 SDK 分支。现用模拟账户、SDK 和缓存未命中走真实读取逻辑。 | 是，保留随机输入、标准列序和非空断言，并核实 SDK 取数参数。 |
| 12 | `test_feature_props.py::test_property3_feature_tensor_shape` | 旧特征常量 20 与注册表不符。要求随机 `N、T` 的输出为 `[N, F, T]`，`F` 来自词表。 | 是，保留原随机范围和示例数。 |
| 13 | `test_prop_engine.py::test_alphagpt_forward_any_length` | 旧测试把两个已停用的返回槽当张量。当前接口返回形状匹配且有限的 `logits`，两个兼容位为 `None`。 | 是，遍历支持的长度范围，有限值检查同时排除 NaN 和 Inf。 |
| 14 | `test_prop_features.py::test_compute_features_shape_and_nan_free` | 固定 20 通道过时，按词表维数检查实际特征栈输出。 | 是，保留随机形状和原 NaN/Inf 断言。 |
| 15 | `test_prop_ops.py::test_all_ts_ops_no_nan_inf_random` | 双参数分支无法调用三元 `IF_GT`。现在按元数传入三个独立随机张量。 | 是，对原算子集合仍检查 NaN/Inf。 |
| 16 | `test_prop_ops.py::test_all_ts_ops_no_nan_inf_zeros` | 同一元数错误导致零值用例提前失败。按元数传入全零操作数。 | 是，保留零值和原安全断言。 |
| 17 | `test_prop_ops.py::test_all_ts_ops_no_nan_inf_large_values` | 同一元数错误。按元数传入幅度不同的大值张量。 | 是，保留极端数值与 NaN/Inf 检查。 |
| 18 | `test_prop_ops.py::test_all_ts_ops_no_nan_inf_constant_input` | 同一元数错误。按元数传入具有不同基准值的常量张量。 | 是，保留常量样本、覆盖范围及 NaN/Inf 检查。 |

### 保留的 65 维一致性问题

`tests/smoke/test_config_fields.py::TestFeatureNamesSmoke::test_feature_names_length_matches_input_dim` 仍失败。`Config.INPUT_DIM` 为 20，`ModelConfig`、特征注册表及 VM 算子偏移依赖 65。正常 `MT5DataManager.feat_tensor` 走注册表计算。其旧 `ImportError` 回退可能生成 20 列全零占位，导致旧消费者得到缺失特征、失真的信号或维数错误。当前 Web 文件训练、回测及实时信号的常规特征路径使用注册表。未修改配置、回退分支、模型结构、算子或研究数学。

## 最终回归验收

| 检查 | `main` 的 `5cae397` | PR #6 初版 `188437b` | 最终复核 |
| --- | --- | --- | --- |
| 同范围离线 Python | 330 通过、19 失败、4 排除 | 357 通过、1 失败、4 排除 | **364 通过、1 失败、4 排除**。失败节点与初版相同。 |
| Chrome 157 / WebKit 26 | V4 已通过 | 通过 | 两个引擎均通过。覆盖六页、四种宽度、简体中文 / English、浅色 / 深色与持久化。 |
| Chrome ↔ FastAPI | V4 已通过 | 通过 | 真实 `127.0.0.1` 和 `[::1]` 通过六页、保存、Audit、模拟原生选档回调及凭据脱敏。`localhost` 健康端点和合法同源请求通过。 |
| macOS 原生选择器 | 已有回归 | 通过 | 生产 AppleScript 由系统 `osacompile` 编译通过。`osascript` 命令、路径保真、取消和错误处理单测通过。宿主机未授予自动系统键盘操作权限，实际 GUI 手动选档未执行。 |
| 研究文件和产物 | 基线 | 按范围隔离 | 研究核心、会计、数据转换、模型、策略及执行模块比对无变化。数据管线唯一有意改动为 `fetcher.py` 的 MT5 认证入口。本地工作区 19 个受监测文件或目录的元数据指纹一致，未打开 Checkpoint、策略或实验产物内容用于校验。 |

实际运行仅使用隔离副本、清空的进程环境、断外部 socket 审计钩子和合成输入。没有连接券商、运行真实训练或读取 Final Holdout。两条 FastAPI `on_event` 弃用 warnings 为既有行为。 [V4 验收报告](ui-v4/verification.md)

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

## 合并门槛与残留风险

- **必须由账户所有者在服务端完成**。更换旧 TqSdk 密码、处理旧会话。撤销或重发旧 Tushare token。旧提交、克隆、缓存、本机日志可能仍保有旧值。轮换状态未经确认前，PR #6 保持 Draft，禁止据此批准合并。
- 需要分享历史日志或本地任务导出时，先在受控环境检查。若发现旧日志中出现 AI 密钥、飞书 Webhook 或签名，应由所有者按相应服务撤销并更新。
- 65 维一致性缺陷、离线 CI 演练和跨进程设置写入协调仍有待处理。PR #3 在 PR #6 合并前保留。
