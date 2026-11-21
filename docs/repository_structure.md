# Alpha Research Lab 仓库结构

Phase 2 从 `main` 的 `cb6fa416f111` 开始。基线包含 Phase 1 和 macOS 文件选择器修复。本轮迁移 13 个 Python 文件，根目录由 31 个 Python 文件减至 18 个。历史迁移见[第一阶段报告](archive/repository_structure_phase1.md)，研究口径及验收见[量化研究审计](research_audit_final_report.md)。

```text
Alpha-Research-Lab/
├── README.md / LICENSE / HANDOFF.md / start_web.bat
├── research.py / run_web.py / run_backtest.py / train_file.py / config.py
├── main.py / train_ftmo.py / train_ftmo_index.py / train_index.py / train_precious_metals.py
├── backtest_all_groups.py / backtest_detailed.py / run_v1_backtest.py
├── live_trade.py / monitor_live_risk.py / run.py
├── prune_features.py / save_metals_best.py
├── model_core/ / data_pipeline/ / backtest_viz/
├── strategy_manager/ / execution/
├── web/                        # 数据源、FastAPI、静态资源
├── utils/                      # 通用工具与行情服务认证配置
├── tools/
│   ├── analysis/
│   ├── benchmarks/
│   ├── data/
│   └── diagnostics/
├── legacy/
│   ├── backtesting/
│   ├── integrations/
│   └── training/
├── scripts/ / tests/ / lord/ / strategies/
└── docs/                       # 现行文档及 archive/ 历史记录
```

## 根目录 31 个 Python 文件的调查与决定

通过 AST、仓库内文本引用、启动脚本、文档和测试检查静态与动态 imports、subprocess、CLI、`__file__`、工作目录和产物路径。下表按运行风险标记。高风险涉及联网、交易、训练、模型输入或覆盖产物。产物路径依然按原有工作目录或 Windows 绝对路径解析。迁移后的历史 CLI 以仓库根目录为调用点，例如 `python legacy/training/train_single.py`。该示例不带品种参数，只用于查看用法。

| 原路径 | 分类与风险 | 真实依赖与副作用 | 迁移决定 |
|---|---|---|---|
| `_test_tqsdk_login.py` | 集成探针，高 | TqSdk 登录与行情。原有明文凭据，曾在导入时联网。 | → `legacy/integrations/probe_tqsdk_login.py`。显式环境变量与 CLI guard。 |
| `backtest_all_groups.py` | 历史回测，高 | `Config.SYMBOL_GROUPS`、模型、数据加载。旧 Windows checkpoint 可能覆盖 `strategies/best_metals_comm.json`。 | 保留。导入不再因组配置失败，CLI 在读写或连接前诊断缺失。 |
| `backtest_current.py` | 历史回测，高 | 导入 `backtest_elite`，读取 forex 策略和 MT5 数据，写 `backtest_output/`。 | → `legacy/backtesting/backtest_current.py`。与 `backtest_elite.py` 一起迁移。 |
| `backtest_detailed.py` | 历史回测，高 | `Config.SYMBOL_GROUPS`、模型、数据加载。旧 Windows checkpoint 可能覆盖金属组策略。 | 保留。导入安全，CLI 在读写或连接前诊断缺失。 |
| `backtest_elite.py` | 历史回测，高 | 被 `backtest_current` 导入。CLI 按旧口径读 checkpoint 和 MT5 数据并写报告。 | → `legacy/backtesting/backtest_elite.py`。工作目录约定照旧。 |
| `backtest_xauusd.py` | 历史回测，高 | 导入 `scan_all_factors.solo_backtest`。原本导入即读策略、做回测并写 `xauusd_scan.json`。 | → `legacy/backtesting/backtest_xauusd.py`。加 CLI guard。 |
| `config.py` | 核心配置，高 | 核心包、历史脚本和测试共用；路径与配置影响研究代码哈希。 | 保留共享导入路径和内容。 |
| `download_pvc_5m.py` | 数据工具，高 | TqSdk 下载 PVC，固定 Windows 桌面 Parquet 路径，与 AkShare 版本输出相同。 | → `tools/data/download_pvc_5m.py`。加 CLI guard，删除固定认证路径与默认账号，保留输出路径。 |
| `fetch_all_domestic_futures.py` | 数据工具，高 | TqSdk 批量拉取，写 Windows 国内期货 Parquet。 | → `tools/data/fetch_all_domestic_futures.py`。加 CLI guard，用显式环境变量。 |
| `fetch_rubber_data.py` | 数据工具，高 | TqSdk 拉取四个橡胶周期。和全周期脚本共用部分 Parquet 目标。 | → `tools/data/fetch_rubber_data.py`。加 CLI guard，用显式环境变量。 |
| `fetch_rubber_full.py` | 数据工具，高 | TqSdk 拉取橡胶全周期，写 Windows 国内期货 Parquet。 | → `tools/data/fetch_rubber_full.py`。加 CLI guard，用显式环境变量。 |
| `live_trade.py` | 交易入口，高 | 调交易 runner，按脚本目录读取 `backtest_output/factor_scan.json`。`monitor_live_risk` 参考其品种清单。 | 保留。迁移因子扫描脚本时维持该产物契约。 |
| `main.py` | 历史训练，高 | 向四个入口提供 `train_group`，交易 runner 提示和 `run.py` 文档引用。无控制台时可能写旧 Windows 日志。 | 与四个调用者原位保留。 |
| `monitor_live_risk.py` | 交易诊断，高 | MT5、行情缓存、策略输出，默认品种与 `live_trade` 约定相关。 | 保留与实盘脚本的兼容路径，未验证在线行为。 |
| `prune_features.py` | 研究诊断，高 | 写脚本所在地的 `active_features.json`，核心特征注册与词表依赖其位置。 | 保留。迁移没有必要改变该路径契约。 |
| `research.py` | 活动研究入口，高 | 分区协议、审计源码版本哈希、实验路径、验证与最终评估。测试和文档直接引用。 | 保留。 |
| `run.py` | 交易入口，高 | 调用 `MT5StrategyRunner`，快速指南仍识别该入口。 | 保留。 |
| `run_backtest.py` | 活动回测入口，高 | Web 用固定路径启动，研究 CLI 与测试导入函数。 | 保留。 |
| `run_v1_backtest.py` | 历史回测，高 | 旧版公式 token、MT5 实时点差和行情。原本导入即连 MT5。 | 保留原 CLI 路径。将 MT5 初始化和回测放到 `main()`。 |
| `run_web.py` | 活动 Web 入口，中 | `start_web.bat`、文档及测试直接调用。 | 保留回环监听及原有 CLI。 |
| `save_metals_best.py` | 历史产物工具，高 | 从 checkpoint 覆盖交易 runner 消费的策略，写入脚本路径作为 `saved_at`。 | 保留路径及序列化约定。加 CLI guard 阻止导入时读写。 |
| `scan_all_factors.py` | 历史回测，高 | 被 XAUUSD 脚本导入。按工作目录写 `backtest_output/factor_scan.json`，交易入口消费该文件。 | → `legacy/backtesting/scan_all_factors.py`。保留输出契约。 |
| `times.py` | 独立历史训练，高 | Tushare、独立 Transformer、`data_cache_final.parquet`、图表输出。历史速读文档引用。 | → `legacy/training/times.py`。仅无缓存时要求环境 token，将精度设置放到显式入口，算法不变。 |
| `train_all.py` | 历史训练，高 | 导入 `train_single.train_single`，批量启动训练并共享产物布局。 | → `legacy/training/train_all.py`。与单品种入口一起迁移。 |
| `train_file.py` | 活动训练入口，高 | Web 管理器用固定路径启动，测试和研究 CLI 依赖，与新运行目录隔离。 | 保留。 |
| `train_ftmo.py` | 历史训练，高 | 导入 `main.train_group`，引用缺失的 `metals_comm` 配置，仍可训练其他已配置组。 | 与 `main.py` 保留。 |
| `train_ftmo_index.py` | 历史训练，高 | 导入 `main.train_group`，使用指数配置。 | 与 `main.py` 保留。 |
| `train_index.py` | 历史训练，高 | 导入 `main.train_group`，使用指数配置。 | 与 `main.py` 保留。 |
| `train_precious_metals.py` | 历史训练，高 | 导入 `main.train_group`，使用 `precious_metals` 配置。 | 与 `main.py` 保留。 |
| `train_single.py` | 历史训练，高 | 由 `train_all` 导入。CLI 从工作目录读写旧 checkpoint 和策略。 | → `legacy/training/train_single.py`。更新调用路径和用法。 |
| `verify_data_integrity.py` | 数据诊断，高 | TqSdk 重新抽样，再与 Windows Parquet 比对。原本导入即联网及读行情。 | → `tools/data/verify_data_integrity.py`。加 CLI guard，用显式环境变量。 |

## 边界与仍需人工处理的事项

- **认证。** TqSdk 与 Tushare 明文凭据从当前源码和示例消除。旧 Web 设置字段不再作为认证来源，也不再通过 `/api/settings` 返回。六个历史提交仍包含两类凭据，需对两个服务人工轮换。涉及路径、提交与环境变量见[凭据风险报告](security_credentials.md)。
- **Windows 路径。** 移除了 TqSdk 对旧 Windows `web_settings.json` 的绝对路径依赖。行情下载与校验的 Windows 路径、两份金属回测的 checkpoint 来源以及 `main.py` 的无控制台日志路径仍是历史运行环境的一部分。没有重定位任何真实行情、策略、日志约定或 checkpoint。
- **导入副作用。** 五个 TqSdk 数据脚本、两个登录或接口探针、XAUUSD 补跑、v1 回测和金属策略导出都将业务操作移至显式入口。仍有未纳入本轮的旧工具在导入时运行，例如 `legacy/training/smoke_test_constraints.py` 和 `tools/analysis/analyze_ckpt.py`。请使用明确的 `tests/` 范围，`scripts/test_*.py` 里仍有手工任务脚本。
- **金属组。** 原 `metals_comm` 使用 XAUUSD、AAVUSD、COCOA.c。当前配置已明确移除后两者，`precious_metals` 使用 XAUUSD、XAGUSD，因此不能按简单改名处理。两份旧回测在配置缺失时给出明确诊断。恢复历史配置仍需人工确认行情与策略兼容性。
- **兼容。** 被迁移的旧 CLI 要改用表中的新路径。从仓库根目录运行时，原相对产物路径不变。认证脚本需要显式进程环境。重构只在缺参、缺配置、空临时工作目录和禁止网络的条件下验证历史入口。未验证真实 Windows SDK、账户、旧策略兼容性或行情下载。

## 19 项基线失败

| 基线失败用例 | 分类 | 本轮处理 |
|---|---|---|
| `test_config.py::TestConfigCostRate::test_cost_rate_equals_0001` | 遗留配置 | 断言固定旧成本 `0.0001`，当前为 `0.0003`。保留。 |
| `test_config.py::TestConfigDataParams::test_min_bars_equals_100` | 遗留配置 | 旧断言期望 3000，当前为 300。保留。 |
| `test_e2e_pipeline.py::TestKeyNumbers::test_operator_count` | 断言过期 | 旧断言 66，当前注册 62。保留。 |
| `test_e2e_pipeline.py::TestKeyNumbers::test_vocab_size` | 断言过期 | 旧断言 131，当前词表 127。保留。 |
| `test_e2e_pipeline.py::TestStackVM::test_op_map_size_is_66` | 断言过期 | 旧断言 66，实际映射 62。保留。 |
| `test_features_extended.py::TestComputeFeaturesShape::test_output_shape_default` | 断言过期 | 旧断言 20 个特征，实际 65。保留。 |
| `test_features_extended.py::TestComputeFeaturesShape::test_feature_dim_equals_10` | 断言过期 | 用例名与断言自身已不一致，断言 20，实际 65。保留。 |
| `test_ops_ts.py::TestOpsConfigLength::test_ops_config_length_equals_22` | 断言过期 | 用例名 22、断言 28、当前注册 62。保留。 |
| `test_snapshot_restore.py::TestSnapshotRestoreAttentionParams::test_qk_norm_params_match_snapshot_after_restore` | 断言过期 | 模型已移除未调用的 `qk_norm`，测试要求该参数存在。保留。 |
| `test_training_time.py::test_record_and_summarize_session` | Fixture 错误 | 固定开始日期却读取运行当天时钟。测试固定时钟，已通过。 |
| `test_data_props.py::test_property1_fetcher_returns_canonical_dataframe` | Fixture 错误 | 缺少连接状态和缓存隔离。使用假的 MT5 上下文及空缓存 mock，已通过。 |
| `test_feature_props.py::test_property3_feature_tensor_shape` | 断言过期 | 属性断言 20 个特征，实际 65。保留。 |
| `test_prop_engine.py::test_alphagpt_forward_any_length` | 断言过期 | 测试假设总有 critic 张量，当前 `AlphaGPT.forward` 返回 `(logits, None)`。保留。 |
| `test_prop_features.py::test_compute_features_shape_and_nan_free` | 断言过期 | 属性断言 20 个特征，实际 65。保留。 |
| `test_prop_ops.py::test_all_ts_ops_no_nan_inf_random` | Fixture 错误 | 对三元算子只传两个参数。按声明元数传入参数，已通过。 |
| `test_prop_ops.py::test_all_ts_ops_no_nan_inf_zeros` | Fixture 错误 | 同一调用错误。零张量检查通过。 |
| `test_prop_ops.py::test_all_ts_ops_no_nan_inf_large_values` | Fixture 错误 | 同一调用错误。大值检查通过。 |
| `test_prop_ops.py::test_all_ts_ops_no_nan_inf_constant_input` | Fixture 错误 | 同一调用错误。常量输入检查通过。 |
| `test_config_fields.py::TestFeatureNamesSmoke::test_feature_names_length_matches_input_dim` | 遗留配置 | 根配置 `INPUT_DIM=20` 与实际注册 65 不一致。需另查旧消费者，保留。 |

本轮未确认需要修改研究生产算法的新增失败。6 项修复均在测试端完成。

## 验证

| 范围相同的安全测试 | 通过 | 失败 | 排除 | 警告 |
|---|---:|---:|---:|---:|
| main `cb6fa416f111` | 328 | 19 | 3 | 2 |
| Phase 2 | 339 | 13 | 3 | 2 |

新增通过包括 6 项旧测试修复和 5 项凭据回归测试，新增失败 0。已对照 JUnit 用例标识及剩余失败签名。使用现有 Python 3.11.18 环境，无需安装依赖。执行的范围为：

```sh
python -m pytest -q tests/unit tests/property tests/smoke \
  --deselect=tests/unit/test_research_causality.py::test_validation_cannot_change_replay_pools_or_restart_weights \
  --deselect=tests/unit/test_research_isolation.py::test_small_offline_cli_end_to_end \
  --deselect=tests/unit/test_research_web_training.py::test_web_worker_two_step_training_is_offline_and_isolated
```

macOS 文件选择及 loopback 测试单独运行，11 项通过。17 个 CLI 检查和 22 个模块导入检查在空临时目录中完成。检查屏蔽外部 SDK、网络连接和真实产物访问。FastAPI 以临时设置执行进程内 ASGI 启动与关闭，首页、三个静态资源和健康接口均返回 HTTP 200，无任务或实时线程启动。所有跟踪的 Python 源码编译通过。许可证、上游 Attribution、研究核心、实验协议及现有产物的路径和文件元数据保持不变。
