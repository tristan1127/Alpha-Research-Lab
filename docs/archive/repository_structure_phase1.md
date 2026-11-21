# Repository Structure Cleanup

第一阶段在 `refactor/v2-foundation` 上整理了 37 个 Python 文件和 5 篇历史文档。根目录的 Python 文件由 68 个减至 31 个。对照起点是 `42baf41c84952015f3040dd78b0e5cc5df8a2301`。

```text
Alpha-Research-Lab/
├── README.md / LICENSE / HANDOFF.md
├── research.py / run_web.py / run_backtest.py / train_file.py
├── config.py
├── 其余根目录 Python 文件（见保留表）
├── model_core/
├── data_pipeline/
├── backtest_viz/
├── strategy_manager/
├── execution/
├── web/
│   ├── data_sources/
│   └── static/
├── tests/
│   ├── property/
│   ├── smoke/
│   └── unit/
├── tools/
│   ├── analysis/
│   ├── benchmarks/
│   ├── data/
│   └── diagnostics/
├── legacy/
│   ├── backtesting/
│   ├── integrations/
│   └── training/
├── scripts/
├── strategies/                  # 版本库中的策略说明
├── utils/
├── lord/                        # 既有独立实验
└── docs/
    ├── archive/
    └── images/
```

迁移后的脚本路径以仓库根目录为调用点，例如 `python tools/data/download_okx_klines.py --help`。需要导入项目模块的脚本按新文件深度定位仓库根目录。脚本原有的工作目录相对路径继续由调用者的工作目录决定。OKX 下载日志仍定位到仓库根目录的 `logs/`。`tools/data/` 可追踪源码，原有市场数据忽略规则继续生效。旧版分析和回测输出沿用各自的历史口径。

## Python 文件迁移表

依赖调查检查了 Git 跟踪的源文件、测试、脚本与文档中的 imports、动态调用、进程入口、文件路径及命令引用。下表记录了影响移动决定的依赖或运行副作用。迁移项没有发现指向原文件路径的仓库内运行调用。

| 原路径 | 新路径 | 分类 | 用途及依赖 |
|---|---|---|---|
| `analyze_ckpt.py` | `tools/analysis/analyze_ckpt.py` | Legacy Experiment | 读取最近的 checkpoint，使用 VM 和 MT5 数据管理器统计交易频率。 |
| `analyze_index_overfit.py` | `tools/analysis/analyze_index_overfit.py` | Legacy Experiment | 读取 Windows 指数 checkpoint，统计历史训练指标。 |
| `analyze_index_overfit2.py` | `tools/analysis/analyze_index_overfit2.py` | Legacy Experiment | 读取指数策略和离线 MT5 缓存，用 VM 做分段分析。 |
| `analyze_results.py` | `tools/analysis/analyze_results.py` | Legacy Experiment | 读取 Windows 路径下的训练历史及最优策略。 |
| `generate_factor_equity_curves.py` | `tools/analysis/generate_factor_equity_curves.py` | Legacy Experiment | 依赖策略 JSON、VM 和 MT5 缓存，写 `backtest_output/`，可选在线更新。 |
| `read_progress.py` | `tools/analysis/read_progress.py` | Legacy Experiment | 读取固定 checkpoint，用 VM 和 MT5 数据计算信号统计。 |
| `trace_index_factor.py` | `tools/analysis/trace_index_factor.py` | Legacy Experiment | 从指数策略与离线缓存追踪 VM 步骤。 |
| `_scan_deps.py` | `tools/diagnostics/_scan_deps.py` | Diagnostic Utility | 从工作目录扫描 Python AST，报告第三方依赖。 |
| `check_ckpt.py` | `tools/diagnostics/check_ckpt.py` | Diagnostic Utility | 汇总 Windows 金属组 checkpoint 的最近记录。 |
| `check_ckpt2.py` | `tools/diagnostics/check_ckpt2.py` | Diagnostic Utility | 抽样检查 Windows 金属组 checkpoint 的步数与重启。 |
| `check_ckpt3.py` | `tools/diagnostics/check_ckpt3.py` | Diagnostic Utility | 列出 Windows 金属组 checkpoint 的字段、分数和熵。 |
| `check_ckpt4.py` | `tools/diagnostics/check_ckpt4.py` | Diagnostic Utility | 查看 Windows 最新金属组 checkpoint 的历史条目。 |
| `check_ckpt5.py` | `tools/diagnostics/check_ckpt5.py` | Diagnostic Utility | 查看 Windows 最新金属组 checkpoint 的历史字段长度及尾部。 |
| `check_metals_status.py` | `tools/diagnostics/check_metals_status.py` | Diagnostic Utility | 查看 Windows 金属组 checkpoint 的停滞与验证分数。 |
| `inspect_checkpoint.py` | `tools/diagnostics/inspect_checkpoint.py` | Diagnostic Utility | 查找工作目录下的最新指数 checkpoint。 |
| `show_strategies.py` | `tools/diagnostics/show_strategies.py` | Diagnostic Utility | 读取 `strategies/best_*.json`，使用项目词表解码。 |
| `check_data_coverage.py` | `tools/data/check_data_coverage.py` | Data Utility | 检查 `Config` 定义的品种及离线缓存覆盖。 |
| `check_data_details.py` | `tools/data/check_data_details.py` | Data Utility | 读取指定 Windows Parquet，检查 OHLC、零成交量及跳变。 |
| `check_domestic_data.py` | `tools/data/check_domestic_data.py` | Data Utility | 扫描 Windows 国内期货 Parquet 的字段、时间和价格。 |
| `deep_check_all.py` | `tools/data/deep_check_all.py` | Data Utility | 汇总 Windows Parquet 中的价格、成交量和时间异常。 |
| `deep_investigate.py` | `tools/data/deep_investigate.py` | Data Utility | 对 Windows 期货文件做夜盘、间隔及残留 bar 排查。 |
| `download_full_history.py` | `tools/data/download_full_history.py` | Data Utility | 经 MT5 下载 H1 行情，保存至 `Config.KLINE_CACHE_DIR`。 |
| `download_okx_klines.py` | `tools/data/download_okx_klines.py` | Data Utility | 请求 OKX 公开行情，写 Parquet、下载清单和根目录日志。 |
| `download_pvc_5m_full.py` | `tools/data/download_pvc_5m_full.py` | Data Utility | 经 AkShare 合并 PVC 合约，写原有 Windows 输出路径。 |
| `find_aligned_symbols.py` | `tools/data/find_aligned_symbols.py` | Data Utility | 使用 MT5 更新 `KlineCache`，将对齐列表写到 `strategies/`。 |
| `verify_rubber.py` | `tools/data/verify_rubber.py` | Data Utility | 读取指定 Windows 橡胶 Parquet，检查 OHLC 和成交量。 |
| `benchmark_speed.py` | `tools/benchmarks/benchmark_speed.py` | Diagnostic Utility | 使用离线缓存与 `AlphaEngine` 测训练速度。 |
| `smoke_test_constraints.py` | `legacy/training/smoke_test_constraints.py` | Legacy Experiment | 导入时直接用离线缓存开始约束检查训练。 |
| `train_ftmo_island.py` | `legacy/training/train_ftmo_island.py` | Legacy Experiment | 通过 `IslandAlphaEngine` 训练指数品种。 |
| `backtest_index_best.py` | `legacy/backtesting/backtest_index_best.py` | Legacy Experiment | 读取指数策略和 MT5 数据，输出旧版报表。 |
| `deep_backtest_metals.py` | `legacy/backtesting/deep_backtest_metals.py` | Legacy Experiment | 读取金属组策略，产出旧版分品种与分折回测报告。 |
| `rigorous_backtest_audit.py` | `legacy/backtesting/rigorous_backtest_audit.py` | Legacy Experiment | 旧版策略成本压力与独立回测，使用 MT5 缓存或在线行情。 |
| `run_backtest_new_account.py` | `legacy/backtesting/run_backtest_new_account.py` | Legacy Experiment | 依赖 Windows MT5，以新账号的品种名复算旧公式。 |
| `verify_all_strategies.py` | `legacy/backtesting/verify_all_strategies.py` | Legacy Experiment | 离线验证历史策略，输出 `verification_results.json`。 |
| `_test_akshare.py` | `legacy/integrations/_test_akshare.py` | Legacy Integration | 独立行情探针，导入时调用 AkShare。 |
| `get_spreads.py` | `legacy/integrations/get_spreads.py` | Legacy Integration | 导入时读取 MT5 实时报价并打印点差。 |
| `test_tqsdk_limits.py` | `legacy/integrations/probe_tqsdk_limits.py` | Legacy Integration | 读取本机设置并探测 TqSdk K 线限制。改用 `probe_` 前缀以避免 pytest 按文件名收集。 |

| 原文档 | 新路径 |
|---|---|
| `AlphaMaster_Codex_Research_Audit_Prompt.md` | `docs/archive/AlphaMaster_Codex_Research_Audit_Prompt.md` |
| `CATREADME.md` | `docs/archive/CATREADME.md` |
| `move_ai_panel_20260721.md` | `docs/archive/move_ai_panel_20260721.md` |
| `tongdaxin_fix_20260803_153000.md` | `docs/archive/tongdaxin_fix_20260803_153000.md` |
| `vm_rolling_zscore_fix_20260803_154900.md` | `docs/archive/vm_rolling_zscore_fix_20260803_154900.md` |

## 保留在根目录的 Python 文件

| 文件 | 分类 | 原位保留原因 |
|---|---|---|
| `research.py` | Active Entry Point | 离线研究 CLI。`code_version()` 从仓库根目录索引受审计源码并通过 `git rev-parse HEAD` 记录提交。实验分区路径由 manifest 和实验目录解析。 |
| `run_web.py` | Active Entry Point | 文档与 `start_web.bat` 直接调用。 |
| `run_backtest.py` | Active Entry Point | Web 回测管理器以固定根目录路径启动子进程。`research.py` 与会计测试还会导入其函数。 |
| `train_file.py` | Active Entry Point | Web 训练管理器以固定根目录路径启动子进程，CLI 及隔离测试依赖该入口。 |
| `config.py` | Core Module | 多个核心包、入口和测试直接导入共享配置。 |
| `main.py`、`train_ftmo.py`、`train_ftmo_index.py`、`train_index.py`、`train_precious_metals.py` | Legacy Experiment | 四个入口直接导入 `main.train_group`。交易 runner 的缺失策略提示也指向 `main.py`。 |
| `train_all.py`、`train_single.py` | Legacy Experiment | 批量训练直接导入单品种训练函数，两者共享训练产物布局。 |
| `backtest_current.py`、`backtest_elite.py` | Legacy Experiment | 前者导入后者的回测函数，依赖共同的策略输出路径。 |
| `backtest_xauusd.py`、`scan_all_factors.py` | Legacy Experiment | 前者导入后者的回测函数，后者生成 `backtest_output/factor_scan.json` 供 `live_trade.py` 读取。 |
| `live_trade.py`、`monitor_live_risk.py` | Legacy Integration | 交易入口按脚本位置读取因子扫描产物。风险监控与交易入口共用约定的品种列表。 |
| `run.py` | Legacy Integration | 原 MT5 实盘入口，直接调用 runner，macOS 快速指南仍引用该文件。 |
| `prune_features.py` | Unknown / Dependency-Sensitive | 写入根目录的 `active_features.json` 会影响特征白名单和公式词表。 |
| `backtest_all_groups.py`、`backtest_detailed.py` | Unknown / Dependency-Sensitive | 基线导入触发 `KeyError: 'metals_comm'`。主流程还可能从旧 checkpoint 覆盖金属组策略。 |
| `run_v1_backtest.py` | Legacy Experiment | 顶层立即初始化 MT5 并拉取行情，无法在安全条件下验证原有入口。 |
| `save_metals_best.py` | Unknown / Dependency-Sensitive | 导入时可覆盖交易 runner 消费的金属组策略，且将脚本目录写进策略元数据。 |
| `_test_tqsdk_login.py` | Legacy Integration | 顶层登录探针含疑似硬编码凭据。 |
| `download_pvc_5m.py`、`fetch_all_domestic_futures.py`、`fetch_rubber_data.py`、`fetch_rubber_full.py`、`verify_data_integrity.py` | Data Utility | 存在硬编码账户回退，运行时连接 TqSdk 并读取或更新历史数据。 |
| `times.py` | Legacy Experiment | Tushare 历史训练与回测实验，含疑似硬编码 API token。 |

## 验证范围

使用现有 Python 3.11.18 环境。批次验证覆盖迁移文件的语法编译、安全模块加载和相关现有测试。对于导入即读取真实 checkpoint、连接外部服务、写入历史产物或运行训练的脚本，采用源码编译和路径差异检查。

| 批次 | 验证 |
|---|---|
| 诊断工具 | 9 个脚本编译通过，5 个脚本在空临时目录加载通过。策略数据与 Parquet 命名测试 16 项通过。 |
| 分析与数据工具 | 17 个脚本编译通过，4 个脚本在空临时目录加载通过。仓库根目录直接运行 OKX 工具 `--help` 成功。研究会计及隔离测试 36 项通过，排除 1 个会实际训练和评估的用例。 |
| 基准、旧回测、训练及集成 | 11 个脚本编译通过，6 个受入口保护的脚本加载通过。因果性、Web worker 隔离及回测测试 13 项通过，排除 2 个会执行训练的用例。 |
| 文档 | 归档 5 篇，更新 README 的结构说明与原审计报告中的路径。 |

四个主入口和相关核心模块导入通过。`research.py --help`、`run_web.py --help` 都退出 0。`run_backtest.py`、`train_file.py` 未实现标准帮助，使用 `--help` 在空临时工作目录进行无输入检查，分别在无策略、缺少 `--data-file` 时退出 1，与原有输出一致。Web 在进程内发出 ASGI GET 请求，首页和 `app.js`、`style.css`、`bg.js` 均返回 HTTP 200。验证未进入 ASGI 生命周期，也未调用业务 API。上次临时检查依赖当前环境未安装的 `httpx2`。本次直接调用 ASGI 完成了验证。

| 同一测试范围 | 通过 | 失败 | 排除 | 警告 |
|---|---:|---:|---:|---:|
| 迁移前 | 317 | 19 | 3 | 2 |
| 迁移后 | 317 | 19 | 3 | 2 |

新增失败 0，修复原有失败 0。19 个失败用例的 JUnit 标识完全一致。归一化对象内存地址和一项训练时长测试随检查日期变化的秒数后，失败消息也完全一致。历史失败详见[审计报告](../research_audit_final_report.md#7-测试记录与-19-项历史失败)。两条警告来自已有的 FastAPI `on_event` 弃用提示。

在仓库根目录，用已有研究环境运行同一范围：

```sh
python -m pytest -q tests/unit tests/property tests/smoke \
  --deselect=tests/unit/test_research_causality.py::test_validation_cannot_change_replay_pools_or_restart_weights \
  --deselect=tests/unit/test_research_isolation.py::test_small_offline_cli_end_to_end \
  --deselect=tests/unit/test_research_web_training.py::test_web_worker_two_step_training_is_offline_and_isolated
```

三个排除项一致，均会执行训练，离线端到端用例还会评估合成 Final Holdout。源码路径与内容检查确认 `code_version()` 纳入的文件保持原样，新的本地提交会更新其返回的 Git 提交号。既有本地研究产物仅核对了文件路径、大小、修改时间和 inode。真实 Final Holdout 内容没有被读取、复制、哈希或评估。

## 已知技术债务与凭据

- 历史脚本中仍保留 Windows 绝对路径、可选 SDK、导入即执行以及会覆盖策略或行情的行为。`legacy/` 及 `tools/` 包含历史工具，目录位置不代表它们安全可运行。使用显式 `tests/` 范围执行自动测试，仓库的 `scripts/test_*.py` 中仍有会启动训练或修改运行产物的手工脚本。
- 金属组配置缺失会使两个旧回测脚本在导入阶段失败。当前主入口的研究口径与旧脚本的回测算法各自保留。
- TqSdk 疑似明文登录凭据涉及 `_test_tqsdk_login.py`、`download_pvc_5m.py`、`fetch_all_domestic_futures.py`、`fetch_rubber_data.py`、`fetch_rubber_full.py`、`verify_data_integrity.py`、`web/settings.py`、`web/data_sources/domestic_futures_source.py`、`web_settings.example.json`。`times.py` 包含疑似明文 Tushare token。有效性未验证。如已无法确认凭据失效，应撤销或轮换，并单独处理源代码及已发布历史中的遗留内容。
