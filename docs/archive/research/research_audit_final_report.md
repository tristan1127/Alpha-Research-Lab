> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# AlphaMaster 最终研究审计报告

验收日期：2026-11-18（Asia/Singapore）。范围：本地 Parquet、公式搜索、离线研究回测与现有 Web UI。

## 1. 结论与现场

**达到有条件的 Offline Research Ready：可以开始可复现的小规模开发实验；不构成策略有效、独立样本外收益或实盘就绪的证明。**

- 分支：`research/backtest-audit-holdout`；HEAD：`666c20829c439f4947b0f4138ff622c8fda3a538`。
- 工作区保留未提交修改与新增文件；未重新建分支，未 commit/push/merge/reset。
- Transformer 与 Formula Vocabulary 未修改；不接账户、不下单、不运行 9000 steps。
- 真实 SPY 仅有切分数据，没有新 Training、Validation Backtest 或 Final Holdout Evaluation。
- `model_core/config.py` 中 20 steps / Batch 32 是审计开始前的用户修改；`.before-demo` 也是原有文件。两者未覆盖。
- 本轮补上 `research.py validate`：复用同一账本，只评分固定 Validation 区间，生成三种 Baseline。没有新建另一套回测实现。

完整操作说明见 [offline_research_workflow.md](offline_research_workflow.md)。完成交付后的停止点是：保留现有实验与未提交 diff，等待用户选择正式开发训练计划。

## 2. P0 数学口径与会计一致性

展示与研究评估使用 `cash_units_v2`，初始资本为 1。每个开盘先对旧仓位按市价计值，再以成本后的 Equity 为基数调整目标仓位。

```text
marked_equity = old_cash + old_units * open_price
new_notional = target_weight * equity_after_cost
fee = cost_rate * abs(new_notional - old_units * open_price)
equity_after_cost = marked_equity - fee
new_units = new_notional / open_price
new_cash = equity_after_cost - new_notional
equity_after_cost = new_cash + new_units * open_price
```

代码解析求解费用方程。目标仓位限制在 [-1, 1]，long-only 模式把负仓位截为零。空头卖出所得计入 Cash，但不等同于财富；短仓或分数仓位因价格变化发生的漂移再平衡也要付费。账户资不抵债时报错，不剪裁为漂亮收益。

| 指标 | 原口径 | 修复后定义 |
| --- | --- | --- |
| Total Return | 近似 log-PnL 的累计和直接当作百分比 | `final_equity / initial_equity - 1`；JSON 为小数，UI/CLI 为百分比 |
| Equity | `cumsum(pnl)` | Cash + Units × Open；等价于 simple account returns 的复利连乘 |
| Maximum Drawdown | 硬编码 0 | `max(1 - equity / running_peak)`，峰值包含初始资本 1，回撤以正数表示 |
| CAGR | 缺少一致的实际日期定义 | `final_equity ** (1 / calendar_years) - 1`；一年按 365.25 天 |
| Sharpe | 训练统计与报告计数不一致 | 净持有期收益均值 / 总体标准差 × √年区间数；无风险利率 0 |
| Sortino | 与训练启发式混用 | 均值 / `sqrt(mean(min(return,0)^2))` × √年区间数；目标收益 0 |
| Fees/Slippage | 目标权重变化的近似扣费 | 实际成交名义金额 × 单边成本，包括漂移再平衡、反手与最终平仓 |

首个开盘只有入场费用，不是额外持有周期。风险统计把它与第一个 open-to-open 收益复合，后续按实际持有区间计算；年区间数由区间数量 / 实际日历年数决定。Equity 曲线仍在首个开盘立即体现费用。滚动 Sharpe 窗口不足为 null，不作 ±20 剪裁。

标准差为零、无下行样本等不可定义风险比率采用明确的 **0 展示约定**，不意味着风险优良。无有效日历跨度或数值溢出时 CAGR 为 null。Zero Position 的收益、回撤、CAGR 和风险比率为 0。

CLI 参数 `--commission 0.02 --slippage 0.01` 表示单边 0.02% + 0.01% = **0.0003**；引擎收小数。Slippage 在此是按名义金额扣除的现金摩擦，并非真实订单簿/不利成交价模拟。没有利息、借券费、融资、股息现金流、保证金强平或税费模型。

Trade 是一个连续同方向持仓段，包括其同向调整，至清仓、反手或末日平仓结束。Trade Count 不是订单数量；Win Rate 是净盈利持仓段占比；Profit/Loss Ratio 是平均盈利 / 平均亏损绝对值，缺少任一侧时为 null。Trade PnL 以初始资本为单位，反手两腿各分摊一次费用，所有已平仓 Trade PnL 之和等于最终 Equity − 1。

手算回归包括：开盘 100 → 110 → 88 → 96.8，Equity 1 → 1.1 → 0.88 → 0.968，Return −3.2%，MDD 20%；平价、单边 1% 成本的全仓多头往返财富为 `0.99/1.01`。另有多空、分数仓位、短仓漂移、反手、最终 Cash、零交易及费用单位检查。

CLI、JSON、PNG、HTML 报告与 Web 指标共用会计定义。多标的组合按初始等额资本分账的财富平均，不再用收益率平均暗示免费再平衡。

## 3. 时间对齐与基准

- close[t] 后得到因子，open[t+1] 成交；该持仓承受 open[t+1] → open[t+2] 的市场变化。
- `target_ret[t] = log(open[t+2]/open[t+1])` 已经前移，IC 必须比较 factor[t] 与 target_ret[t]，不能再移一日。
- 每次评估从现金开始，末个开盘强制平仓；最后两个尚无完整持有期的 close 信号不用于开新仓。
- Buy & Hold 全程做多；Momentum 为 close[t] > close[t−20] 的 20-bar long/cash 策略，下一开盘执行；Zero Position 始终空仓。
- 三种 Baseline 与策略共用评估开盘、成本与平仓政策；Baseline 均不做空。研究策略默认 long-only，允许做空必须在 split 时显式冻结 `--allow-short`。
- D1 时间戳是 UTC 日期标签，并非美股交易所真实开盘时刻；收益按相邻观测开盘计算，未建盘中执行模型。

## 4. Training Objective 与 P1 隔离

训练保留并明确命名为 `approximate_log_pnl_v4_train_only_search`：
`position * forward_log_return - target_weight_turnover * cost`。它是公式搜索启发式，包含原有 clipped/downside-std 等 reward 组件，不是账户收益、报告 Sortino 或财富回撤。未用 `exp(cumsum(...))` 冒充实际记账。

为纠正已验证的问题，必要的训练语义变化如下：

| 路径 | 修复及证据 |
| --- | --- |
| IC 标签 | 去掉 target 上的额外 shift；手算相关性测试与 property test 同时校正 |
| 切分与成本 | 固定按时间的 Train/Validation，20-bar purge；各段从现金计入场成本，排除尾部两行不可用标签 |
| VM Normalization | 删除依赖全段方差的分支；500-bar warm-up 对任意前缀一致，避免因序列长短而改变过去输出 |
| Features/Operators | 保留已有因果特征实现；未来价格/成交量扰动与全部 62 个算子前缀测试通过 |
| Reward / IC / EMA | 只使用 Training 片段；训练年化频率也只看 Training 时间戳 |
| Elite Replay | 用 Training reward 决定入池、权重和回放 |
| Factor Pool | 所有合格候选按 Training reward 入池，向量只保存 Training 片段；不再只收 Validation 冠军 |
| Restart Snapshot | 按 Training 最优 reward 保存快照和停滞计数；Validation 排名不能改变重启权重或噪声状态 |
| Checkpoint / Strategy | 新研究只允许 from-scratch；协议、objective、cutoff、vocab 与冻结文件哈希校验拒绝旧产物混入 |
| Final Holdout | 独立物理文件与 sealed sidecar；普通 loader、Training、普通回测有边界保护；显式最终命令才读取 |

强制两次重启的测试，仅改变 Validation 排名和时间戳，最终模型参数、快照、Elite/Factor Pools 与训练年化值保持一致。该测试在重启修复前实际失败。Validation 只用于候选选择，仍是被反复查看的开发集；不能当作无偏最终测试。

原 walk-forward helper 与 gap 回归测试保留，但实际研究训练使用固定的单个冻结 fold，不再把较早 Validation 轮回收入训练。

## 5. 数据、时间戳与实验元信息

现有实验根目录：`research_runs/SPY_audit_20261117/`。

| 用途 | 日期 / 索引（左闭右开） | 行数 |
| --- | --- | ---: |
| 物理 `train_validation/SPY_D1.parquet` | 2005-02-25 至 2023-12-29 | 4,743 |
| Training 信号 `0,3774)` | 2005-02-25 至 2020-02-25 | 3,774 |
| Purge 信号 `[3774,3794)` | 2020-02-26 至 2020-03-24 | 20 |
| Validation 信号 `[3794,4741)` | 2020-03-25 至 2023-12-27 | 947 |
| 开发集尾部，仅作标签端点 | 2023-12-28 至 2023-12-29 | 2 |
| 物理 `final_holdout/SPY_D1.parquet` | 2024-01-02 至 2026-11-16 | 722 |

日期边界是 `<2024-01-01` / `>=2024-01-01`。Purge 指不评分的信号行：最后 Training 标签可用 gap 内两个开盘，最晚退出 2020-02-27，不碰 Validation；Validation 标签不跨入 Holdout。Validation 账户评估首个成交日为 2020-03-26，末日 2023-12-29。实际 SPY 尚未执行该评估。

原始 SPY 的 Unix seconds 被截短约 1000 倍。新 loader 不再猜单位或静默排序/去重；切分显式使用 `--time-repair daily-seconds-div1000`，按 D1 UTC 午夜日期恢复与 `floor(seconds/1000)` 一致的时间，记录修复方式和数据哈希，只写新分区。该恢复不是外部来源核验；必须与新下载 CSV 日期交叉检查。原文件 SHA-256：
`d61b3b1725221f3041bb72fbbb3e942cbd7e4b210feff274e102fde80c321d95`。

合成数据生成器也修正了 pandas datetime 底层 us/ns 假设错误，直接生成 Unix seconds；原 DEMO 文件未改动。

严格校验涵盖 time 单位、排序、重复、有限数值、正价格、OHLC 上下界、非负 volume/tick_volume、单标的。缺口仅报告，不填充、不认证交易日历。CSV 导入拒绝 HTML 验证页，记录原 CSV 和 Parquet 哈希、来源与调整口径未知标记。

训练时不打开、也不 hash Holdout 文件。合成测试将其物理移走，Training 和 Validation Backtest 仍能完成。最终评估允许带入全部历史 warm-up，因为存在累计算子，但账户从 Holdout 首个开盘现金入场，仅统计之后收益。

`training/run_config.json`、`completed.json` 和 `frozen_strategy.json` 保存随机种子、Git commit、`code_sha256`、所有 ModelConfig、数据/manifest 哈希、日期 fold、成本、做空约定、vocab、objective/accounting version。`source_sha256` 独立表示原数据哈希。旧 split manifest 无独立代码哈希，但新训练 receipt 会在搜索前冻结当前代码。

最终命令先校验冻结材料，再以排他方式建立永久 `final_evaluation.json`，之后才读取 Holdout；重复评估、后续训练/Validation 被拒绝。即使最终计算中途失败，标记也不删除。这是每个实验的应用层保护，不能阻止人为复制数据、篡改全部 receipt 或“看过再忘掉”。

## 6. SPY Holdout 污染结论

旧 Demo 已使用包含 2024 年以后行情的完整 SPY 数据。新的代码隔离不能撤销这段历史暴露。

**2024–2026 可以用于注明污染限制的历史检验，不能称为用户和研究过程从未接触过的首次独立测试。** 更改日期标签、重新下载同一行情、重新初始化 Transformer 都不能恢复独立性。

真正前瞻检验需要先冻结研究与选择协议，再保留未来新到达数据，或使用可证明此前封存、未参与开发的合适数据集。当前 SPY manifest 标记 `demo_exposed`；本轮没有消耗其正式最终评估。

## 7. 测试记录与 19 项历史失败

上轮日志已存在且重新检查：`/tmp/alphamaster-final-suite-20261118.log` 为 **320 passed / 19 failed / 2 warnings**；原始 HEAD 独立 archive 的 `/tmp/alphamaster-head-20261118.log` 为 **275 passed / 19 failed**。这两行是历史证据，不冒充本轮新执行结果。

本轮重新验收结果列在报告末尾，含独立 HEAD 对照、关键测试、合成 E2E 与 Web 启动证据。

以下 19 项在原始 HEAD 与审计分支均失败，未删除、跳过或为凑数改写。节点名省略 `tests/` 前缀。

| # | 测试节点 | 实际原因 | 影响分类 |
| ---: | --- | --- | --- |
| 1 | `unit/test_config.py::TestConfigCostRate::test_cost_rate_equals_0001` | 断言 .0001，配置 .0003 | 过时成本断言；实际单位有新测试 |
| 2 | `unit/test_config.py::TestConfigDataParams::test_min_bars_equals_100` | 断言 3000，配置 300，名字也过时 | 过时门槛断言 |
| 3 | `unit/test_e2e_pipeline.py::TestKeyNumbers::test_operator_count` | 预期 66，实际 62 | 过时算子计数 |
| 4 | `unit/test_e2e_pipeline.py::TestKeyNumbers::test_vocab_size` | 预期 131，实际 127 | 过时词表计数 |
| 5 | `unit/test_e2e_pipeline.py::TestStackVM::test_op_map_size_is_66` | 预期 66，实际 62 | 过时 VM 计数 |
| 6 | `unit/test_features_extended.py::TestComputeFeaturesShape::test_output_shape_default` | 预期 20，实际 65 个 feature | 过时维度断言 |
| 7 | `unit/test_features_extended.py::TestComputeFeaturesShape::test_feature_dim_equals_10` | 实际断言 20，输出 65 | 过时维度断言 |
| 8 | `unit/test_ops_ts.py::TestOpsConfigLength::test_ops_config_length_equals_22` | 实际断言 28，输出 62 | 过时算子计数 |
| 9 | `unit/test_snapshot_restore.py::TestSnapshotRestoreAttentionParams::test_qk_norm_params_match_snapshot_after_restore` | 要求存在 qk_norm 命名参数，当前模型无此参数 | 过时架构契约；未修改 Transformer |
| 10 | `unit/test_training_time.py::test_record_and_summarize_session` | 固定 2026-07-14 开始时间，未冻结当前时钟却断言耗时 0 | 测试时钟 fixture 错误 |
| 11 | `property/test_data_props.py::test_property1_fetcher_returns_canonical_dataframe` | 只 mock MT5 可用性，未设置已初始化连接；离线 guard 返回空表 | 测试 mock 不完整；未连接真实 MT5 |
| 12 | `property/test_feature_props.py::test_property3_feature_tensor_shape` | 20 vs 65 features | 过时维度断言 |
| 13 | `property/test_prop_engine.py::test_alphagpt_forward_any_length` | 对 None 调 isnan；现 REINFORCE 模型辅助输出为 None | 过时返回值契约 |
| 14 | `property/test_prop_features.py::test_compute_features_shape_and_nan_free` | 20 vs 65 features | 过时维度断言 |
| 15 | `property/test_prop_ops.py::test_all_ts_ops_no_nan_inf_random` | 用两个参数调用三元 IF_GT | 过时算子 arity fixture |
| 16 | `property/test_prop_ops.py::test_all_ts_ops_no_nan_inf_zeros` | 同上 | 同上 |
| 17 | `property/test_prop_ops.py::test_all_ts_ops_no_nan_inf_large_values` | 同上 | 同上 |
| 18 | `property/test_prop_ops.py::test_all_ts_ops_no_nan_inf_constant_input` | 同上 | 同上 |
| 19 | `smoke/test_config_fields.py::TestFeatureNamesSmoke::test_feature_names_length_matches_input_dim` | 根 Config.INPUT_DIM=20，与注册的 65 features 不一致 | **遗留配置元数据问题**；研究模型使用 ModelConfig/vocab 维度，未在本次扩展清理 |

分类：18 个过时断言/fixture/接口契约，1 个遗留配置一致性问题；均为原始 HEAD 已存在。后续修理应先确认预期接口，不能据此直接删除测试。已修正的 IC property test 不属于这 19 项：它的时间对齐定义有独立手算证据。

## 8. 尚未完成及研究风险

- 全仓库测试仍有上述 19 失败，不是全绿；其他旧训练/回测脚本未全部纳入新协议。
- 旧多标的 CLI 的组合 Profit/Loss Ratio 仍是各标的比值的平均，不是汇总全部 Trade 后计算的组合指标。正式 `research.py` 采用每标的独立实验，不把该旧组合字段作为研究证据。
- SPY 数据源、拆股/分红调整未知，不能当作已认证 Total Return。MDD 只观察执行开盘，没有盘中风险。
- 多次选择 Validation 与比较 budgets/seeds 仍存在选择偏差；2-step smoke 只验证流程，不证明信号或收益。
- 每实验一次的逻辑限制不等同于不可篡改实验注册；当前不提供正式 checkpoint resume。
- Web 测过真实本机 HTTP 启动与关键路由、隔离 worker，但未进行人工完整点击/视觉验收。仅限 localhost；旧在线功能、账户权限、凭据管理与公网安全未达到实盘审计要求。遗留源码中仍有默认凭据字段，实盘前需清理并轮换相关凭据；本轮未使用这些字段。
- 尚无借券、交易所日历、实际滑点/成交量约束、资金/订单风控、故障恢复和券商沙盒验证。实盘前均需独立验证，当前不接交易账户。

建议先补充数据质量：用户手动下载 SPY、QQQ、IWM、TLT、GLD 的独立 daily CSV 和调整说明，逐一导入，别合并成单时间序列。暂不增加大额计算预算；先做 20-step 开发烟雾测试，再预先确定 100/500-step 对照与 seeds。不要看 Holdout 来决定预算。

## 9. 修改文件与用途

以下为审计文件，既包含上轮已完成改动，也包含本轮补齐部分；原有用户 Config 修改另列，不混入审计功劳。

| 用途 | 文件 |
| --- | --- |
| 账户账本、指标、图表、CLI、基准 | `backtest_viz/engine.py`、`backtest_viz/metrics.py`（新增）、`backtest_viz/chart.py`、`backtest_viz/report.py`、`run_backtest.py` |
| 训练/归一化/旧产物保护 | `model_core/backtest.py`、`model_core/engine.py`、`model_core/vm.py`、`train_file.py` |
| 数据与研究 CLI | `data_pipeline/parquet_manager.py`、`data_pipeline/validation.py`（新增）、`research.py`（新增）、`scripts/import_stooq_csv.py`（新增）、`scripts/make_synthetic_parquet.py` |
| 现有 Web 指标与隔离产物路由 | `web/app.py`、`web/static/app.js`、`web/training_manager.py`、`web/progress.py`、`web/strategy_file.py`、`web/training_package.py` |
| 新回归测试与 IC 断言修正 | `tests/unit/test_research_accounting.py`、`tests/unit/test_research_causality.py`、`tests/unit/test_research_isolation.py`、`tests/unit/test_research_web_training.py`（以上新增）、`tests/property/test_prop_engine.py` |
| 文档与交接 | [原始审计任务说明 (retained privately; see [research index](../../RESEARCH_INDEX.md))（新增，现已归档）、`docs/mac_research_quickstart.md`、`docs/research_audit_final_report.md`（新增）、`docs/offline_research_workflow.md`（新增）、`HANDOFF.md`（新增） |
| 忽略本地实验产物 | `.gitignore` |

审阅 `git diff --stat` 时注意它不包含未跟踪文件；应同时查看 `git status -sb`。最终 diff 汇总及本轮验收证据见下节。

## 10. 本轮新执行的最终验收

环境为现有 Python **3.11.18** `.venv`。没有安装依赖。以下是文档落盘后重新执行或本轮实际执行的结果，区别于第 7 节的历史日志：

| 本轮检查 | 实际结果 / 证据 |
| --- | --- |
| 核心 Unit/Regression：accounting、causality、walk_forward_gap、backtest、factor_pool | **62 passed，2 warnings，2.80s**；`/tmp/alphamaster-handoff-focused.log` |
| 当前分支完整 `tests/unit tests/property tests/smoke` | **320 passed，19 failed，2 warnings，31.38s**；`/tmp/alphamaster-handoff-suite.log` |
| 原始 HEAD archive，同一完整命令 | **275 passed，19 failed，6.08s**；`/tmp/alphamaster-handoff-head.log` |
| 对照源码与失败集合 | 对照目录中 **180 个 Python 文件**的 Git blob hash 与 HEAD 一致；两个日志中的 **19 个失败 node ID 完全相同**，新增失败 0，原因未分类 0 |
| 独立合成 E2E | **1 passed，22.63s**；`/tmp/alphamaster-handoff-e2e.log`；包含 2/8 训练、Holdout 不可读时的 Validation、显式/重复最终评估保护 |
| Web 实际服务启动 | `run_web.py --host 127.0.0.1 --port 55243`；首页、`/static/app.js`、`/api/training/status` 均 **HTTP 200**；Training idle；随后服务终止；`/tmp/alphamaster-handoff-web.log` |
| 手工 CSV 导入 CLI | 对 **SPY/QQQ/IWM/TLT/GLD** 分别使用合成 CSV，5 次均退出 0，Parquet/manifest 与 schema 校验通过；没有下载真实行情 |
| 只读数据校验命令 | 现有 SPY 开发分区 **4,743 行**，2005-02-25 至 2023-12-29，通过 |
| JavaScript / diff | `node --check web/static/app.js`、`git diff --check` 均退出 0 |
| 原文件保护 | 初始快照的 **8/8** 文件 SHA-256 不变；本轮 Web 启动前后 `web_settings.json` 哈希也不变 |
| 真实 SPY 状态 | 实验下无 `training/`、`validation/`、`final/`、`final_evaluation.json`；没有新真实数据训练或评分 |

两项 warning 来自原有 FastAPI `on_event` 弃用提示，不是被隐藏的失败。

关键命令（均使用前缀 `MPLCONFIGDIR=/tmp/alphamaster-matplotlib .venv/bin/python`）：

```bash
python -m pytest -q tests/unit/test_research_accounting.py tests/unit/test_research_causality.py tests/unit/test_walk_forward_gap.py tests/unit/test_backtest.py tests/unit/test_factor_pool.py
python -m pytest -q tests/unit tests/property tests/smoke
python -m pytest -q tests/unit/test_research_isolation.py::test_small_offline_cli_end_to_end
```

原始 HEAD 对照采用单独 `git archive HEAD` 目录，没有切换/回滚当前工作区。可复现对照方式：

```bash
AM_HEAD_DIR=$(mktemp -d /tmp/alphamaster-head-XXXXXX)
git archive HEAD | tar -x -C "$AM_HEAD_DIR"
(cd "$AM_HEAD_DIR" && MPLCONFIGDIR=/tmp/alphamaster-matplotlib $HOME/Quant-Lab/AlphaMaster/.venv/bin/python -m pytest -q tests/unit tests/property tests/smoke)
```

最终文件范围为 **31 个审计文件**：19 个原已跟踪文件的修改，12 个新增文件。另有用户原有的 Config 修改和 backup，不算本次审计。新增文件必须连同 `git diff` 一并审阅。没有发现与本次研究会计/隔离/测试/文档无关的新增改动；未提交任何代码。

**停止点：文档、核心验收与本地 Web 启动检查完成。保持真实 SPY 未训练、最终集未评估，等待用户决定是否开始 20-step 开发实验。**
