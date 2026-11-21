# Codex task: AlphaMaster Research / Backtest Audit (NOT Live Trading)

工作目录：`/Users/daphnischloe/Quant-Lab/AlphaMaster`

## 背景与目标

用户在 Mac M4 / Python 3.11 环境中，使用本地 data/SPY_D1.parquet（约 5,465 根 SPY 日线，时间大致 2005-02-25 至 2026-11-16）已跑通 20-step AlphaGPT/Transformer + REINFORCE Training 与网页 Backtest，产生 strategies/best_SPY.json。目前结果仅是功能演示，不能作为真实收益证据。现要升级为可信的 offline quantitative research 原型，不接交易账户，不增加训练预算。

## 第 0 步：保护现场

1. 检查 pwd, git status -sb, 当前 branch、现有未提交改动；不要覆盖或回退用户改动。关注此前的 fix/walk-forward-purge-20261111 分支/PR 修复，但以本地实际状态为准。
2. 在安全前提下从当前工作建立 research/backtest-audit-holdout 分支；如果工作区不干净，先报告并保留，不要 hard reset。保留原始 data/SPY_D1.parquet、`strategies/best_SPY.json` 和训练输出。
3. 先阅读：`backtest_viz/engine.py`, run_backtest.py, model_core/backtest.py, model_core/engine.py, model_core/vm.py, data_pipeline/parquet_manager.py, data_pipeline/data_manager.py, strategy_manager/signal.py, docs/mac_research_quickstart.md。

## P0：Backtest 数学与报告审计（优先完成）

1. backtest_viz/engine.py 当前以 np.cumsum(pnl_np) 构造 cum_pnl，并以最后一个累计值作为 total_return，但 pnl_np 使用 position * log(open[t+2]/open[t+1]) - turnover*cost_rate 的近似 log-PnL；不可直接把这项当成普通账户累计百分比收益。更严重的是 max_drawdown=0.0 硬编码。请设计明确且一致的会计口径，区分 approximate log PnL diagnostics 与真正的 wealth/equity，统一 CLI、网页、JSON、画图输出。优先采用严格定义的 simple-period strategy returns 与 equity_t = equity_{t-1}(1+r_t)，审查空头、仓位和交易成本计算；如果为训练兼容性而保留 log 近似，必须明确命名、标识并说明差异。不能仅机械地 exp(cumsum(...))-1 然后宣称已实现真实交易账户记账。
2. 正确实现 Maximum Drawdown、CAGR/Annualized Return（根据实际日期）、Sharpe、Sortino、Win Rate、Trade Count、Profit/Loss Ratio；处理首日、末日、无交易、全亏、零方差等边界。审计 backtest_viz/engine.py 的 trade records / timestamps 与 PnL 是否一致，避免双重扣费。不要默默修改现有 Training Objective；如有口径不一致，要列出差异并做有明确测试的修改。
3. 核实 target_ret[t] = log(open[t+2]/open[t+1]) 的信号/成交时序；保证 t 日收盘才知道的 OHLCV 在 t+1 开盘前不能提前使用；每个成本参数的单位（百分比还是小数）明确统一；避免任何未来泄漏。
4. 加入基准：SPY Buy & Hold（确认价格是否分红调整；不能确认时明确警示）、简单 20-day Time-Series Momentum、Zero Position；同一时段、同一成本/记账约定对比，不隐含同等可卖空条件。

## P1：不可触碰的 Final Holdout / 数据验证

1. 保留 data/SPY_D1.parquet 原样只读。新增显式日期切分脚本和 CLI，不重写现有数据。初始实验设计：`Train/Walk-forward: date < 2024-01-01`，`Final Holdout: date >= 2024-01-01`（直到文件实际最新日期）。
2. 必须物理/逻辑隔离：Formula Search、RL Gradient、Elite Replay、Early Stop、Hyperparameter Tuning、Best Formula Selection、Reward Normalization 都禁止读取 Final Holdout。不能先在全量数据上搜索，再用 holdout 评分。旧 best_SPY.json 不符合独立测试条件，不复用为“新实验”的训练结果。
3. 对 Holdout 计算滚动 Feature/Normalization 时允许携带截止日期之前的历史 warm-up context（例如 500 bars），但回测收益与评分只统计 Holdout 起点之后，并严格避免未来信息泄漏及训练标签跨边界污染。保持数据的时间顺序与日期边界。
4. 给 final evaluation 设计一次性、显式的 --final-evaluate 命令与日志；不把 Holdout 指标反馈到训练与选优，也不要在每次 step 后显示测试集得分。保存实验元数据：Git commit、时间区间、种子、Formula/Vocab Version、数据哈希、成本参数、Reward Mode、运行配置。
5. 审核 Parquet schema：`time` Unix seconds、`open/high/low/close`、`volume` 或 tick_volume、时间排序/重复、非有限值、OHLC 逻辑一致性、缺口和数据源元信息。警告 SPY/ETF 企业行为、拆股、分红调整口径未知：不要把未经核实的 Stooq OHLCV 当作完整 Total Return 数据。拒绝误把 HTML 验证页读作 CSV。
6. 可选增加 scripts/import_stooq_csv.py，将用户手动下载的 Stooq CSV（Date,Open,High,Low,Close,Volume）转换为兼容的 {SYMBOL}_D1.parquet，带 schema 校验与数据来源 sidecar manifest；不要依赖 yfinance、禁止自动绕过 XProtect/Gatekeeper。每个标的独立文件，不能拼接不同 symbol 的时间序列。

## 测试（验收必须满足）

- 编写单元测试覆盖：已知 3—5 bar 收益的 Equity 与 MDD 手算值、成本扣除、空仓、Long/Short、手续费/滑点单位、没有交易、日期对齐、特征 rolling lookahead、防数据重复/脏数据、跨 Train/Holdout 边界、Holdout 被误传到 Training 时的保护。
- 保留并运行已有测试，例如 python -m pytest -q tests/unit/test_walk_forward_gap.py；运行所有相关测试并汇报真实结果，不能声称未跑的测试通过。
- 提供一条能复制的 end-to-end 小实验命令：先数据切分、再 --from-scratch 小步 Training、最后一次 Final Holdout Backtest。训练规模默认 <=20 steps / batch<=32，仅用于 smoke test。不可自动开始 9000-step Training。
- 保留现有 Web UI 可正常运行；若需调整 UI，只修指标显示与清晰的 English labels (Training, Backtest, Strategy, Equity, Max Drawdown, Final Holdout)；不要重新设计 UI。
- 不接 IBKR、MT5、TradingView、不启用交易执行、不收集 API Keys、不发真实订单、不购入收费数据、不擅自安装系统级软件或改系统安全设置。

## 最终交付

按 P0 → tests → P1 → tests 完成，并向用户报告：1) 修改文件列表；2) 修复前后指标定义；3) 测试命令与实际结果；4) 如何从本地旧数据做隔离训练/评估；5) 尚未解决的研究风险；6) 下一步需要用户手动下载哪些 CSV。只修改必要代码；提交前给 diff summary，不要未经明确授权 Push、Merge、改远端仓库。
