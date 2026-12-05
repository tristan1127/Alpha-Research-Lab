> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# AlphaMaster Offline Research 工作流

本文仅使用本地文件、现有 Python 环境与 Web UI。没有联网下载、账户连接、实盘交易或 9000-step 训练步骤。代码验收及已知问题见 [最终审计报告](research_audit_final_report.md)。

截至交付，真实 SPY **只切分，未重新训练、未做 Validation 或 Final Holdout 评估**。以下真实数据命令供用户决定开始后执行，不表示已执行。

## 1. 环境与目录

```bash
cd $HOME/Quant-Lab/AlphaMaster
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/alphamaster-matplotlib
python --version
set -o pipefail
```

使用现有 `.venv`，不需要安装系统软件或新依赖。也可始终使用 `.venv/bin/python`。

| 路径 | 用途 |
| --- | --- |
| `data/SPY_D1.parquet` | 原始旧文件，只读保留；时间戳损坏，不直接传训练 |
| `data/imported_20261118/{SYMBOL}_D1.parquet` | 新 CSV 转换输出，配套 `.manifest.json` |
| 用户 Downloads 或自选原始 CSV 目录 | 保留原 CSV，不覆盖、不自动下载 |
| `research_runs/{EXPERIMENT_ID}/manifest.json` | 冻结数据、日期、来源/暴露状态、成本和做空约定 |
| `.../train_validation/` / `.../final_holdout/` | 物理隔离的开发数据与封存数据 |
| `.../training/` | 新训练的配置、日志历史、checkpoint、冻结 Formula |
| `.../validation/` | 仅 Validation 的账户回测、基准、JSON 和 PNG |
| `.../final/` | 用户明确执行最终评估后才产生 |
| `research_runs/web/run_*/` | Web 发起的独立开发烟雾测试；不作为正式最终评估产物 |

`research_runs/` 被 Git 忽略，完成后自行归档 manifest、receipt、日志和报告。不要清理现有实验目录，也不要删除最终评估消费标记。

## 2. 首先跑合成数据验收

```bash
MPLCONFIGDIR=/tmp/alphamaster-matplotlib python -m pytest -q \
  tests/unit/test_research_accounting.py \
  tests/unit/test_research_causality.py \
  tests/unit/test_research_isolation.py \
  tests/unit/test_research_web_training.py \
  tests/unit/test_walk_forward_gap.py
```

其中 `test_small_offline_cli_end_to_end` 会在临时目录生成合成数据，依次 split → 2-step/Batch-8 from-scratch train → Validation → 明确的合成 Final Holdout evaluation。训练及 Validation 时 Holdout 文件被物理移走，以检验隔离。它不读真实 SPY。

若只需要这条 E2E：

```bash
MPLCONFIGDIR=/tmp/alphamaster-matplotlib python -m pytest -q \
  tests/unit/test_research_isolation.py::test_small_offline_cli_end_to_end
```

完整回归使用 `python -m pytest -q tests/unit tests/property tests/smoke`；已知 19 项历史失败必须连同审计报告解读，不能声称全绿。

## 3. 手工 CSV 导入与 Data Validation

先手动取得每个标的自己的 daily CSV。字段必须严格为
`Date,Open,High,Low,Close,Volume`，日期为 `YYYY-MM-DD`。确认下载的是 CSV 而非 HTML 验证页；同时保留来源网址、下载日期及拆股/分红调整说明。工具不绕过安全机制，也不认证数据来源。

例如把手动下载文件分别命名为 `spy_us_d.csv`、`qqq_us_d.csv`、`iwm_us_d.csv`、`tlt_us_d.csv`、`gld_us_d.csv`。准备好全部文件后才运行以下导入循环；没有下载的品种可只运行对应单条命令：

```bash
for symbol in SPY QQQ IWM TLT GLD; do
  csv_name=$(printf '%s' "$symbol" | tr '[:upper:]' '[:lower:]')
  python scripts/import_stooq_csv.py \
    --input "$HOME/Downloads/${csv_name}_us_d.csv" \
    --symbol "$symbol" --output "data/imported_20261118/${symbol}_D1.parquet"
done
```

该循环只转换本地文件，不下载任何行情。每个 symbol 独立存储；不同标的不能拼成同一时间序列。输出文件或 sidecar 已存在就拒绝覆盖。CSV 可以倒序，导入时明确排序并在 manifest 记录；重复日期、缺失值、非有限数值和错误 OHLC 不被静默修复。

可直接运行以下只读校验，默认检查目前已存在的 SPY 开发分区；检查新导入文件时只修改 `path`：

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd
from data_pipeline.validation import validate_ohlcv
path = Path('research_runs/SPY_audit_20261117/train_validation/SPY_D1.parquet')
data = validate_ohlcv(pd.read_parquet(path))
dates = pd.to_datetime(data.time, unit='s', utc=True)
print(path, 'rows=', len(data), 'from=', dates.iloc[0], 'to=', dates.iloc[-1])
print('maximum observed gap (days)=', data.time.diff().max() / 86400)
PY
```

校验涵盖 Unix seconds（不猜 ms/us）、时间顺序和唯一性、有限数值、正价格、High/Low 包含 Open/Close、非负成交量。支持 volume 或 tick_volume。缺口需要结合来源和交易日历人工核对，工具不会自动填平。默认来源调整状态为 unknown，不能把 OHLCV 当作已认证 Total Return。

准备足够长的历史，宜至少上千根日线：VM 有 500-bar warm-up，能通过最低 schema/行数检查不代表已有足够可评分的 Training 和 Validation 数据。

## 4. 新 Experiment ID 与数据切分

新实验 ID 就是一个**尚不存在的目录**。下面使用旧 SPY 原始文件，显式记录已暴露历史和专用时间戳修复：

```bash
AM_EXPERIMENT=research_runs/SPY_smoke_20261118_seed42
python research.py split \
  --data-file data/SPY_D1.parquet --experiment "$AM_EXPERIMENT" \
  --holdout-start 2024-01-01 --time-repair daily-seconds-div1000 \
  --prior-exposure demo_exposed --commission 0.02 --slippage 0.01
```

不要为已正确转换的 CSV 加 `--time-repair`。它仅针对 D1 的 `floor(unix_seconds/1000)` 损坏模式；不是普通日期修正选项。其他尚未核实历史使用状态的数据，`--prior-exposure unknown` 比冒称未使用更准确。

初始设计：`date < 2024-01-01` 为开发集；之后为 Final Holdout。开发集约 80% 训练，20% 验证，两者间去除 20 个 signal bars，尾部两行仅作标签端点。实际 SPY 的 4,743/722 行与详细边界见审计报告。split 会校验整个原始文件，但不会计算任何 Holdout 策略指标。

成本单位为百分比，0.02 + 0.01 对应小数 0.0003；默认 long-only。确需研究做空时必须预先在 split 增加 `--allow-short`，同时承认尚无借券/融资模型。每个实验冻结这些选择，不事后更改 manifest。

如果直接使用已有未训练切分，可设置
`AM_EXPERIMENT=research_runs/SPY_audit_20261117` 并跳过 split；该目录只能开始一次新的研究训练。

## 5. From-Scratch Smoke Training 与结果检查

用户决定启动真实开发烟雾测试后，可明确指定 20 steps / Batch 32：

```bash
python research.py train --experiment "$AM_EXPERIMENT" \
  --from-scratch --steps 20 --batch-size 32 --seed 42 \
  2>&1 | tee -a "$AM_EXPERIMENT/train.log"
```

更小的安装验证改为 `--steps 2 --batch-size 8`。参数由当前 CLI 提供；实际自动验收只执行了**合成数据 2/8**，未替用户运行真实 SPY 20-step。默认入口只接受 1–20 steps、Batch 2–32；没有冠军会报错并禁止 final，不应把失败 smoke 当作策略结果。

```bash
tail -n 30 "$AM_EXPERIMENT/train.log"
python -m json.tool "$AM_EXPERIMENT/training/frozen_strategy.json"
python -m json.tool "$AM_EXPERIMENT/training/run_config.json"
```

`frozen_strategy.json` 包含 Formula token、vocab version、最佳 Validation heuristic score；可读公式与每步历史在 `training/strategies/best_{SYMBOL}.json` 和 `training/training_history_{SYMBOL}.json`。训练 score 是 approximate log-PnL objective，不是账户 Return。

`run_config.json` / `completed.json` 自动保存 seed、模型配置、Git commit、代码哈希、manifest/数据哈希、日期 fold、成本、shorting、reward mode、objective/accounting version 与冻结策略哈希。不要人工复制旧 best_SPY.json/checkpoint 到实验目录；新入口只接受 fresh training，不 resume，也不把旧最优公式作为下限。

## 6. 不读取 Final Holdout 的 Validation Backtest

```bash
python research.py validate --experiment "$AM_EXPERIMENT"
python -m json.tool "$AM_EXPERIMENT/validation/report.json"
```

该命令验证已冻结的 run 与代码版本，仅打开 train_validation 分区。历史数据只作因果 warm-up；从第一个 Validation close 信号的下一开盘开始记账，末个开发集开盘平仓。已用 Holdout 文件不存在的测试验证。报告目录拒绝覆盖；结果已生成后直接查看，不删除旧报告来混淆实验记录。

`validation/report.json` 的 `metrics` 同时包含 `strategy`、`buy_hold`、`momentum_20`、`zero_position`，有 Total Return、CAGR、Sharpe、Sortino、Max Drawdown、Trade Count、Win Rate、费用和 Profit/Loss Ratio。

每个账户分别输出：

```text
validation/strategy/equity_curve.json
validation/strategy/portfolio_equity.png
validation/buy_hold/...
validation/momentum_20/...
validation/zero_position/...
```

Equity 初始资金为 1，Return/MDD 在 JSON 是小数。风险比率的零值可能表示无交易或统计不可定义，不能机械排序；one-sided trade P/L ratio 为 null。比较策略时要连同交易数量、费用和做空条件阅读。

普通 `run_backtest.py --data-file ... --strategy-file ... --output-dir ...` 与 Web Backtest 使用同一账本，但会评分给定开发文件的整个可执行区间，**不是严格 Validation-only**。正式开发对照优先使用上面的 `research.py validate`。

## 7. 现有 Web UI

```bash
python run_web.py --host 127.0.0.1 --port 8765
```

访问 `http://127.0.0.1:8765`。选择切分出的 **train_validation** 文件，使用现有 Training、Strategy、Backtest 页面。每次 Training 都进入新 `research_runs/web/run_*/`，最大 20 steps/Batch 32；进度、策略导出、Backtest 跟随新目录，不覆盖旧 SPY 策略。

Web 是快速开发检查入口，其产物不满足 `research.py evaluate` 的冻结 receipt。正式研究选用 CLI；Validation-only 与 Baseline 独立报告直接查看 CLI 产物。不要点击实时行情/交易相关功能，不配置账户或 Keys。启动前确保没有启用自动恢复的 realtime watches。本轮已在 watches=0 时检查真实本机 HTTP 首页、静态脚本和训练空闲状态，随后关闭服务；未作人工全页面视觉验收。

## 8. 20 → 100 → 500 Steps 的安全推进

先检查导入数据和 20-step smoke 的完整性，再预先确定预算、seeds、成本、做空条件、候选选择标准。每个预算/seed 使用独立目录，保持同一开发切分；只根据开发 Training/Validation 决策。不要对每个候选运行 Final Holdout。

以下先准备两个独立 split，再明确启动对照；它们不是本轮自动执行内容：

```bash
for steps in 100 500; do
  python research.py split --data-file data/SPY_D1.parquet \
    --experiment "research_runs/SPY_compare_${steps}_seed42" \
    --holdout-start 2024-01-01 --time-repair daily-seconds-div1000 \
    --prior-exposure demo_exposed --commission 0.02 --slippage 0.01
done

python research.py train --experiment research_runs/SPY_compare_100_seed42 \
  --from-scratch --comparison-run --steps 100 --batch-size 32 --seed 42
python research.py validate --experiment research_runs/SPY_compare_100_seed42

python research.py train --experiment research_runs/SPY_compare_500_seed42 \
  --from-scratch --comparison-run --steps 500 --batch-size 32 --seed 42
python research.py validate --experiment research_runs/SPY_compare_500_seed42
```

只有显式 `--comparison-run` 才允许 100/500；9000 被拒绝。自动测试验证了预算 guard，但**未执行**100/500 训练、未测其资源消耗。当前建议先增加可核验的数据来源说明与少量独立标的，再决定是否增加计算预算。

## 9. Final Holdout：只在未来明确决定后运行

2024–2026 SPY 已被旧 Demo 使用。新流程能防止本次训练读取它，但不能让人和研究过程忘掉已暴露历史。重新下载、from-scratch 或改日期标签都不能制造独立 Holdout；报告应标为“曾暴露的历史检验”。真正前瞻测试须使用协议冻结后新到达数据，或确实预先封存且未被研究过程接触的数据。

只有已经完全冻结、在开发集选定的一个实验才考虑以下命令。示例继续使用 `$AM_EXPERIMENT`，不是推荐某个预算：

```bash
python research.py evaluate --experiment "$AM_EXPERIMENT" --final-evaluate
```

这是本轮**没有对真实 SPY 执行**的命令。它创建永久消费日志，然后读取 Holdout 并输出 `final/`；失败也不能删除 marker 后重试，代码/配置/策略变化则先拒绝。最终指标不得反馈给下一次同 Holdout 的训练/选优。交付停止于文档和验收，用户决定是否进入正式研究阶段。
