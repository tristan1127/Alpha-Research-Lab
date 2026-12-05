# Phase 5A-1：联合训练基础设施与预注册草案

本轮交付基础设施，正式 Pilot / Initial Study 未执行。所有 Stooq 历史区间、收益和资产留出诊断均为探索性研究；不代表全新独立 OOS 或真实可交易利润。SPY 自 2024-01-01 封存，QQQ Strategy Artifact v1 保持原件及原代码校验。

## 接口与边界

| 文件 / 正式接口 | 用途 |
| --- | --- |
| `joint_research.features.bridge(panel, stage, formula_length)` | Phase 4C Panel → `JointPanel`；版本 `joint_relative_ohlc_v1` |
| `load_panels(manifest, symbols, stage, asset_batch_size, formula_length)` | 按资产分区读取、校验 Parquet 哈希，每阶段读取一次并缓存 8 个获准特征 |
| `MaskedStackVM.execute(tokens, panel)` | 复用旧 StackVM 的 Token ID、RPN 栈、arity 和算子函数；返回 `(factor, valid)` |
| `JointScorer.score(tokens)` | 固定面板、逐资产评分、等权聚合和候选缓存；原生账户入口不可用 |
| `JointPolicy` | 复用 AlphaGPT 和 AlphaEngine 的约束采样、REINFORCE、熵下限、奖励 EMA 与 Elite Replay |
| `freeze / run_training / run_selection / run_evaluation` | 冻结协议及独立阶段执行，CLI 为 `python -m joint_research` |

旧模型目录、CRSP V2、Ensemble、Web 入口、策略词表及旧 VM 默认行为均不修改。模型参数配置在联合模块内组合原组件；默认仍为 d_model=96、4 heads、3 layers、3 loops、FF=192、dropout=0.1。允许缩小作工程检查，不允许在 v1 扩容；公式长度上限仍为 8。新特征语义单独版本化，不能把联合 checkpoint 当作旧策略文件加载。

Phase 4C `load_panel` 有一处共享修正：保留每行存储的 membership，缺失日期为 False；不再仅根据成员生效日重建整个成员 Mask。这使退出记录也能沿正式 Panel 接口传递。

## Feature Bridge 与 Mask

输入严格要求 `[Asset, Time, 5]`，字段顺序为 `open/high/low/close/volume_relative`。前四项为当日调整观察价 / 上一观测收盘 − 1，volume 为当日量 / 上一观测量 − 1。拒绝把绝对 OHLCV 或 CRSP native 数据冒充这个接口。

输出是 `[Asset, 8, observed Time]` 的紧凑张量，Feature 轴通过 `FEATURE_IDS` 映射到旧词表的原始 ID。每个资产保留自己的观测日期，`dates` 为 `[Asset, Time]`；尾部补齐为 NaN / False。没有截面算子，因而不同资产不需要把各自的第 t 个观测当成同一天。资产分块大小改变不会改变单资产特征、公式值或评分。

令 `o,h,l,c` 为相对字段加一，`r=log(c)`。开放的原始量为：

| Token | 原始量；不是旧特征实现的无条件认证 |
| --- | --- |
| RET | `r[t]` |
| RET5 / RET20 | 过去 5 / 20 个有效观测的 log return 之和 |
| RVOL | 过去 20 个 r 的总体标准差 |
| HL_RANGE | `(h-l)/c` |
| PRESSURE | `(c-o)/(h-l)`；真实零振幅时为 0 |
| GK_VOL | `sqrt(mean20(max(0, 0.5*log(h/l)^2-(2log(2)-1)*log(c/o)^2)))` |
| PARKINSON_VOL | `sqrt(mean20(log(h/l)^2/(4log(2))))` |

八项各自在资产内部做因果 200 观测 rolling z-score，至少 160 个有效输入，截断到 ±5。窗口必须已经跨过 200 个观测位置；缺失位置不进入分子或样本数，当前值无效则结果始终无效。常数有效窗口输出 0。这里使用均值/总体标准差，**不是旧实现的 median/MAD**，因此另设语义版本。

上市前不存在的观测不生成数据；成员生效前的已有历史仅提供上下文。显式退出后的观测屏蔽，重新入池也不能借用退出期间的数据。缺失日期不前填，已有但无效的观测保留其失效状态。每个资产独立按实际观测排序；间隔超过 7 天打断相对特征和标签。小于等于 7 天的缺日仍只能解释为“相邻供应商观测”，无法认证它是相邻交易所会话，也不凭工作日历伪造停牌/假日。

每个算子同时传播值及依赖 Mask。数值运算内部可使用占位数，但占位数始终带 False Mask，不能变成有效信号。最终因子按资产做因果 500 观测 z-score（至少 250 个有效值，±3），不调用旧 VM 的自动截面标准化。

候选评分使用**固定共同日期 Mask**：所有八项特征有效性、8-token 公式的最坏有限依赖跨度（`1+19*(length-1)`）、最终标准化的有效数量、成员、观测日历、Phase 4C 角色、698 warmup、20 purge 和两次开盘成熟关系的交集。算子可以有更短依赖，但不能据此偷偷扩展它的评分日期。若公式在共同日期发生数值失效，整个资产记固定惩罚，不删除坏日期。当前标签还须在下一、下下观测都保持成员资格，成熟时间与下下观测日期一致。

资产/时间边界：v1 **不随机抽资产或时间片**。每一公式遍历同一完整训练资产名单和阶段前缀；`asset_batch_size` 只控制读盘和 VM 内存。Selection 从原始起点读取到 2020 年末以保留 rolling context，但只有 2018–2020 的成熟日期评分；Development 同理。这避免时间批次边界丢失上下文，也保证 Replay 的历史分数仍可比较。

## 全算子审查

输入已无量纲，允许算子的任何合法组合仍不依赖原始资产的乘法价格/成交量尺度。DIV 的固定 epsilon、CLIP、符号和幂次会改变无量纲数值响应，但不会恢复原始价格单位。不能由此声称已经消除 Stooq 的时变复权、修订或身份偏差。

| 最大向后观测数 | 开放算子 |
| --- | --- |
| 0 | ADD, SUB, MUL, DIV, NEG, ABS, SIGN, GATE, SIGNED_POWER_2, MIN, MAX, POWER, SIGNED_LOG, SQRT, CLIP, SIGMOID, TANH_SQUASH, IF_GT |
| 1 | DELAY1, DELTA |
| 2 | DECAY, MAX3, WMA |
| 4 | DELAY4, TS_MEAN_5, TS_STD_5, TS_RANK_5, TS_ARG_MAX_5, TS_ARG_MIN_5, DECAY_LINEAR_5, PRODUCT_5, TS_DECAY_EXP_5, TS_SUM_5 |
| 5 | DELTA_5 |
| 9 | TS_MEAN_10, TS_STD_10, TS_RANK_10, TS_CORR_10, TS_MAX_10, TS_MIN_10, TS_QUANTILE_10, TS_SKEW_10, COVARIANCE_10, TS_SUM_10, TS_ZSCORE_10 |
| 19 | TS_MEAN_20, TS_STD_20, TS_RANK_20, TS_MAX_20, TS_MIN_20, MOMENTUM_5, MOMENTUM_10, WINSORIZE, TS_SUM_20, TS_ZSCORE_20 |
| 禁用：无限历史/递推状态 | JUMP, SCALE, EMA_5, EMA_20；尚未冻结状态重置/有限 context 协议 |
| 禁用：截面批次依赖 | CS_RANK, CS_SCALE, CS_NEUTRALIZE；留待 Phase 5B |

采样、Random Search 和 Replay 共用同一个合法 Token Mask、栈深约束和旧感染链约束。词表新增任何特征或算子都会触发审查门禁，默认不开放。

## Reward 定义

共同 Mask 内，信号在 t 收盘观测后形成，`q[a,t]=tanh(factor[a,t])`，目标区间是下一开盘到下下开盘：

```text
y[a,t] = log(adjusted_open[a,t+2] / adjusted_open[a,t+1])
proxy[a,t] = q[a,t] * expm1(y[a,t]) - c * turnover[a,t]
s[a] = clip(sqrt(252) * mean(proxy[a]) / max(population_std(proxy[a]), 1e-6), -5, 5)
joint_reward = mean_assets(s[a]) - lambda * population_std_assets(s[a])
```

`c=cost_bps*1e-4`，默认 3 bps；`lambda=0`。每个连续有效评分片段从空仓开始，按 `|q[t]-q[t-1]|` 扣代理成本，末端再扣平仓成本。不存在标签的日期不记为零收益。至少需要 128 个共同观测；不足或公式无效的资产记 −5，保留等权权重，不依据公式表现移出股票池。长历史资产不会因样本更多得到更多权重。252 仅为观测频率的固定年化约定，不认证历史交易日历。

这是简单的 bounded Sharpe-like **相对收益代理**，不是 CRSP V2 资金账本：调整开盘不是原生成交价；不建 cash/shares、保证金、借券、公司行动或退市结算；短头寸和成本只是数学代理。供应商调整可能已经包含股息影响，故不再加股息。候选附带逐资产 Pearson IC 诊断；当前不使用 Rank IC、截面排名或 Phase 5B 选择规则。

基准保留 Momentum20、Mean Reversion20、固定 +1 / −1 / 0 暴露。`equal_exposure` 是**同一诊断区间内**匹配被选公式平均有符号暴露的常数，明确标记 `diagnostic_only`，不是可部署策略或可参与筛选的候选。基准和额外 VM 诊断计算在单独计数器中登记。

## 对照、资产留出与预算

| 臂 | Fresh 提案 | 权重更新 | Training 评分资产 |
| --- | --- | --- | --- |
| A | 共享 AlphaGPT | REINFORCE | 全部训练资产 |
| C | 同 seed、同初始化、同词表 AlphaGPT | 0 | 同 A |
| D | 在同一合法继续集合中逐 Token 均匀随机 | 0 | 同 A |
| S | 与 A 相同的 AlphaGPT | REINFORCE | 预先指定的 AAPL.US |

各臂每轮默认 32 slots = 24 fresh + 8 replay，首轮 replay 复用本轮开头的 fresh；D 的 fresh 始终均匀随机，Replay 只消耗同样预算，不更新生成分布。缓存键是固定阶段面板中的完整公式；跨阶段不复用评分。全体唯一候选按 Training reward 排序，取最多 32 个，使用共同 Selection 面板同一 Reward 评分，选一个冠军；相同分数按 Token 序列排序。不同 Updates 是独立冻结的研究单元，不从多个剂量里挑一个再声称独立检验。

记录 `formula_attempts`（包含 replay）、`fresh_generated`、`unique_formulas`、实际 `scorer_calls`、`cache_hits`、Formula×Asset×Time、Token×Asset×Time、有效标签 cell、optimizer_updates、replay_requests、Replay pool、熵、重复率、耗时和峰值 RSS。Formula×Asset×Time 包括为计算 rolling context 实际执行的前缀及资产块尾部 padding；有效标签量另列。CPU VM 按候选串行、资产块向量化，避免分配 Formula×Asset×Time 的巨大特征张量。

预算在完整 batch 开始前按最坏情况预留，因此可能剩下少量预算也提前停止；不拆半个梯度 batch。公式 slots 和实际数据计算预算分别报告，S 的数据计算通常明显较小，不能将这组对照称为公平计算效率比较。默认公式/调用上限为 `batch_size*updates`，数据 cell 上限可用 `--budget-cells` 在冻结时指定。

资产分割先按 Phase 4C 成员顺序取候选池，再从除 AAPL.US 外的成员按 `SHA256([501, symbol])` 排序，冻结 20% 为留出，其余为 Training/Selection 共同池。Pilot 是 20 总资产中的 16 训练 + 4 留出；Initial 是 100 总资产中的 80 + 20。这是对“20 个资产 Pilot”的明确调整，用于同一 Pilot 验收资产留出。实际名单、清单摘要、软件版本、源码摘要和预算写入私有 `protocol.json`，所有运行 seed 共用名单。

留出资产不参与策略训练、Replay、候选 Training 排名或 Selection；runner 只在已冻结冠军的 Development 阶段读取其价格及自身早期 rolling context。Phase 4C 的池构建已使用其 2007 年以前元数据，本轮工程验收也使用全 20/100/291 池的允许 Training 历史做固定公式检查。因此这些资产没有“完全未接触历史”的声明。相关证券、共同市场风险、幸存者及供应商修订会削弱独立性；Development 自动报告留出与训练资产的调整收益代理两两绝对相关性均值/最大值，不能据此再调池或选公式。

ETF 和跨资产 2018 年生效名单不能通过本协议进入更早 Training；入口拒绝倒填。各历史时间段均沿用原角色、purge 和成熟约束。

## Checkpoint 与恢复

每个提交完毕的 batch 原子保存 `checkpoint.pt`：模型、优化器、CPU/设备随机状态、Python/NumPy/Random Search/Replay RNG、奖励 EMA、Replay heap、候选评分缓存、完整计数和进度。加载使用 `weights_only=True`，同时校验协议、环境、源码、词表、manifest、arm 和 seed。

Ctrl-C / SIGTERM 请求在当前 batch 结束后停止；再次运行 resume 得到相同的后续提案、参数和预算。强制 kill/断电可能留下未提交 batch；下次恢复重放最后持久边界，并将丢失工作的**上界**单独计入预算，不声称精确知道未完成算子的工作量。预算不足则停止。已完成 checkpoint 不因重复 resume 改写，保护 Selection 绑定的摘要。

`progress.jsonl` 和 `progress.png` 展示实际训练进度，精简 `summary.json` 汇总。CLI 共享面板加载的 CPU/墙钟时间另存 `panel-loads.jsonl`，不会把读盘成本隐去。运行中的 RSS 为进程累计高水位；不同配置的性能验收各用独立进程。GPU 算法位级恢复未在此机认证，正式首轮固定 CPU；device 配置支持可用的 cpu/mps/cuda，不能静默回退。

## 已验证命令与正式配置

以下入口在合成完整流程中验证；真实数据只运行固定公式性能验收及极小训练/恢复检查，**没有执行下面的正式矩阵**。使用已存在的 Python 环境，不安装依赖。

```sh
cd "$HOME/Quant-Lab/Alpha-Research-Lab"
lab_python="$HOME/Quant-Lab/AlphaMaster/.venv/bin/python"
lab_data="$HOME/QuantData/Stooq/derived/phase4c-20261129"
lab_runs="$HOME/QuantData/Alpha-Research-Lab/runs"
lab_manifest20="$lab_data/datasets/dataset-02fe3663a90b8b502aa57c3fbc86bef5a592e3f695322a79d558bea07118c631.json"
lab_manifest100="$lab_data/datasets/dataset-0a980e0e004c41b0503221f250c38d934b1bfc8ce0981eeeac482c846fdfe3fa.json"

# 所有者执行：先冻结；已有目录不能改协议。run 名称可按自己的正式启动日更换。
lab_run="$lab_runs/phase5a1-pilot-owner-v1"
"$lab_python" -m joint_research freeze --config configs/phase5a1_pilot.json \
  --manifest "$lab_manifest20" --output "$lab_run"
"$lab_python" -m joint_research train --protocol "$lab_run/protocol.json" --dry-run
"$lab_python" -m joint_research train --protocol "$lab_run/protocol.json"
"$lab_python" -m joint_research select --protocol "$lab_run/protocol.json"
"$lab_python" -m joint_research evaluate --protocol "$lab_run/protocol.json"
"$lab_python" -m joint_research inspect --protocol "$lab_run/protocol.json"

# 中断后：跳过已完成单元，恢复已有 checkpoint，并执行尚未开始的预注册单元。
"$lab_python" -m joint_research resume --protocol "$lab_run/protocol.json"
# 仅恢复一个确定的单元：
"$lab_python" -m joint_research resume --protocol "$lab_run/protocol.json" \
  --checkpoint "$lab_run/A-seed42/checkpoint.pt"
```

Initial 的 32 / 128 Updates 分别使用新目录冻结；Seeds 42–51、A/C/D/S、80/20 资产划分和单资产 AAPL.US 固定。下面只列操作命令，本轮不自动执行。

```sh
for lab_updates in 32 128; do
  lab_run="$lab_runs/phase5a1-initial-u${lab_updates}-owner-v1"
  "$lab_python" -m joint_research freeze --config configs/phase5a1_initial.json \
    --manifest "$lab_manifest100" --updates "$lab_updates" --output "$lab_run"
  "$lab_python" -m joint_research train --protocol "$lab_run/protocol.json" --dry-run
  "$lab_python" -m joint_research train --protocol "$lab_run/protocol.json"
  "$lab_python" -m joint_research select --protocol "$lab_run/protocol.json"
  "$lab_python" -m joint_research evaluate --protocol "$lab_run/protocol.json"
  "$lab_python" -m joint_research inspect --protocol "$lab_run/protocol.json"
done
```

`freeze --help` 提供 universe、batch、updates、seed/seeds、device、threads、asset batch、模型 JSON、reward JSON、formula/cell budget 参数。冻结后不可就地改超参数、数据、特征、奖励或源码；需要新协议目录。`train/resume/select/evaluate --arms A C D S --seeds 42 43` 可只执行预注册集合的一个子集。训练阶段不自动进入 Selection 或 Development。

固定公式性能检查：

```sh
"$lab_python" -m joint_research benchmark --manifest "$lab_manifest100" \
  --universe-size 100 --batch-size 32 --asset-batch-size 20 \
  --output "$lab_runs/phase5a1-benchmark-owner-v1"
```

这个命令只评分四个预定公式，并对固定 8-token 序列做模型前反向以测激活内存；不生成候选、不反馈 reward、不执行 optimizer.step。Batch 128/192、291 资产扩展仅在工程性能和第一轮结果审阅后另行冻结；当前参数不是最优参数声明。

## 验收收据

2026-11-29，Apple M4、24 GiB RAM，CPU 4 threads；每项单独进程、asset batch=20。四个固定公式各占 1/4：两个简单公式，以及包含 WINSORIZE / rolling correlation 的两个 8-token 公式。另用原始 96 维 AlphaGPT 对固定 8-token 序列前反向；0 次候选生成、0 次 optimizer update。

| 资产数 | Batch | 读盘+Bridge 秒 | 固定公式/秒 | 固定 Token 前反向秒 | 总 CPU 秒 | 峰值 RSS GiB |
| --- | --- | --- | --- | --- | --- | --- |
| 20 | 32 | 0.77 | 111.04 | 0.088 | 2.03 | 0.517 |
| 20 | 128 | 0.69 | 111.65 | 0.231 | 4.06 | 0.768 |
| 20 | 192 | 0.70 | 104.91 | 0.319 | 5.57 | 0.942 |
| 100 | 32 | 4.29 | 21.96 | 0.087 | 8.62 | 0.576 |
| 100 | 128 | 3.99 | 21.93 | 0.231 | 18.08 | 0.820 |
| 100 | 192 | 3.99 | 22.03 | 0.305 | 24.47 | 0.977 |
| 291 | 32 | 16.50 | 7.59 | 0.086 | 28.29 | 0.661 |
| 291 | 128 | 15.86 | 7.70 | 0.232 | 55.14 | 0.914 |
| 291 | 192 | 15.80 | 7.71 | 0.305 | 73.19 | 1.084 |

这是单次工程测量，文件系统缓存热度不同；公式复杂度影响明显。先前只测简单公式时 291 资产约 15 个/秒，因此不能用简单算子的吞吐预测完整搜索。峰值包括 Bridge、VM 及模型激活，尚未分配 Adam moments，也不包含未来长运行累计的候选缓存。现有测量支持首轮 CPU、Batch 32、asset batch 20 的配置；不据此增加正式搜索预算或宣称 Batch 192 有研究优势。

20 / 100 / 291 池的每资产共同 Training 观测最小数分别为 2,593 / 2,252 / 1,854。真实 20 总资产中的 16 训练资产做了两次极小 A 臂验收：2 Updates × Batch 4、seed 42；每次 6 fresh + 2 Replay、6 scorer calls、434,688 Formula×Asset×Time cells。连续运行与暂停/恢复的模型、优化器、所有 RNG、Replay、奖励 EMA、缓存和预算计数逐项完全一致。真实 smoke 峰值 RSS 495,419,392 bytes，未做真实 Selection/Development 收益选择。

自动化专项 **73 passed**；完整回归 **703 passed、1 个既有 xfailed、6 warnings**（88.33 秒），包含 CRSP V2、Ensemble、Web、Phase 4C。额外隔离 ASGI 检查 `/`、`/api/health`、`/api/realtime/status` 均为 200。原 QQQ Artifact SHA-256 `3889935ebd86b054bf4f94f2bc6faf868875924a4a576e1bd4e870b16422c693` 与原加载器校验通过；旧模型、VM、账户及前瞻代码字节未改。

权威私有收据在 `~/QuantData/Alpha-Research-Lab/runs/phase5a1-acceptance-20261129-v1/`：`perf-n*-b*/benchmark.json`、`performance.png`、`smoke-validation.json`、`validation.json` 和真实 smoke 的协议/进度/checkpoint。初轮简单公式测量放在该目录的 `preliminary-simple-formulas/`，不作为上表结果。完整 CLI 的 freeze/dry-run/train/resume/select/evaluate/inspect 另由临时合成数据测试验证。

受限行情、候选、checkpoint 和研究产物仅保留在私有 runs 目录；Git 只提交源码、合成测试、配置和本说明。正式 Pilot、Initial 32 / 128 Updates 均未启动。

## 65 项旧特征审查表

“待认证”表示可能适合后续扩展，不等于允许通过旧 `compute_features` 零填路径使用。绝对价格、绝对量、点时市值及任何新增未认证特征默认关闭。Volume 相对字段已映射，但本轮没有获准的量能特征。

| 旧 Token | 本轮 | 审查结论 |
| --- | --- | --- |
| RET | 开放 | 仅允许联合 Bridge v1 实现 |
| RET5 | 开放 | 仅允许联合 Bridge v1 实现 |
| RET20 | 开放 | 仅允许联合 Bridge v1 实现 |
| MA_DIFF | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| SLOPE20 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| ATR | 关闭 | 维度量或维度量的非线性变换，尺度不安全 |
| RVOL | 开放 | 仅允许联合 Bridge v1 实现 |
| HL_RANGE | 开放 | 仅允许联合 Bridge v1 实现 |
| VOL_REGIME | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| DEV | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| DEV60 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| RSI14 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| PRESSURE | 开放 | 仅允许联合 Bridge v1 实现 |
| AC1 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| VOL_RATIO | 关闭 | 调整量含义、缺失窗口与累计量状态待认证 |
| VOL_Z | 关闭 | 调整量含义、缺失窗口与累计量状态待认证 |
| PV_CORR | 关闭 | 调整量含义、缺失窗口与累计量状态待认证 |
| REL_RET5 | 关闭 | 截面成员与日历语义，延后至 Phase 5B |
| REL_RET20 | 关闭 | 截面成员与日历语义，延后至 Phase 5B |
| REL_VOL | 关闭 | 截面成员与日历语义，延后至 Phase 5B |
| VWAP_DEV | 关闭 | 调整量含义、缺失窗口与累计量状态待认证 |
| BOLL_POS | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| BOLL_WIDTH | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| MACD_HIST | 关闭 | 维度量或维度量的非线性变换，尺度不安全 |
| OBV_SLOPE | 关闭 | 调整量含义、缺失窗口与累计量状态待认证 |
| MFI14 | 关闭 | 调整量含义、缺失窗口与累计量状态待认证 |
| WILLR_14 | 关闭 | 旧符号/截断实现需要单独修复 |
| CCI_14 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| ROC_12 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| TYPICAL_DEV | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| EMA_RATIO_12_26 | 关闭 | 递推状态、重置与 context 待认证 |
| TREND_STRENGTH_50 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| PRICE_POS_50 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| TRIX_15 | 关闭 | 递推状态、重置与 context 待认证 |
| PPO | 关闭 | 递推状态、重置与 context 待认证 |
| ULT_OSC | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| RET_ACCEL | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| GK_VOL | 开放 | 仅允许联合 Bridge v1 实现 |
| PARKINSON_VOL | 开放 | 仅允许联合 Bridge v1 实现 |
| YANG_ZHANG_VOL | 关闭 | 旧近似不等于标准 Yang-Zhang 定义 |
| RS_VOL | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| AMIHUD_ILLIQ | 关闭 | 维度量或维度量的非线性变换，尺度不安全 |
| KYLE_LAMBDA | 关闭 | 维度量或维度量的非线性变换，尺度不安全 |
| CMF_20 | 关闭 | 调整量含义、缺失窗口与累计量状态待认证 |
| AD_LINE_SLOPE | 关闭 | 调整量含义、缺失窗口与累计量状态待认证 |
| STOCH_K_14 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| STOCH_D_3 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| AROON_OSC_25 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| DMI_ADX_14 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| DMI_DIFF_14 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| TRIX_SIGNAL | 关闭 | 递推状态、重置与 context 待认证 |
| DONCHIAN_POS_20 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| KELTNER_POS_20 | 关闭 | 递推状态、重置与 context 待认证 |
| ICHIMOKU_KIJUN_DEV | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| ICHIMOKU_TENKAN_DEV | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| SUPERTREND_DIR | 关闭 | 递推状态、重置与 context 待认证 |
| SAR_DIST | 关闭 | 维度量或维度量的非线性变换，尺度不安全 |
| ROLL_SKEW_20 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| ROLL_KURT_20 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| HURST_50 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| FRACTAL_DIM_30 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| AC2 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| RET_ENTROPY_20 | 关闭 | 相对候选；旧零填、epsilon 与窗口语义待认证 |
| CS_RANK_RET5 | 关闭 | 截面成员与日历语义，延后至 Phase 5B |
| CS_ZSCORE_RET20 | 关闭 | 截面成员与日历语义，延后至 Phase 5B |
