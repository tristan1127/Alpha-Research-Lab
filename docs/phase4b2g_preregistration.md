# Phase 4B-2G｜多资产泛化与 Search Scaling 预注册

2026-11-25 SGT，在真实策略评分之前登记。开发基线为本地 2F 结果 `4bad5bbbf1a85aecaa7afc3d07d24825d60f6183`。两个历史研究独立运行。使用 AlphaMaster venv、CPU float32、确定性 Torch、一个 intra-op 及八个 inter-op 线程。真实运行计划每项三进程，各 worker 独立运行一个标的/seed。环境中的 BLAS 线程上限为一。禁止读取 SPY 2024 起封存分区、上传行情或权重、连接账户和提交订单。

## 2G-A｜资产准入与角色

先在指定的不可变 pre-2024 CRSP ZIP 上按 PERMNO 机械审查。优先 IWM、EFA、IEF、QQQ、DIA、TLT、GLD，随后按金融股 JPM、GS、MS、VIRT，软件 MSFT，半导体 AMD、INTC、ASML、TSM、NVDA、AVGO，再 AAPL、AMZN、GOOG、GOOGL、META、TSLA 的顺序补足。先每风险类别按顺序收一个，仍少于六个时按原顺序补足。SPY 单独用于 2G-B。排除同 S&P 500 暴露的 VOO 以及同名旧证券。合格标的若少于六个，使用全部合格标的。

用锁定的 SPY 预验中由 XNYS 日历核对的 2006-03-08 至 2023-12-29 美国核心时段会话。要求预设首日至末日之间完整覆盖。QQQ 用 2011-03-23 ticker 恢复后的连续后缀。其他无核验首日的前段缺口按缺失处理。排除身份不连续、日历缺口、坏成交/退市标志、未解决拆分或异常分配、非正或非有限 OHLCV、OHLC 边界错误、同日冲突，及前收/上一交易日不一致或原生 close-to-close 对 DlyRetx 差超过 0.000000501 的数据。仅允许已证实的 DIA 和 QQQ CUSIP 更替及完全相同重复去重。原生价不调整。预先隔离低于开盘、收盘、前收三者最小值 60% 的低价，高于三者最大值除以 0.60 的高价，或开盘/收盘相对前收的绝对变动大于 50% 的记录所在资产。本次无独立逐笔核验。常规现金分配保留。无总收益再投资、现金利息或市场冲击。 [数据身份、范围与处置](phase4b2g_inventory.md)

固定 cohort 为 QQQ、DIA、JPM、MSFT、INTC、GS。未知历史暴露的六个资产只支持探索性历史检验。每资产先用 698 bars 因果预热。固定 Selection 从 2018 第一个交易日，Evaluation 从 2021 第一个交易日。每个角色留两个后续 opens 成熟标签，Training 与 Selection 末各有 20-session purge（包含上述两开盘）。最少可评分信号为 Training 900、Selection 600、Evaluation 600。QQQ Training 988 个，其他 2,258 个。Selection 736 个，Evaluation 751 个，末次成熟开盘依次 2017-12-04、2020-12-04、2023-12-29。

## 2G-A｜冻结公式迁移与独立搜索

- **I · Zero-Shot** 逐 seed 使用 2F Selection 冻结 A/B/C/D 冠军。来源 Selection 冻结哈希为 `419b25227767b24c46fcdd969cbe21a95f8306a1d91b70ff586e1dde01818f1d`。直接计算各资产同样的单资产特征、StackVM 和 Long/Cash 仓位。目标资产 Selection 只用于暴露匹配基准，公式保持预先锁定。
- **II · Per-Asset** 在每个自有 Training 上跑 A 原 Reward、B Exact Net Ledger Reward、C 同初始化冻结模型、D 合法 token 均匀 Random Search。沿用 2F 的原 scorer、Exact log wealth、失败惩罚、八 token 词表及共享 AdamW/LoRD/Reinforce/EMA/裁剪/replay。固定种子 42–51。A/B 32 次更新，C 32 采样批，D 独立抽样。每批 24 fresh 与 8 replay，最多 768 首次调用、1,024 attempts。只对合法首次 token 序列调用 scorer，合法失败照计，同一步的两奖励共享 VM。Replay 无新调用。
- 每臂固定 96 独立 probe draws，神经臂流 `44000+seed`，D 流 `46000+seed`。同时报告成功及含罚分分布。小于 87 个成功则标出对应成功子样本，保留完整执行。各 seed 用四臂最小 K 的首次调用前缀。只纳入 Training 成功公式，按 Selection 三 bp 净累计收益排序，同分取最早 attempt。所有资产和 seed 的训练与候选先写哈希冻结，再打开 Selection。所有资产的冠军与暴露匹配权重冻结后才打开 Evaluation。每角色价格读取及完整 cohort 冻结有收据。允许在数据权限及协议不变时重新执行未完成的确定性 job，保留失败临时产物。
- 开盘到开盘，Close[t] 信号在 Open[t+1] 建仓，末次清仓，现有现金/单位账本含实际成交额单边费用。费用情景为 1.5、3、6 bp。Long/Cash 由现有 deadband 及 tanh 决定。经典策略是现金、买入持有、20 日动量、20 日均线反转、恒定 25% 和 50% 目标权重。按 *实验 × 资产 × arm × seed* 用该公式在目标资产 Selection 的平均目标仓位登记恒定暴露匹配规则，沿用再平衡与清仓费。

## 2G-A｜估计量与判读

主要比较为 Experiment II 的 A−D。Experiment I 以同口径报告迁移差异，关键次要比较为 A−C、B−A、C−D。以三 bp 账户 `252/N × log(末次净权益)` 差为主要经济统计量，对资产和 seed 分别等权。经济意义门槛为年化净 log wealth **+1.00 个百分点**。同时报告净累计收益、CAGR、Sharpe、Sortino、最大回撤、Beta、平均目标权重、实际换手和费用。Beta 用净持有期收益与各自标的 open-to-open 收益计算。净 log wealth 逐账户拆为 `sum(log(1+平均权重 × 市场回报))`、实际权重时序相对该静态项的差、费用余项。事后分解另附冻结暴露基准的对照。

采用 10,000 次配对 seed bootstrap（固定 NumPy seed 421）及 2,000 次 20-session 循环时间块 bootstrap（seed 420）。后一方法在所有资产、arms 和 seeds 用同一交易日块索引，基于逐持有期净 log return，首尾费用折入首末收益。分别给 95% percentile 区间、配对方向计数、逐资产和风险类别结果、留一资产与留一风险类别诊断。seed 区间条件于实现的市场历史，时间区间条件于已冻结的策略。双区间下界均大于 0 表示方向性探索证据，均大于 +1.00 pp 才认为数据支持达到经济门槛。完整保留跨零区间。单独列出费率敏感性、资产异质性和暴露基准。多个次要对比为描述性，区间为名义区间。

## 2G-B｜SPY 连续剂量与匹配搜索

沿用 2F 三个已暴露 SPY 前缀及字节哈希。A 在每个 seed 连续训练 256 次，固定 0、8、16、32、64、128、256 的全状态 checkpoint。学习配置同 2F，独立 probe 事后从快照采样，不触碰在线 RNG、AdamW 或 replay。C 冻结初始权重仅采样，最多 272 批，第一批达到 A256 的实际调用数后停。D 运行至 A256 的实际调用数，最多加 512 个 attempt 的余量。C/D 各 seed 用同一条对照流，在 A 每个剂量实际首次评分数 K 截断，继续生成后续剂量的前缀。记录 C 批内生成/记账边界及末批额外成本。剂量 0 的在线预算为 0，只报告等 96-call probes。其余剂量报告完整的 attempts、fresh、replay、首次评分、合法尝试与 CPU/wall；A 以完整 checkpoint 批计，C/D 的剂量前缀以第 K 个计分事件计。

记录在线 fresh 分布、固定 probes 的成功与失败及奖励分位数、归一化熵、梯度裁剪和 reward floor、elite 年龄和 replay 唯一率、不同公式结构与目标权重路径。Best-of-N 使用前 K 次评分的 Training 最高分及分布、Selection 绝对冠军收益及 p95、Training 到 Selection 的 Spearman，均与 C/D 同 K 对照。每个剂量的冠军按同一 Selection 键冻结。事先登记 A 的 Top-5 和 Top-20。按 Selection 排名取成员并等权平均已映射到 Long/Cash 的目标权重，再结算一个组合账户。所有剂量、控制和组合冻结后才打开 SPY Development。

Development 三 bp 以同一实际开盘净收益评估 A/C/D、A 的两个组合及经典与暴露基准，同时保留两档附加费率。对每剂量报告 A−C、A−D 与相对 32 步的同预算优势变化，报告 128/256 是否扩大 Selection 优势与是否得到 Development 区间支持。剂量、尾部与组合均为预先登记的探索比较。Selection 冠军减候选中位，以及从 Selection 到 Development 的下降，作为选择乐观偏差的诊断。时段市场不同，结合固定组合对照判读，无法直接鉴别所有差值的来源。SPY 的结果不进入 2G-A 的配方、数据或结论门槛。

## 源码和输入指纹

```json
{
  "code": {
    "core": "be459c1c12d7641aec3e71e983aebd5fb298a723b72bf667b8788ac173b4f406",
    "crsp_panel.py": "0995e4bb2275adaa724df58478d358f7f2db388b04dbb488010de2979947b987",
    "phase4b2g.py": "6b1f021f1dde7d54aafbc0b6397b6e3eb7cc89177939fa30822e63ef19fc7344",
    "alphagpt_pilot.py": "4f5ce6dd7e845076ac72b6d8427ed41312fc8c44d965d672a4e5fd872e7f9cdc",
    "baseline_research.py": "c209d6e681df54585234c765af80ac67ee803617d8c4fc4fd229af2dd842d867",
    "spy_preflight.py": "8bade694c974a191c828104e67ed05ac78a60191b45bc3794a567ba976dc2991",
    "spy_reward_alignment.py": "748223ffe07ed72b5cf85a9c593b79148ce4e416f34509de941a87b127735856",
    "spy_training_dose.py": "2292dd3ada1ba42c3c51b7cbfefd2bf12cd81fa0ab5f4e5a7db43097262bb022",
    "spy_reward_alignment_report.py": "0a921207e1940aa2c569a2b0c2e3820e64f7594d5b888b4324d38b311a3e1d25",
    "tests/unit/test_phase4b2g.py": "dea41d7223a9bb1610e4c5fc9fcbfdf49798d958245815584d73c67e1dc683bc"
  },
  "inventory_sha256": "32755047181dc4c0f0dbeaa9b46253e251743b44aa9d97af10207780323019a3"
}
```
