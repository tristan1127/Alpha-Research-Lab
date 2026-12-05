# Phase 4B-2F 奖励对齐预注册

**2026-11-25｜执行前冻结。** 所有者批准 4B-2F-1 合成验收、4B-2F-2 真实 Training 及 4B-2F-3 已暴露开发评估连续执行。基线为 `f633169c4a75663ed2010359acb5d8a5a0d134ba`。固定唯一私有运行目录 `~/QuantData/CRSP/reports/spy_crsp_reward_alignment_20261125_v1`。预估使用小于 500 MiB，开始前要求至少 1 GiB 可用。

## 数据与访问

CRSP Tier B SPY（PERMNO 84398，ARCX，D1）使用已核验的 `spy_crsp_ciz_20060308_20231229_20261125_v2`，仅计算 price-only 账户。年份、开盘时点和成熟边界沿用 2C。Training 前 698 bars 为因果 warm-up。两个角色之间各留 20 个不评分信号，标签用两个后续开盘。不存在独立可成交开盘核验和精确 CRSP 年度发行版本。本实验的 2021–2023 Development 已暴露，2024 起的 SPY Final Holdout 保持封存。早期 Demo 对 2024 起已知历史的暴露记录仅作元信息。 [历史数据角色](phase4b2c_real_spy_experiment.md) · [早期 Demo 记录](research_audit_final_report.md)

| 角色 | 左闭右开信号索引 | 前缀 bars | 最终成熟开盘 | Canonical SHA-256 |
| --- | --- | ---: | --- | --- |
| Training | [698,2956) | 2958 | 2017-12-04 | `c3b2c11a4c252727a07b1027cc6ffeede523f598234d6093cefedaa2d4372fa7` |
| Selection | [2976,3712) | 3714 | 2020-12-04 | `820a198308eb743eebce0ee5a2b2de2c1f98e50db438b63a9aee37eabfaa5414` |
| Development | [3732,4483) | 4485 | 2023-12-29 | `29d9f8938994818d5d544eccc96ac95e1c77b7b672ed36edc46b648f8b9a096c` |

Bundle manifest SHA-256 为 `10625cc953616059692a8174957ced87e0daa23f8e09dccf72ba18d51686d641`，历史 preflight SHA-256 为 `3a39b0e007139662853fd67abf62eabc5c8af4b7be0e1304364f43c90e5331b5`。Training 仅读 2E 已固定的 `bars.csv` 220,081 bytes 和 `sessions.csv` 50,303 bytes，逐文件核验原始前缀哈希。后两阶段用独立子进程，各自无缓冲地读到注册行数，并验证上述截断哈希。Development 还验证读取的两个 CSV 的完整 pre-2024 文件哈希。每阶段在打开行情前复核此前阶段 manifest、receipt 和冻结文件 SHA-256，包含候选、模型状态与选择记录。2024 起行情与其它资产均不在这条输入路径。每个角色产出访问收据。

## 四臂与评分预算

- **A** 优化原 `approximate_log_pnl_v5_sign_safe_episodes_entropy`。**B** 优化当前账本末次清仓后 `log(equity[-1] / 1)`。实际成交名义金额、漂移再平衡、首末费用和当前 0.05 deadband 均沿用 `cash_units_v2`。双方统一 long/cash，单边 3 bp。共同状态 `invalid_syntax` / `none` 用 −5，`const` 用 −2。B 保留 raw log 尺度。
- 对每个首次合法评分候选执行原 scorer 一次并复用它的 VM 因子计算另一通道。两组独立缓存和 elite heap，仅各自指定的反馈进入 advantage 与 replay。C 冻结权重、AdamW 和 EMA，以 A 值维持相同 replay 与 teacher-forced likelihood 流程。D 用 Python `Random(seed)` 在合法 token 集合逐步均匀采样。C 的 replay 不增加有效候选。
- Seeds **42–51**。A/B **32 次 AdamW 更新**，C **32 个采样批次、零更新**。批内 **24 fresh + 8 replay**，固定 8-token 语法。每臂每 seed 最多 1,024 attempts 和 768 首次 scorer 调用。attempt 统计每次提案，包括失败、重复或 replay。仅第一次合法 token 才消耗 call，失败的合法评分也计。D 无 replay，到先达的 cap 停。A/B/C 完成固定批次，不补抽。选择按各 seed 的四臂最小首次调用数 `K` 取前缀。任何实际调用差异单列，不能用剂量相同替代评分相同。
- 采用 2E 固定的 CPU 进程和随机流规则。Python 3.11.18、Torch 2.15.0、NumPy 2.4.6、pandas 3.1.1，CPU float32、确定性算法、1 intra-op / 8 inter-op 线程。AlphaGPT、词表、特征语义、AdamW `lr=0.001`、betas (0.9, 0.999)、epsilon 1e-8、weight decay 0.01、LoRD、梯度 L2=1、合法支持熵及地板、分数标准差地板 0.1、前十步 batch baseline / 之后 EMA 0.95 和 elite replay 均保持原实现。各神经臂同 seed 初始化和采样流分别拥有本地状态。线上 RNG 与 probes 隔离。
- 每 arm/seed 固定 **96 个**独立 probe draws。A/B 读取最终快照，C 读取仍为初始权重的最终冻结快照。神经臂各用 `44000 + seed`，D 用 `46000 + seed`。重复合法抽样仍各调用一次，非法抽样记状态与罚分。Probe 只写诊断，不进入在线学习、replay、搜索前缀或 Selection。
- 硬时间上限每臂/seed **300 wall/CPU 秒**用于 Training 和 probes 合计，Training worker 总计 14,400 秒。Selection 每臂/seed 300 秒，worker 总计 7,200 秒。Development 每 seed 60 秒，worker 总计 1,800 秒。计时包括实际计算和 I/O。训练记录初末 checkpoint、逐步裁剪前后 L2、原始与标准化 advantage、EMA、标准差地板、熵、失败类别、fresh 与 replay 双分数分布、elite 池和调用日志。

## 选择、冻结与估计

1. **主要 Training 诊断**是 B32−A32 的 96 次固定 probe 中，成功公式平均 Exact `log E` 的十个配对 seed 差。四臂每 seed 需至少 87 个成功 probe 才报告主要结论。若未满足仍报告完整训练及开发结果，不能用缺失配对补足主要诊断。报告成功条件分布和含失败罚分的全样本分布，均按 seed 等权，含均值、中位、p75/p90/p95。对共同候选双分数计算并列平均秩 Spearman。A/B 各与 C/D 比较，检查在同一通道下的分布、梯度、失败项及多样性变化。10,000 次配对 seed bootstrap，NumPy seed 421，报告 95% percentile 区间。该区间仅描述共同训练历史上的算法随机性。
2. **Selection** 仅在每 seed 的共同前缀 `K` 内评估成功候选，按三 bp 净累计收益最高选一个，完全相同时取最早 attempt。保留两种 Training 评分到 Selection 回报的秩相关。无可用冠军属于该阶段失败。模型、候选和 Selection 输出哈希验证成功后进入 Development。
3. **Development** 比较 A/B/C/D 与 Cash、Buy & Hold、Momentum 20、Mean Reversion 20。冻结冠军在三个单边费率 **1.5/3/6 bp** 上结算，三 bp 为主要比较。报告净累计、CAGR、Sharpe、Sortino、最大回撤、暴露、换手、总成本、交易数、持仓时长、逐开盘权益、回撤和目标权重。主要探索对比为 B−A，B−C、B−D、A−C、A−D、C−D 以及 A/B 相对四个经典策略的对比均属描述性。报告 20-session 循环区块、2,000 draws、seed 420 的同步时间区间，所有组和 seeds 共用同一索引，另报配对 seed 区间。比较窗口已经暴露，整个阶段仅支持探索。
4. **暴露诊断**记录实际零仓位、至少 95% 的目标权重比例和实际净持有收益对 SPY open-to-open 的 Beta。以同路径平均权重为静态基项，定义 `static = sum(log1p(avg_weight * market_return))`，`timing = sum(log1p(weight * market_return)) − static`，`fees = log(NetEquity) − static − timing`。这是冻结结果的事后分解。报告风险指标与成本敏感性，不据此挑选参数或重选冠军。

## 停止条件

合成四臂 smoke、原始奖励 golden parity、既有研究回归和账本/数据边界测试通过后才开始真实数据。错误的 hashes、未来数据接触、数值非有限或账本不一致、优化器状态错误、预算超限未完成、缺臂或无法评估冻结冠军均保留部分产物与失败收据，停止后续阶段。允许的常量或重复按事先规则计数。收益好坏和 probe 门槛结果不触发运行重试。整个实验使用一次冻结协议，无参数事后调整。

## 实际执行代码 SHA-256

```json
{
  "core": "be459c1c12d7641aec3e71e983aebd5fb298a723b72bf667b8788ac173b4f406",
  "spy_reward_alignment.py": "748223ffe07ed72b5cf85a9c593b79148ce4e416f34509de941a87b127735856",
  "spy_reward_alignment_report.py": "0a921207e1940aa2c569a2b0c2e3820e64f7594d5b888b4324d38b311a3e1d25",
  "spy_training_dose.py": "2292dd3ada1ba42c3c51b7cbfefd2bf12cd81fa0ab5f4e5a7db43097262bb022",
  "alphagpt_pilot.py": "4f5ce6dd7e845076ac72b6d8427ed41312fc8c44d965d672a4e5fd872e7f9cdc",
  "baseline_research.py": "c209d6e681df54585234c765af80ac67ee803617d8c4fc4fd229af2dd842d867",
  "spy_development.py": "f761150d45549985c5a1f8052b4e8e37a9bb6addec717d9bf9c42ef0de50ee3b",
  "spy_preflight.py": "8bade694c974a191c828104e67ed05ac78a60191b45bc3794a567ba976dc2991",
  "tests/unit/test_spy_reward_alignment.py": "04e545cac5cac40a700e41bc0dde7400183b8cfac43f27924a1233588b3c9bcf"
}
```
