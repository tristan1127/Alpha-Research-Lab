# Phase 4B-2H｜组合、稳健选择与前瞻准备

2026-11-25 SGT，在 2H 真实候选评分前冻结。基线为本地 2G 结果 `0e329482aa99bafc4381bc487ec6c41b0c7e6696`。所有历史评分只用已暴露的 pre-2024 价格。公司行动新功能不替换旧价格或既有结果。末次成熟开盘不得晚于 2023-12-29。使用原 CPU 浮点精度与公式语义。每研究最多三进程，每 worker 一个 intra-op 线程。完整基线和原始费用规则见上一期协议。 [2G 注册](phase4b2g_preregistration.md)

## 2H-A · 历史同预算比较

- 沿用 QQQ、DIA、JPM、MSFT、INTC、GS 及 SPY 的已冻结候选和角色。固定 seeds 42–51，前缀按合法首次评分顺序截断，失败占用预算。Selection 只给 Training 状态成功的候选排名。六资产各自的 A/B/C/D 32 步，新资产原公式转移与 SPY 32 步是对照组。SPY 32 步的 B 来自同 Training 与 Selection 角色的 2F，四臂共同前缀遵循 2F 的最小调用数。SPY 64/128/256 仅有 A/C/D 冻结候选，按实际首次调用配对。复用已有排名并用代数等价的现金/单位账本复算原始 Top-20 分数。
- 原排名按 Selection 三 bp 净累计收益降序，同分以最早首评分 attempt 优先。稳健排名将 Selection 的信号索引均分为三个连续块，早块最多比晚块多一个信号。各块重置首末账户，费用和两开盘时序保持一致。每个公式的固定仓位是其 Training 平均 Long/Cash 目标权重。同一资产/块的净 log wealth 分别年化为 252/N，并用公式减其冻结仓位基准。Robust score 为三个超额的均值减总体标准差，系数 1，以最早 attempt 打破并列。
- 对各臂实施原排名和稳健排名 Top-1/5/20，以及稳健排序后的 Diversity Top-20。后者跳过与已接纳成员任一绝对 Pearson 相关大于 0.8 的 Selection 目标路径。完全相同的路径、相同 token 或已支持的交换律等价式只保留排序首个。常数与变动路径相关按 0，两条常数路径相关按 1。保留实际成员数。记录平均绝对相关和有效成员数 `n/(1+(n−1)×mean_abs_corr)`。有效成员数是仓位冗余指标。
- 组合对单公式映射后的目标仓位等权平均，在一套账户内交易、再平衡和清仓。评估费用为单边 1.5、3、6 bp。经典基准是 Cash、Buy & Hold、Momentum 20、Mean Reversion 20、Constant 25%/50%。A 的单冠军、原 Top-20、稳健 Top-20、Diversity Top-20 各有冻结 Training 暴露匹配账户。跨资产转移迁移同 seed 的 SPY32 公式与成员，目标 Training 仅用于暴露匹配账户。重新计算各资产成员多样性，保留所有注册变体。等暴露回撤诊断将 Evaluation 的 A 原 Top-1/20 两条仓位下调至较低的实现均值，只作事后归因。
- 产品主端点是六资产逐资产 32 步、三 bp 的 A 原 Top-20 对 A 原 Top-1 的最大回撤和 Sharpe，以及 A 原 Top-20 相对 D/C 原 Top-20 和 A 自身 Training 暴露匹配的年化净 log wealth。稳健 Top-20 对原 Top-20、Diversity Top-20 对稳健 Top-20 同时报告。SPY 剂量、其他 K、零样本转移、各资产及费率敏感性属次要探索。日均净 log return ×252，seed 及资产各自等权。预定经济门槛为 +1.00 年化 pp。回撤较低和 Sharpe 较高各自需两个区间方向一致且排除零。重复比较均报告名义区间。
- 使用 10,000 次配对 seed bootstrap，NumPy seed 421。时间采用 1,000 次循环区块，主长度 20，敏感性 10 和 40，共用交易日索引，固定 seed 420。跨资产与配对 seeds 始终使用相同时间索引。各次重新计算年化净 log wealth、Sharpe（252 会话日尺度）和最大回撤。首日费用单独带入重采样权益路径，末次清仓含在原末次持有期。报告条件于市场或条件于冻结策略的两类 95% 区间。

## 2H-B · Walk-Forward

固定 SPY 和 JPM。SPY 为旧基准，JPM 是 2G 名单中最早的非 ETF 金融资产，便于检验不同市场路径。固定三个互不重叠的年度 Evaluation 2021、2022、2023。Selection 均为之前三个日历年，Training 从 698-bar 预热后扩展至 Selection 前。两个边界各 20 个信号 purge，含早角色的两个成熟开盘。Evaluation 的最后两行只用于成熟，年度最后开盘以后不读取。训练、排序、评估各自由角色哈希和 cohort 收据限制，历史仅作探索。

2021 折复用当时已结束 Training 的 2G A/C/D 32 步候选。2022 和 2023 折分别在各自新 Training 运行 32 步 A、32 批 C 与随机 D，同 2G 的 24 fresh / 8 replay、最多 768 次首次评分和 seeds 42–51，每 seed 共同前缀。控制本轮在笔记本所需计算，Walk-Forward 固定 A/C/D。新训练快照、候选、同大小 Top-K 和 Diversified 集合在各自 Evaluation 前冻结。每年单独报告，再对三个窗口等权汇总，时间块在同年两资产同步，各年独立抽样。

## 2H-C · CRSP Data Engine V2

当前导出只用于审查旧排除原因。V2 接收经独立核验的 PERMNO 片段、逐日可用时间、公司行动与开盘证据。沿有效日因果正向连结拆股因子，保留原生价格用于成交。Price-only 不计现金分配，dividend-inclusive 在除息日按隔夜持股计提、到应付日的首个适用开盘入现金。拒绝未核验拆分、缺日、异常原生记录与缺失发布时间。旧包保持冻结。交付独立测试、WRDS 日期有效身份及永久 ID 取数规范。新增风险类别在实际新数据通过准入前不进入实验。

## 2H-D · 前瞻冻结

预先指定 QQQ、seed 42、32 步普通 Top-20 的 A、D、C 三个组合与 A Training 暴露匹配常量，另保留六个经典规则。来自 2H-A 的 Selection 选择收据，不用 Evaluation 输出来挑资产、种子、成员及方法。冻结代码、公式、等权、资产和费用、仓位、历史截止及前瞻启动边界。仅在冻结以后产生的合格会话登记前瞻收益。首个评价信号需要 698 个连续完成的因果预热会话，输入必须合乎批准日历和可用时间。启动使用合成端到端测试，实行情留待新的会话到来。

## 实际注册指纹

```json
{
  "code": {
    "core": "be459c1c12d7641aec3e71e983aebd5fb298a723b72bf667b8788ac173b4f406",
    "ensemble_research.py": "c544b982a56d7116758a7b5cb71f2f96b5d843ad96f15e681a7ca05a1421a0e5",
    "phase4b2h.py": "af4c3aeacac98f0e5010127d6929a79602e221686024f0e22d46b8c52c16fb35",
    "tests/unit/test_phase4b2h.py": "139893b1c9ca480bd8592d7ce9630506c6949a6b0234aa1ff95a4a1ca1ceda52"
  },
  "windows_sha256": "d299bcf1f677cbe5eda5e6a45662f9eb7b40e26a29bfe0c974074d7aa378e3a5",
  "source_receipts": {
    "2g_panel_training": "db2f2766e15387451938b60654fd539c6eef4f695dba3425a87a4f412149d79b",
    "2g_panel_selection": "e5014a5a115a9a7d27d38d81f0b7bd19c5531c6dd66d42dc94aa7dffa05e93d0",
    "2g_scaling_training": "2b5b53bcbfbc789d1276bee208c0e4b1fae2bd770afc7ac7218b61d5ded45f4f",
    "2g_scaling_selection": "b1002b4739af5f68254a1ee925ac68b35271903094ce5dd3d423712caa9e011d",
    "2f_training": "229fa02efdc5ea0b531436518e717836125880aab14d5303d2f26bc2580fbdcb",
    "2f_selection": "419b25227767b24c46fcdd969cbe21a95f8306a1d91b70ff586e1dde01818f1d"
  }
}
```
