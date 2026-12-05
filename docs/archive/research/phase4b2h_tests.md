> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Phase 4B-2H｜验收与复核

## 合成与旧版回归

| 检查 | 结果 |
| --- | --- |
| 2H-A/B 合同 | 5 项通过。原交易账本与向量化末值、同费率进出与漂移、三块稳健分、目标仓位等权、去重/相关性、purge、成熟与读取门禁。 |
| 2G 及研究核心回归 | 102 项通过。覆盖 2G runner/报告、2F 四臂、CRSP 适配、AlphaGPT、现金/单位账本、因果和 walk-forward gap。 |
| CRSP V2 | 9 项通过。原生成交、因果拆股、反向拆股、现金应收与到账、发行 SHA、缺日、身份重叠、可用时间、独立开盘及异常打印。 |
| 前瞻接口 | 2 项通过。SHA 和语义绑定、698 会话预热、下一开盘、未来前缀、封存、失败账户不部分更新、清仓。 |
| 配对风险 | 1 项通过。独立复算年化 log、Sharpe 和最大回撤，验证首日交易费只计一次以及同步区块重算。 |
| WRDS SQL | 合成关系表验证。保留旧 ticker 和事件分量，排除 SPY 与 2024 起记录。本地关系测试，无真实 WRDS 会话。 |

运行环境为 Python 3.11.18、Torch 2.15.0、NumPy 2.4.6、pandas 3.1.1。已知提醒来自旧 pandas round-trip 选项及 FastAPI 事件注册。初次 V2 文件测试发现字符串行情需先转数值，适配器已修正并通过全部 V2 测试。 [合成与角色验收](../../../tests/unit/test_phase4b2h.py) · [V2 测试](../../../tests/unit/test_crsp_engine_v2.py) · [前瞻测试](../../../tests/unit/test_forward_research.py) · [风险复算](../../../tests/unit/test_phase4b2h_report.py)

## 真实 Walk-Forward Training

2022/2023 年各两资产、十个 seeds，共 40 个独立训练任务。逐提案复算 112,640 次 attempts、92,160 次首次评分及 20,480 次缓存 replay。A 完成 1,280 次 AdamW 更新。每个 A 的 32 步模型/优化器/RNG checkpoint 哈希匹配。C 均为零更新、零参数改动，D 为合法随机搜索。2021 沿用冻结的 2G 候选和当时可用的模型来源。实验新训练未超过 32 步。

完整报告亦用合成双资产、三年度数据通过了一次端到端渲染，涵盖 10/20/40 区块、配对端点和独立 HTML。

## 原生账本与前瞻验收

V2 在无公司行动的合成路径上以 0/1.5/3/6 bp 逐开盘对账原引擎。两个模式的现金、份额、权益及费用逐条匹配。合成股息专案另外核对应收款在应付日前不进入可用现金。

已签发的实际 QQQ artifact 与冻结 Selection 的 60 个公式成员一致。校验哈希后的固定包通过 705 条合成日线的 698-bar 预热、下一开盘、前缀不变和清仓检查。 [前瞻冻结记录](phase4b2h_forward.md)

## 真实 Selection、Evaluation 与费用

- 历史研究 70 个 Selection、60 个迁移基准、70 个 Evaluation 作业；Walk-Forward 40 个新 Training、60 个 Selection、60 个 Evaluation。六个本轮阶段冻结与 **360 个角色访问收据**通过核对。
- 独立复核 160 个预算组和 550 个多样性名单，包含所有成员的等权、Training 暴露、稳健分复算、语法和绝对相关上限。向量化 Selection 复算历史前 20 分值与原账本排序一致。
- 历史 15,338 个、Walk-Forward 4,728 个费用账户通过费用单调性、暴露、末值与净 log 归因对账。年度持有期分别为 250、249、248；长窗口为 751。最后成熟开盘为 2023-12-29。
- 实际 QQQ 前瞻包签发早于本次历史复用研究的首次 Evaluation 读取。账户验收是合成的。选定的自动化测试合计 **119 项通过**。

10,200 个不同的入选八 token 公式逐一通过当前词表和语法检查。Chrome 1420 px 与 410 px 验证了独立报告、移动端章节跳转、横向滚动和展开控件。独立 PNG 与 HTML 内嵌图逐字节一致，七个报告组均含 10/20/40 会话区间。
