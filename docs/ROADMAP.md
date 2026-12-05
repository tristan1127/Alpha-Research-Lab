# 研究路线图

Phase 4B-2H、4C、5A-1、5A-5、5A-6 和 5A-7 已完成。当前优先级改为 V1.0 端到端研究与模拟交易；[实现、方法与边界](V1_METHODOLOGY.md) 和 [验证证据](V1_VERIFICATION.md) 已提供。下列历史阶段描述保留作路线背景，不是启动新正式实验的授权。不会自动进入 5A-8、大规模再训练或实盘。

1. **Expanded Data Foundation（4C 已验收）**。Stooq 三个快照已登记 SHA-256、字段、质量、长度分布和时间边界；新增能力分层接口、确定性资产池、分区 Parquet、manifest 与离线 CLI。实际 US 包为 20/100/291 个资产，500 请求的 209 个缺口由既定历史/质量门槛决定。ETF、跨资产仅准备候选名单，宏观仅盘点。Stooq 仍为有幸存者/修订偏差的探索性来源；CRSP V2 未重写。
2. **Multi-Asset Joint Training（5A-1 基础设施）**。已提供相对特征 Bridge、逐资产 Mask/归一化、共享 AlphaGPT 与等权探索性 Reward、A/C/D/S 对照、固定共同评价面板、资产留出、预算及原子恢复。正式运行前用 `freeze` 将 Pilot 或 Initial Study 的具体名单、数据/源码摘要、配置及预算写入私有协议；配置不是最优参数声明。完整接口、验收与命令见 [Phase 5A-1](phase5a1_joint_training.md)。ETF/跨资产 2017 年末的候选名单不得倒填至更早 Training；500+ 资产需另外冻结更晚的入池日或补充合格数据，不能通过未来表现凑数。
3. **Factor Anatomy & Mechanism Diagnosis（5A-6 工程完成）**。[独立模块与协议](phase5a6_factor_anatomy.md) 保留全部 168 单元、既有 shortlist 和探针，区分语法/数学/信号重复、Reward/组合收益/Beta 残差，冻结 Selection 去冗余规则并报告同步时间块区间。工程只做合成验证与真实只读预检；不据熵下降直接修改模型，不提前作正式机制结论。
4. **Cross-Sectional Alpha Discovery（V1.0 合成工程已实现）**。新增因果截面特征、Rank IC/ICIR、分位分析、传统基线、Ridge 与有界符号搜索；合成数据完成严格时间切分验证。真实实验仍需点时资产池、可交易性、退市、费用及预先冻结的评价协议。
5. **新因子与组合**。保留随机公式、固定仓位和等暴露对照。QQQ 冻结策略的独立前瞻留待合格的新会话数据。

正式收益核算仍需独立交易日历、真实原生成交价、公司行动、历史身份和退市证据；World 的汇率、指数、CFD 与利率分别定义收益和可交易性。宏观需先补齐发布日期和修订版本。保持 SPY 2024-01-01 起封存，保持 QQQ Strategy Artifact v1 原样。

先完成数据验收，再决定后续研究的资产范围、窗口和运行计划。 [数据目录](DATA_CATALOG.md)

## V1.0 release gate · 2026-12-05

The refined UI and existing Phase 5B-1 arithmetic diagnostic are included in the candidate. Phase 5B-2 remains design-only, blocked on owner review and data capabilities. First approve the sanitized publication snapshot; then separately resolve native execution-price, corporate-action, calendar, identity, delisting, PIT and tradability evidence.
