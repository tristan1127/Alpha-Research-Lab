> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Strategy Artifact v1｜QQQ 前瞻研究

预注册的 QQQ（PERMNO 86755）32 步、seed 42 普通 Selection Top-20 固定为 A 原奖励 AlphaGPT、D Random Search 和 C 冻结 AlphaGPT 三个组合。每个成员采用 1/20 权重。Exposure-Matched Constant 使用 A 组合的 Training 平均目标暴露。另有 Cash、Buy & Hold、Momentum 20、Mean Reversion 20、Constant 25% 和 50%。候选成员取自 2H-A 的 Selection 冻结，数据截止为 2020-12-04 的成熟开盘。完整交易法、模型搜索来源、词表和 VM SHA、实际首次评分、选择及冻结时间、Git 版本随 artifact 一起绑定。

## 数据与记账

只使用冻结时刻之后开启并完成的核验会话来累计前瞻数据。前 698 个收盘只作因果预热，自第 699 个完成会话生成首批信号，委托目标记在后一个核验开盘的模拟账户。收盘数据应记录审计过的可用时间。报价和交易在本地离线账本内计算。Price-only 初始权益为 1，单边 3 bp，Long/Cash、沿用 0.05 deadband，按实际成交名义额计费。普通现金分配以价格影响进入数据，账本不计现金分配。其他公司行动会触发该版本的输入验证失败。

日历为获核验的美国核心会话序列，固定 `time,close_time` UTC 整数秒，包含半日会话并延伸至下一可成交开盘。行情 tape 按该日历连续追加。列为 `time,known_at,ticker,permno,action_flag,open,high,low,close,volume`。保留可信日历和原生价格的授权来源、SHA-256，以及 bar 收盘后的实际可用时间。必须对已收盘会话按时间依序追加。系统拒绝缺失会话、冻结前历史、尚未可用的行情、错误证券及与原收盘信号不配对的开盘。

## 本地接口

- `forward_research.py signal` 根据完整收盘前缀生成目标和明确的下一开盘时间，预热期间返回剩余完成会话数。
- `forward_research.open_accounts` 在指定下一开盘对固定 roster 整批更新，失败时保持原账户。只进行现金与份额计算。
- `forward_research.py simulate` 用已获批日线 tape 进行逐日离线重放，从已知前缀计算信号，按下一开盘结算。正常运行保持尚未清算的当前账户和最后一个信号。合成测试另覆盖终端清仓及未来行扰动下的前缀一致性。

信号/重放 CLI 接收 `--artifact`、`--artifact-sha256`、`--calendar`、`--calendar-sha256`、`--tape`、`--tape-sha256`、`--as-of` 和新 `--output` 路径。声明式 `--as-of` 使用带时区的 ISO 8601。保存机器可读的发行收据和合成验收。历史试验与前瞻评价是单独时间段，数据从真实冻结时刻开始积累。

## 实际冻结与验收

发行于 **2026-11-25 20:32:48.914066 SGT**。接口 Git 版本为 `155c78d`。四臂共同前缀为 768 次首次评分。QQQ 三个组合各 20 个成员全部与已冻结 Selection 一致。已用实际 artifact 在 705 个合成会话上复核预热、6 次下一开盘结算、因果前缀和终端清仓。实际前瞻账户尚未开始。

文件 SHA-256 为 `3889935ebd86b054bf4f94f2bc6faf868875924a4a576e1bd4e870b16422c693`。 Strategy Artifact v1 (private historical artifact; see [research index](../../RESEARCH_INDEX.md)) · 哈希 (private historical artifact; see [research index](../../RESEARCH_INDEX.md)) · 合成验收收据 (private historical artifact; see [research index](../../RESEARCH_INDEX.md))
