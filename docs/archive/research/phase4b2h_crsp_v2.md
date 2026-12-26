> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# CRSP Data Engine V2｜公司行动与 WRDS 取数

## 已实现

V2 用 PERMNO 贯穿行情、身份、逐笔开盘和公司行动。逐日检查有效且已公布的 ticker/CUSIP，拒绝重叠身份、缺失会话、错误成交、未核验的分配或未解决的异常价格。交付分为五个 CSV 和 SHA-256 绑定的 `bundle.json`。manifest 登记权益和本地研究权利、发行版本、WRDS job、交付时间、日历版本、点时修订策略及独立证据。

- `bars.csv` 含 PERMNO、UTC 开盘 `time`、`known_at`、ticker、CUSIP、原生 OHLCV、`trade_flag`、`action_flag`。后者是经核对的分类 `none / split / cash / split_cash`。
- `sessions.csv` 含连续的 `time,close_time`，包括半日会话。各 OHLCV 的 `known_at` 在该会话收盘后、下一开盘前。
- `identity.csv` 含 PERMNO、`begin,end_exclusive,known_at,ticker,cusip`，使用左闭右开的 UTC 生效区间。
- `actions.csv` 含 PERMNO、`event_id,kind,effective_time,known_at,ratio,amount,pay_time`。拆股 `ratio` 是核验的股数新/旧比，反向拆股小于 1。现金分配用拆股后每股 USD 金额。同日同时发生时先更新股数，后按过夜权益计提分配。所有事件须在生效开盘前可用。分拆、换股、非现金权利及退市现金结算暂保留隔离。
- `open_prints.csv` 含 PERMNO、`time,trade_time,known_at,price`，用于逐日核对独立首笔常规时段交易。UTC 时钟均为整数秒。

原生成交价始终用于算名义额和交易成本。因子价格仅在拆股日及以后乘累计的股数比，成交量除以该比，之前的特征输入保持原值。原始 CIZ 发行版中的最终累计调整因子仅用于对账。Price-only 只处理拆股下实际股数，dividend-inclusive 在除息时记应收款并计入权益，在应付时点或之后的首个开盘转入可投现金。应收款在到账前不用于再平衡。保持长期限、现金及费用的原目标方程与终端清仓。模型假定可持有小数份额。 [V2 实现](../../../studies/crsp_engine_v2.py) · [验收](../../../tests/unit/test_crsp_engine_v2.py) · [CIZ 原始表与字段映射](https://www.crsp.org/wp-content/uploads/guides/CRSP_Cross_Reference_Guide_1.0_to_2.0.pdf)

## 旧资产审查

| 类型 | PERMNO 与 ticker | 仍待提供的证据 |
| --- | --- | --- |
| 拆股及极值 | 14593 AAPL、86580 NVDA、84788 AMZN | 每笔拆股有效比率、独立开低高收或逐笔交叉核验、发行版及发布记录 |
| 证券与公司行动 | 14542 GOOG、90319 GOOG/GOOGL、81472 ASML | 日期有效的 ticker/CUSIP/类别沿革、公司行动分量、缺口解释、独立打印与发布记录 |
| 公司行动及回报对账 | 85442 TSM | 分配类别、货币转换、分量及应付时间、ADR 比例变化与原生价格 |
| 异常价格 | 61241 AMD、88222 IWM | 2016-04-22 与 2008-09-29 的独立可追溯交易证据、分配和可用时间证明 |

本批九个永久证券全部保留旧排除状态。原 CSV 导出中的 `DlyFacPrc`、`DlyDistRetFlg` 和逐日股息摘要可定位复核日期。它们不提供完整逐笔开盘、除权组件、点时可用性或确切发布版本。私有审查 JSON 保存逐 PERMNO 的计数和原状态。

## WRDS 下载清单

| 风险类别 | 优先证券 |
| --- | --- |
| 美国小盘 | IWM · iShares Russell 2000 ETF |
| 国际发达 | EFA · iShares MSCI EAFE ETF |
| 新兴市场 | EEM · iShares MSCI Emerging Markets ETF |
| 中期国债 | IEF · iShares 7–10 Year Treasury Bond ETF |
| 长期国债 | TLT · iShares 20+ Year Treasury Bond ETF |
| 黄金 | GLD · SPDR Gold Shares |

先用日期有效的 CUSIP、份额类别、发行人和交易所确认六个发现结果。按 PERMNO 下载 2003-01-01 至 2023-12-29 的连续 CIZ 历史，保留历史 ticker 更替。若同 ticker 返回多个 ID，须逐个确认身份。四份关系表分开导出避免公司行动成分重复 OHLCV。表名先由 SQL schema 预检确认。WRDS 公布的 `DSF_V2`、`StkSecurityInfoHist`、`StkDistributions` 是此查询的目标。 [可执行 SQL](../../../tools/data/phase4b2h_wrds.sql) · [WRDS CIZ 表映射](https://wrds-www.wharton.upenn.edu/documents/2084/Webinar.pdf) · [WRDS 日期有效 join 示例](https://wrds-www.wharton.upenn.edu/pages/wrds-research/macros/crsp-ciztosiz-macro/)

1. **日线。** `PERMNO, DlyCalDt, DlyOpen, DlyHigh, DlyLow, DlyClose, DlyVol`，以及 `DlyPrc, DlyPrcFlg, DlyPrevDt, DlyPrevPrc, DlyPrevPrcFlg, DlyDelFlg, DlyRet, DlyRetx, DlyRetMissFlg, DlyRetDurFlg, DlyOrdDivAmt, DlyNonOrdDivAmt, DlyDistRetFlg, DlyFacPrc`。若可用，保留 `DlyCumFacPr, DlyCumFacShr, ShrOut` 用于对账。
2. **身份。** `PERMNO, PERMCO, SecInfoStartDt, SecInfoEndDt, Ticker, CUSIP, HdrCUSIP, SecurityNm, IssuerNm, PrimaryExch, ShareType, SecurityType, SecuritySubType, ShareClass, TradingStatusFlg`。日历另交会话、核心区间、半日标识、规则版本和已验证的开盘。
3. **公司行动。** `PERMNO, DisExDt, DisSeqNbr, DisOrdinaryFlg, DisType, DisPaymentType, DisDetailType, DisDivAmt, DisFacPr, DisFacShr, DisOrigCurType, DisDeclareDt, DisRecordDt, DisPayDt, DisPermno, DisPermco`，外加 `StkDelists` 的有效日、返回、支付状态和新永久 ID。请另附发行人/交易所核验、精确股数比和现金币种/每股单位。对 ADR 核验 ADR 比例及现金折算。
4. **点时与版本。** 另存带时间戳的下载作业、授权引用、产品 ID、确切年版和修订号、查询文字、字段清单、原始 CSV SHA-256。供应方需追加真实可用时间或独立时间戳记录。声明日和数据下载时刻不足以推断某个历史版本在下个开盘前已知。
5. **独立价格。** 常规时段第一笔价格、交易所、时戳、数据来源和修订凭据。对孤立低/高价需核验极端打印或可复现更正，记录与 CRSP 原值的差及处置。

查询供具备授权的所有者在 WRDS 自行运行，本轮没有连接该账户。查询输出与独立证据补齐后，按上述 normalized CSV 合同和哈希验证，再另行冻结研究入选集合。SPY 2024 起封存路径不属于下载规范。
