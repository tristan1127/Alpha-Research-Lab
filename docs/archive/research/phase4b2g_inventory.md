> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Phase 4B-2G｜CRSP 数据盘点与准入

2026-11-25 SGT。盘点读取既有 CRSP CIZ Daily Stock File，压缩包与成员哈希均匹配原预验。覆盖 2003-01-02 至 2023-12-29，共 98,288 行、22 个 ticker、26 个 PERMNO。涉及资产的原始数据、分段 CSV 和逐证券诊断 JSON 仅保存在本地受限目录。数据来源为 WRDS 的 CRSP CIZ 年度数据，确切年度发行及修订标识缺失。所有者授权此次非商业科研和离线分析。此前 SPY 批次的来源和权利留档已核对。 [SPY 来源与授权记录](phase4b2c_real_spy_experiment.md)

## 准入名单与覆盖

| 固定顺序 | 标的 | PERMNO | 风险类别 | 上市或成立证据 | 因果前缀首日 | Training 信号 |
| ---: | --- | ---: | --- | --- | --- | ---: |
| 1 | QQQ | 86755 | Nasdaq-100 ETF | 1999-03-10 成立 | 2011-03-23 | 988 |
| 2 | DIA | 85765 | 蓝筹 ETF | 1998-01-14 成立与交易起始 | 2006-03-08 | 2,258 |
| 3 | JPM | 47896 | 金融股 | 导出确认自 2003-01-02，现证券最早上市日未核 | 2006-03-08 | 2,258 |
| 4 | MSFT | 10107 | 软件股 | 1986-03-13 IPO | 2006-03-08 | 2,258 |
| 5 | INTC | 59328 | 半导体股 | 1971-10-13 IPO | 2006-03-08 | 2,258 |
| 6 | GS | 86868 | 金融股 | 1999-05-04 IPO | 2006-03-08 | 2,258 |

QQQ 的当前 ticker 自 2011-03-23 起替换 QQQQ。导出跳过 QQQQ 期间，并保留 2003–2004 年一段旧 QQQ。按 86755 连续识别同一基金，使用 2011-03-23 起完整的连续后缀。2018-06-04 因更名换 CUSIP。DIA 的旧名 DIAMONDS 和新名 SPDR Dow Jones Industrial Average ETF Trust 在监管备案中同为 DIA，CRSP 日期序列在 2010-03-01 变更 CUSIP。所有前缀都检验逐日的身份标识。 [QQQ 发行方](https://www.invesco.com/us/en/financial-products/etfs/invesco-qqq-trust-series-1.html) · [QQQQ 更名备案](https://www.sec.gov/Archives/edgar/data/1067839/000110465912078569/a12-27371_2497.htm) · [QQQ CUSIP 变更备案](https://www.sec.gov/Archives/edgar/data/1067839/000119312518179684/d593862d497.htm) · [DIA 旧备案](https://www.sec.gov/Archives/edgar/data/1041130/000095012309009547/y01705e497.htm) · [DIA 发行方](https://www.ssga.com/us/en/institutional/etfs/state-street-spdr-dow-jones-industrial-average-etf-trust-dia)

MSFT、INTC 和 GS 的上市信息由发行方支持。其余档案的第一日记录为 **first_observed**，受导出日期与 ticker 筛选限制。IWM 成立于 2000-05-22。导出缺少所有非入选证券的完整上市记录。 [Microsoft 投资者关系](https://www.microsoft.com/en-us/investor/FAQ) · [Intel 投资者关系](https://www.intc.com/stock-info/faq) · [Goldman Sachs IPO 记录](https://www.goldmansachs.com/our-firm/history/ipo-anniversary/) · [iShares IWM](https://www.ishares.com/us/literature/fact-sheet/iwm-ishares-russell-2000-etf-fund-fact-sheet-en-us.pdf)

六个前缀按预验的美国核心交易时段日历对齐，没有缺日、冲突重复、OHLCV 非正值、未解决的极值、非普通分配或非单位价格因子。保留普通现金分配日。OHLCV 使用原生价格和成交量。CRSP 的首笔交易价格作为历史开盘代理，缺少独立成交打印与点时修订证据。账本为 price-only，排除股息及现金利息。 [CRSP CIZ 数据字典](https://www.crsp.org/wp-content/uploads/guides/CRSP_US_Stock_%26_Indexes_Database_Guide_Flat_File_Format_2.0.pdf)

## 逐证券处置

| Ticker | PERMNO | 导出首日 | 审核窗口内行数 | 准入或主要排除原因 |
| --- | ---: | --- | ---: | --- |
| IWM | 88222 | 2003-01-02 | 4,485 | 2008-09-29 孤立低价超阈值，缺独立核验 |
| QQQ | 86755 | 2003-01-02 | 3,215 | 连续后缀合格 |
| DIA | 85765 | 2003-01-02 | 4,485 | 合格 |
| JPM | 47896 | 2003-01-02 | 4,485 | 合格 |
| GS | 86868 | 2003-01-02 | 4,485 | 合格 |
| MSFT | 10107 | 2003-01-02 | 4,485 | 合格 |
| INTC | 59328 | 2003-01-02 | 4,485 | 合格 |
| AMD | 61241 | 2003-01-02 | 4,485 | 2016-04-22 的日变动超阈值，原始开收盘未独立核验 |
| MS | 69032 | 2006-01-17 | 4,485 | 非单位价格因子、非普通分配及极值 |
| MS | 82621 | 2003-01-02 | 0 | 不同证券，未覆盖窗口 |
| VIRT | 15302 | 2015-04-16 | 2,193 | 前段缺失及收益对账失败 |
| ASML | 81472 | 2003-01-02 | 4,485 | 身份变更、非单位价格因子及收益对账失败 |
| TSM | 85442 | 2003-01-02 | 4,485 | 非单位价格因子及收益对账失败 |
| NVDA | 86580 | 2003-01-02 | 4,485 | 拆股及极值 |
| AVGO | 88618 | 2003-01-02 | 0 | 不同证券，未覆盖窗口 |
| AVGO | 93002 | 2009-08-06 | 3,625 | 前段缺日、身份变更及收益对账失败 |
| AAPL | 14593 | 2003-01-02 | 4,485 | 拆股及极值 |
| AMZN | 84788 | 2003-01-02 | 4,485 | 拆股及极值 |
| GOOG | 14542 | 2014-04-03 | 2,453 | 前段缺日、身份变更及拆股 |
| GOOG → GOOGL | 90319 | 2004-08-19 | 4,485 | ticker/CUSIP 变更及拆股 |
| META | 13407 | 2022-06-09 | 392 | 前段缺日 |
| META | 21413 | 2021-06-30 | 148 | 不同证券，历史过短 |
| TSLA | 93436 | 2010-06-29 | 3,400 | 前段缺日、拆股及极值 |
| VOO | 12305 | 2010-09-09 | 3,350 | 与 SPY 同为 S&P 500 暴露，另有反向拆股及覆盖缺口 |
| VOO | 86379 | 2003-01-02 | 0 | ticker 复用，未覆盖窗口 |
| SPY | 84398 | 2003-01-02 | 4,485 | 仅用于独立的扩展搜索实验 |

审核窗口内行数已去掉完全相同的重复，冲突重复会使资产不合格。五个跨 PERMNO 复用 ticker 为 AVGO、GOOG、META、MS、VOO。研究期内缺失的优先标的是 EFA、IEF、TLT 和 GLD。资料以美国股票风险为主，无合格的债券、黄金或独立的国际股票 ETF。JPM 和 GS 属同类，留一金融类别诊断同时去除两者。

## 历史暴露等级

| 等级 | 本次证据 |
| --- | --- |
| 可证明未参与历史开发 | 无可验证记录 |
| 已暴露开发数据 | SPY 2008–2023。旧实验对各角色的先前使用见 2F。 |
| 暴露状态未知 | QQQ、DIA、JPM、MSFT、INTC、GS。项目曾提出这些类型的扩展，部分 ticker 有合成导入测试。现有项目资料未证实任何入选非 SPY 真实行情曾训练或评估 AlphaGPT，也不足以证明无人接触。 |
| 冻结后新产生的前瞻数据 | 无 |

Data Inventory 包含历史 Evaluation 的机械质检、日历核对和分段哈希。实验评分进程从受控角色文件首次读取相应价格。2024 年及之后的 SPY 文件不在输入路径。 [2F 历史边界](../../phase4b2f_reward_alignment_preregistration.md) · [早期资产暴露记录](research_audit_final_report.md)
