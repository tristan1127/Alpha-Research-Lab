# 数据目录

| 数据 | 私有位置 | 格式与权限 |
| --- | --- | --- |
| CRSP CIZ 与 WRDS 原始授权数据 | `~/QuantData/CRSP/raw/` | 原始导出或 ZIP。保留原件及权限，下载完成后登记来源、下载时间、许可和 SHA-256。 |
| 已核验 SPY Development 基准 | `~/QuantData/CRSP/verified/spy_crsp_ciz_20060308_20231229_20261125_v2/` | 日线、交易日历与 `bundle.json`。有效区间 2006-03-08 至 2023-12-29。 |
| 其余 CRSP 派生及质量证据 | `~/QuantData/CRSP/{staged,verified,reports}/` | 保留分片边界、日历、取数清单及审核记录。旧报告路径可打开精简结果，完整实验见研究索引。 |
| Phase 4B-2G 与 2H | `~/QuantData/Alpha-Research-Lab/{results,archive}/` | 已核验的冻结收据、配置、结果和必要模型产物。受限分片和候选池仅存私有完整归档。 |
| 本地合成测试 | `mktemp -d`、pytest 临时目录 | 独立构造数据和留出集，见 README。 |

已验证的 CRSP 原始历史包 `oibucrx0azqzhjez_csv.zip` 的 SHA-256 为 `2738ccf1c1c684c37af0d245bb26c98b6c56be3599fcef8c973e240a72e37694`。SPY Development `bundle.json` 的 SHA-256 为 `10625cc953616059692a8174957ced87e0daa23f8e09dccf72ba18d51686d641`，清单逐项记录派生文件摘要。

SPY Final Holdout 起始日为 2024-01-01。维护和开发回归使用封存日前的已批准历史数据或合成数据。扩展 WRDS 下载由所有者保存，完成后再核验标的身份、日期有效映射、资产范围、交易日历和公司行动。 [CRSP V2 与下载说明](archive/research/phase4b2h_crsp_v2.md) · [WRDS SQL](../tools/data/phase4b2h_wrds.sql)
