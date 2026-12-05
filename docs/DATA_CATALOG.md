# 数据目录

| 数据 | 私有位置 | 格式与权限 |
| --- | --- | --- |
| CRSP CIZ 与 WRDS 原始授权数据 | `~/QuantData/CRSP/raw/` | 原始导出或 ZIP。保留原件及权限，下载完成后登记来源、下载时间、许可和 SHA-256。 |
| 已核验 SPY Development 基准 | `~/QuantData/CRSP/verified/spy_crsp_ciz_20060308_20231229_20261125_v2/` | 日线、交易日历与 `bundle.json`。有效区间 2006-03-08 至 2023-12-29。 |
| 其余 CRSP 派生及质量证据 | `~/QuantData/CRSP/{staged,verified,reports}/` | 保留分片边界、日历、取数清单及审核记录。旧报告路径可打开精简结果，完整实验见研究索引。 |
| Stooq 2026-11-29 批量快照 | `~/QuantData/Stooq/raw/20261129/` | 三个 ZIP 原件只读保留；官方批量页下载，按所有者提供的许可限制仅供个人非商业用途，不上传。 |
| Phase 4C 盘点、资产池、数据集 | `~/QuantData/Stooq/derived/phase4c-20261129/` | 私有 inventory、交叉核验、Parquet 与 manifest；原始和受限派生数据不得提交 Git。 |
| Phase 4B-2G 与 2H | `~/QuantData/Alpha-Research-Lab/{results,archive}/` | 已核验的冻结收据、配置、结果和必要模型产物。受限分片和候选池仅存私有完整归档。 |
| Phase 5A-1 / 5A-5 已完成实验 | `~/QuantData/Alpha-Research-Lab/runs/phase5a{1,5}-*-owner-v1/` | 五个来源、168 单元；冻结候选、checkpoint、独立采样和评价产物只读保留。 |
| Phase 5A-6 独立诊断 | `~/QuantData/Alpha-Research-Lab/runs/phase5a6-*/` | 新目录隔离，不复制原行情。工程只读预检；正式结果由所有者离线执行。[协议和结果清单](phase5a6_factor_anatomy.md) |
| 本地合成测试 | `mktemp -d`、pytest 临时目录 | 独立构造数据和留出集，见 README。 |

已验证的 CRSP 原始历史包 `oibucrx0azqzhjez_csv.zip` 的 SHA-256 为 `2738ccf1c1c684c37af0d245bb26c98b6c56be3599fcef8c973e240a72e37694`。SPY Development `bundle.json` 的 SHA-256 为 `10625cc953616059692a8174957ced87e0daa23f8e09dccf72ba18d51686d641`，清单逐项记录派生文件摘要。

SPY Final Holdout 起始日为 2024-01-01。维护和开发回归使用封存日前的已批准历史数据或合成数据。扩展 WRDS 下载由所有者保存，完成后再核验标的身份、日期有效映射、资产范围、交易日历和公司行动。 [CRSP V2 与下载说明](archive/research/phase4b2h_crsp_v2.md) · [WRDS SQL](../tools/data/phase4b2h_wrds.sql)

## Phase 4C 验收 · 2026-11-29

入口为 `python -m data_pipeline.sources`，冻结配置为 [phase4c_stooq.json](../configs/phase4c_stooq.json)。使用现有 Python 环境，未安装新依赖。数据集 manifest 固定实际 pandas、NumPy、PyArrow 版本、六个新模块的代码摘要、原始 ZIP 摘要、来源成员、参数、成员名单及每个 Parquet 摘要。

三个原件的 SHA-256 已逐一与所有者提供的值核对；`--verify-official` 指核对这组登记摘要，不是供应商数字签名。ZIP 共 16,849 个 TXT，包括 11 个空文件；目录给出的 stocks 为 9,458 个 Symbol，ETFs 为 3,946 个文件、3,944 个 Symbol，World 为 2,618 个文件，Macro 为 827 个。目录分类不等同于法律证券类型或永久证券身份。World 中没有独立商品目录；商品暴露仅在已识别 ETP 中登记。

完整数值结果只保留一份私有清单和报告：

- `inventory-final/inventory.json` 与 `inventory.md`：目录、编码、字段、各时间段记录数、每标的实际有效日数、3/5/10/15/20 年跨度与 252 日门槛、质量标志和重复 Symbol。
- `evidence-final/crosscheck.json`：SPY、QQQ、AAPL、NVDA、MSFT、GOOGL、JPM 的 CRSP 允许区间核验。价格比例、相邻交易日收益、成交量、拆股和股息差异分别记录。
- `universes/`：20、100、申请 500 的 US 池，以及 ETF 和跨资产候选池。
- `datasets/`：三个 manifest 共用 `objects/` 下按资产、年份切分的内容寻址 Parquet。20 和 100 的对象均为最大包的子集。
- `dataset-*.receipt.json`、`dataset-*.validation.json`、`panel-validation.json`：命令输出、实际峰值 RSS、完整文件哈希校验及真实 Panel 验收。

US 池只使用截至 **2006-12-29** 的观测，要求至少 3 年跨度、756 个有效观测日、调整成交量中位数至少 100,000、无效比例不超过 1%、工作日覆盖代理至少 85%、最近观测距筛选日不超过 10 天。按此前成交量中位数排序，seed 42 的摘要打破并列；不使用 Selection/Development 的表现或后续质量筛选。成员资格自 2006-12-30 起生效，早期记录仅提供上下文。当前仅 **291** 个股票目录 Symbol 合格，因此 500 的请求明确记录 shortfall 209，未放宽规则凑数。

已验收的实际包为 **20 / 100 / 291** 个资产，分别 120,716 / 603,413 / 1,753,331 行。共享 Parquet 总计 331,244,635 bytes，最大构建峰值 RSS 368,476,160 bytes。20 资产 Training Panel 为 `20 × 4528 × 5`，包含缺失、成员资格、观测日历、信号和标签成熟 Mask；按需读取峰值 RSS 167,772,160 bytes。统计是构建/读取进程峰值，不是训练显存或全量特征预算。

ETF 和跨资产候选池复用盘点中 **2000–2017** 的统计，筛选日为 2017-12-31，成员从 2018-01-01 生效，分别保留 29 个 ETF 风险组代表和 2,111 个跨资产候选。它们是未来协议的候选名单，本轮未将其倒填到 Training。SPY/VOO/IVV 属于同一风险组；QQQ 另列成长/纳指暴露。有限的人工分类区分已知普通、杠杆、反向和未知产品，未知及杠杆/反向产品默认不进入 ETF 池。风险组不是完整的历史持仓或法律产品分类。

## 数据语义和限制

- Stooq 只开放标准化观测及明确的探索性相对特征。交叉核验显示美国股票/ETF 的历史调整迹象，但没有取得完整的官方调整算法、公司行动、历史身份、退市或点时可用证据。官方页面访问返回浏览器验证。不会反推伪造公司行动，不开放原生成交价、绝对价格因果特征或正式账户核算。
- 成交量中位数是调整后快照代理，不能解释为当时已知的真实股数/美元流动性。下载时点不当作历史发布日期；目录、历史值及股票池仍有幸存者、修订和身份偏差。所有 Stooq 包均标记 `exploratory_only`。
- 不解压 ZIP、不执行包内文件。只扫描允许的时间前缀，遇到首个更晚日期即停止；SPY 在读入价格载荷前检查日期。不验证或统计封存尾部。全部研究输入拒绝 2024-01-01 及以后。
- 无静默填充。默认将坏值及未核验的大幅变动置为缺失，并保留原因；重复日期阻止构建，需先解决。工作日覆盖只是代理，节假日、停牌、退市和交易所日历未被独立认证。
- Stooq `time` 是供应商日期/时钟标签，`known_at` 为空，不是实际开盘或发布时间。面板使用各资产实际观测日；没有共享证券账户。收益率/货币市场利率及未识别债券工具不生成价格收益标签。
- 宏观的原始 PER 虽为 D，实际观测间隔主要为月度/季度。只盘点，不建立训练池或训练数据集；禁止将观测日期当发布日期或无条件前填。其他长历史序列的 D1 也是供应商标签，不保证全历史每天均有观测。
- 沿用 698 个观测的 warmup、20 个观测的 purge、未来两次开盘的标签成熟关系；按日期截取时再次屏蔽尚未成熟标签。Training 截至 2017、Selection 为 2018–2020、Development 为 2021–2023，均不能宣称全新独立 OOS。
- CRSP facade 调用原来的 `crsp_engine_v2.load_bundle`，保留 native、causal feature、actions 分层。只有通过 V2 独立证据校验的 bundle 才具有对应能力。当前已登记 SPY 历史包实际是 `spy_crsp_exploratory_bundle_v3`，不能因目录含 v2 就升格为 native V2。其旧入口和历史结果保持兼容。
- H1/M5 TXT 的解析扩展已用合成数据验证，时区/会话证据未建立前，正式构建只接受 D1。Yahoo 是明确未实现的供应商，不自动回退或下载。

## 已真实验证的 Terminal 命令

以下使用同一私有目录。重复构建复用已有对象；现有 manifest 和 inventory 只允许内容相同的重放。

```sh
cd "$HOME/Quant-Lab/Alpha-Research-Lab"
lab_python="$HOME/Quant-Lab/AlphaMaster/.venv/bin/python"
lab_data="$HOME/QuantData/Stooq/derived/phase4c-20261129"

"$lab_python" -m data_pipeline.sources list-universes
"$lab_python" -m data_pipeline.sources inventory \
  --config configs/phase4c_stooq.json --output "$lab_data/inventory-final"
"$lab_python" -m data_pipeline.sources validate \
  --config configs/phase4c_stooq.json --input "$lab_data/inventory-final/inventory.json"

for n in 20 100 500; do
  "$lab_python" -m data_pipeline.sources build-universe \
    --config configs/phase4c_stooq.json \
    --input "$lab_data/inventory-final/inventory.json" \
    --size "$n" --output "$lab_data/universes" > "$lab_data/universe-$n.receipt.json"
  lab_universe="$("$lab_python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["result"]["universe"])' "$lab_data/universe-$n.receipt.json")"
  "$lab_python" -m data_pipeline.sources build-dataset \
    --config configs/phase4c_stooq.json --universe-file "$lab_universe" \
    --start 2000-01-01 --output "$lab_data/datasets" > "$lab_data/dataset-$n.receipt.json"
  lab_manifest="$("$lab_python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["result"]["manifest"])' "$lab_data/dataset-$n.receipt.json")"
  "$lab_python" -m data_pipeline.sources inspect-dataset --input "$lab_manifest" --verify
done

"$lab_python" -m data_pipeline.sources build-universe \
  --config configs/phase4c_stooq.json --input "$lab_data/inventory-final/inventory.json" \
  --universe etf --size all --as-of 2017-12-31 --output "$lab_data/universes"
"$lab_python" -m data_pipeline.sources build-universe \
  --config configs/phase4c_stooq.json --input "$lab_data/inventory-final/inventory.json" \
  --universe cross-asset --size all --as-of 2017-12-31 --output "$lab_data/universes"
"$lab_python" -m data_pipeline.sources crosscheck \
  --config configs/phase4c_stooq.json \
  --crsp-archive "$HOME/QuantData/CRSP/raw/oibucrx0azqzhjez_csv.zip" \
  --start 2006-03-08 --output "$lab_data/evidence-final"
```

按需读取，不分配全股票池张量：

```python
from pathlib import Path
import json
from data_pipeline.sources.datasets import load_panel, iter_long

root = Path.home() / "QuantData/Stooq/derived/phase4c-20261129"
manifest = json.loads((root / "dataset-20.receipt.json").read_text())["result"]["manifest"]
symbols = list(json.loads(Path(manifest).read_text())["assets"])
panel = load_panel(manifest, symbols=symbols, start="2000-01-01",
                   end="2023-12-31", stage="training")
assert panel["values"].shape == (20, 4528, 5)
for partition in iter_long(manifest, symbols=symbols[:1], stage="training"):
    assert partition.date.max() < "2018-01-01"
```

Stooq 面板默认特征为 OHLC/前收盘比例及成交量比例，不能直接视为旧 Transformer 的完整词表或 native OHLCV。后续训练消费者必须显式处理 Feature/Asset/Time 轴、有效性和成员 Mask、成熟标签、资产分组与能力门禁。超过默认面板预算会失败，按资产/时间切小批读取。

## Phase 5A-1 消费接口

联合训练入口为 `python -m joint_research`；正式 Bridge 只开放 8 项已审查的相对 OHLC 特征，沿每资产实际观测计算并传播 Mask。训练与 Selection 不读资产留出价格，Development 才执行冻结冠军诊断。原 Panel 现保留存储的逐行成员资格，缺失日不再由生效日期合成 membership。固定公式性能和极小 smoke 的产物位于私有 `runs/`；正式 Pilot / Initial Study 由所有者执行。接口、全词表审查、Reward、预算、恢复和完整命令见 [Phase 5A-1](phase5a1_joint_training.md)。

## Publication boundary

This repository distributes no market rows or licensed source files. The restrictions above record the owner's storage policy; code licensing does not grant redistribution rights to third-party data. Phase 5A-7 private Selection artifacts and all Phase 5B diagnostic reports remain under the run directory described in the research index. Synthetic fixtures are generated independently.
