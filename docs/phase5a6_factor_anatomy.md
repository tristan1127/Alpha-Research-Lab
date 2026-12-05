# Phase 5A-6 — Factor Anatomy & Mechanism Diagnosis

2026-12-02。交付独立 `factor_anatomy` 模块、冻结协议、单元和完整合成流程验证、真实历史产物只读预检。**正式诊断由所有者在 Terminal 执行，工程验收没有执行真实候选的 Selection/Development 诊断。** 不训练、不生成新的真实候选、不扩大资产池、不改 Transformer / StackVM / Reward / Replay / Entropy Control，不进入 Phase 5B，不 push。

## 输入、范围和冻结

指定已完成的 Phase 5A-5 U32/U128 两份协议；自动追溯其中冻结的 Pilot、旧 100 资产 U32/U128。共五个研究、168 个 A/C/D/S × seed 单元；所有 seed、负结果、无效资产和候选不足均保留。相同来源的 reference 视图是重复证据，不算独立实验。

预检完整读取每个实验树的报告、JSON、日志、候选缓存、模型/优化器状态及评价 NPZ，校验协议 ID、Selection ID、checkpoint SHA-256、权重摘要、候选首次评分顺序、日志一致性、诊断绑定和序列日期。PyTorch 仅使用 `weights_only=True`，NumPy 使用 `allow_pickle=False`。诊断还绑定当前核心源码、新模块源码、依赖版本和 Git commit；不弱化旧训练入口的来源门禁。

源码、配置和测试进入 Git；真实公式、模型、数值证据和报告只写到 `~/QuantData/Alpha-Research-Lab/runs/` 的**新独立目录**。拒绝在历史实验树、源码或 raw 目录写入。不下载、不上传、不触碰 WRDS / CRSP / SPY 封存尾部或 AlphaMaster checkout/venv。只借用已有 Python，以 `-B` 禁止写 bytecode。

两个范围分开记录，避免二次方计算含义不清：

- **结构盘点**：全部 Training 唯一候选、全部初/末独立探针抽样（保留重复次数）、探针未见公式和冻结 Selection 公式。训练缓存没有完整 fresh/replay 抽样序列，因此不能伪造训练期逐公式出现次数。缓存统计按唯一公式，探针按每次抽样。
- **信号和机制**：每个单元每个已冻结视图的完整 shortlist（原规则最多 32 个），以及其 Top-1/5/20 和两种预设去冗余方法。包括旧实验 original、新实验 full/matched_native/matched_common，以及 reference original/matched。不对数十万 Training cache 做全量两两信号矩阵，不从中重新挑候选，也不把探针加入候选池。

## 事先指定的诊断假设

固定配置为 [`configs/phase5a6_anatomy.json`](../configs/phase5a6_anatomy.json)。两个剂量共同构成 **10 项主要检验的一个家族**，不能看完结果后缩小范围：

| 假设 | 固定端点 | 对比数 |
| --- | --- | ---: |
| H1：表达式多样性可能没有变成持仓多样性 | 新实验 full 视图，Selection Top-20 持仓 Pearson 相关矩阵有效秩；A−C、A−D | 2 剂量 × 2 = 4 |
| H2：按实际信号去冗余是否改变 Top-20 的收益代理 | 新实验 A/full，在旧 80 只共同资产 Development 的等资产组合日均净收益；deduplicated−equal、cluster−equal | 2 × 2 = 4 |
| H3：相对固定做多的差异是否在市场调整后仍存在 | 新实验 A/full Top-1，在旧 80 只共同资产 Development 的 Selection 固定 Beta 调整日均收益，与同样调整的固定做多比较 | 2 |

每项保留完整配对 seeds。缺一个 seed、K 不足、Beta 不可估或组合无完整日期，整项不可用，不删除该 seed 重算。配对 seed 均值、差值、exact sign-flip 双侧 p、seed bootstrap 区间，以及固定家族大小 10 的 Holm p 均报告；不可用检验不缩小多重比较家族。

同步 circular moving block bootstrap：主块长 20 日，60 日敏感性分析；2,000 次，seed 5606。所有资产、方法、seed 使用相同日历块。H1 使用每日期的跨资产一阶/二阶充分统计量重算相关矩阵和有效秩；H2/H3 对固定资产完整日期组合进行相同日期重采样，资产加总和日期重采样线性可交换。另用同一批 paired-seed 索引给出 seed+时间区间。缺失保持缺失；不在块拼接处重算交易成本，不在 bootstrap 中重估 Selection Beta。短于块长、重采样后支持不足均显式不可用。

其余 K、视图、资产组、收益指标、公式结构、收益/风险贡献、市场状态和 Reward 排序关系均为**探索性诊断**，报告全量描述，不事后扩展“主要显著结论”。H1/H2 联合证据可以支持进一步研究冗余，不能单凭相关性证明因果机制。

## 公式、相关性与组合规则

RPN 按真实 arity 解码；例如 DIV 写成 `x / (y + 1e-6)`。函数式 `TS_*` 等名称保留旧算子的精确定义，见 `model_core/ops.py`；特征名称指 Bridge 的 200 观测 z-score（±5），不是原始价格。复杂度包括 Token 数、深度、栈深、有限算子 lookback、子树和重复子树。

三类重复不混用：

1. 语法重复：完整 Token 序列相同。
2. 可证明等价的有限子集：ADD/MUL/MIN/MAX 交换律（不重结合），双 NEG，重复 ABS/SIGN 的幂等律。只在有限有效输入、相同掩码语义下声明；不把 `x/x`、`x-x` 或 rolling 代数化简成常数，也不把相关性当证明。
3. 经验相似：原始 VM 输出、500 观测因果归一化输出（±3）、最终 `tanh` 持仓、各公式扣成本净收益四层的 Pearson/Spearman、绝对相关性均值、聚类和有效秩。

独立 VM 实例包装最后一个算子以观察原始输出，仍调用原 `MaskedStackVM.execute` 完成全部执行和 Mask 传播。四层使用同一固定 score mask；raw 指最终输出归一化**之前**、基础特征归一化**之后**。对无效公式，原评分仍按整个资产 −5 处理；信号诊断显示其有限重叠数，净收益保持整个无效资产 NaN。

相关矩阵以同一资产、同一标签结束日配对，按 asset×date 合并，长历史资产贡献更多相关性观测；它不同于 Reward 的等资产权重。每个元素保存重叠数，默认至少 128；常数序列的相关性为不可定义，不填成 0。Spearman 在实际重叠上重新排名，ties 用平均秩。平均绝对相关性仅统计有限的非对角元素，并同时报告实际/应有 pair 数。

两两缺失矩阵可能非 PSD，**不对它补零或修复后宣称有效秩**。谱只在该因子池共同完整支持上计算；常数因子贡献零特征值。报告全部特征值、`exp(−Σp log p)` 有效秩、participation rank、共同观测数和常数个数。聚类是 `|ρ| ≥ 0.90` 图的连通分量，有 chaining 效应；缺失 pair 不能解释为独立。

只用冻结 shortlist 和 Selection 排序：

| 方法 | 规则 |
| --- | --- |
| equal | 沿旧 Selection 排序取前 K，保持旧 `q = mean(tanh(f))`、净仓位扣成本 |
| deduplicated | 按同一排序贪心保留；与每个已选因子的 Selection 持仓相关性须有限且 `abs(Pearson) < 0.90` |
| cluster | 对 Selection 持仓图聚类；每群取旧排序最高者，按其原排名取前 K；不按 Development 挑代表 |

阈值、K、等权和图规则在读 Development 之前冻结，不调参、不选择有利视图。常数/支持不足候选对去冗余方法不可用；cluster 遇到候选之间未定义相关性时明确不可用。所有方法都要求恰好 K 个候选，不补抽、不缩 K、不回退。

`select` 必须完成全部单元，形成 `selection-freeze.json`，然后 `diagnose`/`evaluate` 才能进入。中断只重做未提交单元；已发布结果有内容 ID 和数组哈希。Development 等权结果逐资产与历史原件校验，容差 `1e-8`；漂移会停止，不悄悄接受新口径。

## 收益、Beta、预测信息与贡献

沿用 `q[t] × expm1(label[t]) − 3bps × turnover[t]`，每个连续有效片段从空仓开始、末端扣退出成本。报告逐资产平均有符号/绝对持仓、多/空/零持仓比例、换手、毛/净收益、成本、Pearson/Spearman 时间序列 IC。IC 使用同一最终持仓与既有未来两次开盘标签。

每日横截面 Rank IC 只作诊断：同一信号日、下一开盘日和标签结束日，至少五个有限资产；不对齐的日期不强行合并，输出全部日期、参与资产数和不可用状态。不引入横截面特征、训练目标或 Phase 5B 交易规则。

**三个量分列**：

- 既有 Reward：逐资产 bounded Sharpe-like 分数的等权均值（含 −5 无效惩罚）；不是平均账户收益。
- 组合收益代理：固定等资产权重、先合成因子持仓后扣净交易成本。只在所有固定资产具有同一持有区间且有限的完整日期计算；不动态再加权、不将缺失当现金零收益。复合收益/回撤是这些观测上的路径摘要，缺日不能解释为连续可执行 NAV。
- 市场调整后的均值：固定 Beta 残差的均值，零无风险收益约定，不能称完整 CAPM/Jensen Alpha 或真实可交易 Alpha。

市场代理不读取 SPY：使用**旧 U32 的 80 只 Training/Selection 股票**的固定等权 adjusted-open 收益代理。要求全部市场成分完整且信号/入场/结束区间一致；不随缺失改变权重。它是内生代理，包含部分被解释资产；不是正式市场指数，也没有行业、风格或无风险收益控制。Pilot 曾留出的 AMZN/KLAC 已进入旧 80 池，Pilot 的市场调整也不能当新独立资产留出检验。

组合及每个 shortlist 因子的 OLS Beta（含截距）只在 **Selection 2018–2020**、至少 128 个共同完整日上估计并冻结。Development 2021–2023 使用该 Beta；能在 Selection 取得的同资产组使用自身拟合，资产留出使用 Selection 共同池的迁移 Beta，明确标记 `beta_transport`。Development 不重新挑 Beta。另报告整个评价窗口的 ex-post Beta/R²；逐资产 Beta 同样标为 ex-post，不冒充事先估计。

市场状态按信号时点已经成熟的最近 20 个市场观测收益和/波动率划分，趋势正负 × 高低波动，共四组。波动阈值为 Selection 的中位数，Development 冻结使用；Selection 无法估计阈值时 Development 仍不可用，不偷用其分位数。Training 的市场状态仅用 Training 自身阈值，作回顾性描述。缺失不前填。

因子贡献按每个成分的 `q_k × label / K` 计毛贡献；总净仓位成本等分给 K 个成分，这是可加总的会计约定，不是边际交易成本估计。报告贡献加总误差、协方差风险贡献（允许负值）、绝对风险份额 HHI；同样报告资产维度的收益和风险贡献。结果不推导最优权重。

## 离线运行、性能与恢复

CLI 在导入数值库前启用已有离线 guard，阻止 Python 网络、DNS 和外部子进程，唯一允许本地 `git rev-parse HEAD`。没有在线补全依赖或数据路径。OS 级断网验收使用 macOS `sandbox-exec`；guard 不是恶意原生库沙箱。

`profile` 仅生成固定 seed 的合成张量：八资产 × 1,200 观测，另用 20/233 资产 × 4,500 观测验证 VM/Reward 的规模成本；都是四个固定测试公式和原始 96 维 Transformer。分别测 eval teacher forcing、training 模式前向/反向、VM、滚动归一化、rolling 算子、Reward/成本，以及 Selection/Diagnose/Evaluate/JSON 序列化微基准。**零候选采样、零 optimizer step，前后模型权重相同**。这不是实际训练吞吐，Adam 状态和真实采样/Reward 反馈开销不包含在该项中。

正式阶段记录每个单元墙钟、CPU 秒、进程累计峰值 RSS，以及面板加载耗时。CPU% 以一个核心 100% 表示，可超过 100%；RSS 不能被解释为单个函数独占内存。完整阶段计时和小规模微基准分列，不能把微基准中的序列化称为正式报告阶段总耗时。并行机会为独立单元或矩阵计算；当前单写进程、CPU 四线程，以控制内存和避免 BLAS/进程叠加。没有 CUDA/MPS 重构。

本机 M4、10 logical CPUs、4 PyTorch threads 的三次稳态中位数如下（每项另有一次 warmup）。规模检查把资产放在单个合成张量中；正式 runner 按原 20 资产执行块运行，不能据此声称正式阶段的精确占比。

| 工作量 | 墙钟中位数 |
| --- | ---: |
| Transformer eval，固定 8 Token × Batch 32 | 0.0270 秒 |
| Transformer training 模式前向/反向，Batch 32，无 optimizer step | 0.0773 秒 |
| VM：4 固定公式 × 20 资产 × 4,500 观测 | 0.0249 秒 |
| VM：4 固定公式 × 233 资产 × 4,500 观测 | 0.2456 秒 |
| Reward/成本：1 持仓 × 233 资产 × 4,500 观测 | 0.0700 秒 |
| 八资产小样本 Selection / Diagnose / Evaluate | 0.0010 / 0.0318 / 0.0010 秒 |

规模测试的进程累计峰值约 **1.05 GiB**。所测 rolling 算子中 WINSORIZE 耗时最高。结果支持优先定位大面板的 VM/rolling 和逐资产 Reward 循环；小样本诊断还包含逐日 Rank IC。这里未测正式全部 shortlist 的排序、I/O 和报告规模成本，最终瓶颈应结合正式阶段日志，不能据微基准直接决定 GPU 重构。

预计正式工作是五个来源的 168 单元，5A-5 每单元五个视图，其余一个视图，共 488 个视图/阶段；全量结构记录约 29 万个 Training 唯一候选，另有探针和重复视图。CPU 四线程，建议预留 **6–8 GiB 内存和 20 GiB 私有磁盘空间**；运行时间保守预留 **数小时到一天**。相关性排名、复杂 rolling 算子及 JSON/CSV 输出会明显影响耗时，不能用合成数据线性保证真实时长。每个完成单元会打印耗时，可据实际速度更新预期，但不能因此删 seed/视图。

下面命令全程离线，首轮逐阶段执行。若目录已存在，不修改协议；换新名字或使用其现有协议重入。`profile` 先单独运行，避免其他 CPU 重负载影响测量。

```sh
cd "$HOME/Quant-Lab/Alpha-Research-Lab"
set -euo pipefail
lab_python="$HOME/Quant-Lab/AlphaMaster/.venv/bin/python"
lab_runs="$HOME/QuantData/Alpha-Research-Lab/runs"
lab_anatomy="$lab_runs/phase5a6-anatomy-owner-v1"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/alpha-research-matplotlib"

"$lab_python" -B -m factor_anatomy freeze \
  --sources "$lab_runs/phase5a5-291-u32-owner-v1/protocol.json" \
            "$lab_runs/phase5a5-291-u128-owner-v1/protocol.json" \
  --config configs/phase5a6_anatomy.json --output "$lab_anatomy"

"$lab_python" -B -m factor_anatomy profile \
  --output "$lab_anatomy/micro-profile.json" --threads 4 --repeats 3

for lab_stage in select diagnose evaluate report inspect; do
  "$lab_python" -B -m factor_anatomy "$lab_stage" \
    --protocol "$lab_anatomy/protocol.json" \
    2>&1 | tee -a "$lab_anatomy/owner-${lab_stage}.log"
done
```

断点恢复：保留同一代码、依赖、协议、原件与输出目录，直接重跑下面的阶段循环。Ctrl-C/断电后，已提交单元核对哈希后跳过，未提交单元重算；不会训练或从中间 Token 状态续算。单元内临时数组可被内容相同地重放。单写锁会拒绝活跃写进程，死掉的同机 PID 锁自动回收；不要手工删除结果、改协议或并发跑同一目录。

```sh
cd "$HOME/Quant-Lab/Alpha-Research-Lab"
set -euo pipefail
lab_python="$HOME/Quant-Lab/AlphaMaster/.venv/bin/python"
lab_anatomy="$HOME/QuantData/Alpha-Research-Lab/runs/phase5a6-anatomy-owner-v1"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/alpha-research-matplotlib"
for lab_stage in select diagnose evaluate report inspect; do
  "$lab_python" -B -m factor_anatomy "$lab_stage" \
    --protocol "$lab_anatomy/protocol.json" \
    2>&1 | tee -a "$lab_anatomy/owner-${lab_stage}.log"
done
```

可选只读预检（输出另用新目录；不运行任何真实公式）：

```sh
"$lab_python" -B -m factor_anatomy preflight \
  --sources "$lab_runs/phase5a5-291-u32-owner-v1/protocol.json" \
            "$lab_runs/phase5a5-291-u128-owner-v1/protocol.json" \
  --load-training --output "$lab_runs/phase5a6-preflight-owner-v1"
```

## 最终交付与审阅

| 文件 | 内容 |
| --- | --- |
| `factor-anatomy-report.md` | 六个研究问题、主要假设、所有预设方法和限制 |
| `factor-anatomy-report.json` | 来源绑定、主要检验、全部逐 seed/汇总结果、结构统计、目标错配诊断、交付文件摘要 |
| `factor-formulas.csv` | 全部候选/探针/冻结选择的可读表达式、有限等价类、结构复杂度和频率依据 |
| `factor-diversity.csv` | 所有阶段/视图/资产组/方法的四层相关性、重叠范围、谱和聚类摘要 |
| `exposure-attribution.csv` | 逐公式/组合/资产持仓、毛净收益、成本、换手、IC、ex-post Beta |
| `ensemble-comparison.csv` | 全部 seed/视图/资产组的方法结果，包含负面和不可用组合 |
| `performance-profile.json` | 合成微基准与正式各阶段/单元耗时、CPU、内存和来源 |

还必须在本地保留 `protocol.json`、`source-audit.json`、阶段完成清单、`select/diagnose/evaluate/` 内逐单元 JSON 和 NPZ，以及 owner 日志。完整两两矩阵、重叠数量、市场状态和风险贡献位于 JSON；逐日截面 IC/参与资产数与组合收益位于压缩 NPZ。主报告不复制日序列。

后续审阅首先提供上述七个最终文件及冻结协议/完成清单；**只有符合本地数据许可的汇总部分才能上传**。不上传行情 Parquet、逐日信号/收益 NPZ、模型权重、完整 checkpoint、原始 ZIP 或其他受限数据。仅需本地审阅时给出私有目录即可。

## 工程验证

`tests/unit/test_factor_anatomy.py` 覆盖解码/epsilon/等价边界、四层观察、Top-1/5/20 原评分与逐日成本复现、无效资产惩罚、不填缺失、PSD/常数、去重短缺、Beta 区间对齐、状态因果性、同步 seed/time bootstrap、固定 Holm 家族、全部旧/新四臂的合成冻结→选择→诊断→评价→报告、强制中断恢复及旧文件不变。

真实只读预检核对 **168 单元、292,727 个唯一缓存候选、5,880 个模型张量**。前后 **1,210 份证据文件摘要相同**。仅加载 233 只已授权 Training 资产，最少共同观测 1,854，最终载入约 15.01 秒，整个预检约 54.50 秒，峰值约 619 MiB；零真实候选评分、零 optimizer step、零真实 Selection/Development 数据面板。

完整回归 **715 passed、1 个既有 xfailed、6 warnings**（212.88 秒）；新增专项 **7 passed**，完整合成 CLI 在 macOS 禁网沙箱最终复核 **1 passed**（81.18 秒）。收据登记在 `HANDOFF.md` 及私有 `phase5a6-engineering-20261202-v1/`。回归入口为 `python -B -m pytest tests -q`；仓库根目录裸 `pytest` 会额外收集既有 `scripts/test_import_during_training.py`，该 Windows 手工脚本在 macOS 因缺少 `D:` 目录而于联网/启动训练之前退出，本阶段不修改它。工程用合成数据产物不代表正式研究结论；正式运行后才可依据输出回答机制问题。
