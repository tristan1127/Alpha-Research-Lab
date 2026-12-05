# Phase 5A-5 — Asset Scaling & Robustness

2026-11-30。本轮只完成工程、旧结果汇总、协议冻结与轻量验收。291 资产的正式 U32/U128 由所有者在 Terminal 执行。所有数值仍是 Stooq adjusted-open 的探索性 Reward 代理，不是实际账户收益或独立 OOS；SPY 2024-01-01 起继续封存。

## 旧实验统一研究总结与生成诊断

全部 88 个已完成单元（Pilot 8，U32/U128 各 40）的定量结果、逐种子/逐资产明细、全部基准、配对分析、熵与重复诊断保存在私有目录，不进入源码 Git 历史：

`~/QuantData/Alpha-Research-Lab/runs/phase5a5-engineering-20261130-v1/`

- `research-summary.md`：统一中文研究总结，保留改善、退化、基准落后与统计限制。
- `legacy-summary.json`：全部原始诊断、预算、来源哈希及配对统计。
- `legacy-per-seed.csv`、`legacy-summary.md`：全部逐种子标量与四臂汇总。

旧日志的 `mean_entropy` 对 A/S 是 fresh 与 Replay 的混合量，不能当作独立采样熵。fresh 重复率用 `1 − unique_formulas / fresh_generated`，另列包含 Replay 的 slots 重复率。精确 Token 序列重复不等于所有语义等价公式；本轮没有引入重写器或行为去重，也不修改 REINFORCE、奖励 EMA、Replay、熵系数/下限、优化器、学习率、dropout 或重启机制。

新日志单列 fresh token entropy、批内重复、与此前缓存重复、累计 fresh 重复；仍保留旧混合熵。`diagnose` 在 Selection 冻结后，对初始/最终权重各抽 256 个 8 Token 公式，batch=32，eval 模式关闭 dropout，无 Replay、不为凑唯一数重采样。probe seed 为训练 seed+50000，初末使用相同独立随机流。报告 token 熵、合法支持归一化熵、样本内重复、最大单式频数、经验公式熵、相对 Training 缓存的未见数量，以及全部样本/未见样本的 Training 平均 Reward。探针单独计费，不更新权重、不进入候选池、不读取留出资产。eval 熵与旧训练态混合熵不直接视为同一量。

## 两套冻结协议与资产划分

- U32：`~/QuantData/Alpha-Research-Lab/runs/phase5a5-291-u32-owner-v1/protocol.json`
- U128：`~/QuantData/Alpha-Research-Lab/runs/phase5a5-291-u128-owner-v1/protocol.json`

唯一数据包为本地 Phase 4C 291 资产 manifest `dataset-5272ddf13843ff712d10ef6adf32c1aeaad227d1b46965ecff4608580e3c0838.json`。共同证券的每份 partition SHA-256 必须与旧包一致，不能在扩大股票池时换成刷新后的价格。全部具体资产名单写入协议；冻结不是仅保存 universe_size。

保留旧 100 资产的 80 Training/Selection、20 Holdout 身份。对新增 191 只证券按 `SHA256([501,symbol])` 排序取 38 只留出，其余 153 只用于训练，合计 **233 Training/Selection + 58 Holdout**。两剂量使用同一划分。S 仍只在 AAPL.US 训练；A/C/D 的 Training 池为 233；四臂的 Selection 规则一致。

评价同时报告完整共同池 233、完整留出 58、旧共同池 80、旧留出 20、Pilot 共同池 16、Pilot 留出 4。Pilot 的 AMZN.US、KLAC.US 已属于旧 100 资产 Training，故这两只在新实验中也是训练资产；`pilot_holdout` 只是旧同集合对照，不宣称为新留出。原先 T.US、XOM.US 仍留出。不能为了匹配 Pilot 而悄悄改变旧 100 资产的角色。

Transformer 保持 d_model=96、heads=4、layers=3、loops=3、FF=192、dropout=0.1；8 Token、Batch Size 32、24 fresh+8 Replay、Seeds 42–51、AdamW lr=0.001、Reward cost=3bps/stability=0/min_observations=128 不变。A 为联合 REINFORCE，C 为同初始化冻结模型，D 为合法空间均匀随机，S 为单资产 REINFORCE。U32/U128 的每臂每 seed slots 上限分别 1024/4096，fresh 提案数分别 768/3072；继续使用原 batch 边界预算与恢复协议。S 的资产计算量较小，不能称四臂等计算。

Training 截止 2017-12-31，Selection 为 2018–2020，Development 为 2021–2023；698 warmup、20 purge、两次开盘成熟以及共同评分 Mask 不变。完整旧协议、原实验与历史数据不修改；旧 runner 仍须使用原 commit `d9a9806`，新代码不弱化其 source/environment 门禁来续跑旧实验。

## 实际评分预算匹配、Selection 与组合

每个 seed 在新实验及相同剂量旧实验的 A/C/D/S 共八条已完成轨迹上取实际 committed scorer calls 的最小值 B。保留每条轨迹最初 B 次实际评分的候选，然后依照原 Training Reward 排序取最多 32 个；不能先选最好 B 个，也不延长训练或重采样来补足预算。新候选带递增 `scorer_call_index`；旧 checkpoint 使用原缓存的首次插入顺序，并验证 cache 长度等于 scorer calls。所有输入 checkpoint 哈希随 Selection 冻结。

| 视图 | 候选预算 | Selection 资产 | 用途 |
| --- | --- | --- | --- |
| full | 各自全部已评分候选 | 新 233 | 保留原规则完整结果 |
| matched_native | 相同 B 的首次评分前缀 | 新 233 | 控制有效候选评分次数 |
| matched_common | 相同 B 的首次评分前缀 | 旧 80 | 主对照，进一步控制 Selection 资产变化 |
| legacy original | 旧冻结 shortlist/ranking | 旧 80 | 原结果与组合的回顾性诊断 |
| legacy matched | 旧轨迹同一 B 前缀 | 旧 80 | 与 matched_common 比较 |

所有视图在 Development 前冻结，按 Selection 分数及 Token 序列确定排序；不在 Development 上挑视图、K、剂量或冠军。旧 original Top-1 在新评价代码中必须逐资产复现原分数及状态，容差 1e-8，否则停止比较。旧式组合和 matched 重选结果写入新实验目录，绝不覆盖旧结果。

主比较在旧 80/20 评价集上执行，使用 matched_common 对新各臂及 legacy matched。固定的是评价集合与 Selection 集合，扩大训练池仍是研究变量。其余四个评价集合与 full/matched_native 同时报告，避免只展示有利视图。

Top-1/5/20 都来自冻结的 Selection 排序。`q[t] = mean_k(tanh(factor_k[t]))`，再按合成净仓位计算入场、换手和退出成本；不是平均各公式 Sharpe，也不是平均各公式扣费收益。缺少 K 个候选时明确 unavailable，不自动缩 K。任一成分在共同 Mask 上失效，该资产维持 −5 惩罚，不删除资产、不补零、不动态换权重。

B 匹配的是已提交唯一公式的实际评分次数，不等于 Formula×Asset×Time、Token×Asset×Time、优化器计算或总时间。原训练、Selection、探针和组合 VM 开销分开计数。hard-kill 的未提交重做只有保守上界：报告 `includes_lost_work` 和各输入上界，存在该情况时不能宣称物理执行过的总 scorer 调用精确相等；不抹掉这些成本。

## 配对种子与同步时间块统计

每个剂量预注册 42 个对比：Top-1/5/20 × 旧共同池/旧留出 ×（新 A−C/D/S 三组 + 新旧同臂 A/C/D/S 四组）。每个对比使用完整 Seeds 42–51，任何种子组合不足则整项标为 unavailable，不能删种子后重新计算。

统计量仍是先逐资产计算 bounded Sharpe-like score，再资产等权聚合。报告各 seed 差值、均值、中位数、标准差、极值、正差个数；2^10 个 exact sign-flip 的双侧 p 和配对 seed bootstrap 95% 区间。对单个剂量的 42 个 seed p 做 Holm 校正。两个剂量是两个报告家族，跨剂量检索有利结果需要另外考虑多重比较；本轮不据此改变研究选择。

保存每种合成信号的逐资产净收益序列，以标签实际结束日 `open[t+2]` 对齐。缺失日期保持 NaN，无效资产保持固定 −5。使用长度 20 的 circular moving blocks，长度 60 作预注册敏感性分析；每种 2,000 次，seed=5505。同一次重采样中，所有资产、种子和两个被比较方法使用同一组日历块，不把股票当作独立样本。重算均值/方差/资产 score 后给出固定 seeds 的时间区间，以及同时重采 paired seeds 的联合区间。成本已在原时间顺序上扣除，不在 bootstrap 拼接处制造交易。短于块长时明确 unavailable。

区间只反映这份固定历史面板下的 seed/时间不确定性；供应商调整、历史修订、幸存者选择、相关证券及已暴露的研究历史仍在。完整池的留出/训练 adjusted-return 相关性也保留，不声称 58 个独立观测。

## 离线运行检查

正式入口 `python -B -m joint_research` 在加载数值和模型模块前安装离线 guard：阻止 Python 网络连接、DNS、bind/sendto 及外部子进程，唯一允许的子命令为本地 `git rev-parse HEAD`。本地随机初始化 Transformer、已有 checkpoint、manifest/Parquet、PyTorch/NumPy/pandas/pyarrow 和 Matplotlib 即可完成全流程；不使用外部 API、行情接口、预训练模型下载、W&B/Hugging Face 遥测。缺少文件或依赖会报错，没有联网补齐逻辑。

共享模块的导入图仍包含旧数据适配器定义，但新 runner 不实例化在线 fetcher。Python guard 是运行时防误连措施，不声称抵抗恶意原生库；另用 macOS `sandbox-exec` 的 `(deny network*)` 对完整合成流程做操作系统级断网验证。所有者的依赖已安装，本轮没有安装或更新依赖。调用 AlphaMaster 的现有 Python 只执行解释器，使用 `-B` 禁止写 bytecode，checkout/venv 内容保持不动。

## 完整 Terminal 命令

以下协议已由工程阶段冻结，不需再次 freeze。分别在每个阶段完成并审阅后运行下一段；任一阶段出错即停止。`diagnose` 必须在 `select` 后。日志为增量追加，产物绑定协议和 checkpoint。

```sh
cd "$HOME/Quant-Lab/Alpha-Research-Lab"
set -euo pipefail
lab_python="$HOME/Quant-Lab/AlphaMaster/.venv/bin/python"
lab_runs="$HOME/QuantData/Alpha-Research-Lab/runs"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/alpha-research-matplotlib"

# 只读预检；不采样、不更新权重。
for lab_dose in 32 128; do
  lab_run="$lab_runs/phase5a5-291-u${lab_dose}-owner-v1"
  "$lab_python" -B -m joint_research train --protocol "$lab_run/protocol.json" --dry-run \
    2>&1 | tee -a "$lab_run/owner-preflight.log"
done

# 正式训练：由所有者执行。两个剂量是独立运行，不从中选一个当独立检验。
for lab_dose in 32 128; do
  lab_run="$lab_runs/phase5a5-291-u${lab_dose}-owner-v1"
  "$lab_python" -B -m joint_research train --protocol "$lab_run/protocol.json" \
    2>&1 | tee -a "$lab_run/owner-training.log"
done
```

训练中断后，用下面的恢复段替代训练段。它跳过已完成单元，恢复已开始单元，并执行尚未开始的预注册单元；不要再次使用 `train` 覆盖已存在的 checkpoint。Ctrl-C/SIGTERM 在完整 batch 提交后退出。

```sh
for lab_dose in 32 128; do
  lab_run="$lab_runs/phase5a5-291-u${lab_dose}-owner-v1"
  "$lab_python" -B -m joint_research resume --protocol "$lab_run/protocol.json" \
    2>&1 | tee -a "$lab_run/owner-resume.log"
done

# 可选：只恢复一个确定单元；Selection 前仍须完成相同 seed 的全部四臂。
lab_run="$lab_runs/phase5a5-291-u128-owner-v1"
"$lab_python" -B -m joint_research resume --protocol "$lab_run/protocol.json" \
  --checkpoint "$lab_run/A-seed42/checkpoint.pt" \
  2>&1 | tee -a "$lab_run/owner-resume-A-seed42.log"
```

全部训练完成后执行独立阶段与汇总。新协议的 select/diagnose/evaluate 支持核对绑定后跳过已完成单元，便于中断后重入。

```sh
for lab_dose in 32 128; do
  lab_run="$lab_runs/phase5a5-291-u${lab_dose}-owner-v1"
  for lab_stage in select diagnose evaluate report inspect; do
    "$lab_python" -B -m joint_research "$lab_stage" --protocol "$lab_run/protocol.json" \
      2>&1 | tee -a "$lab_run/owner-${lab_stage}.log"
  done
done
```

每个目录产出 `robustness-report.json` 和 `robustness-report.md`；前者保留所有 seed、视图、K、评价集、探针、原始/校正 p、同步时间块区间及来源证据。`summary.json` 是原兼容精简摘要，不能代替 robustness report。每个单元另有 `sampling-diagnostic.json` 和 `development-series.npz`。

重建旧三实验统一总结时使用一个**新的**私有目录：

```sh
"$lab_python" -B -m joint_research summarize-legacy \
  --protocols "$lab_runs/phase5a1-pilot-owner-v1/protocol.json" \
              "$lab_runs/phase5a1-initial-u32-owner-v1/protocol.json" \
              "$lab_runs/phase5a1-initial-u128-owner-v1/protocol.json" \
  --output "$lab_runs/phase5a5-legacy-summary-owner-v1"
```

复现冻结用下面的命令；当前两个指定目录已有协议，不要就地变更。若将来修改代码、参数、依赖或数据，应使用新的 run 名称并保留旧 checkout。冻结参数源为 `configs/phase5a5_291.json`，诊断默认值写入每份协议。

```sh
lab_manifest="$HOME/QuantData/Stooq/derived/phase4c-20261129/datasets/dataset-5272ddf13843ff712d10ef6adf32c1aeaad227d1b46965ecff4608580e3c0838.json"
for lab_dose in 32 128; do
  "$lab_python" -B -m joint_research freeze --config configs/phase5a5_291.json \
    --manifest "$lab_manifest" --updates "$lab_dose" \
    --reference-protocols "$lab_runs/phase5a1-pilot-owner-v1/protocol.json" \
                          "$lab_runs/phase5a1-initial-u32-owner-v1/protocol.json" \
                          "$lab_runs/phase5a1-initial-u128-owner-v1/protocol.json" \
    --output "$lab_runs/phase5a5-291-u${lab_dose}-owner-v2"
done
```

## 工程验收

验收记录保存在上述 `phase5a5-engineering-20261130-v1/validation.json`。完整回归 **708 passed、1 个既有 xfailed、6 warnings**，耗时 133.06 秒；操作系统级断网专项 **5 passed**。合成流程验证冻结、dry-run、A/C/D/S、batch 边界恢复、精确 checkpoint、全部 Selection 视图、独立初末采样、Top-1/5/20、同步统计、原件哈希与阶段重入；固定 S 在扩池前后模型/优化器/RNG 完全一致。额外核对合成净信号的成本、无效成分惩罚、chronological scorer prefix、配对 seed 和同步块符号对称性。

真实数据只做共用训练输入的断网只读预检：233 资产加载/Bridge 约 13.92 秒，最少共同 Training 观测 1,854；AAPL 2,749；进程峰值约 493 MiB。没有采样、optimizer step、Selection 或 Development 评分。两个正式协议的同源名单/模型/输入边界与预检配置逐项核对，不重复读取相同面板；正式目录没有训练 checkpoint。完整日志与协议摘要一同保留在私有验收目录。
