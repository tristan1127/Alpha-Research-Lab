> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Alpha Research Lab Phase 4B-1

审查基准为 `124d7e02c1cf05ebe627d2efd594b23b1f7eacc0`。开始时本地工作区干净，`main`、`origin/main` 与 GitHub `main` 均匹配此 SHA。以下发现引用该提交中的行号，修复清单使用 `codex/phase-4b-1` 的行号。数据、Quant/ML、回测审查使用独立的只读基准，Independent Reviewer 复核数据边界、兼容性和分支 diff。[Phase 4A 基准提交](https://github.com/tristan1127/Alpha-Research-Lab/commit/124d7e02c1cf05ebe627d2efd594b23b1f7eacc0)

默认单折在固定样本上通过了 Validation 标签反事实检查，现金账本也通过了独立手算。完整研究结果仍受评分反向、部分前缀漂移及代理目标与账户指标定义差异影响。此次分支提供输入校验、剪枝边界和回归证据。实际市场训练、模型搜索、超参数优化、Final Holdout 评估和实盘接口均未执行，封存数据内容未读取。

## 1. Independent Audit Report

### 当前调用链

| 环节 | Phase 4A 源码与数据契约 |
|---|---|
| Data → Features | `data_pipeline/parquet_manager.py:177–217` 校验单品种 OHLCV，生成 `[N,T]` 原始张量和前瞻标签。组数据经 `data_pipeline/data_manager.py:46–95,201–263` 对齐。特征入口 `model_core/features.py:1366–1373` 按注册顺序堆叠 `[N,F,T]`。 |
| Vocabulary → AlphaGPT | `model_core/vocab.py:48–58,114–156` 从有序 Feature/Operator 名称派生 ID 与摘要。 `model_core/alphagpt.py:215–287` 将 Token 序列经 96 维嵌入、3 层 4 头注意力与 3 次循环映射为下一 Token logits。引擎在 `model_core/engine.py:720–792` 应用语法约束并维护采样 log-prob 与熵。OHLCV 特征通过 VM 和 Reward 反馈给生成器。 |
| StackVM → Reward | `model_core/vm.py:141–152,208–238` 运行后缀公式及最终标准化。 `model_core/engine.py:358–445` 分别打 Train 和 Validation 分，内部使用 `model_core/backtest.py:421–476` 的连续仓位代理收益。 |
| REINFORCE → Formula Selection | `model_core/engine.py:883–982` 用 Train 分更新策略、回放、因子池和重启快照。Validation 分经暴露与过拟合筛选后选冠军并写策略。 `research.py:175–185,191–220` 冻结候选与收据，再按固定区间报告。 |
| Backtest → Report | `run_backtest.py:429–491,518–611` 与 `research.py:243–267` 调用 `backtest_viz/engine.py:131–232` 的开盘账本，结果配合 `backtest_viz/metrics.py:19–65` 输出权益、交易与绩效指标。通用 JSON 报告也直接使用这些账户结果，见 `backtest_viz/report.py:78–123`。 |

### A. Feature Dimension 与 Vocabulary

#### A1 · P1 · 导入回退与特征契约

- **位置** `config.py:124–126`，`model_core/config.py:43–44`，`data_pipeline/data_manager.py:126–153`，`data_pipeline/parquet_manager.py:215–217`，`model_core/features.py:1366–1373,1497–1500`，`model_core/vm.py:208–238`。
- **实际行为** 默认 65 个特征、62 个 Operator、127 个 Token，版本为 `v9217a2c0d91a`。特征 ID 为 0–64，算子为 65–126，ID 65 对应 ADD。根配置的 20 维仅被 MT5 回退使用。MT5 管理器捕获导入或特征计算阶段的 `ImportError`，返回 20 维零张量。Parquet、SingleSymbol 及主程序的直接特征路径使用注册表，直接传播导入异常。VM 按所访问的列检查边界，负索引可读取末列，`int(token)` 会转换布尔和小数。
- **预期与影响** 计算入口应使用当前词表的有序特征和准确形状。静默回退可把依赖导入失败变成合法维度错误和伪造的中性因子。负索引或类型转换可执行与产物声明不同的特征。
- **复现** 模拟特征计算抛出 `ImportError`，基准管理器返回 `[1,20,600]` 全零。20 维输入执行 `[0]` 成功，执行 `[20]` 返回 `None`。完整维度时 `[-1]` 访问 ID 64，`[True]` 和 `[1.9]` 访问 ID 1。
- **建议与状态** **FIXED**。移除占位，校验注册顺序、VM 输入宽度、目标轴及 ID。根字段保留作外部兼容，旧 smoke 中的 20=65 断言仍可独立复现。同宽度的任意外部裸张量缺少列元数据，生产者以外的列身份为 **NOT VERIFIED**。

#### A2 · P1 · 白名单重排 ID 与历史文件绕过

- **位置** `model_core/features.py:1469–1500`，`model_core/vocab.py:48–58,88–100`，`run_backtest.py:44–51,362–403`，`web/realtime_manager.py:113–123,255–276`，`web/strategy_file.py:201–240`，`train_file.py:120–139`。其余入口见修复表。
- **实际行为** 白名单按原注册顺序保留特征，文件行序对排序无效。删掉前列会改变后列 ID，删掉任意特征都会降低算子偏移并改变摘要。旧解析吞掉错误或空列表，混入未知名时默默遗漏。CLI 显式和 `--single` 接受旧列表，默认批量才比较版本。Web 实时路径警告后仍采用旧 Token。同步和若干 checkpoint 导出脚本可给未经校验的 ID 写入当前版本。Runner 两种回退检查版本，但将 Token 强制转为整数。
- **预期与影响** 所有解释或再导出文件 Token 的入口应先验证原始版本及整数 ID。否则历史数字可能变成另一特征或算子，且重新贴版本后无法从产物察觉。
- **复现** 默认 ADD 为 65，保留 RET5 和 RSI14 后为 2。基准 CLI 的 `load_strategy` 接受 `[0]` 并标为 `legacy`，显式路径继续到数据加载。基准 Web 的候选比较及写入源码可将高分旧候选标为当前版本。分支用临时策略、导出和 checkpoint 验证拒绝顺序。
- **建议与状态** **FIXED**，文件入口使用共享版本和 ID 校验，合法旧拼写 `formula_tokens` 在版本相容时仍受支持。带内嵌旧 ID 的脚本 `run_v1_backtest.py:16–19,62`、`backtest_elite.py:142–155,183–184`、`legacy/backtesting/run_backtest_new_account.py:39–49` 缺少原词表证明，历史内嵌公式的原始含义为 **NOT VERIFIED**。

#### A3 · P1 · Checkpoint 校验与导入顺序

- **位置** `model_core/engine.py:1332–1369`，`web/progress.py:98–111`，`web/training_package.py:37–48,138–179,187–216`，`save_metals_best.py:14–25`。
- **实际行为** 引擎恢复已有协议、目标、截止日及版本门槛。进度读取丢弃版本并暴露公式。Web 导入先删除旧 checkpoint 或历史、写文件，再检查 checkpoint，ZIP 中的策略 JSON 也跳过声明验证。
- **预期与影响** 在替换或解码前检查所有待安装产物。失败的兼容性检查应保留现有数据。错误恢复还可能给同一哈希但不同实现的 Token 或模型状态分配有效身份。
- **复现** 基准删除与写入顺序通过源码验证。分支用内存 `.pt` 与 ZIP、替换哨兵及空临时目录验证旧版本拒绝。合法带点号品种和下划线 checkpoint 名完成临时往返。
- **建议与状态** **FIXED** 版本、冠军 Token、Replay Token 和导入预检。现代工具使用张量与基本类型的 checkpoint 读取模式，带自定义 pickle 对象的包会报错。摘要仅包含有序名称，权重加载仍有 `strict=False` 等精确恢复限制。真实历史 checkpoint、语义一致性和安装期间的磁盘故障恢复为 **NOT VERIFIED**。

### B. Research Data Leakage

#### B1 · P1 · 全缓存监督筛选

- **位置** `prune_features.py:52–78,91–111,119–133`，`model_core/evaluator.py:91–118,121–169,173–233,357–399,447–470`。
- **实际行为** 脚本在全量离线缓存上评 IC、RankIC、MI 和相关性，然后写影响搜索空间的全局白名单。统计器将因子 `x[t]` 与已经前移的 `y[t]` 配对，模块级默认只裁最后 1 条，open-to-open 标签有 2 个不可用尾项。相关性用传入的整段特征。
- **预期与影响** 在 Train 内拟合和比较特征，且每个标签的最后一个成交价也落在该区间内。使用 Validation 或可能晚于研究截止日的数据可改变入选特征、Token ID 和后续搜索。
- **复现** 固定两组候选及训练标签，只变 Validation 标签，全量评分排序由 `(1,0)` 变为 `(0,1)`。分支对两套 T=400 合成开发文件将隔离段及 Validation 价格整体乘三，Train 标签、评分和剪枝结果完全相同。测试对 `t=train_end-3` 的标签独立校验。
- **建议与状态** **FIXED**。剪枝要求冻结的开发 manifest，先检查路径和角色，再检查哈希与时间，物理裁切 Train OHLCV 后重算标签。评分明确裁掉两条尾项，相关性用同一批有标签的训练行。历史白名单使用的数据为 **NOT VERIFIED**。

#### B2 · P1 · 固定单折、遗留门控与 Validation 异常耦合

- **位置** `data_pipeline/validation.py:42–52,55–68`，`model_core/engine.py:96–125,358–445,662–690,883–982`，`model_core/backtest.py:660–679`。
- **实际行为** 默认用一个固定 80% 分割点，Train 为 `[0, split-gap)`，Validation 是 `[split, T-2)`，`gap=20`。默认 `n_folds=5` 和多折构造器未进入训练循环。Train 的最后一个标签可用 purge 内的 open，最小 gap=2 保证其到期早于 Validation。两段评分共用异常边界，Validation 出错可把 Train Reward 改成 −5。私有 `use_wf=False` 路径取全段 IC，且把 `evaluate_fold` 第一个返回值赋给 `vl_sc`。遗留公开 `evaluate` 用尾段 Sortino 乘 Train 分，无 purge。
- **预期与影响** Validation 应只决定开发选型及报告，Train 数据与失败处理应独立。固定单折支持一次固定样本选择，反复选冠军会消耗同一段 Validation 的统计独立性。追加开发行并重算 80% 会改变训练成员，冻结清单应固定范围。
- **复现** T=800 得 Train `[0,620)`、Validation `[640,798)`，Train 最后一条标签由 open[620] 与 open[621] 产生。用基准两条固定公式翻转 Validation 标签后，Train Reward 仍为 `[2.3993938,-0.3526533]`，Validation `[3.7839253,-0.1122757]` 对调。执行提取的基准状态更新和 loss 语句，训练最佳、回放池、快照、EMA、模拟 logits 梯度逐项相同，冠军发生变化。将异常限在 Validation 评分时 Train Reward 变成 −5。遗留 `evaluate` 分数由 2.5106692 变为 0.2092224。T=400 追加 10 行并重算时 train_end 由 300 变 308。
- **建议与状态** **PROPOSED**。单折正常调用通过固定长度反事实检查。分离异常边界，停用或版本化遗留共享评分，多折方案需审批。完整 optimizer、replay 和重启运行轨迹为 **NOT VERIFIED**。

#### B3 · P1/P2 · 集合对齐和短前缀漂移

- **位置** `data_pipeline/data_manager.py:65–72,229–263`，`model_core/features.py:175–186,225–274,427–438,1056–1076,1329–1373`，`model_core/ops.py:34–37,53–66`，`model_core/vm.py:154–206`。
- **实际行为** 固定时间轴上，滚动与截面归一化用过去窗口或同一时点。MT5 组数据的品种资格及交集/并集选择取决于全样本长度。部分 EMA 在总长门槛两侧切换精确递推与截断未归一化卷积。小于 20 根时部分 lag 固定填充越过原轴。JUMP 只在 T>5 时掩掉前五根，短 DELAY4 输出四根。
- **预期与影响** 确定历史和当时可用的品种后，未来变动及延长应保留历史输出与时间轴。组数据对齐可改变历史样本甚至产生休市填充 open。前缀数值漂移可造成训练与运行的窗口偏差。
- **复现** 组内共同时间戳从 2 增至 3 后，历史网格从 `[1,2,3,4]` 改为 `[2,3,5]`。固定长度、改变 t≥600 后输入时，单品种和多品种的 65 列过去值相同。将 650 根截到 200 根时七列超过 `2e-5`，另一夹具在 350 根时 MACD_HIST 偏差约 `0.00030231`。5 个零给 JUMP 的输出为 −0.9051483，追加第 6 个零后相同前缀清零。3 根 DELAY4 得 4 根。现有 62 算子的 160→110 根测试通过。
- **建议与状态** **PROPOSED**。冻结点时截面、固定 EMA 及短窗策略并发布新数值版本。组数据时间轴为 P1，短前缀为 P2。分支保持强性质断言并标注三个已知失败。

#### B4 · P1 · 可选多岛的 Validation 反馈

- **位置** `model_core/island_engine.py:83–89,119–132`，`model_core/engine.py:1112–1125,1151–1157`。
- **实际行为与影响** 迁移用各岛 Validation 冠军选供体，将该岛训练快照写给其他岛重启。虽然快照内部使用 Train Reward，Validation 可决定下一次重启参数。
- **预期与复现** 训练供体应由 Train 内准则确定。固定两个岛的训练快照权重为 10 和 11，单独交换 Validation 排名，提取源码运行的重启快照由 11 变成 10。
- **建议与状态** **PROPOSED**。用 Train 排名管理迁移快照，Validation 冠军继续用于报告。多岛训练轨迹为 **NOT VERIFIED**。

#### B5 · P2 · 日期保护、同分与统计窗口

- **位置** `research.py:59–65,119–124`，`data_pipeline/parquet_manager.py:159–184`，`model_core/evaluator.py:165–170,236–244,278–302,307–339,388–399`。
- **实际行为** 基准研究分区检查在校验角色前哈希数据。常规 Parquet 有封存侧车入口检查，`before` 在读完整文件后切片。统计器的 `eval_window` 未参与评分，rank 归一用双 `argsort` 打破并列，IR 通过品种间 IC 差异计算。
- **预期、影响与复现** 开发路径应在打开数据前验证角色契约。相同分数应相同排序权，时间稳定性应通过时间块估计。两个不同变化候选对常数标签的 IC、RankIC、MI 均为零，聚合仍分为 0 与 1。单品种的 evaluator IR 为零。
- **建议与状态** **PARTIAL**。分区路径和侧车角色前置检查进入本轮，剪枝错误角色夹具只包含元数据，哈希哨兵未调用。未标记输入的真实来源、物理权限和封存侧车的真实性为 **NOT VERIFIED**。统计并列、窗口定义和 MI 偏差校正待批准。

### C. Reward 与 Loss

基准令 `p[t] = tanh(factor[t])` 后应用最小仓位和多空限制，`y[t] = log(Open[t+2]/Open[t+1])`。每折从零目标仓位开始。代理收益为 `q[t] = p[t]·y[t] − c·|p[t]−p[t−1]|`。定义 `A=periods_per_year·mean(q)`、`S` 为训练 Sortino 代理、`C` 为 Calmar 代理、`I` 为训练 IC 稳定项、`Q` 为频率质量。下表各行另加暴露、方向和前后半段项 `B`。详见 `model_core/backtest.py:152–221,351–456,537–639`。

| 模式 | 基础评分 |
|---|---|
| FTMO 单品种默认 | `0.80A + 0.05S + 0.10C + 0.03I + 0.02Q + B` |
| FTMO 多品种 | `0.75A + 0.05S + 0.10C + 0.02I + 0.03Sym + 0.02Stress + 0.03Q + B` |
| Standard 单 / 多品种 | 单品种依次为 `(0.60,0.15,0.10,0.10,0.05)`。多品种按 `A,S,C,I,Sym,Stress,Q` 为 `(0.60,0.10,0.05,0.10,0.05,0.05,0.05)`。 |
| Forex 单品种 | `0.25A + 0.05S + 0.05C + 0.25I + 0.20Reversal + 0.15Symmetry + 0.05Q + B`。多品种走 Standard 分支。 |

Train 基础分再减 `clip(3·(mean(turnover)−0.2),0,3)`。Validation 基础分乘 Sortino 门控。引擎对各切片应用方向 IC 倍率，Train 额外乘 `REWARD_ALPHA=1`，再减公式重复项，超过相关门槛时乘 0.8。默认单折只聚合一个分数。

#### C1 · P1 · 负值上的三处反向门控

- **位置** `model_core/engine.py:379–433,488–500,558–598`，`model_core/config.py:49–52,132–134`，`model_core/backtest.py:467–474`。
- **实际行为** IC > .01 乘 1.15，IC < −.01 乘 .75，相关绝对值 > .85 乘 .8。Sortino `s≤0` 的验证倍率为 `max(.1,.5+.4s)`，`s>0` 时为 `min(1.2,1+.1s)`。
- **预期与影响** 同一基础分上，较差 IC 或较高冗余应降低或保持分数，较差验证 Sortino 应降低或保持排序。负分的候选会被反向选择。
- **复现** `R=-2` 时好 IC 得 −2.3、坏 IC 得 −1.5、高相关得 −1.6。保持验证基础分 −2，Sortino 从 −1 变 +1 时评分从 −0.2 降到 −2.2。正分和零分断言通过，负分三项原样复现。
- **建议与状态** **PROPOSED**。讨论加性罚分或有符号单调倍率，明确验证门槛作为资格条件还是连续分数。三个负分性质为严格 XFAIL。

#### C2 · P1 · Sortino、Calmar 和年化代理

- **位置** `model_core/backtest.py:160–183,282–298,537–545`，`backtest_viz/metrics.py:35–65`。
- **实际行为** `S=clip(mean(q)·√ppy/max(std(q<0),.2·std(q),ε),-20,20)`，负样本标准差围绕其自身均值。Calmar 用品种逐行展开的累计 `q` 取差值回撤，缺初始零峰，分子为线性年化代理 (A)，再截到 ±10。压力项用成本倍增后的同一 Sortino 代理。
- **预期与影响** 若以标准账户定义为目标，下行分母是全样本相对零 MAR 的 RMS，Calmar 使用按共同时间排序的组合净值回撤及 CAGR。代理结果不适合作为可兑现年化或账户表现。组合排序可受品种排列影响。
- **复现** `[-.02,-.02,.04,.04]`、ppy=1，训练代理得 1.6667，下行 RMS 定义得 0.7071。交换 `[[.1,-.05],[-.07,.1]]` 两行，Calmar 由 0.1667 变为 0.4。固定 .5 仓位和 T=1000，2 倍成本的每点 PnL 更差，压力分却由 −2.665864 升至 −2.582560。
- **建议与状态** **PROPOSED**。先明确 Reward 是否使用代理目标，若迁移账户目标则版本化收益、组合净值、年化及无下行约定。成本压力报告同时给净收益绝对变化与风险调整指标。

#### C3 · P1/P2 · 连续仓位统计和惩罚不连续

- **位置** `model_core/backtest.py:189–221,300–372,596–605`，`model_core/vm.py:183,206`，`strategy_manager/signal.py:48–52`。
- **实际行为** 频率质量把连续 `p` 转成 `int(p)`。VM 标准化截到 ±3，tanh 在 ±.995 内，因此正常路径被统计为空仓。多品种计数先取仓位绝对值，等幅反手不可见。方向惩罚在 85% 阈值有向上跳跃。单品种 IC 稳定项在 `|IC|≥3e-6` 时饱和。
- **预期与影响** 交易频率应遵循明确的开仓、调仓与反手定义。惩罚应随失衡单调，稳定性应反映时间波动。这些项的偏差会改变搜索偏好和跨因子比较。
- **复现** 仓位 `[-.995,.995,-.995,.995]` 的频率质量为 −2，`+.5→−.5` 的目标换手为 1、旧计数为零。方向占比 84.9%→85.1% 时罚项 −0.4967→−0.0133。
- **建议与状态** **PROPOSED**。定义账户交易事件、连续阈值和时间块 IC，再用固定公式对照排名。连续仓位计数为 P1，其余为 P2。

#### C4 · P1 · Entropy Floor 无梯度

- **位置** `model_core/engine.py:953–982`，`model_core/config.py:67–81`。
- **实际行为** `H=mean_ent`，`h=H.item()`。Loss 为 `L_policy−β(h)H+λ·tensor(max(τ−h,0))`。最后一项是脱离计算图的常量，常规熵项仍提供梯度。
- **预期与影响** 低熵触发的正则应该提供额外梯度。当前开关只改变显示的 loss 数值，尤其无法提供已声明的低熵恢复压力。
- **复现** logits `[3,0]` 给 `H=.19086494`，加项为 4.0456753。纯 autograd 计算的开关两侧梯度均为 `[.11380798,−.11380801]`。
- **建议与状态** **PROPOSED**。比较可微 `λ·relu(τ−H)` 与按合法 token 支持集归一后的熵正则。批准前保持 Loss 行为。

#### C5 · P1 · Advantage、EMA 与 Elite Replay 的实际权重

- **位置** `model_core/engine.py:744–792,925–951,957–961`，`model_core/config.py:83–86,119–121`。
- **实际行为** 优势为 `(R−b)/(max(sample_std(R),.1)+1e-5)`。前 10 步用当前混合批均值，之后用更新前的 EMA，更新为 `b_next=.95b+.05mean(R)`。回放抽样权重与 `2^(normalized_score/.5)·2^(−age/half_life)` 成正比，用当前策略重算存量公式 log-prob。两组按各自样本数取均值，Elite 项另乘 1.2，无采样分布校正。空池用首批新公式重复填充。
- **预期与影响** 若目标是严格 on-policy REINFORCE，回放应有明确的独立目标或采样权重。当前 EMA 时间顺序合理，全负批次会有相对正优势。默认 24 新样本、8 回放时单条回放权重为新样本的 3.6 倍，组系数占 54.55%。最小 batch=2 时空池会重复唯一新样本，优势为零。
- **复现** 在固定的 `R=-1,b=-2` 上优势为正。代入默认组大小和 1.2 可手算组权重。纯张量反事实见 B2。
- **建议与状态** **PROPOSED**。预注册回放辅助目标，或设计并验证重要性权重。将梯度尺度、冷启动和 EMA 续训状态纳入消融。真实训练梯度统计 **NOT VERIFIED**。

#### C6 · P2 · LoRD 绑定、模型组件与恢复语义

- **位置** `model_core/alphagpt.py:22–67,110–126,143–200,215–287`，`model_core/engine.py:246–259,711,981–982,1063–1157,1297–1369`，`model_core/island_engine.py:35–39`。
- **实际行为** 单引擎 LoRD 匹配 attention 和 qk_norm 关键词。当前 QKNorm 未实例化，Critic 已移除，MTPHead 是 logits 线性投影 `[127,96]`。多岛路径替换 model/optimizer 后，LoRD 与 rank monitor 仍绑定旧模型。Newton–Schulz 迭代压向 polar factor，未单独提取最小奇异方向。所谓完整重置只调用公开 `reset_parameters`，部分参数保留。Checkpoint 缺 EMA、RNG 和低熵连续计数，并在当步重启前保存。
- **预期、影响与复现** 正则与监控应指向同一正在更新的模型，恢复应明确仅恢复参数还是确定性续跑。基准一次模拟 LoRD 调用只改三个注意力层的六个输入/输出投影。提取重置块后 14 个参数名保持原值，包括位置嵌入、注意力输入投影和 RMSNorm。多岛对象引用验证指向旧参数。
- **建议与状态** **PROPOSED**。记录实际启用模块、每个被 LoRD 改动的参数、恢复状态边界和预算。真实训练及逐位续训为 **NOT VERIFIED**。

### D. Backtesting Correctness

#### D1 · P1 · 账本通过，搜索代理与账户目标存在差异

- **位置** `data_pipeline/data_manager.py:306–335`，`strategy_manager/signal.py:35–56`，`model_core/backtest.py:439–456,537–543`，`backtest_viz/engine.py:131–232`，`backtest_viz/metrics.py:19–26`。
- **实际行为** Close[t] 决定信号，以 Open[t+1] 执行，持有到 Open[t+2]，因此标签前瞻端点对应账本间隔。正式账本在下一 open 盯市，以交易后净值为目标仓位分母，按实际交易名义金额收费，末开盘清仓。设交易前权益 `E`、旧头寸市值 `V`、目标权重 `w`、方向 `s=sign(wE−V)`，交易后权益为 `(E+c·s·V)/(1+c·s·w)`，现金为交易后权益减新头寸市值。CLI 单边费用 `(.02%+.01%)=.0003`。训练按目标权重变化收费，未考虑漂移调仓和各折退出费用，使用加性 log-PnL 近似。
- **预期与影响** 账本应在相同时间轴和单位下对账。研究报告应标清代理目标，账户收益会因仓位漂移、复利和清仓发生不同排名。训练与正式回测的简单收益差异也不能靠同名指标消除。
- **复现** opens `[500,100,120,90,99]`、目标 `[.5,.5,−.5,1,−1]`、单边 1%。分数账本权益逐笔为 `[.9950248756,1.0940273507,.9484291834,.8957913637]`，费用总计 `0.0195362459`。开仓、漂移调仓、反手、最后清仓的现金、单位数、逐期收益和交易盈亏独立对账。最后两条信号不产生新头寸。
- **建议与状态** **VERIFIED** 正式账户夹具，**PROPOSED** 搜索代理对齐和版本化。真实成交、融资与仓位容量为 **NOT VERIFIED**。

#### D2 · P2 · 报告时标和指标标签

- **位置** `backtest_viz/chart.py:103–126,266–268,549–553,585–605,624–639`，`backtest_viz/engine.py:197–220`，`backtest_viz/metrics.py:29–65`，`run_backtest.py:82–104,527–537`，`model_core/engine.py:861–877,997,1034–1036`。
- **实际行为** 账户 Sharpe 使用简单持有期收益的总体标准差，Sortino 为零 MAR 下行 RMS，零分母报 0。CAGR 用实际经过秒数，MDD 在净值序列中包含初始权益 1。无时间戳时，账户会把第一笔仅费用事件当成一个收益周期。图表将已经是本地执行索引的交易标记再加一，裁图时还有全局/局部索引问题。滚动 Sharpe 的年化使用全段时间戳。训练 history 的 `sortino` 记录验证复合分均值。CLI 组合盈亏比取有定义子账户比值的均值。
- **预期、影响与复现** 交易标记应落在真实执行 bar，滚动指标应只用当时可用的年化估计，指标字段应指向所定义的量。D1 的真实索引为 (0,2) 和 (2,3)，图表逻辑生成延后的标记。改变固定前缀之后的时间戳可改变先前滚动 Sharpe 年化。无时间戳夹具的 Sharpe 为 −0.172951，先合入首个持有期时为 −0.220423。
- **建议与状态** **PROPOSED**。采用执行时间映射，明确风险指标事件结构、滚动年化及组合盈亏比定义。图表和报表变更待审阅。

#### D3 · P2/P3 · 资产与成本假设

- **位置** `research.py:59–61,108–113,252–266`，`run_backtest.py:479–483,563–565,604`，`backtest_viz/engine.py:136–141,159–193`。
- **实际行为** 研究协议默认 long-only，普通 CLI 默认允许做空。报告披露分红复权未知、借券利息和分红现金流未建模。滑点参数是固定比例费用，成交价仍为数据中的 open。账本用分数单位和同一单边费率，流动性、借券可得性、真实开盘价可成交性和交易所日历未建模。
- **预期与影响** 报告应记录价格调整口径、空头权限与资金、成交和容量假设。缺少公司行动元数据时，只能解读给定 OHLCV 对应的价格路径。相同公式在 long-only 与 long-short 下可有不同权益，直接比较需要相同权限。
- **复现** `.02%+.01%` 转为 .0003 的对账通过。合成同一权重可按 `allow_short=False` 截到零并改变账户路径。历史数据供应商及实盘成本假设 **NOT VERIFIED**。
- **建议与状态** **PROPOSED**。Phase 4B-2 在实验清单声明这些假设，并用同一权限复核所有基准。遗留脚本存在额外的已前移标签二次移位及固定年化，见 `backtest_all_groups.py:63–76`、`backtest_detailed.py:60–73`、`backtest_elite.py:48–62`。旧结果的可比性为 **NOT VERIFIED**。

## 2. Safe Fixes

下表为工作分支行号。S 表示 `test_phase4b1_safety.py`，M 表示 `test_phase4b1_properties.py`，R 表示本页 Test Report 的既有离线回归。静态表示语法编译及调用方追踪。涉及历史脚本或实盘的整程序运行均为 **NOT VERIFIED**。

| 文件与行号 | Diff、原因与兼容性 | 证据 |
|---|---|---|
| `config.py:126`，`model_core/config.py:44` | 明确根字段 20 的旧接口作用，模型维度仍由词表派生。 | S:25–55，历史 smoke 复现 |
| `data_pipeline/data_manager.py:26,125–138` | 删除全零占位和吞掉 ImportError 的分支。错误显式传播，正常路径沿用同一特征函数。 | S:58–78，R Data Manager |
| `model_core/features.py:1366–1381,1480–1501` | 校验特征列的注册顺序及张量轴。非法、空、重复或未知白名单现在报错，合法清单按原注册顺序工作。 | S:25–55,81–96，M:71–82 |
| `model_core/vm.py:129–146,212–244` | 校验算子顺序和完整特征宽度，拒绝负索引及非整数 token。有效公式执行路径和归一化结果对照原计算。 | S:25–55，R E2E |
| `model_core/vocab.py:41–51,95–119,176–214` | 集中验证名称派生版本、整数 ID、策略 JSON 和 checkpoint 冠军/回放。摘要算法及默认 ID 保持同一版本，兼容格式为带原版本的对象。 | S:81–214，R E2E |
| `model_core/engine.py:442–447,678–682,1337–1356` | 特征契约错误显式上抛，Train 特征行和时间轴须匹配标签。恢复使用张量读取模式，在应用参数前校验冠军和 Replay ID。采样、Loss 和评分表达式沿用基准。 | S:25–55,157–174，M:53–68，静态 |
| `data_pipeline/validation.py:55–69` | 显式拒绝 Validation 与 Final Holdout 角色进入 Training，沿用日期保护。 | S:217–231，R 数据校验 |
| `research.py:62–65,120–132,199–213` | 冻结开发路径、侧车角色与协议前置于哈希，split 入口识别 sealed 侧车，冻结公式检查 ID。研究清单必须保留原目录和侧车。 | S:217–231，R 时间边界 |
| `prune_features.py:38–66,69–90,107,122–123,141–161` | 要求 `--experiment`，校验未消费状态和冻结切分。以裁切的 Train 计算候选、标签、评分与相关性，输出记录边界和数据摘要。旧全缓存用法需改为冻结实验。 | S:234–297 |
| `run_backtest.py:44–48,359–404` | 同一加载器覆盖显式、`--single` 和默认批量。批量逐项跳过不兼容产物，显式请求给出错误。有版本的公式别名仍可加载。 | S:108–130，M:106–132，R 账户 |
| `strategy_manager/runner.py:109–135,198–206` | 品种、组和根回退都用共享检查。原分数条件和当前版本的正常选择保持一致。 | R Runner mock，静态 |
| `train_file.py:120–140,142–173` | 已有策略用于下限或保留元数据时先校验。遇到不兼容已有文件时保留原文件，报出原因。 | 静态，R Web mock |
| `web/app.py:313–316,676–681` | 同步和导出的无效产物返回 HTTP 400。 | S:133–154 |
| `web/progress.py:96–114,124–130,154–157,245–260` | 验证 checkpoint 及策略后再提供、解码 Token。历史进度可从历史 JSON 显示，列表跳过不兼容策略。 | S:133–154，R Web |
| `web/strategy_file.py:99–142,174–229` | 检查导入选择的 JSON 和同步候选，已有不兼容策略保持原样。高分旧候选无法被重写为当前 Token。 | S:133–154，R 数据文件 |
| `web/realtime_manager.py:112–113,245–266` | 监控配置加载时拒绝缺失/不匹配版本和非法 ID，保留跨品种提示。 | S:133–154，静态 |
| `web/training_package.py:36–49,130–217` | 检查点和 ZIP 全部成员预检通过后才开始替换，包括策略版本与 Token。校验导出布局，兼容点号及已有下划线 checkpoint 名。自定义 pickle 类型不能经张量读取器载入。 | S:157–214，Independent Reviewer 内存预检 |
| `backtest_all_groups.py:244–250,397–406` | 策略和 checkpoint 分别在进入回测或导出前校验。旧 checkpoint 不会赋新版本。 | 静态，共享 S 策略/检查点 |
| `backtest_current.py:35–43` | 校验后解码，保留批量跳过行为。 | 静态，共享 S 策略 |
| `backtest_detailed.py:542–549,657–667` | 逐组加载与 checkpoint 导出走版本检查。 | 静态，共享 S 策略/检查点 |
| `backtest_xauusd.py:20–26` | 带备用字段名的候选走同一版本检查。 | 静态，共享 S 策略 |
| `monitor_live_risk.py:71–75` | 存在的策略需相容，错误会阻止计算目标。监控路径只做静态复核。 | 静态，共享 S 策略 |
| `save_metals_best.py:14–25` | 导出前确认 checkpoint 版本和冠军 ID，拒绝空冠军。 | 静态，共享 S 检查点 |
| `scan_all_factors.py:82–94` | 因子扫描按共享验证拒绝错误 ID。 | 静态，共享 S 策略 |
| `legacy/backtesting/backtest_index_best.py:253–259` | 分组历史脚本校验后才读 Token。 | 静态，共享 S 策略 |
| `legacy/backtesting/deep_backtest_metals.py:126–133` | 旧路径保留显式拒绝，检查扩展到 Token ID。 | 静态，共享 S 策略 |
| `legacy/backtesting/rigorous_backtest_audit.py:62–78` | 对有备用字段名的审计候选校验版本，缺版本也拒绝。 | 静态，共享 S 策略 |
| `legacy/backtesting/verify_all_strategies.py:304–309` | 批量校验后再解码和执行各策略。 | 静态，共享 S 策略 |
| `tools/analysis/analyze_ckpt.py:6–18`，`tools/analysis/read_progress.py:6–13` | 解释 checkpoint 公式前验证词表。 | 静态，共享 S 检查点 |
| `tools/analysis/analyze_index_overfit2.py:11,19–23`，`tools/analysis/trace_index_factor.py:11,17–20` | 诊断执行前验证策略。 | 静态，共享 S 策略 |
| `tools/analysis/generate_factor_equity_curves.py:81–98` | 统一 JSON 版本与 ID 后才算权益。 | 静态，共享 S 策略 |
| `tools/diagnostics/show_strategies.py:5–15` | 显示前校验，旧产物能看到明确跳过原因。 | 静态，共享 S 策略 |
| `tests/unit/test_strategy_data_file.py:37–69`，`tests/unit/test_research_isolation.py:115–131` | 原合法路径夹具补上当前版本。保留原数据路径、错误及输出断言。 | R |
| `tests/unit/test_phase4b1_safety.py:25–297`，`tests/unit/test_phase4b1_properties.py:17–132` | 增加词表、角色和写入顺序回归，固定标签反事实、评分性质、前缀与手算账本。 | S、M |
| `docs/phase4b1_research_audit.md:1`，`HANDOFF.md:1` | 记录审计基准、证据、交付和待批准决定。 | 对照本轮 diff 与执行结果 |

现存 Phase 4A 冻结实验的 `code_sha256` 与本分支不同。复查原收据应使用原提交和原词表。阶段间迁移需要真实的版本来源与单独的新产物。源码内嵌旧 Token 的脚本须先有旧词表映射。

## 3. Test Report

### 基准与历史失败

基准运行结果为 **46 passed、1 failed、1 deselected**。失败的是 `tests/smoke/test_config_fields.py:107` 比较实际 65 列和旧根配置 20。工作分支单独执行该节点得到同一 **1 failed**，原断言保留。

```sh
phase_python=$HOME/Quant-Lab/AlphaMaster/.venv/bin/python
TQDM_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 "$phase_python" -m pytest -p no:cacheprovider -q \
  tests/smoke/test_config_fields.py tests/unit/test_e2e_pipeline.py \
  tests/unit/test_research_accounting.py tests/unit/test_research_causality.py \
  -k 'not replay_pools_or_restart_weights' --tb=short

PYTHONDONTWRITEBYTECODE=1 "$phase_python" -m pytest -p no:cacheprovider -q --tb=short \
  tests/smoke/test_config_fields.py::TestFeatureNamesSmoke::test_feature_names_length_matches_input_dim
```

### 工作分支回归

首轮聚焦执行两个新增测试文件与 `test_strategy_data_file.py`，结果为 **28 passed、6 xfailed、1 failed**。失败只在新账本测试的标签比较，期望值使用了双精度，生产标签发布为 `float32`。按发布精度独立计算参考值并进行数组精确相等比较后，该节点单独通过。账户权益及费用和原有断言保持原精度。

以下范围由源码审读后选定，结果为 **166 passed、6 strict XFAIL、2 deselected**，另有 2 条已有 FastAPI `on_event` 弃用提示。

```sh
phase_python=$HOME/Quant-Lab/AlphaMaster/.venv/bin/python
export MPLCONFIGDIR=/private/tmp/alpha-phase4b1-mpl
export HYPOTHESIS_STORAGE_DIRECTORY=/private/tmp/alpha-phase4b1-hypothesis
export TQDM_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
"$phase_python" -m pytest -p no:cacheprovider -q -rxX --tb=short \
  tests/unit/test_phase4b1_safety.py tests/unit/test_phase4b1_properties.py \
  tests/unit/test_strategy_data_file.py tests/unit/test_e2e_pipeline.py \
  tests/unit/test_research_accounting.py tests/unit/test_research_causality.py \
  tests/unit/test_data_manager.py tests/unit/test_parquet_filename.py \
  tests/unit/test_backtest.py tests/unit/test_factor_pool.py \
  tests/unit/test_walk_forward_gap.py tests/unit/test_runner.py \
  tests/unit/test_research_isolation.py::test_reject_dirty_data \
  tests/unit/test_research_isolation.py::test_ordinary_backtest_cannot_expose_unsealed_holdout \
  tests/unit/test_research_isolation.py::test_ic_already_forward_and_fold_entry_cost \
  tests/unit/test_research_web_training.py::test_web_training_uses_new_artifact_directory_and_progress \
  tests/property/test_prop_features.py tests/property/test_prop_ops.py \
  tests/property/test_backtest_props.py tests/smoke/test_config_fields.py \
  --deselect tests/unit/test_research_causality.py::test_validation_cannot_change_replay_pools_or_restart_weights \
  --deselect tests/smoke/test_config_fields.py::TestFeatureNamesSmoke::test_feature_names_length_matches_input_dim
```

- **严格 XFAIL** 三项负分 IC、Correlation、Validation Sortino 的单调性，以及 EMA 长度切换、5 bar JUMP、3 bar DELAY4。只认可 `AssertionError`，意外通过使套件失败。
- **Deselect** `test_research_causality.py:66–116` 实际进入 optimizer 循环。旧 Config 断言在独立命令保留失败记录。
- **合成日期边界** `test_ordinary_backtest_cannot_expose_unsealed_holdout` 使用临时混合日期输入，断言在账户评估前拒绝。错误分区角色夹具只写元数据。
- **范围外** `test_research_isolation.py:42–63,66–80,103–112,175+` 涉及 Final Holdout 入口或训练入口，`test_research_web_training.py:65+` 启动两步训练子进程。还排除了采样生成、真实数据、实盘和未审阅的脚本。原测试文件和断言继续保留。
- **静态** `git diff --check` 通过。对所有 39 个新增或改动的 Python 文件用 `compile(path.read_bytes(), path.name, "exec")` 语法检查通过，静态检查不加载模块。
- **独立复核** 通过精确提交源码的模拟张量/片段执行和 Fraction 账本复现主要问题。分支使用隔离的模拟代码与内存导入哨兵复核了版本、形状、冻结切分和写入顺序。
- **NOT VERIFIED** 完整搜索、真实优化器与恢复轨迹、真实实验白名单历史来源、完整 UI 部署、市场数据复权与公司行动、实盘成本及一切封存集结果。

## 4. Research Design Decisions

以下决定需要用户批准。每项通过已列出的固定合成样本后，再定义研究版本与训练预算。

| 决定 | 可评审的选择与验收 |
|---|---|
| Reward 权重、IC 与相关门控 | 先对比加性惩罚、有符号倍率及 Validation 资格门槛。固定正、零、负基础分衡量单调性，明确空头和非线性因子的目标。同步决定是否保留现有混合权重。 |
| Entropy 与 Replay | 选择可微 floor 和支持集尺度，决定单独回放辅助目标或受控重要性权重。固定 logits 看梯度，固定批次看新/旧样本的权重和冷启动。明确 LoRD 与重启的适用角色。 |
| Validation 与多岛 | 选择继续单折、预注册扩窗或滚动多折。锁定固定行数、间隔、选择预算和 Validation 失败处理。多个岛只根据 Train 准则迁移，以固定快照反事实检查。 |
| Factor Pruning | 选择完整词表作为参照、冻结剪枝子集作为独立实验臂。审批同分规则、MI 箱数、IR 时间块、样本窗口和按折重拟合策略。新子集以新词表身份保存。 |
| 前缀与特征语义 | 批准 EMA 单一算法及 lag/JUMP warm-up，定义点时可用品种与可交易 open。固定不同序列长度的 golden prefixes，再决定历史策略的可复用范围。 |
| Backtest Objective | 决定保留版本化筛选代理或用账户目标统一排序。审批权重漂移、组合同步、清仓、零下行、缺时标、方向和真实压力成本口径。通过 D1 对账与资产行置换不变性。 |
| 恢复与报表 | 定义可比的代码、词表、模型、随机和目标版本。批准是否保存 EMA/RNG/计数器、明确模型键匹配策略，以及成交时间、滚动 Sharpe 和训练复合分字段迁移。 |

## 5. Phase 4B-2 Proposal

1. **冻结实验协议。** 在批准的开发清单登记 instrument、timeframe、分区哈希、日期、标准化 warm-up、标签到期、Train/Validation 折与成本。记录 Git SHA、代码摘要、词表有序 ID 和版本、训练/账户目标版本、seed、设备、依赖、公式评估预算、候选与异常计数。每次写入新的 run 目录，冻结结果及收据。
2. **Classical Baselines。** 用同一账本和执行窗口计算 cash、buy & hold、现有 20-bar momentum，再预注册一个均线或均值回复规则。所有规则的方向、仓位上限、入场、终端清仓与成本一致。固定规则占用的估计或筛选参数只由 Train 确定。
3. **Random Formula Search。** 使用同一版本词表、长度、栈合法性及结构约束。固定 seed 与 Train 评分次数，记录无效和重复公式，以及每个唯一有效候选消耗的预算。对 AlphaGPT 使用相同的候选预算和选择规则，另报运行时间。
4. **AlphaGPT Ablation。** 先记录当前算法基线，再一次改变一个已批准因素，例如 LoRD、Elite Replay、Entropy 或剪枝。固定种子组、输入、成本和同一比较账本。额外报告合法率、唯一率、熵、训练/Validation 排名及启动后恢复元数据。初步 smoke 限离线纯张量或合成开发数据，真实训练须单独批准。
5. **成本压力与不确定性。** 以被冻结的候选在 0×、1×、2×、3× 单边费率下跑完全相同的开发窗口。报告费用、换手、净收益、CAGR、Sharpe、Sortino、MDD 与名次变化。按种子和预注册的时间块报告分布及区间，保留多重筛选调整与没有交易的候选记录。完成开发阶段后冻结候选和报告，另走用户审批安排 Final Holdout。
