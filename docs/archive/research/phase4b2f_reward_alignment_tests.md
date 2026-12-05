> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Phase 4B-2F 验收记录

执行基线为 `f633169c4a75663ed2010359acb5d8a5a0d134ba`。真实实验前提交的执行版本为 `5479c50`。验收使用 AlphaMaster venv 的 Python 3.11.18、Torch 2.15.0，测试缓存写入临时目录。

## 4B-2F-1 合成与回归验收

| 检查 | 已核实结果 |
| --- | --- |
| 新增四臂合同测试 | **10 通过**。手算现金、满仓、漂移再平衡、三 bp 费用、首尾费用、精确权益对账、原 reward/VM parity、未来扰动、Purge、标签成熟、未训练 C、重现相同 seed、冻结读门、非法及非有限结果、计数与同分顺序。 |
| 双 seed 四臂合成端到端 smoke | **通过**。每 seed 运行四臂及固定 probes，先冻结 Training，再冻结 Selection，随后完成八个 Development 策略和三档成本。验证了六个学习臂配对、八个经典策略对照、同步 bootstrap、JSON 和独立 HTML。 |
| 既有研究回归 | **161 项通过**。首轮 160 项通过，唯一失败来自沙箱禁止 Web 模块在持久工作树创建本地日志目录。用允许该目录写入的权限单独重跑 ASGI 合成账本测试后通过，保留两条既有 FastAPI deprecation 提示。真实实验启动前无未解决的选定回归失败。 |

新测试覆盖的是实验合同。固定奖励、账本核心、时间序列因果与旧研究入口沿用已有回归。 [新增测试](../../../tests/unit/test_spy_reward_alignment.py)

研究回归路径包括 `test_spy_source_adapters.py`、`test_spy_development.py`、`test_alphagpt_pilot.py`、`test_baseline_research.py`、`test_phase4b16_golden_prefix.py`、`test_phase4b16_math_and_provenance.py`、`test_spy_training_dose.py`、`test_research_accounting.py`、`test_research_causality.py`、`test_walk_forward_gap.py` 与 `tests/smoke/test_config_fields.py`。合成 ASGI 请求直接调用应用接口，使用测试路径中的结果文件。

## 4B-2F-2/3 冻结产物复核

- 独立读取全部四臂十个 seeds 的 attempts 和 scorer 事件，确认 38,400 attempts、30,719 次首次调用、3,840 次独立 probes、640 次真实 AdamW 更新及全量 replay 零额外评分。B seed 49 唯一 fresh 重复已匹配 767 次候选前缀。
- 三个神经臂的 60 个初末 checkpoint 经阶段哈希验证。逐 seed 比对 A、B、C 的模型初始化，验证 C 的最终模型与空 optimizer state 保持冻结。A 的每个 seed 的 1,024 次候选、32 次更新指标及 96 次固定 probes 和 2E 一致。A 的 step-32 模型、AdamW、EMA、RNG 和 elite pool 状态逐位匹配 2E。旧产物仅本地读取用于对照。
- 三阶段的访问、冻结和完成收据按时间排序通过。访问末日为 2017-12-04、2020-12-04 和 2023-12-29。Selection 复算共同前缀候选与冠军排序，Development 对账 120 个公式账户与 12 个经典账户的净收益、费用及持仓统计。
- 用独立循环重算主要 Training 配对区间和 Development 的 B−A 同步时间块区间，均与统计 JSON 一致。固定报告中的两个 PNG 嵌入及六张表经过结构检查和图像检查，两个 PNG 已单独导出。
