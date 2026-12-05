> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Phase 4B-2G｜测试与复核

## 合成与回归验收

| 检查 | 结果 |
| --- | --- |
| 合成实验合同 | 5 项通过。覆盖 purge、两开盘成熟、封存日期拒绝、逐阶段文件访问、cohort 哈希防篡改、训练及 probes 随机流分离、同预算前缀、未训练 C、零样本转移与暴露匹配、三档费用账户归因。 |
| 2F 与既有研究回归 | 171 项通过。包含旧四臂、CRSP 适配器、AlphaGPT、Training dose、基准、账本、因果性、golden prefix、walk-forward 和配置兼容性。 |
| 配对推断 | Training 运行中、Evaluation 开放前完成。用逐次抽样重算 seed 与时间区块区间，验证同一时间索引可抵消两个持有期差值完全相反的资产，避免将两资产视为独立时间样本。 |
| 运行环境 | Python 3.11.18、Torch 2.15.0、NumPy 2.4.6、pandas 3.1.1。保留已有 FastAPI 弃用提醒。pandas 对明确的 round-trip CSV 精度选项有版本提醒，冻结环境继续使用该选项以核对字节前缀与 canonical 哈希。 |

新增测试分别在 [实验合同](../../../tests/unit/test_phase4b2g.py) 和 [配对推断](../../../tests/unit/test_phase4b2g_report.py)。执行提交为 `342e448`。代码和资产 inventory 的指纹写入冻结协议。 [预注册](../../phase4b2g_preregistration.md)

## 真实 Training 复核

- 多资产 60 个任务，共 230,400 次 attempts、184,315 次首次评分、46,080 次 replay、3,840 次 AdamW 更新及 23,040 次 probe draws。Search Scaling 10 个任务，共 196,828 次 attempts、147,656 次首次评分、36,912 次 replay、2,560 次更新及 8,640 次 probe draws。逐提案用 token 集合独立验算首次评分与 replay。所有 replay 的首次评分消耗为零。逐 arm 验证反馈通道及 C 权重冻结。
- SPY 十个 seed 的 A 第 32 步与 2F 逐位相同，包括模型、AdamW、EMA、elite 池和 RNG。每个 seed 前 1,024 个在线候选及 96 个第 32 步 probes 的非计时字段也匹配。第 0 步与 C 的固定 probes 匹配。

## 冻结与 Evaluation

- 六个阶段冻结、中间文件及 210 个访问收据全部核对。所有后置读取均在同一研究的先前 cohort 冻结之后。各次读取分别止于 2017-12-04、2020-12-04 和 2023-12-29 的成熟开盘。
- 逐 seed 核对四臂共同首次调用前缀，以及 SPY 每剂量的 C/D 与 A 调用数配对。SPY 最后一个 C 全批合计有 116 次额外首次调用，只用于完成批次，超出 A256 前缀的候选未进入 Selection。
- 多资产 2,988 个、SPY 1,458 个费率账户的末值和归因通过复核。每条路径在三档费用下的目标权重一致，费用提高时净权益不增，匹配基准权重等于已冻结 Selection 暴露。两项 A−D 的同步时间块区间用独立循环重算，与 JSON 一致。
- 报告模块两项测试通过，覆盖同步重采样及按 token 合法支持汇总的熵。最终选定测试为 **178 项通过**。报告层的 probe 熵输入已修正为展开后的 token 序列，真实运行与冻结账本保持原产物。
- Chrome 离线验证 1420 px 和 410 px 版面。窄屏的章节跳转、图表和表格横向滚动、原生展开控件均通过。五张内嵌 PNG 与独立导出文件逐字节匹配。

| 研究 | Training wall / CPU 秒 | Selection wall / CPU 秒 | Evaluation wall / CPU 秒 |
| --- | ---: | ---: | ---: |
| 多资产 | 1,588.4 / 4,474.3 | 868.1 / 2,492.7 | 36.6 / 100.1 |
| SPY Scaling | 1,446.7 / 3,608.4 | 906.6 / 2,262.5 | 27.7 / 65.9 |

Wall 为运行进程的计时，CPU 为 worker 求和。UTC 收据另记录系统休眠间隔。最终资产和 SPY 冻结哈希、访问时间及各 arm 的预算见统计 JSON。
