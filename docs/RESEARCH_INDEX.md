# 研究索引

Phase 5A-6 与 5A-7 已由所有者完成；5A-7 的 30 cells 全部提交并通过完整性检查，六份可分享文件已审阅。当前工程优先级为 V1.0 研究与模拟交易平台，合成端到端实现已完成；不启动 5A-8 或新的大规模实验。历史原件不覆盖。

## Phase 5A-7 完成结论与 V1.0

- 研究提交 `60935e4a45b0feb49f4aac7821503fda1cb2fff1`；49,675 次广池 VM 评价和 5,181 次诊断评价。
- AlphaGPT 平均 correlation-greedy 容量从 T32 的 9.3 增至 T256 的 82.5、T1024 的 617.9；Top-20 可行 seed 从 0/10 恢复至 10/10。主要 breadth 对比 capped capacity +10.7，Holm p=0.0078125。
- 广缓存保留显著语义多样性，但 Reward 排序集中仍存在；只最大化多样性明显损害观察到的经济表现。未建立对随机搜索的统计经济优势。全部是已暴露 Selection 的探索性诊断。
- 4,138 个成功 ensemble 均仅有 383/736 个完整组合日期；冻结 mask 只读复算已定位为五资产的因果支持交集损失。60 日 bootstrap 的 2,000 draws 中 7 个少于 128 完整日期，解释 264 个 otherwise available return contrasts 的 unavailable_resampled_support。历史结果及 masks 不变；[证据与解释](V1_VERIFICATION.md)。
- [V1.0 架构与方法](V1_METHODOLOGY.md) · [本地合成演示及命令](../README.md) · [当前交接](../HANDOFF.md)。

| 阶段 | 协议与入口 | 私有位置 |
| --- | --- | --- |
| 5A-1 / 5A-5 | [联合训练](phase5a1_joint_training.md) · [扩池与稳健性](phase5a5_asset_scaling.md) | `runs/phase5a1-{pilot,initial-u32,initial-u128}-owner-v1/`；`runs/phase5a5-291-{u32,u128}-owner-v1/` |
| 5A-6 工程 | [Factor Anatomy 协议、统计边界、离线命令与恢复](phase5a6_factor_anatomy.md) · `python -B -m factor_anatomy` | 验收：`runs/phase5a6-engineering-20261202-v1/`；所有者正式新目录：`runs/phase5a6-anatomy-owner-v1/` |
| 5A-7 已完成 | [Candidate Diversity 协议](phase5a7_candidate_diversity.md) · [完成结论](V1_VERIFICATION.md) | `runs/phase5a7-diversity-owner-v1/`；原 shareable 文件保留 |

历史 Phase 4B-2H 基线的结果提交为 `a90139f`，执行提交 `2bcd8c6`，CRSP V2 与前瞻接口提交 `155c78d`。历史报告保留原件。以下归档包均位于 `~/QuantData/Alpha-Research-Lab/archive/`，日常报告位于同级 `results/`。

| 阶段 | 结论与原件 | 完整归档包 |
| --- | --- | --- |
| Phase 3、4B-1、1.5、1.6 | 安全与回环 UI、隔离、会计和数学修正。 [Phase 3](archive/research/phase3_stabilization.md) · [4B-1](archive/research/phase4b1_research_audit.md) · [1.5](archive/research/phase4b1_5_correctness_review.md) · [1.6](archive/research/phase4b1_6_mathematical_fixes.md) | Git bundle |
| 4B-2A、2B | 可复现基线和按用途冻结的合成候选。 [2A](archive/research/phase4b2a_baseline_framework.md) · [2B](archive/research/phase4b2b_alphagpt_pilot.md) | `local-phase4b-history` |
| 4B-2C、2D | SPY 数据准入、首次 Tier B Development 独立评分与研究诊断。 [准入](archive/research/phase4b2c_data_preflight.md) · [Tier B](archive/research/phase4b2c_real_spy_experiment.md) · [2D](archive/research/phase4b2d_research_diagnosis.md) | `spy_crsp_tier_b_20261125_v1`；预检及审计见 `local-phase4b-history` |
| 4B-2E | 固定公式搜索预算下比较训练剂量。 [报告](archive/research/phase4b2e_training_dose_diagnosis.md) · [预注册](phase4b2e_training_dose_preregistration.md) | `spy_crsp_training_dose_20261125_v1` |
| 4B-2F | 比较奖励与选择规则，保留四臂的冻结候选、收据和报告。 [报告](archive/research/phase4b2f_reward_alignment_report.md) · [预注册](phase4b2f_reward_alignment_preregistration.md) | `spy_crsp_reward_alignment_20261125_v1` |
| 4B-2G | 六个非 SPY 资产的迁移与逐资产复现区间均跨零。 [报告](archive/research/phase4b2g_report.md) · [预注册](phase4b2g_preregistration.md) | `phase4b2g-20261125-v1` |
| 4B-2H | 六资产 Top-20 对单冠军的最大回撤差 −6.31 pp，等暴露后 −5.37 pp，Sharpe 时间区间跨零。QQQ seed 42 已冻结。 [报告](archive/research/phase4b2h_report.md) · [预注册](phase4b2h_preregistration.md) · [前瞻接口](archive/research/phase4b2h_forward.md) | `phase4b2h-20261125-v1` |

2G、2H 日常报告在各自的 `delivery/dashboard.html`，同目录保留统计和区间图。2H 的 `strategy_artifact_v1.json` 及摘要文件位于结果目录根部。其余结果目录内保留 `report.html` 或 `comparison.html`。

使用 [存储规则](STORAGE_POLICY.md) 中的命令恢复完整实验目录。`local-phase4b-history/original-paths.json` 随包解出，记录各临时工作树及本地证据原先的位置。历史阶段代码、预注册相对路径与环境以原提交为准。只读汇报 CLI 可从当前项目根目录调用 `python -m legacy.research.phase4b2g_report --help` 和 `python -m legacy.research.phase4b2h_report --help`。

## 恢复历史代码

在现有仓库检验 bundle，按需恢复独立 checkout：

```sh
archive_dir="$HOME/QuantData/Alpha-Research-Lab/archive/git"
(cd "$archive_dir" && shasum -a 256 -c phase-4b-through-2h.bundle.sha256)
git bundle verify "$archive_dir/phase-4b-through-2h.bundle"
restore_dir="$(mktemp -d)"
git clone --branch codex/phase-4b-2-h-robust-ensemble \
  "$archive_dir/phase-4b-through-2h.bundle" "$restore_dir/source"
git -C "$restore_dir/source" rev-parse --short HEAD
```

2H 应返回 `a90139f`。用 `git bundle list-heads` 查看各阶段分支，或在现有仓库用对应提交创建临时 worktree。历史报告中的旧相对路径可在该阶段的原始版本解析。

## V1.0 publication and existing Phase 5B work

The public snapshot excludes private datasets, complete generated reports, checkpoints, protocol instances and historical screenshots. Historical commit IDs identify private recovery points, not ancestors of the release. Original narratives and archives remain authoritative; the public historical copies normalize paths and links. See [release notes](RELEASE.md).

Phase 5B-1 already completed bounded adjusted-observation accounting diagnostics before this cleanup. It did not validate native executable prices, corporate actions, certified calendars or PIT availability. Its detailed report and all three attempts remain private. `research_platform/validation.py` and its synthetic tests are included; `configs/phase5b2_benchmark.json` is a frozen proposal, not a launched study. No new historical prices were read during release validation.
