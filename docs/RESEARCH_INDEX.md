# 研究索引

当前研究基线是 Phase 4B-2H，结果提交 `a90139f`，执行提交 `2bcd8c6`，CRSP V2 与前瞻接口提交 `155c78d`。历史报告保留原件。以下归档包均位于 `~/QuantData/Alpha-Research-Lab/archive/`，日常报告位于同级 `results/`。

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
