> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Phase 4B-2A baseline framework

This branch starts at Phase 4B-1.6 commit `844e01a484e851f30129169539351d49b22bc4cb`. B2-A runs a single-instrument development comparison on generated daily OHLCV. Its purpose is to verify the research protocol and accounting before an empirical comparison.

## 1. Architecture and data flow

[`baseline_research.py`](../../../studies/baseline_research.py) generates the local fixture, validates it and freezes a manifest before any candidate is scored. The command accepts no market-data, strategy or checkpoint input. It rejects a destination inside the sealed partition. Each run creates an exclusive directory; the completion receipt is written last. An interrupted run can leave a partial directory without a completion receipt.

1. Build a single fixed fold. The Validation signal range starts at bar `floor(.8*T)`. The Training signal range ends before the registered purge, which covers at least the two label-maturity bars. Both stop indices are exclusive. The final two bars carry no eligible forward label.
2. With default settings the feature normalization is 200 bars and the single-instrument VM normalization is 500 bars. The first scored Training signal is bar 698, after the nominal combined warm-up. The full causal prefix still initializes the indicators and VM. The last Training label endpoint is strictly before the first Validation signal. Compute both Training features and labels from the prefix ending at that label endpoint. Estimate Training annualization from Training opens.
3. Validate and meter candidate proposals. Score Training with the [fixed-fold worker](../../../model_core/engine.py#L366), including the existing IC gate and repetition penalty. The standalone benchmark freezes the correlation reference pool as empty for candidate scoring. The worker at the existing AlphaGPT entry point still passes its own pool adjustment.
4. Close the proposal budget before computing Validation features or running any account. Execute all eligible candidates and the four classical rules over the same Validation open range. Select the candidate with the highest net Validation account total return. The earlier attempt wins ties. Record failure counts and a null champion when applicable.

Close[t] determines the target executed at the next observed Open[t+1]. The proxy label is `log(Open[t+2] / Open[t+1])`. Validation starts fresh at Open[val_start+1] and liquidates at the available Open[val_end+1]. Neither the legacy OOS-gated evaluator nor a group loader runs. The code guard requires a single instrument, ordered disjoint scoring bounds and timestamps before the sealed cutoff.

## 2. Classical baselines

All rules use deterministic, fixed parameters. Targets are fractions of post-cost equity. Every rule starts from cash, consumes Close[t] signals at Open[t+1], pays the same single-side rate on traded notional, and liquidates at the final Validation open. The closing open takes precedence over a fresh signal.

| Strategy | Close rule | Position and transitions |
| --- | --- | --- |
| Cash | Always zero | Stays flat. There are no fills or fees. |
| Buy & Hold | Always one | Opens a fully invested long account at the first eligible open. Holds until terminal liquidation. |
| 20-bar Momentum | Close[t] > Close[t−20] | Long at weight 1 when true. Otherwise exit or stay in cash. The first 20 signals are cash. |
| 20-bar mean reversion | Close[t] < mean of Close[t−19] through Close[t] | Long at weight 1 when true. Otherwise exit or stay in cash. The first 19 signals are cash. |

The [four target rules](../../../studies/baseline_research.py#L165) are long/cash. Equality produces cash for both indicators. The symbolic arm uses the repository's thresholded `tanh` position sizing and defaults to long-only. The synthetic CLI can explicitly allow short positions in that arm, which changes the comparison policy and is recorded in the manifest.

## 3. Random Formula Search and fairness

Each proposal uses the existing eight-token sampler length, active vocabulary, operator arity and infection-chain mask. The proposal generator draws uniformly over the legal tokens at each step using a private seeded PRNG. It does not assign equal probability to every completed formula. The common evaluator checks token IDs, legal masks and final stack depth, then runs the existing StackVM. A constant or failed formula still consumes its allocated evaluation.

The manifest binds two caps, attempted proposals and unique syntactically valid formulas sent to Training scoring. The first cap reached ends proposals. Each invalid attempt consumes an attempt. A duplicate consumes an attempt and receives its cached Training feedback. It gets no additional evaluation or chance at selection. A successful Training candidate is eligible for exactly one Validation account evaluation. The comparison records:

- Attempts, syntax passes including duplicates, unique valid formulas, Training evaluations, and successful Training evaluations.
- Training and Validation failures, separately from syntax failures and duplicate attempts.
- Training proxy per evaluable attempt, Validation account results per eligible unique formula, and proposal, scoring and run times.

For a later comparison, preregister both caps and retain all attempt logs, including replays and rejections. Present results at the registered attempted cap and at the largest common attained unique-evaluation prefix within it. Report when a method falls short. Identical tokens are deduplicated. Algebraically or economically equivalent formulas can still be distinct proposals. Classical rules use no candidate budget.

## 4. AlphaGPT comparison interface

[`CandidateSource`](../../../studies/baseline_research.py#L73) has `propose()` and `observe(TrainingFeedback)`. Training feedback exposes only attempt number, status and reward. The source can propose based on previous Training feedback or stop early. The evaluator owns the budget, split, scorer, ledger, and Validation selection. The scripted-policy test exercises this interface without a model instance or gradient update.

AlphaGPT and ablations can later provide proposals and optional per-token entropy diagnostics through the same interface. Use the existing sampler masks and public model outputs. A future adapter must account for every policy/replay proposal and score request before it can participate in B2-B. In particular, the standalone empty-pool benchmark and AlphaGPT's history-dependent correlation adjustment have different contexts. Preregister the permitted Training-only pool and batching policy for matched comparisons, or label the adaptive Training policy as a separate treatment. The current optimizer and architecture retain their behavior.

Record raw entropy in nats, legal token count, and `ln(legal_token_count)` separately. The [diagnostic helper](../../../studies/baseline_research.py#L41) consumes detached logits. The existing differentiable Entropy Floor still has threshold 1.0. The reachable two-token mask has maximum entropy `ln(2) ≈ 0.693`. The uniform random baseline operates at its legal-support maximum at each step. The reported values are diagnostics and do not recalculate the loss.

## 5. Manifest and artifact schema

| Section | Contents |
| --- | --- |
| Identity and code | `single_instrument_baselines_v1`, run ID, output directory, Git commit, existing source hash, separate runner source hash, Python/NumPy/Pandas/PyTorch versions, CPU, architecture and Torch thread count |
| Data and fold | Synthetic OHLCV snapshot filename and exact SHA-256, instrument and timeframe, role, cutoff, UTC signal and execution boundaries, split indices, label formula, maturity and purge |
| Feature and search | Ordered feature/operator names, numerical semantics, feature/VM normalization windows, warm-up, dtype, independent data and proposal seeds, grammar, fixed length, dual budgets and diagnostics |
| Economics and selection | Commission and slippage percentages, their summed per-side decimal rate, shorting and exposure rules, terminal liquidation, frozen candidate scoring policy, ranking and tie-break |
| Output | `synthetic_ohlcv.csv`, `comparison.json`, optional versioned `strategy.json`, and `completed.json` with artifact digests |

The manifest, report, winner and completion receipt carry independent versions:

| Field | Default value |
| --- | --- |
| `vocab_version` | `v9217a2c0d91a`, derived from 65 features and 62 operators |
| `feature_semantics_version` | `recursive_ema_jump_warmup_v1` |
| `training_objective` | `approximate_log_pnl_v5_sign_safe_episodes_entropy` |
| `accounting_version` | `cash_units_v2` |

The winner validates through the shared strategy contract. The paired strategy and checkpoint tests reject a synthetic historical artifact with the current token order but missing or obsolete numerical provenance. The runner has no artifact import or resume path. Previous artifacts remain associated with their original revision.

## 6. Accounting and metric parity

All accounts use the same [cash/units ledger](../../../backtest_viz/engine.py#L131) and [metrics](../../../backtest_viz/metrics.py#L30). Costs include entry, drift trades, exits and liquidation. Percentage inputs convert once to a one-way decimal rate. Reported turnover is the sum of absolute units changes multiplied by the execution open and divided by initial equity, which is one. It measures actual notional even when the fee rate is zero. Exposure is the mean absolute weight over holding intervals, excluding the terminal flat mark. Trade count is completed directional episodes.

Validation reports include total return, elapsed-date CAGR, annualized Sharpe and Sortino, maximum drawdown against peak wealth including initial capital, turnover, total costs, trade count and exposure. The first risk-metric interval incorporates the opening cost. Existing zero-variance and no-downside conventions are preserved. Training Reward is a log-return proxy and is stored separately from Validation account metrics.

With opens `[500,100,120,90,99]` and targets `[1,1,0,1,1]`, the fixture buys at 100, holds over 120 and exits at 90. At 1% cost, initial units are `1/(1.01*100)`, traded notional is `190*units`, and final equity is `90*units*.99`. The test checks equity at every open and the cost, exposures and label sequence. Equivalent direct and symbolic positions produce bitwise identical cash, units, positions, fees and equity at zero and nonzero cost.

## 7. Synthetic and regression evidence

| Run | Passed | Failed | XFAIL | Skipped | Deselected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial focused B2-A selection | 13 | 0 | 0 | 0 | 0 |
| Final B2-A and relevant Phase 4B-1.6 regressions | 170 | 0 | 0 | 0 | 17 |

The final suite includes a four-candidate artifact run, a same-seed rerun with identical OHLCV bytes, formulas, rewards and account metrics, and Validation counterfactuals that alter both prices and timestamps. Tests put failure sentinels on the legacy evaluator, group loader/alignment, training, Parquet reads and sealed evaluation. A second set of tests rejects two instruments and cutoff-or-later bars before feature creation. The four-candidate CLI smoke reported four syntax passes, four unique Training evaluations, four Validation accounts and zero failed evaluations.

A direct comparison against the Phase 4B-1.6 worker source via `git show` reproduced all 24 single-instrument Train Reward, Validation proxy and IC combinations exactly. It used three Reward modes, float32/64, both shorting policies and an empty or nonempty correlation pool. The first harness attempt stopped on a mis-sized test pool. The rerun used the frozen Training width. The existing ledger, AlphaGPT architecture, entropy loss, and group loader source were unchanged. Compile-only and Git whitespace checks passed.

The 17 deselections cover 12 multi-symbol fold arithmetic cases, one multi-symbol activity case, two island cases, one group-alignment XFAIL, and one test that enters the optimizer loop. Legacy-evaluator suites, mixed-date CLI evaluation, real-market inputs, Final Holdout, and live integrations were outside the selection. Two existing FastAPI deprecation warnings appeared.

```bash
phase_python=$HOME/Quant-Lab/AlphaMaster/.venv/bin/python
export MPLCONFIGDIR=/private/tmp/alpha-b2a-mpl
export HYPOTHESIS_STORAGE_DIRECTORY=/private/tmp/alpha-b2a-hypothesis
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
"$phase_python" -m pytest -p no:cacheprovider -q -rxX --tb=short --hypothesis-seed=420 \
  tests/unit/test_baseline_research.py \
  tests/unit/test_phase4b16_golden_prefix.py tests/unit/test_phase4b16_math_and_provenance.py \
  tests/unit/test_phase4b15_correctness.py tests/unit/test_phase4b15_training_package.py \
  tests/unit/test_phase4b1_safety.py tests/unit/test_phase4b1_properties.py \
  tests/unit/test_research_accounting.py tests/unit/test_research_causality.py \
  tests/unit/test_strategy_data_file.py tests/unit/test_research_isolation.py::test_reject_dirty_data \
  tests/unit/test_research_isolation.py::test_ic_already_forward_and_fold_entry_cost \
  tests/smoke/test_config_fields.py tests/property/test_prop_features.py tests/property/test_prop_ops.py \
  --deselect tests/unit/test_research_causality.py::test_validation_cannot_change_replay_pools_or_restart_weights \
  --deselect tests/unit/test_phase4b15_correctness.py::test_group_timeline_alignment_preserves_the_old_grid_after_appending_bars \
  --deselect tests/unit/test_phase4b15_correctness.py::test_island_validation_rank_only_changes_reporting \
  --deselect tests/unit/test_phase4b15_correctness.py::test_multisymbol_activity_counts_same_magnitude_reversal \
  --deselect 'tests/unit/test_phase4b15_correctness.py::test_fold_score_matches_original_full_width_arithmetic[2-' \
  --deselect 'tests/unit/test_phase4b15_correctness.py::test_fold_score_matches_original_full_width_arithmetic[5-'

trial=$(mktemp -d /private/tmp/alpha-b2a-smoke.XXXXXX)
"$phase_python" baseline_research.py --output-dir "$trial" --run-id smoke --max-attempts 4 --max-unique 4
git diff --check
```

## 8. Limitations and readiness

The workflow is ready for owner review and deterministic synthetic reruns. Real-data ingestion, longer-horizon costs, and AlphaGPT adapters and training are **NOT VERIFIED**. The API prepares the adapter boundary. A full existing-model or ablation comparison needs additional instrumentation and approval. The independent group-timeline [strict XFAIL](../../../tests/unit/test_phase4b15_correctness.py#L228) remains open and excluded.

The single synthetic fold provides a development selection score, with selection bias from comparing candidates. No inference about AlphaGPT performance or significance follows. Daily synthetic bars are equally spaced and executable, so venue session gaps, adjustment, borrow and dividend treatment remain empirical protocol decisions. The warm-up is a declared policy using the feature and VM windows. Recursive inputs consume earlier history, while particular operator chains can have their own lookbacks. Artifact completion uses a receipt and exclusive writes. Crash/power-loss durability is **NOT VERIFIED**.

## 9. Proposed B2-B plan · REQUIRES APPROVAL

1. Approve one instrument, timeframe, data source, point-in-time adjustment policy and verified pre-sealed development partition. Record the development checksum and UTC Train and Validation boundaries before executing. Freeze gap, label maturity, warm-up, feature versions and cash-account policy. Audit missing and nontradeable opens. Keep the Final Holdout sealed.
2. Add a development-only adapter for that approved partition and sentinel tests for excluded roots and timestamps. Add AlphaGPT and individually approved ablation adapters. Verify Train-only feedback, budget accounting and frozen Validation traces with small synthetic calls before granting a real-data run. Preregister any correlation-pool treatment and how the adapters consume cached replay rewards.
3. Compare the four classical baselines, budget-matched random formula search and AlphaGPT using the same execution window, one-way costs and primary long-only policy. Start with a small explicitly approved pilot budget. Freeze attempt and unique-evaluation caps, paired seed list, comparison estimand and candidate selection rule before inspecting comparisons. Report wall-clock cost as a separate outcome.
4. For a subsequent study, propose at least ten predeclared paired seeds. Report per-seed paired net returns, Sharpe, drawdown and turnover versus random search and both active classical rules. Across-seed differences quantify algorithm variability on the same path. Use preregistered contiguous time blocks for uncertainty in returns, with a paired dependence-aware bootstrap and sensitivity to block length. Correct or clearly label comparisons across ablations. A selected Validation result is exploratory even with these intervals.
5. Stress costs at 0.5×, 1× and 2× the preregistered one-way rate with frozen candidates and identical execution opens. Distinguish robustness of a fixed candidate from reselecting under new costs. Report signal coverage, opportunity counts and costs charged. Review the evidence and lock a protocol before seeking any later holdout authorization.

B2-B execution is pending owner approval.
