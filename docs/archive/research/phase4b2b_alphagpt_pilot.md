> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Phase 4B-2B · AlphaGPT integration and controlled pilot

The pilot ran from `67bf884f39f1b679f076198b7545cae1e17e2941`, based on B2-A commit `565477bb683ea914571ed4e6057fb4b9277c2bb6`. It exercised one synthetic dataset and one AlphaGPT initialization on CPU. Both formula methods attempted eight proposals. Random Formula Search made eight unique Training scoring calls and AlphaGPT made six. The resulting performance is a pipeline check on one simulated price path.

## Preflight and chronological protocol

`single_instrument_alphagpt_pilot_v1` uses 1,600 daily bars generated with fixture seed 416. The 200-bar feature and 500-bar VM normalization windows require a combined 698 initially unscored bars. Each role retains the causal history it needs from bar zero. The starts for Selection Validation and Development Evaluation are floor(70% × bars) and floor(85% × bars). Signal stops are exclusive.

| Role | Signal indices | Effective signals | First signal UTC | Last signal UTC | Last label open UTC |
| --- | --- | ---: | --- | --- | --- |
| Training | [698, 1100) | 402 | 2011-11-30 | 2013-01-04 | 2013-01-06 |
| Selection Validation | [1120, 1340) | 220 | 2013-01-25 | 2013-09-01 | 2013-09-03 |
| Development Evaluation | [1360, 1598) | 238 | 2013-09-22 | 2014-05-17 | 2014-05-19 |

Close[t] sets the target for Open[t+1]. The Training label `log(Open[t+2] / Open[t+1])` matures two bars after the signal. The 20-signal purges are [1100, 1120) and [1340, 1360). Each preceding role's last maturity open lies in the first two bars of its purge. The remaining 18 bars separate the last open from the next scoring role. The last two bars, [1598, 1600), supply execution/mark opens with no mature forward labels of their own. The preflight records all boundaries in UTC and rejects timestamps on or after the sealed 2024-01-01 UTC boundary.

Before model initialization, preflight requires at least 256 Training, 100 Selection Validation, and 100 Development Evaluation signals. These are engineering minima for the pilot. The 1,000-bar B2-A fixture gives 82 Training signals under B2-A and zero under the B2-B split. The test rejects it before model initialization. The [B2-A protocol](phase4b2a_baseline_framework.md) remains `single_instrument_baselines_v1`. Its selected Validation metrics belong to that historical protocol.

1. **Training.** Build features and labels through bar 1101. Estimate Training annualization from Training opens only. Freeze the full installed Vocabulary before model creation. Both searches share one fixed-fold Training scorer, and all feedback to the sources consists of attempt number, status, and Training reward. Persist the optimizer state and attempt ledger before preparing Selection Validation.
2. **Selection Validation.** Build its prefix through bar 1341. Score each successful unique Training formula once with the net account ledger. Highest total return wins per method, with the earliest attempt breaking ties. Persist the champions, Training artifact hashes and scoring results. All metrics in this role are **selection-biased**. The plan fixes one initialization and two updates, with no search over checkpoints.
3. **Development Evaluation.** After writing the selection receipt, build its causal prefix through bar 1599. Run only the frozen symbolic champions and four registered classical rules. Evaluation receives the chosen token tuples and has no interface to the candidate sources or optimizer. A missing champion remains unavailable.

All evaluation accounts start from cash and liquidate at the last role open. All use the existing cash/units ledger, long/cash exposure in [0, 1], and a one-way cost of 0.03% of actual traded notional (0.02% commission and 0.01% slippage). The existing formula deadband and `tanh` sizing apply to fractional symbolic targets. Cash stays flat, Buy & Hold enters once, Momentum 20 goes long when the close exceeds its lag-20 close, and Mean Reversion 20 goes long below its trailing 20-bar SMA. Reported metrics include net return, elapsed-time CAGR, Sharpe, Sortino, maximum drawdown, traded notional, transaction costs, directional trade count, and exposure.

## AlphaGPT adapter and preregistered budget

[AlphaGPTCandidateSource](../../../studies/alphagpt_pilot.py) implements B2-A's `CandidateSource` contract. It uses the installed AlphaGPT transformer, constrained sampler, and the shared [REINFORCE update](../../../model_core/engine.py). The update retains the reward EMA and warm-up, fresh and replay policy loss, replay weight and decay, adaptive entropy bonus, differentiable Entropy Floor, AdamW, gradient clipping, and default LoRD. The PRNG starts at 42 for the model and replay, with a separate Random Formula Search PRNG also initialized at 42. Random Search draws uniformly from each legal token mask. Both generate eight-token formulas with the same installed token order.

| Resource or event | Preregistered rule |
| --- | --- |
| Attempted proposals | Cap of eight per symbolic method. Every sampled or replayed candidate occupies one slot. |
| Unique Training evaluations | Cap of eight per method. Each first-seen legal token tuple consumes one scoring call, including constant, failed and nonfinite results. |
| Invalid syntax | Count the attempt and record the reason with no Training scoring call. AlphaGPT's update uses the worker's invalid-reward convention of −5 if no finite reward is available. |
| Duplicate | Record the first attempt and cached Training result. A finite cached reward can feed the update. Reuse has zero new scoring calls and no new Selection Validation slot. |
| AlphaGPT batches | At most two AdamW steps, batch size four, with three policy draws and one teacher-forced replay slot. Admit a batch only when all four attempts and up to three new scoring calls fit. Admitted replay can finish the batch at the unique cap using the cache. |
| Elite Replay | First batch copies a sampled formula while the heap is empty. Later draws come from the Training-reward-ranked elite heap using the existing age decay. Each replay earns its own likelihood evaluation and attempt row. |
| Training objective and correlation | Both methods use the Phase 4B-1.6 `ftmo` fixed-fold Training reward with its sign-safe IC gate and repetition penalty. The primary comparison fixes the identical empty Training reference pool, as in B2-A. The historical adaptive Training correlation pool belongs to a separately labelled, unexecuted ablation. A changing pool would require registering how scorer context affects cache keys and charging any recomputations. |
| Compute accounting | Record wall and process CPU seconds per arm, with initialization and shared feature/label prep reported separately. Sampling time for a batch is charged on its first proposal. Record actual Training calls, replay likelihood evaluations, optimizer steps and gradient norms. |

The adapter's cap is below the default entropy-restart window. Historical online Validation reporting and its distribution probe are outside this pilot. The training architecture and objective versions are carried in the manifest. The pilot fixes the reference pool and the budget before scoring.

## Synthetic pilot results

| Realized count | Random Formula Search | AlphaGPT |
| --- | ---: | ---: |
| Attempted proposals | 8 | 8 |
| Unique Training calls / successful Training calls | 8 / 8 | 6 / 6 |
| Invalid attempts / duplicate attempts | 0 / 0 | 0 / 2 |
| Bootstrap replays / elite replays | 0 / 0 | 1 / 1 |
| Replay likelihood evaluations / replay Training calls | 0 / 0 | 2 / 0 |
| Cached Training rewards reused | 0 | 2 |
| Selection Validation account evaluations / failures | 8 / 0 | 6 / 0 |
| Actual AdamW updates | 0 | 2 |
| Training search wall / CPU seconds | 0.028 / 0.025 | 0.157 / 0.140 |

Attempt parity was verified. Realized Training scoring counts and compute differed. AlphaGPT replayed the reward of attempt 1 at attempts 4 and 8. The initial optimizer state had no moments. The final checkpoint contained 35 AdamW parameter states at step 2, and 35 model tensors changed. Both pre-clip gradient norms were finite and positive. Shared Training prep took 0.253 wall seconds. Selection Validation took 0.308 seconds, Development Evaluation 0.306 seconds, and the measured run 1.923 wall seconds and 1.615 process CPU seconds.

| AdamW step | Mean Training reward | Pre-clip gradient norm | Mean entropy (nats) | Mean reachable upper bound (nats) |
| --- | ---: | ---: | ---: | ---: |
| 1 | −1.2274 | 66.4334 | 3.9398 | 4.1088 |
| 2 | −0.4363 | 39.4798 | 3.8551 | 4.0177 |

Each decision records legal token count, raw entropy, and the reachable maximum `ln(legal_token_count)`. AlphaGPT observed support sizes from 2 to 127, with maxima ranging from 0.6931 to 4.8442 nats. The floor remains 1.0 and operates on batch mean entropy. The hinge contribution was zero for both pilot batches. A support-aware target would be a separate ablation.

| Formula method | Selected attempt | Selection Validation return (selection-biased) |
| --- | ---: | ---: |
| Random Formula Search | 1 | +21.71% |
| AlphaGPT | 5 | +4.70% |

### Independent Development Evaluation

All six accounts used opens from 2013-09-23 through 2014-05-19 UTC. Drawdown is a positive loss magnitude. Turnover and costs are measured against starting equity.

| Method | Net return | CAGR | Sharpe | Sortino | Max drawdown | Turnover | Costs | Trades | Exposure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cash | 0.00% | 0.00% | 0.00 | 0.00 | 0.00% | 0.00× | 0.000% | 0 | 0.00% |
| Buy & Hold | −26.22% | −37.30% | −1.78 | −2.36 | 29.99% | 1.74× | 0.052% | 1 | 100.00% |
| Momentum 20 | −21.70% | −31.30% | −2.93 | −3.33 | 21.70% | 18.87× | 0.566% | 11 | 26.05% |
| Mean Reversion 20 | −3.64% | −5.53% | −0.17 | −0.24 | 13.81% | 34.44× | 1.033% | 17 | 66.81% |
| Random Formula Search | −11.64% | −17.30% | −3.13 | −3.59 | 13.08% | 31.31× | 0.939% | 39 | 15.55% |
| AlphaGPT | −19.93% | −28.90% | −2.97 | −3.50 | 20.68% | 50.62× | 1.519% | 37 | 31.55% |

## Reproducibility and artifacts

The pilot ran with Python 3.11.18, PyTorch 2.15.0, NumPy 2.4.6, and Pandas 3.1.1 on arm64 macOS, with deterministic Torch operations and one intra-op CPU thread. The manifest records both runner digests, the versioned source hash, exact UTC split and maturity indices, seeds, ordered Vocabulary, optimizer defaults, scoring objective and execution policy.

| Identifier | Value |
| --- | --- |
| Protocol | `single_instrument_alphagpt_pilot_v1` |
| Vocabulary | `v9217a2c0d91a` (65 features, 62 operators) |
| Feature semantics | `recursive_ema_jump_warmup_v1` |
| Training objective | `approximate_log_pnl_v5_sign_safe_episodes_entropy` |
| Accounting | `cash_units_v2` |
| Code SHA-256 | `be459c1c12d7641aec3e71e983aebd5fb298a723b72bf667b8788ac173b4f406` |
| Synthetic OHLCV SHA-256 | `dd0074063757794bbf559b123d73db5dacb0973f31284227ff7d3e497530a082` |
| Manifest SHA-256 | `bdcb235d4949af81a9852414f1ca53e71ab92c8660d52cbf44d19c512016de65` |
| Frozen selection SHA-256 | `9af80f5644c4a5e7508a0414594eaa339facd49e403453c9df780b0937d372e8` |
| Comparison SHA-256 | `3ebd85c6d2af8a244a2ea3ff0db47ad1bc4ba4c4e469b3754b1ea26192f00bd6` |

The run directory is `research_runs/phase4b2b/synthetic_416_seed42` in the B2-B worktree. `initial_state.pt` and `trained_state.pt` preserve CPU weights, AdamW state, Torch RNG before and after initialization/training, both proposal/replay Python RNG states, and the Training elite heap and EMA state. `training.json` contains the metered attempts. `selection.json` binds the Training artifacts to the champions, and `comparison.json` binds the independent results to the selection digest. `completed.json` was written last, and all seven file digests and both checkpoints were verified. Output paths are exclusive and the pilot has no import or resume path.

The command below reproduces the pilot from the recorded implementation commit in a fresh worktree. Use a fresh run ID in an existing worktree.

```bash
phase_python=$HOME/Quant-Lab/AlphaMaster/.venv/bin/python
export MPLCONFIGDIR=/private/tmp/alpha-b2b-mpl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$phase_python" alphagpt_pilot.py --preflight
"$phase_python" alphagpt_pilot.py --output-dir research_runs/phase4b2b --run-id synthetic_416_seed42
```

### Leakage, budget and ledger tests

The [B2-B tests](../../../tests/unit/test_alphagpt_pilot.py) exercise actual AlphaGPT forward and backward with optimizer and LoRD mutations stubbed. They verify the ordered Vocabulary and legal masks, the responsiveness of gradients to changed Training rewards, the private RNG, and the shared empty pool. Selection Validation and Development Evaluation prices and timestamps are perturbed. Training traces, RNG and gradients remain identical, and the Development perturbation leaves every Selection Validation result and champion identical. Budget tests exercise invalids, duplicates, failed scoring, cached replay at the unique cap, batch admission and the independent optimizer step cap. Account tests verify identical metrics for identical weights with and without costs. B2-A tests also reconcile cash, units, position, fees and equity.

### B2-A and B1.6 regression counts

| Test run | Passed | Failed | Skipped | XFAIL | Deselected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial focused B2-B and B2-A | 28 | 0 | 0 | 0 | 0 |
| B2-B after final manifest and replay accounting changes | 14 | 0 | 0 | 0 | 0 |
| Additional optimizer-cap case | 1 | 0 | 0 | 0 | 0 |
| B1.6 and B2-A dependency regression selection | 226 | 0 | 0 | 0 | 17 |
| Historical restart/Validation isolation test, with AdamW updates stubbed | 1 | 0 | 0 | 0 | 0 |

There were 256 distinct passing cases, including 14 B2-A and 15 B2-B cases. The dependency selection included the B1.6 golden prefix, mathematical and provenance tests, fixed-fold and accounting regressions, pool tests, property tests, and synthetic isolation sentinels. Seventeen cases were deselected in that run. The historical restart check was covered separately with a gradient recorder in place of AdamW updates. The remaining deselections are group alignment, group arithmetic and island cases. The dependency run reported two existing FastAPI deprecation warnings. Source compilation, Git whitespace checks and the preflight-only CLI also passed.

```bash
export HYPOTHESIS_STORAGE_DIRECTORY=/private/tmp/alpha-b2b-hypothesis TQDM_DISABLE=1
"$phase_python" -m pytest -p no:cacheprovider -q --tb=short \
  tests/unit/test_alphagpt_pilot.py tests/unit/test_baseline_research.py

"$phase_python" -m pytest -p no:cacheprovider -q -rxX --tb=short --hypothesis-seed=420 \
  tests/unit/test_phase4b16_golden_prefix.py tests/unit/test_phase4b16_math_and_provenance.py \
  tests/unit/test_phase4b15_correctness.py tests/unit/test_phase4b15_training_package.py \
  tests/unit/test_phase4b1_safety.py tests/unit/test_phase4b1_properties.py \
  tests/unit/test_research_accounting.py tests/unit/test_research_causality.py tests/unit/test_strategy_data_file.py \
  tests/unit/test_e2e_pipeline.py tests/unit/test_parquet_filename.py tests/unit/test_backtest.py::test_default_cost_rate \
  tests/unit/test_factor_pool.py tests/unit/test_walk_forward_gap.py \
  tests/unit/test_research_isolation.py::test_reject_dirty_data \
  tests/unit/test_research_isolation.py::test_holdout_rejected_before_features_or_gradient \
  tests/unit/test_research_isolation.py::test_ordinary_backtest_cannot_expose_unsealed_holdout \
  tests/unit/test_research_isolation.py::test_ic_already_forward_and_fold_entry_cost \
  tests/unit/test_research_web_training.py::test_web_training_uses_new_artifact_directory_and_progress \
  tests/smoke/test_config_fields.py tests/property/test_prop_features.py tests/property/test_prop_ops.py \
  --deselect tests/unit/test_research_causality.py::test_validation_cannot_change_replay_pools_or_restart_weights \
  --deselect tests/unit/test_phase4b15_correctness.py::test_group_timeline_alignment_preserves_the_old_grid_after_appending_bars \
  --deselect tests/unit/test_phase4b15_correctness.py::test_island_validation_rank_only_changes_reporting \
  --deselect tests/unit/test_phase4b15_correctness.py::test_multisymbol_activity_counts_same_magnitude_reversal \
  --deselect 'tests/unit/test_phase4b15_correctness.py::test_fold_score_matches_original_full_width_arithmetic[2-' \
  --deselect 'tests/unit/test_phase4b15_correctness.py::test_fold_score_matches_original_full_width_arithmetic[5-'
```

## Limitations and scope

Two optimizer steps on one simulated market path establish end-to-end operation. Profitability, algorithm superiority, live execution costs and cross-platform bitwise reproducibility remain untested. The pilot handles one instrument and one process. The chronological counts reflect eligible signals, which can be dependent through overlapping features and formulas. Initial normalization uses the published windows and the full causal prefix. Individual operator chains can still have longer transients. The model effort and realized unique budgets differ. The inspection compares only frozen formulas and cannot establish that a later checkpoint would generate similar formulas.

The sealed Final Holdout stayed isolated. Real-market training, model and hyperparameter search, historical artifact replacement, adaptive-pool or support-aware entropy ablations, the legacy OOS-gated evaluator, multi-instrument alignment, and live trading were outside the executed scope.

## Proposed SPY development experiment · approval required

1. **Source.** Approve an owner-supplied, read-only SPY daily export from Massive Stocks Custom Bars with `adjusted=false` covering 2004-01-01 through 2023-12-31. Require licensed coverage, ticker and exchange identity, delivery date and vendor request IDs, raw export SHA-256, corporate-action evidence, a versioned US exchange-session calendar, and a checksum of the canonical pre-cutoff development file. Verify sample aggregate opens against regular-session opening prints and record that aggregate opens are execution proxies. Reconcile every expected session, timestamp conversion, publication timing and revision policy. Reject missing or non-tradeable opens and unresolved split events in preflight. The primary ledger measures price return and excludes cash dividends and interest. [Massive Custom Bars](https://massive.com/docs/rest/stocks/aggregates/custom-bars) · [Massive adjustment policy](https://massive.com/knowledge-base/article/is-massives-stock-data-adjusted-for-splits-or-dividends)
2. **Partitions.** Stage only the pre-cutoff single-instrument file with a custodian. Use exchange session dates mapped to UTC. Training starts after the full causal warm-up in the 2004 prefix and closes 20 sessions before the first eligible 2018 session. Selection Validation starts at the first eligible 2018 session and closes 20 sessions before the first eligible 2021 session. Development Evaluation starts at the first eligible 2021 session and ends within December 2023, with the last two observations reserved for maturity. Require at least 4,500 daily bars, 2,000 eligible Training signals and 600 eligible signals per later role. Freeze exact UTC boundaries and cut-specific digests before search. Limit supervised feature selection to Training if any is approved. The existing 2024-01-01 seal stays outside the study. Earlier repository SPY work makes this a historical development comparison. Genuine prospective evidence requires a separately sealed post-freeze interval.
3. **Compute and ranking.** Preregister ten paired initial seeds 42–51. Cap each method at 256 proposals and 256 unique Training calls per seed. Cap AlphaGPT at eight CPU AdamW steps in batches of 32 (24 fresh, eight replay), with the fixed-empty pool and existing objective. Use one CPU worker with one Torch intra-op thread. Allow at most 30 wall minutes and 1,800 process CPU seconds per pair and five hours of each clock for the study, including preparation and evaluation. Stop and log incomplete pairs at the first limit. Freeze the fixed-attempt and common attained unique-evaluation prefixes in Training, select each champion on Selection Validation, and bind every winning formula before opening Development Evaluation. Keep proposal, replay, call and compute counts for both estimands. A new guarded loader and separate versioned runner require approval.
4. **Analysis.** Use paired net Development Evaluation return differences at the common unique-evaluation prefix as the primary comparison. Report the fixed-attempt results, drawdown, Sharpe and turnover as additional outcomes. Preserve the 3-basis-point one-way cost as primary and evaluate frozen formulas at 1.5 and 6 basis points as a preregistered sensitivity. Report incomplete pairs and per-seed results. Use a paired contiguous-time-block bootstrap for dependence along the single market path and show seed variation as search variability. Any pool ablation needs its own preregistration. The development report ends before any Final Holdout decision.

Owner approval is requested for the source, partition and compute plan before acquiring or running on real data.
