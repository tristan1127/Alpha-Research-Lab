> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Phase 4B-1.6 mathematical corrections

Scope starts at Phase 4B-1.5 commit `20e7ab0931f8cf0bf4dc32593a7d133d018b3a19`. Phase 4A and Phase 4B-1 remain in the branch history. This review implements the four approved mathematical corrections and records their provenance.

## 1. Sign-safe Reward gates

| Gate | Location | Multiplier, with existing coefficients |
| --- | --- | --- |
| IC | [engine.py:510](../../../model_core/engine.py#L510) | `1.15` when IC > threshold, `0.75` when IC < −threshold, identity otherwise |
| Correlation | [engine.py:580](../../../model_core/engine.py#L580) | `0.8` when correlation exceeds the configured threshold, identity otherwise |
| Fixed-fold Validation Sortino | [backtest.py:462](../../../model_core/backtest.py#L462) | `max(0.1, 0.5 + 0.4S)` for `S ≤ 0`, `min(1.2, 1 + 0.1S)` for `S > 0` |

The old score was `mR` on both sides of zero, so a smaller multiplier improved a negative score. The new [shared gate](../../../model_core/backtest.py#L41) evaluates `R + (m − 1)|R|` in piecewise form. For `R ≥ 0` it uses the original `mR` multiply. For `R < 0` it uses `(2 − m)R`. With `0 < m < 2`, both slopes in `R` are strictly positive, and the slope in `m` is `|R|`. Zero stays zero. Nonfinite and out-of-range multipliers are rejected at the gate.

| Input | Old score | New score |
| --- | ---: | ---: |
| `R = −2`, negative IC, `m = 0.75` | −1.50 | −2.50 |
| `R = −2`, positive IC, `m = 1.15` | −2.30 | −1.70 |
| `R = −2`, correlation penalty, `m = 0.8` | −1.60 | −2.40 |
| `R = −2`, Validation Sortino `S = −1, 0, 1` | −0.20, −1.00, −2.20 | −3.80, −3.00, −1.80 |
| `R = +2`, correlation penalty, `m = 0.8` | 1.60 | 1.60 |

The original three gate counterexamples now pass for all three score signs. Tests check both monotonicity axes, exact positive-side float32/64 arithmetic, and multiplier bounds. The fixed-fold test keeps its zero-tolerance comparison with independent full-width cost arithmetic and uses the approved signed branch in its score reference. REINFORCE advantage, EMA baseline, replay weighting and the Train/Validation feedback boundary retain the Phase 4B-1.5 rules.

[Legacy `MT5Backtest.evaluate`](../../../model_core/backtest.py#L647) still applies `mR` to a Train score using the 20% OOS tail. A deterministic stub with `R = −2` and `S = −1` returned approximately `−0.2`. It shares the approved activity implementation through `_multi_objective`. Retirement, isolation or a separate correction for the legacy gate **requires approval** before using that evaluator for research selection.

## 2. Continuous-position activity

[Backtest activity](../../../model_core/backtest.py#L48) uses the sign of the target *after* the existing exposure threshold. The prior frequency calculation truncated fractional weights toward zero with `int(position)`. The prior multi-symbol count thresholded changes in absolute magnitude, which counted some resizes and missed equal-magnitude reversals.

- An entry moves from flat into an exposure or crosses to the opposite sign. An exit moves into flat or crosses to the opposite sign. A reversal contributes both. A resize changes magnitude within the same nonzero sign.
- [Holding duration and frequency](../../../model_core/backtest.py#L319) use contiguous nonzero sign runs, including any open exposure at the left edge. [Multi-symbol consistency](../../../model_core/backtest.py#L604) counts entries observed between adjacent bars inside its window, preserving its existing left-edge convention.
- [Turnover](../../../model_core/backtest.py#L451) remains `|w[t] − w[t−1]|`. The hold-quality and frequency coefficients, fold resets, turnover penalty, fee rate and cash/units ledger retain their existing definitions.

At weights `[0, .5, .75, 0, −.25, .5, −.5, 0]`, zero-based entries are `[1, 4, 5, 6]`, exits are `[3, 5, 6, 7]`, reversals are `[5, 6]`, and the resize is at `2`. Turnover is `4.0` and one-way cost at rate `.125` totals `.5`. The [per-bar reconciliation fixture](../../../tests/unit/test_phase4b15_correctness.py#L162) verifies all masks and costs. The [next-open cash ledger fixture](../../../tests/unit/test_phase4b1_properties.py#L98) separately reconciles rebalances and reversal.

## 3. EMA and JUMP prefix semantics

[Feature EMA](../../../model_core/features.py#L225) now uses the [same recursive implementation as EMA operators](../../../model_core/ops.py#L144). Previously the feature helper switched from recurrence to a truncated convolution at `2⌈−log(10⁻⁶)/−log(1−α)⌉` bars, changing existing values after an append across the cutoff. The new recurrence is seeded with `e[0] = x[0]` and uses `e[t] = αx[t] + (1−α)e[t−1]`, `α = 2/(span+1)`, for every supported length. This uses sequential accumulation for long histories. Runtime impact on real data **NOT VERIFIED**.

[JUMP](../../../model_core/ops.py#L43) keeps the expanding mean/variance and `tanh(z − 1.5)`. The first five available output values are zero, including sequences with at most five bars. The shape remains `[N,T]`. DELAY4 carries forward the bounded padding implementation from Phase 4B-1.5.

[Golden tests](../../../tests/unit/test_phase4b16_golden_prefix.py) were written and run before editing production. For span 26, the exact fractional start at prices `[3,1,6,2,…]` is `[3,77/27,2249/729,59141/19683,…]`. The tail has a closed form approaching 7. The tests compare 359, 360 and 361 bars across the former cutoff and also check lengths 1, 4 and 800. JUMP uses independent prefix statistics for a ramp over lengths 1–8. The existing future-perturbation test changes values at fixed total length and verifies the earlier prefixes.

## 4. Differentiable Entropy Floor

[Loss assembly](../../../model_core/engine.py#L957) remains `policy_loss − c(H)H + floor_loss`, with the existing coefficient based on the detached entropy value. The prior floor value used `λ max(0, τ−H.item())` and contributed zero gradient. The [new floor](../../../model_core/engine.py#L463) uses `λ relu(τ−H)`. Its derivative with respect to mean entropy is `−5` below the existing threshold of `1.0` and zero at and above it (PyTorch's ReLU convention at the kink). At `H=.75`, both versions contribute `1.25` to loss, and only the new floor changes the gradient. Tests cover the value, derivative, logits gradients relative to the original bonus, finite near-saturated logits, and exact numerical saturation.

The constrained sampler can legally reach a last-step stack depth of three after `RET RET RET ADD RET RET ADD`. The remaining mask allows `GATE` and `IF_GT`. Thus `H_max = ln(2) ≈ 0.693147 < 1.0` for that decision. For fixed support of size `K`, the available entropy is at most `ln(K)`; the upper bound for a fixed collection of masks is the mean of those `ln(K)` values. On a support where the hinge is always active, its gradient still maximizes achievable entropy. The constant residual `λ(τ−ln K)` cannot be eliminated by redistributing probability over that support. At uniform legal logits the entropy gradient is zero. The configured target is retained as a regularization threshold. Support-aware normalization or a different target **requires approval**, and actual search entropy distributions are **NOT VERIFIED**.

## 5. Provenance and compatibility

| Field | Value | Meaning |
| --- | --- | --- |
| `vocab_version` | Derived from the ordered token names, `v9217a2c0d91a` with the default 127 tokens | Existing feature/operator order and token IDs |
| `feature_semantics_version` | `recursive_ema_jump_warmup_v1` | Feature EMA and JUMP numerical conventions |
| `training_objective` | `approximate_log_pnl_v5_sign_safe_episodes_entropy` | Fixed-fold scores, activity counters and differentiable floor |
| `accounting_version` | `cash_units_v2` | Existing cash/units accounting and metric definitions |

[Version definitions](../../../model_core/versions.py) and [shared artifact validation](../../../model_core/vocab.py#L179) keep these identifiers independent. New strategies and checkpoints record all four, including engine, island, CLI and Web export paths. The checkpoint loader checks these fields before applying model or replay state. PT/ZIP import and strategy inspection share the same verification. The Web training marker supports isolated run provenance. The research CLI records versions in its run config, completed receipt, frozen candidate and account report. [`checked_run`](../../../research.py#L197) checks versions and the existing digests before the evaluation entry points read market data. Ordinary exploratory reports record the feature, vocabulary and accounting context plus the current training objective. Legacy diagnostic reports retain their own reporting semantics.

Missing or mismatched identifiers reject automatic migration, even if a historical artifact's vocabulary is valid. An old formula may produce different values and an old checkpoint may encode the older training objective. Preserve the original artifact and use its pinned code revision to inspect or reproduce it. Retagging a historical formula or checkpoint as current requires provenance and a separate decision. Report/score comparisons across versions need explicit labeling. No historical artifact was rewritten during this phase.

## 6. Offline verification

| Run | Passed | Failed | Strict XFAIL | XPASS | Skipped | Deselected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Golden tests against base before production edits | 3 | 11 | 0 | 0 | 0 | 0 |
| First four-file focused run | 85 | 0 | 1 | 0 | 0 | 0 |
| Seeded Phase 4B-1 / 4B-1.5 regression selection plus final new tests | 257 | 0 | 1 | 0 | 0 | 1 |

The golden run failed six EMA and five JUMP cases. All passed in the regression suite. Eight previous strict XFAIL cases now run as normal assertions. They cover three score gates, two activity counters, EMA, JUMP and the entropy gradient. The [group alignment case](../../../tests/unit/test_phase4b15_correctness.py#L228) remains strict XFAIL. Two FastAPI `on_event` deprecation warnings occurred during the Web package tests.

The explicit deselection enters `AlphaEngine.train()` even with mocked updates. Other training, full CLI experiment, Final Holdout, network and live integrations were outside the selection. Real training and downstream model comparisons are **NOT VERIFIED**. No market data, Final Holdout, live service or prior experiment artifact was used.

Additional seeded float32/64 comparisons loaded the relevant Phase 4B-1.5 source via `git show` and ran it beside the current code. All 32 valid EMA operator, JUMP and DELAY4 cases, eight fold position/turnover/turnover-penalty cases, and six short feature EMA cases matched bit for bit. Two comparison harness attempts stopped on module setup or arguments before the successful comparison. The architecture, VM, group data manager, signal threshold code and account ledger were also checked by Git diff.

The golden command was `env PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider -q --tb=no tests/unit/test_phase4b16_golden_prefix.py`. The focused command was `python -m pytest -p no:cacheprovider -q -rxX --tb=short tests/unit/test_phase4b16_golden_prefix.py tests/unit/test_phase4b16_math_and_provenance.py tests/unit/test_phase4b1_properties.py tests/unit/test_phase4b15_correctness.py`.

```bash
export MPLCONFIGDIR=/private/tmp/alpha-phase4b16-mpl
export HYPOTHESIS_STORAGE_DIRECTORY=/private/tmp/alpha-phase4b16-hypothesis
export TQDM_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
python -m pytest -p no:cacheprovider -q -rxX --tb=short --hypothesis-seed=416 \
  tests/unit/test_phase4b16_golden_prefix.py tests/unit/test_phase4b16_math_and_provenance.py \
  tests/unit/test_phase4b15_correctness.py tests/unit/test_phase4b15_training_package.py \
  tests/unit/test_phase4b1_safety.py tests/unit/test_phase4b1_properties.py \
  tests/unit/test_strategy_data_file.py tests/unit/test_e2e_pipeline.py \
  tests/unit/test_research_accounting.py tests/unit/test_research_causality.py \
  tests/unit/test_data_manager.py tests/unit/test_parquet_filename.py tests/unit/test_backtest.py \
  tests/unit/test_factor_pool.py tests/unit/test_walk_forward_gap.py tests/unit/test_runner.py \
  tests/unit/test_research_isolation.py::test_reject_dirty_data \
  tests/unit/test_research_isolation.py::test_ordinary_backtest_cannot_expose_unsealed_holdout \
  tests/unit/test_research_isolation.py::test_ic_already_forward_and_fold_entry_cost \
  tests/unit/test_research_web_training.py::test_web_training_uses_new_artifact_directory_and_progress \
  tests/property/test_prop_features.py tests/property/test_prop_ops.py \
  tests/property/test_backtest_props.py tests/smoke/test_config_fields.py \
  --deselect tests/unit/test_research_causality.py::test_validation_cannot_change_replay_pools_or_restart_weights
```

Python source syntax was checked by compiling each changed or added Python source with `compile(..., 'exec')`, avoiding imports and bytecode writes. `git diff --check` and the staged diff check cover whitespace and conflict markers.

## 7. Group alignment design and Phase 4B-2 readiness

**REQUIRES APPROVAL.** The [group loader](../../../data_pipeline/data_manager.py#L186) picks a timestamp intersection when the full sample reaches `MIN_BARS`, otherwise it uses union with forward-fill and initial zeros. With `MIN_BARS=3`, instruments A at `[1,2,3]` and B at `[2,3,4]` yield union `[1,2,3,4]`. Adding a common bar at `5` switches to intersection `[2,3,5]` and removes historical rows `1` and `4`.

Proposed contract:

1. Freeze the universe definition, observation timestamps, venue calendars, symbol mappings and data versions in the study manifest. At each cutoff use only instrument membership known then, with effective listing and exit dates. An instrument first eligible at time 5 must have no membership before time 5.
2. Map per-instrument sessions and real bar timestamps to UTC with the exchange timezone and calendar version recorded. Build the grid by a declared calendar rule independent of realized overlap or input length. Track membership, bar-observed, feature-eligible and execution-eligible masks separately.
3. Keep true OHLCV and quote presence distinct from marks. Missing sessions or quotes invalidate new fills and any features requiring genuine bars. A mark may carry the last observed price only under an explicit staleness limit and must remain flagged as a mark. Leading bars stay missing. Never impute market opens, extrema, volume, labels, universe membership or execution eligibility.
4. Resolve a signal at Close[t] against the instrument's next scheduled Open[t+1]. Use genuine openings at both endpoints for the corresponding Open[t+1]→Open[t+2] label. If A has a planned opening at time 3 with no quote, mask that fill and label even if A's next observed opening is at time 4. An exchange-scheduled closure can move the next eligible open under the recorded calendar. Choose an explicit no-trade or cancellation rule for missing quotes and expose coverage in the report.
5. Require tests for appends, future listing/delisting, changes in overlap, stale marks, DST boundaries, missing execution quotes and train/validation cuts. Appending future data or future-effective membership must preserve past membership, grid, features, valid labels whose endpoints are already known and Train Reward within the same fixed bounds.

The synthetic checks support owner review of the single-instrument path. Phase 4B-2 execution remains pending review, a frozen development protocol, and a decision on the legacy evaluator. Grouped comparisons also depend on approval and implementation of the alignment contract. The proposed study should register classical baselines, budget-matched random formula search, AlphaGPT ablation and cost stress tests. Record seed, split/gap, data and code hashes, the four version identifiers, search budget, fee/slippage grid and selection rules. Keep supervised pruning training-only and define the comparison estimand and cost model before running. Group alignment and actual model comparisons remain **NOT VERIFIED**. The Final Holdout remains sealed.
