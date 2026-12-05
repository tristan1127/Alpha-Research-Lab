> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# First real SPY development experiment · Phase 4B-2C

**Outcome.** Tier B preflight passed and all ten paired seeds completed. At the common unique Training-evaluation prefix and three basis points one-way, mean net Development Evaluation return was **1.35% for AlphaGPT** and **2.83% for Random Formula Search**. The mean paired difference, calculated before rounding, was **-1.47 percentage points**. The dependence-aware 95% block interval was **-10.02 to +7.15 pp**.

This experiment did not establish a reproducible AlphaGPT advantage. The paired time-block interval included zero.

## Source, authorization and study isolation

On 2026-11-25 Singapore time, the owner confirmed through the supplied execution brief that institutional CRSP access permits this private, noncommercial academic study and local model training. The approved bundle preserves the statement and the brief's checksum. The evidence is an owner confirmation. Independent written institutional verification was unavailable.

The source is the owner-provided WRDS CRSP Annual Update, Stock Version 2 (CIZ), Daily Stock File for SPY PERMNO 84398. The exact annual release is explicitly unknown. The hash-pinned export and CIZ format identify the available snapshot. Intake schema `spy_crsp_exploratory_bundle_v3` permits the documented unknown release in CRSP Tier B. Tier A still requires verified release and independent evidence. The earlier staged bundle and original ZIP digests matched. The registered March 2006 window avoids the January 26, 2006 unresolved low-print anomaly identified during intake.

| Item | Value |
| --- | --- |
| Research baseline | `384c2f97252d24c47b2eabe0d8b1855b9474a2bd` |
| Executed revision | `f654fadf146a7719c1b669cfe80e1ac123c3baeb` |
| Run ID | `spy_crsp_tier_b_20261125_v1` |
| Protocol | `spy_development_v2` |
| Vocabulary | `v9217a2c0d91a` |
| Feature semantics | `recursive_ema_jump_warmup_v1` |
| Training objective | `approximate_log_pnl_v5_sign_safe_episodes_entropy` |
| Accounting | `cash_units_v2` |
| Archive SHA-256 | `2738ccf1c1c684c37af0d245bb26c98b6c56be3599fcef8c973e240a72e37694` |
| Original CSV SHA-256 | `67831dcc0ee4061ae788dcb94baec3fdbf94a2f3592fcc8751156f4501988df8` |
| Approved bundle SHA-256 | `10625cc953616059692a8174957ced87e0daa23f8e09dccf72ba18d51686d641` |
| Canonical market frame SHA-256 | `29d9f8938994818d5d544eccc96ac95e1c77b7b672ed36edc46b648f8b9a096c` |
| Read-only preflight SHA-256 | `3a39b0e007139662853fd67abf62eabc5c8af4b7be0e1304364f43c90e5331b5` |
| Experiment manifest SHA-256 | `b67110c70af807ed6821f07a626b96122f31cd74e3e05b94ce3675b55fab863b` |
| Frozen cohort SHA-256 | `b7d7ff5bc8d5c5cf337f37b19cbe3c510ad3e98e855e4df8940d2c4eae5fcd2e` |
| Study result SHA-256 | `b6d8c11bc236ede8750f2838a3f2f7eeb5a504b8b8a89c9634728232fd719a87` |

The data include 4,485 sessions from 2006-03-08 through 2023-12-29. Training uses the 698-bar causal warm-up, followed by 2,258 eligible signals. Two 20-session purges and two-bar label maturity were preserved. The run uses scheduled UTC session openings as time labels. Final Holdout from 2024 onward stayed sealed.

| Role | First signal | Last signal | Eligible signals | Final maturity open (UTC) |
| --- | --- | --- | --- | --- |
| Training | 2008-12-12 | 2017-11-30 | 2258 | 2017-12-04T14:30:00+00:00 |
| Selection Validation | 2018-01-02 | 2020-12-02 | 736 | 2020-12-04T14:30:00+00:00 |
| Development Evaluation | 2021-01-04 | 2023-12-27 | 751 | 2023-12-29T14:30:00+00:00 |

The primary comparison selects candidates from the first K distinct Training-scoring calls in each arm, with K set to the lower attained count per seed. The secondary comparison ranks within each arm's fixed attempt budget. Both use the fixed-empty Training correlation pool, sign-safe objective, long/cash positions, and the same cash/units ledger. Each prefix chooses the greatest net Selection Validation account return at three basis points one-way. The runner wrote and hashed every selection before building Development Evaluation features. Selection figures in the private artifacts are selection-biased.

## Independent Development Evaluation

Common-prefix metrics at 3 bp one-way. The formula rows are means across ten seed accounts. Classical accounts are identical across seeds. Turnover is traded notional divided by starting equity. Costs are the share of starting equity and maximum drawdown is a positive loss magnitude.

| Method | Net return | CAGR | Sharpe | Sortino | Max drawdown | Turnover × | Costs/E₀ | Trades | Exposure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cash | 0.00% | 0.00% | 0.00 | 0.00 | 0.00% | 0.00 | 0.00% | 0.00 | 0.00% |
| Buy & Hold | 29.37% | 9.03% | 0.58 | 0.82 | 27.13% | 2.29 | 0.07% | 1.00 | 100.00% |
| Momentum 20 | 12.15% | 3.92% | 0.40 | 0.54 | 15.27% | 68.96 | 2.07% | 34.00 | 60.85% |
| Mean Reversion 20 | 18.01% | 5.72% | 0.48 | 0.69 | 17.30% | 89.95 | 2.70% | 40.00 | 38.48% |
| Random Formula Search | 2.83% | 0.86% | 0.12 | 0.19 | 13.65% | 61.75 | 1.85% | 35.80 | 26.80% |
| AlphaGPT | 1.35% | 0.39% | 0.09 | 0.13 | 13.61% | 71.43 | 2.14% | 46.60 | 28.46% |

### Paired seeds

Both methods used the same pre-seal evaluation path. The table shows net price-only returns and paired differences as AlphaGPT minus Random Formula Search. Time includes the seed's training, selection and development stages.

| Seed | AlphaGPT net | Random net | Δ common (pp) | Δ fixed (pp) | Common calls per arm | Pair wall (s) | Pair CPU (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | -11.61% | -6.52% | -5.10 | -5.10 | 192 | 12.33 | 12.25 |
| 43 | -6.83% | 8.17% | -15.01 | -15.01 | 192 | 12.17 | 12.10 |
| 44 | 1.67% | -2.79% | +4.45 | +0.55 | 192 | 15.19 | 14.56 |
| 45 | 1.58% | -6.87% | +8.45 | +8.45 | 192 | 12.88 | 12.85 |
| 46 | -2.46% | 18.49% | -20.95 | -20.95 | 192 | 14.35 | 14.17 |
| 47 | -1.02% | 0.92% | -1.94 | +8.88 | 192 | 19.26 | 18.32 |
| 48 | 17.63% | -1.57% | +19.20 | +19.20 | 192 | 13.34 | 13.15 |
| 49 | 0.43% | 7.92% | -7.49 | -7.49 | 192 | 14.31 | 13.54 |
| 50 | 3.42% | -4.44% | +7.86 | -1.76 | 192 | 13.55 | 13.38 |
| 51 | 10.75% | 14.97% | -4.22 | +5.69 | 192 | 13.40 | 13.36 |

### Per-seed formula accounts

Metrics use each frozen **common-prefix** champion at 3 bp. Unique/valid counts below refer to the full Training search. The preceding table reports the matched calls available to select each primary champion. Search time includes proposals, scoring, feedback and optimizer updates.

| Seed | Method | Net return | CAGR | Sharpe | Sortino | Max drawdown | Turnover × | Costs/E₀ | Trades | Exposure | Unique calls | Valid scored | Search wall (s) | Search CPU (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | AlphaGPT | -11.61% | -4.06% | -0.44 | -0.57 | 20.86% | 46.70 | 1.40% | 31.00 | 29.42% | 192 | 191 | 2.93 | 2.89 |
| 42 | Random Formula Search | -6.52% | -2.24% | -0.24 | -0.33 | 17.98% | 74.21 | 2.23% | 47.00 | 28.18% | 256 | 256 | 2.29 | 2.27 |
| 43 | AlphaGPT | -6.83% | -2.35% | -0.20 | -0.27 | 17.48% | 35.29 | 1.06% | 30.00 | 26.20% | 192 | 191 | 2.74 | 2.73 |
| 43 | Random Formula Search | 8.17% | 2.67% | 0.35 | 0.48 | 18.80% | 49.29 | 1.48% | 26.00 | 35.11% | 256 | 256 | 2.38 | 2.37 |
| 44 | AlphaGPT | 1.67% | 0.56% | 0.11 | 0.15 | 12.46% | 75.25 | 2.26% | 46.00 | 34.52% | 192 | 191 | 3.47 | 3.38 |
| 44 | Random Formula Search | -2.79% | -0.94% | -0.24 | -0.30 | 5.99% | 6.64 | 0.20% | 4.00 | 4.03% | 256 | 255 | 2.80 | 2.78 |
| 45 | AlphaGPT | 1.58% | 0.53% | 0.11 | 0.15 | 15.08% | 53.41 | 1.60% | 35.00 | 28.57% | 192 | 192 | 3.00 | 3.00 |
| 45 | Random Formula Search | -6.87% | -2.36% | -0.22 | -0.29 | 17.59% | 74.72 | 2.24% | 45.00 | 33.39% | 256 | 256 | 2.33 | 2.33 |
| 46 | AlphaGPT | -2.46% | -0.83% | -0.09 | -0.12 | 13.33% | 15.40 | 0.46% | 13.00 | 12.66% | 192 | 189 | 2.97 | 2.96 |
| 46 | Random Formula Search | 18.49% | 5.86% | 0.71 | 1.05 | 9.77% | 62.63 | 1.88% | 33.00 | 22.75% | 256 | 254 | 2.57 | 2.56 |
| 47 | AlphaGPT | -1.02% | -0.34% | -0.01 | -0.01 | 12.83% | 173.01 | 5.19% | 104.00 | 31.89% | 192 | 190 | 4.12 | 4.06 |
| 47 | Random Formula Search | 0.92% | 0.31% | 0.08 | 0.12 | 13.17% | 68.41 | 2.05% | 34.00 | 33.89% | 256 | 254 | 4.46 | 4.06 |
| 48 | AlphaGPT | 17.63% | 5.60% | 0.66 | 0.93 | 11.84% | 52.41 | 1.57% | 28.00 | 35.41% | 192 | 189 | 2.67 | 2.66 |
| 48 | Random Formula Search | -1.57% | -0.53% | -0.02 | -0.03 | 13.24% | 98.54 | 2.96% | 62.00 | 30.63% | 256 | 255 | 2.42 | 2.41 |
| 49 | AlphaGPT | 0.43% | 0.14% | 0.06 | 0.08 | 13.45% | 66.85 | 2.01% | 58.00 | 25.73% | 192 | 192 | 2.91 | 2.90 |
| 49 | Random Formula Search | 7.92% | 2.59% | 0.33 | 0.48 | 8.53% | 103.36 | 3.10% | 60.00 | 31.73% | 256 | 253 | 2.64 | 2.62 |
| 50 | AlphaGPT | 3.42% | 1.13% | 0.20 | 0.29 | 8.08% | 157.52 | 4.73% | 104.00 | 29.64% | 192 | 191 | 2.80 | 2.80 |
| 50 | Random Formula Search | -4.44% | -1.51% | -0.15 | -0.19 | 16.89% | 4.52 | 0.14% | 4.00 | 16.56% | 256 | 255 | 2.47 | 2.46 |
| 51 | AlphaGPT | 10.75% | 3.49% | 0.46 | 0.65 | 10.72% | 38.51 | 1.16% | 17.00 | 30.55% | 192 | 192 | 3.08 | 3.06 |
| 51 | Random Formula Search | 14.97% | 4.79% | 0.61 | 0.88 | 14.51% | 75.16 | 2.25% | 43.00 | 31.77% | 256 | 255 | 2.58 | 2.57 |

## Compute and accounting checks

Seed 42 was the first member of the registered cohort. Its live check covered artifact hashes, score counts, the eight updates and prefix integrity before any Development Evaluation. The existing runner continued the other seeds automatically. The training, optimizer, execution and evaluation semantics use the approved baseline. All ten final checkpoints record eight AdamW steps with finite changed weights. Every trained checkpoint and each seed's training, selection and evaluation artifacts matched the recorded digest. Both methods' attempt ledgers accounted for every scoring call.

| Method | Attempts | Unique calls | Valid scored | Scoring failures | Invalid syntax | Duplicates | Replay cache hits | AdamW steps | Search wall (s) | Search CPU (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AlphaGPT | 2560 | 1920 | 1908 | 12 | 0 | 640 | 640 | 80 | 30.69 | 30.45 |
| Random Formula Search | 2560 | 2560 | 2549 | 11 | 0 | 0 | 0 | 0 | 26.94 | 26.44 |

Actual study time was **142.89 wall seconds** and **139.12 process CPU seconds**. The registered pair cap was 1,800 seconds on each clock and the overall cap was 18,000 seconds on each clock. The manifest was written at 2026-11-25T11:16:26+08:00; the completion receipt was written at 2026-11-25T11:18:48+08:00. All 64 AlphaGPT replay slots per seed counted toward attempts and incurred no fresh Training scoring. The fixed-attempt comparison therefore matches attempts. The common-prefix comparison matches unique Training calls.

## Cost sensitivities and uncertainty

The champions were frozen at the primary cost before applying the other rates.

| Cost/side (bp) | Comparison | AlphaGPT mean | Random mean | Mean Δ (pp) | Median Δ (pp) | Seed SD (pp) | AlphaGPT wins |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.5 | Common unique | 2.47% | 3.77% | -1.30 | -2.51 | 12.27 | 4/10 |
| 1.5 | Fixed attempts | 2.47% | 3.09% | -0.62 | +0.71 | 12.26 | 5/10 |
| 3 | Common unique | 1.35% | 2.83% | -1.47 | -3.08 | 11.87 | 4/10 |
| 3 | Fixed attempts | 1.35% | 2.11% | -0.75 | -0.60 | 12.00 | 5/10 |
| 6 | Common unique | -0.82% | 0.98% | -1.80 | -3.72 | 11.36 | 4/10 |
| 6 | Fixed attempts | -0.82% | 0.17% | -0.99 | -2.75 | 11.68 | 4/10 |

Across the ten primary pairs the mean difference was -1.47 pp, the median was -3.08 pp, and the seed standard deviation was 11.87 pp. Differences ranged from -20.95 to +19.20 pp. AlphaGPT led in 4 of ten seeds, with 0 ties. The fixed-attempt mean difference at the same cost was -0.75 pp. The registered circular 20-session block bootstrap used 2,000 draws with seed 420, sharing each resampled time index across both arms and all seeds. Its 95% interval was -10.02 to +7.15 pp and included zero. Seed variation measures search variability on one market history. The block interval addresses time-path dependence for the frozen accounts and does not recreate selection or training.

## Limitations and future research

Tier B uses native CRSP DlyOpen as a historical next-open proxy. The export provides no independent opening reconciliation, executable auction fill, exact annual vintage or point-in-time publication evidence. The price-only ledger excludes cash dividends and interest. It does not estimate market impact, capacity, live fills or investment profitability. The four classical accounts and all seed pairs use the same 2021–2023 historical price path. Results can be sensitive to the cost, sampling seed and selected formula.

A separately approved follow-up could replicate the pinned comparison on independent pre-seal instruments or market regimes and explicitly preregister the selection and inference plan. Reconcile independent opening prints and release metadata for a Tier A study. A dividend-aware accounting experiment requires its own version and approval. The Final Holdout remains outside these proposals.

## Private artifacts and reproduction

The run is stored at `$HOME/QuantData/CRSP/reports/spy_crsp_tier_b_20261125_v1`. It contains the preflight and study manifests, stage journal, seed manifests, initial and trained checkpoints, full proposal/replay journals, Training feedback, frozen formulas and Selection Validation metrics, Development Evaluation accounts, seed and study timings, the bootstrap summary, and completion receipt. `seed_42_engineering.json` records the live check. Runner stdout and stderr are in `spy_crsp_tier_b_20261125_v1.runner.log`; the run completed without a recorded traceback. The local `comparison.html` contains the tables and comparison charts. This repository report contains aggregate results and provenance digests.

The intake regression run passed **111 tests** with zero failures. This includes the new versioned unknown-release behavior and the previous intake, synthetic pilot and baseline regressions.

```bash
env PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/alpha-spy-real-mpl \
  HYPOTHESIS_STORAGE_DIRECTORY=/private/tmp/alpha-spy-real-hypothesis OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1 \
  $HOME/Quant-Lab/AlphaMaster/.venv/bin/python -m pytest -p no:cacheprovider -q --tb=short \
  tests/unit/test_spy_source_adapters.py tests/unit/test_spy_development.py tests/unit/test_alphagpt_pilot.py \
  tests/unit/test_baseline_research.py tests/unit/test_phase4b16_golden_prefix.py \
  tests/unit/test_phase4b16_math_and_provenance.py
```

The following reproduces the registered study from the executed commit using the private approved bundle. Run the execution command only with fresh authorization and after read-only preflight passes. Use unused output and worktree paths. The observed execution used the same CLI arguments with an external read-only observer for seed 42.

```bash
umask 077
spy_checkout=/private/tmp/alpha-spy-crsp-reproduction
git -C $HOME/Quant-Lab/Alpha-Research-Lab worktree add --detach "$spy_checkout" f654fadf146a7719c1b669cfe80e1ac123c3baeb
spy_python=$HOME/Quant-Lab/AlphaMaster/.venv/bin/python
spy_bundle=$HOME/QuantData/CRSP/verified/spy_crsp_ciz_20060308_20231229_20261125_v2
spy_digest=10625cc953616059692a8174957ced87e0daa23f8e09dccf72ba18d51686d641
spy_pilot=/private/tmp/alpha-research-lab-phase-4b-2-b/research_runs/phase4b2b/synthetic_416_seed42
spy_replay=$HOME/QuantData/CRSP/reports/spy_crsp_reproduction_$(TZ=Asia/Singapore date +%Y%m%dT%H%M%S)
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1
export MPLCONFIGDIR=/private/tmp/alpha-spy-real-mpl
"$spy_python" "$spy_checkout/spy_development.py" --source crsp --tier b --study-window spy_arca_20060308_2023_v1 \
  --bundle "$spy_bundle" --bundle-sha256 "$spy_digest" --pilot-run "$spy_pilot" --output "${spy_replay}_preflight" &&
"$spy_python" "$spy_checkout/spy_development.py" --source crsp --tier b --study-window spy_arca_20060308_2023_v1 \
  --bundle "$spy_bundle" --bundle-sha256 "$spy_digest" --pilot-run "$spy_pilot" --output "$spy_replay" --execute
```
