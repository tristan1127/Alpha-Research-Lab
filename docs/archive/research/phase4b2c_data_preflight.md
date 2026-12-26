> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Phase 4B-2C SPY data preflight

**Decision: blocked at data preflight.** The 2004–2023 real-data study had zero executed seeds and zero Training calls. The missing input is a licensed, custodian-verified, physically pre-2024 SPY Massive Stocks Custom Bars export with `adjusted=false`, the independent opening-price, calendar, corporate-action and revision evidence described below, and a trusted SHA-256 for the bundle manifest.

The implementation and read-only check ran from `1d7565441f5d531101400b141d9fea71c4a49d74`, based on B2-B `978d9eb633740280f86f8282c73b81ef14b56d34`. The versioned machine-readable receipt (retained privately; see [research index](../../RESEARCH_INDEX.md)) has SHA-256 `ed5d25458927c2a306ca3d4be3fb0db42a438a874ec948a46492cd7146cfb505`.

## Data source and execution check

A targeted workspace and Downloads filename inventory found an older SPY parquet file and a historical `train_validation` parquet/manifest pair. Neither was accompanied by the approved Massive provenance, usage rights, regular-session opening prints, or point-in-time revision evidence. Only filenames and the legacy development sidecar's role were inspected. Market price rows in those files were left unread.

Massive's public Custom Bars documentation lists two, five, and ten years of history in the lower tiers and full history in its Advanced tier. Its reference documents `adjusted=false` for unadjusted aggregates. Public documentation establishes provider capability. It supplies no entitlement or licensed export for this workspace. No subscription, credentials, or market-data endpoint were used. [Massive Custom Bars](https://massive.com/docs/rest/stocks/aggregates/custom-bars) · [Massive adjustment policy](https://massive.com/knowledge-base/article/is-massives-stock-data-adjusted-for-splits-or-dividends)

| Mandatory check | Actual SPY evidence |
| --- | --- |
| Licensed 2004–2023 SPY daily export; request IDs and immutable raw bytes | Missing |
| Versioned exchange calendar, DST and session coverage, including early closures | Missing |
| Independent regular-session opening prices reconciled to every aggregate open | Missing |
| Point-in-time availability and revision lineage | Missing |
| Verified splits and cash distributions | Missing |
| Canonical digest and actual exchange-session split counts | Pending the verified bundle |

## Read-only intake gate

The [preflight loader](../../../studies/spy_preflight.py) accepts a local bundle and the custodian's independently supplied SHA-256 of `bundle.json`. The bundle contains only pre-seal records. Supply provider, ticker, exchange, frequency, adjustment mode, and the inclusive start and exclusive end in the manifest. The schema is `spy_development_bundle_v1`, provider `Massive Stocks Custom Bars`, ticker `SPY`, exchange `ARCX`, frequency `D1`, `adjusted=false`, `start=2004-01-01`, and `end_exclusive=2024-01-01`.

The manifest's `files` map binds these four evidence files to their SHA-256 values.

| File | Required content |
| --- | --- |
| `massive_bars.json` | List of original Massive response envelopes. Each has `ticker`, `adjusted`, `status`, a distinct `request_id`, and `results` comprising Eastern-date daily aggregates. Use response bodies without credentials. |
| `sessions.csv` | `session,close_et` from the independently verified exchange calendar. Supported closes are 13:00 and 16:00 Eastern. |
| `opening_prints.csv` | `session,price,open_utc,bar_available_utc` with one independently verified regular-session opening print and point-in-time aggregate availability record per session. |
| `actions.csv` | `session,kind,value` for the data slice, using cash dividend ex-dates and split effective dates. Consolidate same-session cash distributions. A split blocks the price-only ledger pending an approved split treatment. |

The manifest's `evidence` object records `custodian`, `license_reference`, `delivered_utc`, `calendar_source_version`, `opening_print_source_version`, `corporate_action_source_version`, and `revision_and_availability_reference`. The trusted custodian attests `licensed_for_study`, `verified_complete_preseal_session_coverage`, and `verified_as_published_before_next_open`. The program verifies file binding, internal consistency, and timestamps. The custodian supplies independent evidence of rights, holiday coverage, venue identity, corporate-action completeness, and revision history.

The gate joins the calendar, openings and raw aggregates one-to-one by exchange session. It converts Eastern venue times through `America/New_York`, checks market opens against the core session, and requires exact aggregate-to-opening-print price agreement. Availability must follow the session close and precede the next execution open. The final pre-seal bar's availability must precede the seal. The loader rejects missing rows, duplicates, nontradeable or invalid prices, unresolved opening mismatches and sealed paths. NYSE publishes the venue's core session and opening auction timetable. [NYSE hours and calendars](https://www.nyse.com/trade/hours-calendars) · [NYSE historical exchange data](https://www.nyse.com/market-data/historical/)

Canonical OHLCV and the three causal prefixes have independent digests. The real-data gate requires 4,500 total sessions. Training starts after the full 200-bar feature and 500-bar VM normalization windows (698 initial unscored bars). Signal intervals have these requirements:

| Role | Starts | Stops | Minimum eligible |
| --- | --- | --- | ---: |
| Training | First warmed-up session in the 2004–2017 prefix | 20 sessions before the first 2018 session | 2,000 |
| Selection Validation | First 2018 session | 20 sessions before the first 2021 session | 600 |
| Development Evaluation | First 2021 session | Two bars before the end of the verified December 2023 slice | 600 |

Stops are exclusive. The label matures at Open[t+2]. The execution timestamp is the verified actual regular-session opening print. No real signal counts or UTC cut timestamps were inferred from the generated test calendar.

## Registered execution and accounting

The [study runner](../../../studies/spy_development.py) gates initialization on preflight. It persists the data digests, splits, versions, seed/time limits, model configuration and economics before scoring. The two searches share the fixed-empty Training correlation policy, the B1.6 objective, Entropy Floor 1.0 and the existing long-only cash/units ledger. The capped worker is offline and single-process with one Torch intra-op thread.

- Seeds 42–51 each have at most 256 attempts and 256 unique Training scoring calls per arm. AlphaGPT has at most eight AdamW steps and 32 slots per batch (24 fresh and eight replay). This permits at most 192 new scores. Cached replay consumes attempts and likelihood evaluations with zero new scoring calls.
- At the common unique prefix, the first K distinct scoring calls of each arm are eligible, with K the lesser attained count. Failed scoring calls consume their place. Both champions are ranked within that prefix. The fixed-attempt comparison ranks from all registered attempts. Every Selection Validation result is selection-biased. All seed selections are written and hashed before Development Evaluation features are built.
- The pair limits are 1,800 wall and process CPU seconds, cumulative over that seed's stages. The whole study has 18,000 seconds on each clock. The worker sets a wall timer and a whole-second OS CPU limit rounded down. A budget signal stops the study, and the supervisor records completed, partially processed and unstarted seeds. Journals preserve batch proposals, call starts, completed scores and optimizer events.
- Development Evaluation uses Cash, Buy & Hold, Momentum 20, Mean Reversion 20 and both frozen champions. The ledger reports **net price-only returns**. It excludes distributions and cash interest. Costs are three basis points one-way with 1.5- and six-basis-point sensitivities on the same frozen formulas. For separate dividend-aware analysis, register ex-date entitlement and payment-date cash accounting, reconcile the amended ledger on synthetic splits and dividends, then seek approval for its own versioned comparison.
- Per-seed output records account metrics, failure rates, training and replay counts, runtime and paired differences. The planned primary uncertainty calculation resamples shared circular 20-session blocks across both methods and all complete seeds. It uses 2,000 draws and bootstrap seed 420. Seed dispersion is reported separately from the time-series interval because the market path is shared. With preflight blocked, neither the per-seed results nor the development performance report was produced.

## Historical pilot revision check

All seven B2-B receipt digests matched. The verifier reconstructed the core source hash from Git blobs at the pilot's recorded execution commit, compared the exact runner and B2-A helper bytes, and verified the manifest binding. The pilot executed at `67bf884f39f1b679f076198b7545cae1e17e2941`. The later B2-B delivery commit `978d9eb633740280f86f8282c73b81ef14b56d34` contains its report. The original artifacts preserve their executed revision.

## Deterministic checks

| Run | Passed | Failed | Deselected |
| --- | ---: | ---: | ---: |
| Initial B2-C, B2-B and B2-A checks | 41 | 1 | 0 |
| Deadline, study adapter and cohort checks after CPU fix | 4 | 0 | 10 |
| Final B2-C, B2-B, B2-A and B1.6 regression selection | 84 | 0 | 0 |

The initial profiling-timer test expired on the wall limit first on this host. The replacement uses the kernel process CPU limit, verified with a CPU-bound subprocess. The final tests also check malformed and unlicensed bundles, DST conversions, price disagreements, late availability, splits, both chronological purges, the 192-call ceiling, prefix ranking, freeze order, frozen-cost sensitivity and shared-index bootstrap behavior. Data-gate tests use generated prices and sessions. Optimizer calls in the B2-C budget test are stubbed. No skipped or XFAIL cases were observed in the final run.

```bash
phase_python=$HOME/Quant-Lab/AlphaMaster/.venv/bin/python
export MPLCONFIGDIR=/private/tmp/alpha-b2c-mpl
export HYPOTHESIS_STORAGE_DIRECTORY=/private/tmp/alpha-b2c-hypothesis
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1 PYTHONDONTWRITEBYTECODE=1

"$phase_python" -m pytest -p no:cacheprovider -q --tb=short \
  tests/unit/test_spy_development.py tests/unit/test_alphagpt_pilot.py tests/unit/test_baseline_research.py

"$phase_python" -m pytest -p no:cacheprovider -q --tb=short tests/unit/test_spy_development.py \
  -k 'kernel_pair_budget or study_adapter or cohort'

"$phase_python" -m pytest -p no:cacheprovider -q --tb=short \
  tests/unit/test_spy_development.py tests/unit/test_alphagpt_pilot.py tests/unit/test_baseline_research.py \
  tests/unit/test_phase4b16_golden_prefix.py tests/unit/test_phase4b16_math_and_provenance.py

"$phase_python" spy_development.py \
  --pilot-run /private/tmp/alpha-research-lab-phase-4b-2-b/research_runs/phase4b2b/synthetic_416_seed42 \
  --output research_runs/phase4b2c/preflight_20261122
```

Use a fresh output directory for each read-only check. A blocked gate produces `preflight.json`. The approved execution path requires the verified bundle path and `--bundle-sha256` together with `--execute`. This handoff stops at the blocked gate. The Final Holdout stayed sealed.
