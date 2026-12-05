# Phase 5A-7 — frozen candidate pools and semantic diversity

This is a separate, offline `candidate_diversity` research module. The owner runs real numerical work in Terminal. Engineering uses synthetic data and metadata-only historical checks. No production model, optimizer, Replay Buffer, Reward, vocabulary, feature semantics, historical source or artifact is changed.

The reviewed preflight is `~/QuantData/Alpha-Research-Lab/results/phase5a7-preflight/phase5a7-preflight-audit.md`, SHA-256 `44d71f3f3945ed6cea8f9fea7d32dcbbfefb6a44d30ea87e23e031da6a1273ab`. Its proposal is amended by the owner's authorization: **v1 has no Development pass**, and includes a separate nested feasibility witness. The approved anatomy protocol ID is `5dd720ff82c5f5da4576189b659d91cf4382d8927bd71a5f3694feec52c33b8f`.

## Frozen scope and selection

`configs/phase5a7_diversity.json` fixes A/C/D, seeds 42–51, budgets 32/256/1024, K 1/5/20, absolute Pearson threshold 0.90, minimum pair overlap 128, 2,000 bootstrap replicates and one worker/thread. CLI overrides cannot tune these research rules.

For each seed, first truncate each native 291-asset U128 Training cache to the minimum unique scorer-call count across **A/C/D only**. This is intentionally different from the historical eight-trajectory budget match. T orders this prefix by descending Training Reward, then tokens. H orders by SHA-256 of UTF-8 `phase5a7-v1|<decimal seed>|<comma-separated decimal tokens>`, then tokens. Each budget is a prefix of its branch. The original frozen 32-formula shortlist is a separate `reference32` view, unmatched in discovery budget. Freeze persists all ordered lists and hashes before opening any numerical panel.

Selection uses the original 233 Training/Selection assets, 2018–2020, existing causal feature/output normalization, masks, label maturity, purge, costs and invalid-asset penalties. Earlier observations are read only as the original causal feature context. The loader never requests Development, the 58 held-out assets, or dates from 2024 onward. The market proxy is the fixed legacy 80-asset Selection roster, derived from the native grid after freeze verifies identical shared partition provenance.

Every raw admission counts, including failures. No replacement, top-up, duplicate padding, threshold relaxation or silent K reduction is permitted. Exact token evaluations are reused across T/H/reference and nested budgets within each cell. Cache keys bind source, stage, roster, ordered dates, intervals, masks, labels, cost accounting and code. Cross-cell broad caches are intentionally evicted to bound storage; physical misses and logical budgets are reported separately.

Candidates are reranked by Selection Reward, then tokens. The methods are:

| Method | Rule |
| --- | --- |
| `raw_equal` | First K raw candidates, retaining invalid-asset penalties. |
| `canonical_equal` | First K highest-ranked original token representations of the limited canonical classes; never evaluate a rewritten expression. |
| `correlation_greedy` | Scan canonical representatives in Selection order. Require all assets scorable, supported finite diagonal and finite absolute Pearson **strictly below** 0.90 to every selected member. |
| `diversity_greedy` | Same eligibility and constraint; start at highest Reward, then maximize `1-max(abs(rho))`. Ties retain Reward/token order. |
| `cluster` | Connected components of the eligible absolute-correlation ≥0.90 graph; highest-ranked representative per component. Any undefined eligible pair makes this method unavailable. |

Positions keep the exact native float32 output of the frozen VM. Correlation accumulation uses float64 shifted pairwise moments, actual pair overlaps and the original `factor_anatomy.metrics.corr` reference near thresholds or cancellation. No float16/quantized caches are used. Exact constants remain undefined. Full pools get Pearson/overlap/graph summaries only; four-layer Pearson/Spearman and spectra are restricted to selected ensembles of at most 20.

The equal ensemble preserves float32 addition order and charges turnover costs on the combined bounded net position. Historical reference candidates must reproduce stored Selection Reward and per-asset status/score within absolute `1e-8`; synthetic tests also reproduce complete ensemble accounting at that tolerance. There is no new historical Development reproduction pass.

Matched K is computed per seed/pool as the minimum of 20 and **all 15 arm/method capacities**. Undefined or zero capacity makes the whole matched comparison unavailable. Its K, failures and effective-rank/K remain separate from fixed K.

The exploratory witness carries actual selected tokens from the smaller pool into the larger one, checks their scorable/support eligibility and pairwise compatibility, then deterministically extends them. A larger pool can change the canonical representative; an eligible prior token is preserved rather than silently substituted. The witness is a feasible lower bound, not the primary greedy method or a maximum independent-set solver. Greedy capacity can fall when the pool grows. Connected-component count includes graph chaining and is not independent-set capacity.

## Statistics and interpretation

The four primary diagnostics use `min(20, correlation_greedy capacity)`:

1. T_1024 A−C.
2. T_1024 A−D.
3. A T_1024−T_32.
4. A H_1024−T_1024.

Every test retains all ten seeds, their paired differences, mean, median, exact two-sided 2^10 sign-flip reference p-value and 2,000 paired-seed bootstrap means with seed 5707. Holm's family is always four, including unavailable tests. A missing required observation makes its entire contrast unavailable; zero eligible candidates is capacity zero, not missing. Sign flips rely on paired symmetry and are not randomized causal intervention tests.

Exploratory uncertainty compares A−C and A−D for every pool/method/fixed-K or matched-K choice. All groups use the same union label-end-date calendar and synchronized circular blocks, lengths 20 and 60, 2,000 draws, seed 5707. Joint seed/time intervals use seed 5708. Shared support is checked on every replicate. Effective rank is recomputed from centered per-date cross-asset moments; rank/K accommodates matched K varying by seed. Return means use stored portfolio series, with fixed Selection beta and fixed original costs. There is no reselection, asset IID bootstrap, seam turnover or beta refit. These intervals measure fixed-ensemble stability, **not candidate-selection/search uncertainty**. Primary capacity gets seed uncertainty only.

Reward, net portfolio means and internal market-adjusted means are distinct. Portfolios require the full fixed roster and identical signal/entry/end intervals; no dynamic asset reweighting or zero-filled missing returns. Canonical representative Reward, within-pool Reward/performance rank associations, exposures, costs, turnover, time-series IC, cross-section Rank IC and four-layer selected-ensemble diversity are secondary diagnostics.

## Integrity, memory and resume

The metadata compatibility reader binds the approved preflight/anatomy protocol and source audit, validates the original native protocol with its unchanged reader, and checks every consumed checkpoint/summary/Selection/progress/hash and historical budget input. It validates manifests and shared partition metadata without opening numerical partitions. It does not invoke anatomy's broad Development/NPZ audit. Historical legacy market metadata is accepted only through its already-reviewed anatomy bindings and matching dependencies/semantics; native source hashes are never bypassed.

One process writes at a time. Frozen lists, upstream hashes, code/dependency versions and cell commits are checked on resume. A cell's results and array hashes publish last. Failed/uncommitted work can be replayed; committed cells are never overwritten. Per-seed A/C/D capacity plans are staged before matched K is determined. Broad positions are memory-mapped and discarded after each plan; only selected positions wait for the three-arm matched-K calculation. Selected raw/normalized/net layers are regenerated once per exact selected formula for four-layer diagnostics, counted as additional physical VM executions, reused across identical ensembles, then deleted. Final private artifacts retain small selected-ensemble moments/series, not broad positions.

The run enforces a 20 GiB scratch budget and checks process high-water RSS against 8 GiB between bounded work units. Tile size is 32. These are cooperative process limits, not kernel-level RSS reservations; a native operation can temporarily allocate before the next check. Report uncertainty holds only one pool's replicate cache at a time. Partial-stage timing is not reconstructed after interruption; the profile labels committed work and the last invocation separately.

Benchmark mode uses eight already-frozen A/42 T candidates for an explicitly requested real benchmark, or fixed synthetic formulas without `--protocol`. It measures VM, Reward, a full 32-row correlation tile using replicated frozen signals, small ensemble diagnostics and streamed serialization. It publishes performance, support and provenance only, never financial results or candidate tokens. It has a 300-second deadline, one thread and an 8 GiB RSS check, and is not executed automatically by freeze/select.

## Owner Terminal commands

Use the validated local commit and unchanged existing environment. Do not run these commands concurrently in the same directory. Freeze requires a **new empty** run directory.

```sh
cd "$HOME/Quant-Lab/Alpha-Research-Lab"
set -euo pipefail
lab_python="$HOME/Quant-Lab/AlphaMaster/.venv/bin/python"
lab_runs="$HOME/QuantData/Alpha-Research-Lab/runs"
lab_diversity="$lab_runs/phase5a7-diversity-owner-v1"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/alpha-research-matplotlib"

"$lab_python" -B -m candidate_diversity freeze \
  --anatomy "$lab_runs/phase5a6-anatomy-owner-v1/protocol.json" \
  --config configs/phase5a7_diversity.json --output "$lab_diversity"

# Explicit, bounded real-data performance benchmark; no financial output.
"$lab_python" -B -m candidate_diversity benchmark \
  --protocol "$lab_diversity/protocol.json" \
  --output "$lab_diversity/benchmark-owner-v1.json"

# Formal Selection. Freeze already fixed every candidate admission.
"$lab_python" -B -m candidate_diversity select \
  --protocol "$lab_diversity/protocol.json" \
  2>&1 | tee -a "$lab_diversity/owner-select.log"

"$lab_python" -B -m candidate_diversity report \
  --protocol "$lab_diversity/protocol.json" \
  2>&1 | tee -a "$lab_diversity/owner-report.log"
"$lab_python" -B -m candidate_diversity inspect \
  --protocol "$lab_diversity/protocol.json"
```

Safe resume uses the same code, environment and frozen run. Do not freeze again, delete locks belonging to a live process, edit results, prune seeds or change rules based on numerical outcomes:

```sh
cd "$HOME/Quant-Lab/Alpha-Research-Lab"
set -euo pipefail
lab_python="$HOME/Quant-Lab/AlphaMaster/.venv/bin/python"
lab_diversity="$HOME/QuantData/Alpha-Research-Lab/runs/phase5a7-diversity-owner-v1"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/alpha-research-matplotlib"
for lab_stage in select report inspect; do
  "$lab_python" -B -m candidate_diversity "$lab_stage" \
    --protocol "$lab_diversity/protocol.json" \
    2>&1 | tee -a "$lab_diversity/owner-${lab_stage}.log"
done
```

An independent synthetic benchmark can be run without a frozen real protocol:

```sh
"$lab_python" -B -m candidate_diversity benchmark \
  --output "${TMPDIR:-/tmp}/phase5a7-synthetic-benchmark-v1/profile.json"
```

## Deliverable schemas

All five shareable files are under `~/QuantData/Alpha-Research-Lab/runs/phase5a7-diversity-owner-v1/shareable/`. This explicit subdirectory separates aggregates from private candidate/series artifacts. A `report-commit.json` hash receipt is published only after all 30 cells validate and the aggregate delivery stays below 32 MiB. An existing committed report is validated and reused; an interrupted unpublished report is rebuilt.

| File | Contents |
| --- | --- |
| `phase5a7-report.md` | Protocol ID, completeness, primary means/medians/p-values and scientific limitations. |
| `phase5a7-report.json` | Schema/provenance IDs, all ten primary differences and intervals, all capacity/ensemble aggregates, exploratory block intervals, limitations. No tokens, model tensors, asset names, dates or daily paths. |
| `candidate-capacity.csv` | One row per arm/seed/pool/method: prefix/cache/admission/filter counts, missing/constant/failure counts, uncapped/capped capacity, method status, graph chaining, witness bounds, correlation/overlap summaries and Reward/performance rank alignment. Expected 1,050 rows. |
| `ensemble-summary.csv` | One row per arm/seed/pool/method/analysis (fixed1/fixed5/fixed20/matched): exact K/status, Reward, scorable assets, equal-asset exposure/cost/turnover/IC, net/adjusted portfolio means, beta and four-layer rank/correlation/support summaries. Expected 4,200 rows. Unavailable outcomes remain explicit. |
| `performance-profile.json` | Per-cell logical budgets/reuse, broad and selected-layer physical misses, padded asset/token work, validity, wall/CPU/RSS/I/O, serialization and storage counters; last Selection invocation and report timings. |

Private `protocol.json`, `select/<arm>-seed<seed>/result.json` and `ensemble-<hash>.npz` files retain formulas, selected indices and aligned fixed-ensemble moments/returns for reproducibility. Keep them private. Do not upload checkpoints, prices, signals, daily positions/returns, restricted source data or credentials.

## Engineering verification and resource estimates

Run `python -B -m pytest tests/unit/test_candidate_diversity.py -q` for the focused synthetic acceptance checks. The end-to-end test injects synthetic metadata/panels in its child processes, keeps all 30 cells and fixed K, and reduces only candidate budgets/bootstrap replication for speed. This injection exists only in the tests; the production CLI has no validation bypass. Separate tests exercise the actual 32/256/1024 nested budgets, exact threshold/negative correlations, constants, near constants, cancellation, pair masks, all ten primary seeds and 2,000 bootstrap draws. The suite covers no-padding, order-dependent greedy failure, witness correctness, graph chaining, accounting to `1e-8`, source/cache isolation, atomic replay, interrupted resume and report tamper rejection. CLI network/DNS/child-execution guards remain active.

Metadata-only engineering verification validated 177 bound files, all 30 frozen cells and the audit's exact matched prefixes. All inspected historical hashes were unchanged. The deduplicated T/H/reference unions contain **49,675 candidate evaluations** before selected-layer replay; the theoretical broad upper bound remains 62,400. This is an identity count, not a numerical experiment or measured runtime. The 31.4 million unordered broad correlation-pair estimate still applies before reuse.

Engineering regression: **725 passed, 1 existing xfailed, 6 warnings** in 227.95 seconds. The focused accounting/protocol set passed 95 tests. All 10 new tests passed under macOS `deny network*`; the final CLI thread-limit change was rechecked through the full synthetic CLI. Production/core and anatomy source hashes remain `d77fd09ce53f25cd182afb2a81cc8002e5fd5c0bbf017f17b56c35da421b51f8` and `3ac9a5e90b87e6e4b168430a9bf3f765564af90da7c67e2b489b82d51f8c4b76`.

Measured final **small synthetic** benchmark: eight formulas × eight assets × 1,200 context observations, 3,840 pooled score observations, one CPU/BLAS thread. VM 0.00806 s, legacy Reward 0.00566 s, replicated 32-row correlation tile 0.000576 s, small ensemble 0.00273 s, serialization 0.00152 s / 58,202 bytes. Instrumented total 0.0421 s excludes interpreter startup; process peak RSS was approximately 301 MiB. These are single component measurements on a deliberately small synthetic workload, not native 233-asset throughput estimates.

Plan one CPU worker, 6–8 GiB RAM and 10–20 GiB temporary scratch, plus private committed small-ensemble artifacts. The preflight's 4–12-hour Selection estimate is provisional; report/block uncertainty and selected-layer replay add workload. Small synthetic component timings are measurements only, not a full-pool performance guarantee. Real VM/operator mix, nonidentical masks, page-cache pressure, filesystem performance and number of distinct selected ensembles remain unmeasured until the owner's bounded benchmark/formal run. No real benchmark or formal experiment is launched during engineering.
