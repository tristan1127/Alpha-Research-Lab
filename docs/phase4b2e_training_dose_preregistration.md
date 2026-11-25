# Phase 4B-2E · Training dose preregistration

**Registered before the real-data run on 2026-11-25.** The owner authorized one bounded, Training-only diagnostic. The study starts from diagnosis commit `9c5799c1af2e45dc85e63b9b37402d9bdb404263` and uses the same scorer, vocabulary, feature semantics, AlphaGPT initialization and online update code as the previous SPY study. The output is the new private directory `~/QuantData/CRSP/reports/spy_crsp_training_dose_20261125_v1`. The following choices are fixed for this run.

## Source and execution boundary

CRSP Tier B SPY PERMNO 84398 uses the approved native daily open and price-only conventions. The canonical Training prefix has 2,958 bars from 2006-03-08 through 2017-12-04, including 698 warmup bars and two maturity bars. Eligible signal indices are `[698, 2956)`, with 2,258 signals from 2008-12-12 through 2017-11-30. The last opening label matures on 2017-12-04. The adapter verifies the bundle manifest, license and Tier B identity, reads exact unbuffered byte ranges, validates the dates and OHLCV, and rebuilds the previously approved canonical Training prefix. Selection Validation, Development Evaluation and Final Holdout remain outside the input boundary. The run consumes neither a market validation frame nor a financial test return.

| Evidence | SHA-256 | Origin or scope |
| --- | --- | --- |
| Approved bundle manifest | `10625cc953616059692a8174957ced87e0daa23f8e09dccf72ba18d51686d641` | Directly verified |
| Prior approved preflight | `3a39b0e007139662853fd67abf62eabc5c8af4b7be0e1304364f43c90e5331b5` | Prior attestation for the Training prefix |
| Full source `bars.csv` | `8a0c9a7dfe4866779ea4bffbd515b12c2906ea9ba20c62272538cec39057793b` | Declaration in the pinned bundle manifest |
| Full source `sessions.csv` | `f6ee40f822f4d717a664ae4eae37adb3c1389f20236b92736d767eb425fab212` | Declaration in the pinned bundle manifest |
| Full source `actions.csv` | `244cac4f54410e0b695b271ff0f908611385524aabd414eddd00c89e667d6d93` | Declaration in the pinned bundle manifest |
| `bars.csv` first 220,081 bytes | `3078874eabdad804abbb7b160d7f26b3529ec24f5b37a41c081d375bb32df2d4` | Directly verified |
| `sessions.csv` first 50,303 bytes | `af21368a392e537ffd11821f9be65d76f239d0b6932b865a2d3e42ffa19f3b54` | Directly verified |
| Canonical Training frame | `c3b2c11a4c252727a07b1027cc6ffeede523f598234d6093cefedaa2d4372fa7` | Rebuilt and checked against the prior preflight |

The source cutoff applies before feature construction. Prefix hashes validate every byte consumed without opening the actions file or reading full source bars. The recording software pins research core, adapter, runner and report fingerprints. The runner verifies the fingerprints against this committed document before training.

```json
{
  "research_core": "be459c1c12d7641aec3e71e983aebd5fb298a723b72bf667b8788ac173b4f406",
  "spy_training_dose.py": "2292dd3ada1ba42c3c51b7cbfefd2bf12cd81fa0ab5f4e5a7db43097262bb022",
  "spy_training_dose_report.py": "7cf844f21623313826257a662446471e397826499588f32cdac08a136b5750a1",
  "spy_preflight.py": "8bade694c974a191c828104e67ed05ac78a60191b45bc3794a567ba976dc2991",
  "spy_development.py": "1d7ec5eb7f03a4454c2b4f61c42a4acb7e9992cc82db65a51f7ab0d3b8a47043",
  "alphagpt_pilot.py": "11a01fc2223f908d994ca5de573091d4e9a67abd9cbfbedb30c0aae2d21f988e",
  "baseline_research.py": "c209d6e681df54585234c765af80ac67ee803617d8c4fc4fd229af2dd842d867"
}
```

## Training and probe allocation

- Run **seeds 42–51**, serially on CPU, with deterministic Torch algorithms and one Torch intra-op thread. Use Python 3.11.18, Torch 2.15.0, NumPy 2.4.6 and pandas 3.1.1. Save the actual runtime and checkpoint provenance.
- Save complete AlphaGPT checkpoints after **0, 2, 4, 8, 16 and 32** AdamW steps. The optimizer uses constant learning rate 0.001, betas (0.9, 0.999), epsilon 1e-8 and weight decay 0.01. Retain the 1.0 gradient norm clip, LoRD with decay 0.001 and five iterations on its registered targets, EMA decay 0.95 with its first ten batches using the batch-mean baseline, elite reward scale 1.2, the adaptive entropy coefficient and the 1.0-nat entropy floor. The pilot update path has no entropy restart. Log any 20 consecutive online batches below the existing raw entropy threshold of 0.15 × log(vocabulary size).
- Use `approximate_log_pnl_v5_sign_safe_episodes_entropy`, the fixed-empty Training correlation pool and the 3 bp proxy cost. Preserve the eight-token grammar and original target-weight map. Each of 32 batches has **24 fresh slots and eight replay slots**, for **1,024 attempts**, up to **768 distinct fresh scorer calls**, and **256 replay cache hits** per seed. Count fresh exact duplicates as attempts and reuse the existing Training score cache. Save the attempt ledger, all 32 updates and cumulative counts and times at milestones.
- After all Training steps for a seed, load that seed's six read-only checkpoints and draw **96 new proposals** from each one in four groups of 24, in the same policy sampling mode as Training. The Torch CPU probe seed is `44000 + seed` at each checkpoint. Checkpoints share a probe stream within a seed as a common-random-numbers design. The laws of the sampled sequences can change with the model weights. The uniform-legal Random control uses Python RNG seed `46000 + seed` and generates 96 proposals with the same grammar. These streams are separate from optimizer and replay RNG state.
- Invoke the Training scorer once per diagnostic draw, including any exact repeat, to match all 96-call budgets. A repeat remains part of the sampled distribution and reduces the distinct count. No updates, elite-pool writes or follow-up optimization use probe data. There are 60 AlphaGPT probes, ten Random probes and **6,720** total diagnostic calls. The later checkpoint arms have consumed more Training calls and optimizer compute.
- All seeds share a new 1,200-second parent wall deadline. The inherited kernel budget also enforces ceilings of 1,800 wall and process CPU seconds per seed and 18,000 process wall and CPU seconds for the child study. Timing includes initialization, updates and checkpoint I/O through the saved checkpoint. Probe clocks include checkpoint verification, sampling and scoring. Reports use the measured times. The inherited soft CPU limit may further restrict execution.

## Metrics and interpretation

For each arm and seed, record 96 token sequences and score statuses with finite rewards. Primary probe means and percentiles include registered finite penalties for constant and VM-none results. Report mean, median, p75, p90, p95, syntax and scorer success rates, exact formula count and structural shapes after replacing feature names with a common placeholder. For successful scores, count unique float32 Training weight paths and unique binary long/cash paths by byte digest. Report mean absolute target-weight changes from initial cash and the analogous fee proxy per signal. Entropy in nats and the ratio `sum(observed entropy) / sum(log(legal count))` are separate from the financial objective. Save seed-level probe wall and CPU times. Compare endpoint parameter L2 movement with the corresponding initialization.

The primary descriptive effect is the **mean of the ten paired differences** in mean fresh probe Training Reward at step 32 minus step 0. Report each seed's difference, the sample SD, the number of positive pairs, and the 2.5th and 97.5th percentiles of 10,000 paired seed resamples from NumPy's default generator with seed 421. Compare the other milestones and Random to step 0 with the same descriptive procedure. Aggregate per-seed quantiles and diversity with equal seed weights. The seed intervals condition on the shared Training history and the registered sampling procedure. They do not estimate uncertainty across independent markets or dates.

Classify as **deterioration or sampling collapse** if the upper primary interval endpoint is below zero or at least five step-32 seeds have entropy at or below 50% of the legal maximum or at most 48 distinct formulas. Otherwise classify as **evidence of improved Training proposal quality** if the lower endpoint is above zero, and **no clear change** in the remaining cases. Inspect seed-specific and online collapse flags separately. Training dose is the whole prescribed update and feedback process. The primary contrast does not isolate AdamW, replay, regularization or additional feedback time. No checkpoint becomes a selected model.

Abort for wrong code or source hash, disallowed paths, a malformed or out-of-bounds prefix, invalid syntax, nonfinite or unexpected scorer errors, replay calling the scorer, missing updates or checkpoints, wrong AdamW counters, checkpoint hash mismatch, incomplete diagnostic budgets, or a time deadline. Preserve any partial artifacts and withhold classification if a seed or required probe is incomplete. Retain failed attempts and the completion receipt. This preregistration covers one study. Its results support one next research recommendation for owner review.
