> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Phase 4B-2E · AlphaGPT Training dose diagnosis

**Evidence of improved Training proposal quality.** Across ten paired seeds, mean fresh probe Training Reward rose from **−0.2258** at initialization to **−0.0972** after 32 updates. The paired change was **+0.1286**, with a 95% paired seed interval of **+0.0566 to +0.1953**. Nine seeds improved. The step-8 effect was effectively zero. The gains arose during the later part of this schedule and apply to fresh draws scored on the Training period.

## Registered execution

The owner authorized one Training-only study on seeds **42–51**. The protocol and exact code fingerprints were committed in `b7161d837990726b35f127aaaf9c0cf9d2465663` before execution. The run verified the approved CRSP Tier B bundle manifest and read the hash-pinned 2,958-bar Training prefix only. It used 2,258 eligible signals, with last label maturity on **2017-12-04**. The original AlphaGPT architecture, `v9217a2c0d91a` vocabulary, `recursive_ema_jump_warmup_v1` features and `approximate_log_pnl_v5_sign_safe_episodes_entropy` scorer were used. Selection Validation, Development Evaluation and the Final Holdout stayed outside the study. [Preregistration, source hashes and failure conditions](../../phase4b2e_training_dose_preregistration.md)

All ten seeds reached 32 AdamW updates. Each used 1,024 online attempts, including 768 distinct fresh scorer calls and 256 replay cache hits. Across the study this was **320 updates**, **7,680 online Training calls** and **2,560 replay hits**. The 38 unsuccessful online scores were all near-constant factors and retained their registered finite penalties. The optimizer used the pinned 0.001 learning rate, norm-1 clipping and LoRD regularization. Checkpoints at 0, 2, 4, 8, 16 and 32 preserve model, optimizer, RNG, EMA and replay-pool state.

Each checkpoint and the Random control received 96 diagnostic scorer calls per seed, for **6,720** calls. Torch probe streams matched across checkpoint doses within each seed and were separate from training RNG. The Random arm used a separately seeded uniform-legal-token sampler. Probes ran from saved states after online updates and returned feedback only to the diagnostic ledger. All arms draw from the same registered eight-token grammar. [Training and probe runner](../../../studies/spy_training_dose.py)

## Fresh proposal quality

The table averages seed-level statistics. Rewards include the registered finite failure penalties. The paired intervals resample the ten seed differences 10,000 times with seed 421. Step 32 versus step 0 is the registered comparison. Other intervals describe the trajectories and Random comparison.

| Checkpoint | Mean | Median | p75 | p90 | p95 | Δ mean vs step 0 | 95% paired seed interval | Positive pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0 | −0.2258 | 0.3008 | 0.5303 | 0.7534 | 0.8018 | — | — | — |
| 2 | −0.2191 | 0.2481 | 0.5206 | 0.7365 | 0.8064 | +0.0067 | −0.0532 to +0.0707 | 4/10 |
| 4 | −0.1845 | 0.3065 | 0.5242 | 0.7688 | 0.8090 | +0.0413 | −0.0233 to +0.0957 | 7/10 |
| 8 | −0.2258 | 0.2615 | 0.5116 | 0.7379 | 0.7879 | +0.0001 | −0.0419 to +0.0422 | 5/10 |
| 16 | −0.1538 | 0.3386 | 0.5372 | 0.7799 | 0.8103 | +0.0720 | +0.0032 to +0.1417 | 6/10 |
| 32 | −0.0972 | 0.3457 | 0.5833 | 0.7802 | 0.8102 | **+0.1286** | **+0.0566 to +0.1953** | **9/10** |
| Random | −0.1993 | 0.2904 | 0.5291 | 0.7537 | 0.7940 | +0.0266 | −0.0275 to +0.0763 | 6/10 |

The endpoint change had seed SD **0.1185** and ranged from **−0.0928 to +0.2706**. Step 32 exceeded Random by **0.1020** on average and in **six** seeds. The median and p75 moved more than the p95, which was essentially flat from step 16 to 32. An additional tail diagnostic found 301 of 960 initial proposals below −1 versus 269 at step 32. Each endpoint had seven near-constant scores, and their successful-only means moved from −0.2128 to −0.0833.

| Seed | Step 0 | Step 2 | Step 4 | Step 8 | Step 16 | Step 32 | Random | 32 − 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | −0.0920 | −0.1590 | +0.0243 | +0.0113 | +0.0504 | +0.0720 | −0.2401 | +0.1640 |
| 43 | −0.2874 | −0.1657 | −0.1796 | −0.2981 | −0.2768 | −0.0294 | −0.1920 | +0.2580 |
| 44 | −0.2804 | −0.0963 | −0.1685 | −0.3465 | −0.0669 | −0.2299 | −0.1886 | +0.0505 |
| 45 | −0.2472 | −0.3506 | −0.2931 | −0.2316 | −0.0476 | −0.0282 | −0.2581 | +0.2190 |
| 46 | −0.2958 | −0.2350 | −0.1826 | −0.2451 | −0.0643 | −0.1758 | −0.3665 | +0.1201 |
| 47 | −0.1936 | −0.2105 | −0.3044 | −0.2118 | −0.2254 | +0.0770 | −0.2035 | +0.2706 |
| 48 | −0.2864 | −0.4232 | −0.1580 | −0.1846 | −0.3243 | −0.0699 | −0.1391 | +0.2165 |
| 49 | −0.1800 | −0.2036 | −0.3201 | −0.2623 | −0.2023 | −0.1142 | −0.1071 | +0.0658 |
| 50 | −0.2183 | −0.2628 | −0.1215 | −0.3245 | −0.3008 | −0.3111 | −0.1357 | −0.0928 |
| 51 | −0.1770 | −0.0844 | −0.1418 | −0.1642 | −0.0800 | −0.1629 | −0.1618 | +0.0141 |

The fixed probes test the distribution reached by the full training schedule. The step-0 arm controls for initialized policy sampling, and Random gives a same-call grammar baseline. Later policies have more optimizer steps, scorer interactions and cumulative compute. The comparison cannot isolate the separate effects of AdamW, replay, LoRD or the EMA baseline. Seed resampling conditions on the same SPY Training history. The result supplies no independent market or period evidence for financial generalization.

## Mechanism diagnostics

### Fresh versus replay reward

The mixed online reward weights 24 fresh and eight replay rewards. From updates 1–8 to 25–32, the mixed mean rose by **0.2565**. The fresh contribution was **0.1245** and the replay contribution **0.1320**, about **51.5%** of the observed rise. The replay slots increasingly reused high Training scores. The improvement in fresh checkpoint probes independently supports a shift in fresh proposal quality beyond the change in replay composition.

| Updates | Online fresh mean | Cached replay mean | Logged 32-slot mean |
| --- | ---: | ---: | ---: |
| 1–8 | −0.2263 | +0.3049 | −0.0935 |
| 25–32 | −0.0603 | +0.8330 | +0.1630 |

### Entropy, diversity and cost proxies

All probes were syntactically legal and had 96 distinct token sequences per seed. Shape counts retain operator identities and positions with all feature tokens replaced by a placeholder. Behavioral counts compare exact successful Training vectors by hashing either float32 weights or their long/cash masks. Equal counts for those two fingerprints reflect this sample. They leave near-equivalence between different vectors unmeasured.

| Checkpoint | Scorer success | Unique formulas | Shapes | Weight paths | Long/cash paths | Entropy nats | Entropy / legal max | Fee proxy bp/signal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 99.27% | 96.0 | 95.9 | 95.2 | 95.2 | 3.897 | 96.17% | 0.2716 |
| 2 | 99.27% | 96.0 | 95.8 | 95.2 | 95.2 | 3.888 | 95.64% | 0.2731 |
| 4 | 99.69% | 96.0 | 95.6 | 95.6 | 95.6 | 3.863 | 94.91% | 0.2749 |
| 8 | 99.58% | 96.0 | 95.9 | 95.6 | 95.6 | 3.854 | 94.52% | 0.2696 |
| 16 | 99.48% | 96.0 | 95.7 | 95.5 | 95.5 | 3.820 | 93.48% | 0.2625 |
| 32 | 99.27% | 96.0 | 95.8 | 95.2 | 95.2 | 3.743 | 91.53% | 0.2570 |
| Random | 99.69% | 96.0 | 95.8 | 95.7 | 95.7 | 4.041 | 100.00% | 0.2694 |

The decline in normalized entropy shows some concentration while exact formula and behavioral diversity remained high. Zero seeds met the registered step-32 collapse flag or the sustained online raw entropy flag. Mean absolute target-weight change fell from **0.0905** to **0.0857** per signal. The fee proxy is that quantity at 3 bp per unit of weight change from initial cash. It measures the scorer's approximate cost input and excludes cash/units ledger effects.

### Gradients, baseline and weights

All 320 raw gradient norms exceeded 1.0, ranging **13.119–37.501**. The measured post-clip range was **0.99999978–1.00000014**. Online raw batch entropy ranged **3.661–3.993 nats**. The configured entropy floor contributed zero loss in all 320 updates.

The first ten updates used the batch-mean baseline as registered. At update 10 the mean batch reward and baseline across seeds both equaled **+0.0412**. At update 11 the mean batch reward was **+0.0668** and the EMA baseline was **−0.1798**, while mean policy loss rose from **19.14** to **38.46**. Individual logged losses ranged from **−17.86** to **93.93** across the study. Their scale reflects sampled log likelihoods, standardized advantages and replay. The change at the warmup boundary shows why loss values across these stages are a poor standalone indicator of improving proposal quality.

By step 32, **305,022–305,023 of 306,175** parameter values changed per seed. Relative weight L2 movement averaged **3.92%** and ranged **3.81–4.02%**. At step 8 it averaged **1.78%** alongside a nearly flat probe difference. The endpoint probe gain and the checkpoint movement are distinct observations. [Registered optimizer and loss implementation](../../../model_core/engine.py)

## Compute, evidence and verification

These are per-seed means. Training clocks are cumulative through the saved checkpoint. Probe clocks cover the corresponding 96-call operation separately. The full study took **206.14 wall seconds** and **202.28 process CPU seconds**. The 70 probes took **79.08 wall seconds** and **77.67 process CPU seconds** in total.

| Checkpoint | Cumulative fresh calls | Replay hits | Attempts | Training wall s | Training CPU s | Probe wall s | Probe CPU s | Relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0.006 | 0.005 | 1.142 | 1.119 | 0.00% |
| 2 | 48 | 16 | 64 | 0.747 | 0.738 | 1.195 | 1.156 | 0.75% |
| 4 | 96 | 32 | 128 | 1.483 | 1.460 | 1.190 | 1.160 | 1.17% |
| 8 | 192 | 64 | 256 | 2.955 | 2.919 | 1.171 | 1.152 | 1.78% |
| 16 | 384 | 128 | 512 | 6.280 | 6.109 | 1.106 | 1.097 | 2.64% |
| 32 | 768 | 256 | 1,024 | 12.490 | 12.265 | 1.143 | 1.124 | 3.92% |
| Random | — | — | — | — | — | 0.961 | 0.958 | — |

The 111 existing regression checks and two new isolation and reproducibility checks passed. The new prefix test checks the exact read boundary and digest rejection. The synthetic run reproduced identical checkpoint probe draws and verified unchanged checkpoint hashes and caller RNG state after probing. The real-data audit independently reconciled the 320 updates, scoring events, cached replay and all 60 checkpoint hashes, and recomputed the paired endpoint interval. All ten initial and step-8 checkpoints matched the original Training states bit for bit, including optimizer and RNG state. The first 256 attempted formulas, feedback, token entropy and update metrics also matched for each seed. The audit read original Training artifacts only. Their hashes matched the prior inventory. [Focused tests](../../../tests/unit/test_spy_training_dose.py)

Private artifacts are under `~/QuantData/CRSP/reports/spy_crsp_training_dose_20261125_v1`. Open `report.html` for six charts and checkpoint tables. `summary.json` contains seed-level metrics, differences and checkpoint digests. Each seed's `training.json` contains cumulative attempts and update diagnostics, `attempts.jsonl` retains the corresponding batch attempt IDs and scoring events, and `probes.json` stores proposal outcomes. The report can be reconstructed from completed run artifacts using the pinned report script. [Report generator](../../../studies/spy_training_dose_report.py)

| Private artifact | SHA-256 |
| --- | --- |
| `manifest.json` | `5ac4a22c85187591a1974e87990d54fb5eb9eef64fdf77a1afa2a8a9d918ff82` |
| `cohort.json` | `3bbd4dd78af46a07ab643ad82bb95ed50123d1a1fb2b5067ea2e46ad81b6e7fb` |
| `summary.json` | `88cfb124ee26a1ba75cade8cf78d1ceb11cf7c4bd6cf06f5d3b936959d685d50` |
| `report.html` | `49221177a0bf9ac84e17a1043d755eecae98f72366cbde64a0dfe87864280719` |

## Recommended next direction

**Run a controlled reward-alignment experiment under a separate registration.** The schedule shifted fresh proposals toward the existing Training objective. The upper tail changed little after step 16, and Phase 4B-2D found weak rank transfer from the proxy to Selection account returns. Hold the optimizer dose, seeds, calls, grammar and compute ceilings fixed in a paired comparison of the existing proxy and an exact net Training ledger reward at the registered cost. Freeze formulas before testing account transfer on a separately authorized, previously unexposed pre-2024 panel. This study selects no deployment checkpoint. A follow-up requires separate owner authorization. [Phase 4B-2D diagnosis](phase4b2d_research_diagnosis.md)
