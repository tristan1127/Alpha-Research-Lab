> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Phase 4B-2D · AlphaGPT research diagnosis

**Finding.** AlphaGPT averaged **1.35%** net on the frozen SPY Development Evaluation, versus **2.83%** for Random Formula Search. The paired estimate was **−1.47 percentage points (pp)** with a **95% interval of −10.02 to +7.15 pp**. AlphaGPT's parameters demonstrably moved. Fresh proposals showed a small improvement in Training Reward within the run, but learning attributable to the updates and transfer to net account returns remain inconclusive.

The evidence is the completed private run `spy_crsp_tier_b_20261125_v1`. It executed `f654fadf146a7719c1b669cfe80e1ac123c3baeb` under `spy_development_v2`, using CRSP Tier B SPY price-only data. This review is based on report commit `07cd22a7ffeba286ea4a6ba9f2ffe0daaa48522e`. [Original experiment report](phase4b2c_real_spy_experiment.md)

## 1. Paired comparison and budget

The ten complete pairs were seeds **42–51**. For each arm, the primary cutoff is the attempt containing its 192nd distinct Training scoring call, including calls that returned a failure status. It occurred at attempt **248 for AlphaGPT** and **192 for Random** in every pair. Both arms used the same eight-token grammar, Training scorer and per-pair time caps. Random draws uniformly from legal tokens at each step. The primary comparison matches scorer calls. The secondary comparison admits all 256 attempts per arm. Actual search CPU time, summed across seeds, was **30.45 s for AlphaGPT** and **26.44 s for Random**, including proposals and feedback. The shared caps were 1,800 wall and process CPU seconds per pair and 18,000 per study. The study recorded 142.89 s wall and 139.12 s CPU. [Registered runner](../../../studies/spy_development.py)

| Arm | Attempts per seed | Full Training calls | Primary Training calls | Primary successful scores | Full successful scores | Full duplicates | Optimizer updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AlphaGPT | 256 | 1,920 | 1,920 | 1,908 | 1,908 | 640 | 80 |
| Random Formula Search | 256 | 2,560 | 1,920 | 1,910 | 2,549 | 0 | 0 |

The full ledgers agree with all `scoring_started` events and the recorded rewards. All 23 unsuccessful calls across the full searches were classified as near-constant outputs by the Training scorer. Invalid syntax and Selection account failures were both zero. Each AlphaGPT batch contained 24 fresh calls and eight cache hits. Each seed used eight first-batch bootstrap repeats and 56 elite replay attempts. Those 64 slots were **25% of attempts**, contributed teacher-forced policy likelihood and cached reward, and used **zero** new scorer calls. The 64 slots drew from 38–47 distinct replayed formulas per seed. Every fresh sequence was distinct within each arm across the study, and the two arms shared no exact token sequences. [Proposal, scoring and replay implementation](../../../studies/alphagpt_pilot.py)

### Selection Validation champion rules

Each candidate required a successful first Training score and a successful Selection Validation account. Within each prefix, the champion maximized **net cumulative Selection Validation return at 3 bp one-way**, with earliest attempt as the tie-break. All 40 saved prefix-arm winners were reproduced from the candidate tables. The stage journal records all ten selections frozen before the first Development Evaluation began, and the cohort pins all ten selection files. The cost sensitivities use those same winners. AlphaGPT chose the same champion at both budgets in all ten seeds. Random changed at seeds 44, 47, 50 and 51 when it could choose from its last 64 calls. [Selection and freeze logic](../../../studies/spy_development.py)

| Seed | AlphaGPT primary net | Random primary net | Primary Δ (pp) | Fixed-attempt Δ (pp) |
| --- | ---: | ---: | ---: | ---: |
| 42 | −11.61% | −6.52% | −5.10 | −5.10 |
| 43 | −6.83% | +8.17% | −15.01 | −15.01 |
| 44 | +1.67% | −2.79% | +4.45 | +0.55 |
| 45 | +1.58% | −6.87% | +8.45 | +8.45 |
| 46 | −2.46% | +18.49% | −20.95 | −20.95 |
| 47 | −1.02% | +0.92% | −1.94 | +8.88 |
| 48 | +17.63% | −1.57% | +19.20 | +19.20 |
| 49 | +0.43% | +7.92% | −7.49 | −7.49 |
| 50 | +3.42% | −4.44% | +7.86 | −1.76 |
| 51 | +10.75% | +14.97% | −4.22 | +5.69 |
| **Mean** | **+1.35%** | **+2.83%** | **−1.47** | **−0.75** |

Differences use unrounded returns. The median primary difference was **−3.08 pp**, with sample SD **11.87 pp**, four AlphaGPT wins and zero ties. Leaving one seed out moved the primary mean from **−3.77 to +0.69 pp**, depending on the seed. The fixed-attempt means were 1.35% and 2.11%, with five AlphaGPT wins.

### Statistical uncertainty

Each saved primary path has 751 net open-to-open returns. Compounding each path reproduced its account return and paired difference. The registered bootstrap drew 2,000 samples with seed 420. Each draw concatenates 38 circular 20-session blocks and truncates to 751 intervals. One shared time index is used for both arms and all ten seeds. Each resampled path is compounded before averaging the ten differences. The 2.5th and 97.5th percentiles reproduced the recorded interval. The interval describes time-path uncertainty conditional on the ten frozen seed pairs, their Training and Selection outcomes, and this market. The seed SD describes search variability on that same historical path. Both sizeable gains and losses remain compatible with the interval. Equivalence would require a prespecified margin and a sufficiently narrow interval. [Registered bootstrap](../../../studies/spy_development.py)

## 2. What the policy learned

### Training Reward trajectories

The Training scorer uses causal factors, `log(Open[t+2]/Open[t+1])` labels and the registered 3 bp proxy cost on absolute target-weight changes. The single-asset FTMO-mode reward combines annualized proxy P&L, Sortino, Calmar, IC, trade-frequency and holding-time terms, exposure and consistency terms, an extra turnover penalty, sign-safe IC scaling and a token-repetition penalty. The correlation pool was fixed empty. The policy received this Training-only score and cached repeats. The optimizer logged a 32-slot mean with replay included. [Training scoring](../../../model_core/engine.py) · [Proxy objective](../../../model_core/backtest.py) · [Label timing](../../../data_pipeline/data_manager.py)

Each sequence below is the mean Training Reward of the **24 fresh calls** in batches 1–8, including finite failure penalties. Batch 1 samples the initial policy. Batch 8 samples the policy after seven updates. The eighth update occurs after the last proposals, so the final saved checkpoint has zero post-update proposals in this study.

| Seed | Fresh mean by batch 1–8 | Last-four minus first-four mean | Logged 32-slot mean, first → last |
| --- | --- | ---: | --- |
| 42 | +0.086, −0.433, +0.044, +0.042, +0.097, −0.054, +0.232, −0.178 | +0.089 | +0.191 → +0.054 |
| 43 | −0.498, −0.096, −0.635, −0.449, −0.193, −0.332, −0.469, −0.392 | +0.073 | −0.575 → −0.140 |
| 44 | −0.308, −0.290, −0.454, −0.235, −0.529, −0.156, −0.091, −0.261 | +0.062 | −0.223 → −0.026 |
| 45 | −0.442, −0.512, −0.180, −0.064, −0.317, −0.428, −0.211, −0.111 | +0.033 | −0.281 → +0.075 |
| 46 | −0.560, −0.059, −0.202, −0.287, −0.651, −0.243, −0.219, +0.014 | +0.003 | −0.551 → +0.198 |
| 47 | −0.225, −0.686, −0.429, +0.019, +0.037, −0.266, −0.370, −0.316 | +0.101 | −0.228 → −0.070 |
| 48 | −0.044, −0.359, +0.009, +0.052, −0.205, −0.379, −0.143, −0.139 | −0.131 | −0.026 → +0.084 |
| 49 | −0.204, −0.387, −0.155, −0.020, −0.230, +0.210, −0.239, −0.182 | +0.081 | −0.316 → +0.037 |
| 50 | −0.347, −0.440, −0.053, −0.008, −0.202, −0.178, +0.066, +0.013 | +0.137 | −0.545 → +0.185 |
| 51 | −0.161, −0.078, −0.220, −0.610, −0.407, −0.467, −0.097, −0.243 | −0.036 | −0.164 → −0.008 |

Fresh mean reward rose from **−0.247 to −0.206** between the first and last four batches, with eight seeds improving. The successful-only means were **−0.236 to −0.194**, also with eight improving. Grouping the first 192 Random calls into the same 24-call blocks yields **−0.229 to −0.291**, with four improving. These are descriptive within-run trends. The untrained AlphaGPT counterfactual is represented only by the first 24 fresh draws per seed.

The logged 32-slot mean moved from **−0.188 to +0.001**, while the eight replay slots moved from **−0.010 to +0.620**. Replay supplied **0.157 of the 0.188** increase in the mixed mean because later batches reused high-scoring formulas. Fresh reward oscillated across batches. The strongest AlphaGPT Development champion, seed 48 at +17.63%, came from the initial policy at attempt 7.

### Policy loss, entropy, gradients and parameters

The per-batch policy loss combines standardized advantages and token log likelihoods for fresh and teacher-forced proposals. Its scale changes with the sampled batch and replay mix. The logged baseline equals the batch mean in all 80 updates because the EMA warmup is ten steps. Mean raw entropy per batch ranged **3.758–3.993 nats** and the floor term was **zero in all batches** at the configured threshold of 1.0. Across fresh decisions, the ratio of total entropy to total legal maximum fell from **95.8% to 94.7%** from the first to last four batches, and declined from batch 1 to 8 in all ten seeds. Random's ratio is 100% by construction. The logs support modest concentration with substantial legal support still in use. [Update implementation](../../../model_core/engine.py) · [Training defaults](../../../model_core/config.py)

| Seed | Policy loss first → last | Policy loss min to max | Entropy first → last (nats) | Pre-clip gradient L2 min to max | Relative end-to-end parameter L2 |
| --- | --- | --- | --- | --- | ---: |
| 42 | 11.67 → 19.72 | −8.43 to 19.72 | 3.864 → 3.871 | 14.21 to 23.56 | 1.77% |
| 43 | −4.59 → 18.23 | −4.59 to 23.39 | 3.758 → 3.785 | 16.40 to 29.31 | 1.82% |
| 44 | 7.94 → 19.67 | −5.79 to 19.67 | 3.954 → 3.770 | 16.45 to 23.45 | 1.79% |
| 45 | 16.07 → 16.74 | −17.86 to 20.52 | 3.943 → 3.840 | 16.60 to 24.51 | 1.77% |
| 46 | 1.22 → 17.03 | −4.00 to 20.01 | 3.919 → 3.880 | 13.33 to 34.74 | 1.75% |
| 47 | 3.03 → 19.14 | −4.62 to 19.98 | 3.867 → 3.823 | 17.47 to 34.41 | 1.77% |
| 48 | 3.00 → 19.55 | −7.33 to 23.55 | 3.982 → 3.896 | 13.12 to 29.61 | 1.76% |
| 49 | −8.41 → 19.33 | −8.41 to 19.33 | 3.780 → 3.836 | 16.87 to 28.10 | 1.81% |
| 50 | −12.08 → 18.57 | −12.08 to 20.64 | 3.932 → 3.955 | 15.40 to 34.04 | 1.79% |
| 51 | 1.08 → 18.99 | 1.08 to 19.74 | 3.904 → 3.794 | 14.49 to 32.02 | 1.77% |

Eight `optimizer_batch_finished` records per seed match the 80 Training update records. Each initial AdamW state was empty and each final state had 35 parameter slots all at step 8. In each seed **305,022–305,023 of 306,175** saved parameter values changed, with finite weights and relative L2 computed as `||final − initial||₂ / ||initial||₂`. The configured gradient clip was 1.0 and every recorded pre-clip norm exceeded it. AdamW and LoRD were active in the update path. The artifacts establish optimizer activity and parameter movement. Missing diagnostics include intermediate weight snapshots, post-clip and per-layer norms, separate gradient contributions from reward and entropy, and a fixed diagnostic sample from each checkpoint. The reward drift is suggestive. Its attribution to learning and its economic transfer remain open. [Checkpoint serialization](../../../studies/alphagpt_pilot.py) · [Optimizer and regularization](../../../model_core/engine.py)

### Formula diversity and champion transfer

Every formula in both arms was eight tokens. Each row below uses 192 fresh distinct formulas per arm, including constant-score failures. A shape replaces each feature token with the same placeholder and retains operator identities and positions. The matched samples used 62 operator types in aggregate in each arm. AlphaGPT averaged 4.296 operator tokens per formula versus 4.290 for Random. Across AlphaGPT's operator tokens the most frequent were `IF_GT` (995), `GATE` (924) and `SUB` (212). Random's top three were `IF_GT` (984), `GATE` (967) and `DIV` (194). The two conditional operators occupied the final slot in **72.5%** of AlphaGPT and **74.3%** of Random proposals. Their prevalence under the uniform-legal sampler makes the shared grammar a plausible contributor. Behavioral duplicates and correlated position paths are unmeasured. [Vocabulary](../../../model_core/vocab.py) · [Random sampler](../../../studies/baseline_research.py)

| Seed | Operators/formula Alpha / Random | GATE + IF_GT Alpha / Random | Distinct shapes Alpha / Random |
| --- | --- | --- | --- |
| 42 | 4.33 / 4.28 | 188 / 195 | 191 / 191 |
| 43 | 4.19 / 4.18 | 212 / 205 | 191 / 192 |
| 44 | 4.17 / 4.34 | 202 / 189 | 192 / 192 |
| 45 | 4.43 / 4.38 | 182 / 182 | 191 / 191 |
| 46 | 4.42 / 4.23 | 188 / 207 | 191 / 192 |
| 47 | 4.16 / 4.39 | 204 / 183 | 191 / 191 |
| 48 | 4.42 / 4.27 | 172 / 200 | 192 / 192 |
| 49 | 4.34 / 4.28 | 184 / 196 | 192 / 191 |
| 50 | 4.35 / 4.29 | 184 / 196 | 192 / 191 |
| 51 | 4.15 / 4.26 | 203 / 198 | 191 / 192 |

Among eligible matched-prefix candidates, median within-seed Spearman correlation between Training Reward and net Selection return was **0.098** for AlphaGPT (range **−0.032 to +0.296**) and **0.049** for Random (range **−0.051 to +0.103**). Ranking used average ranks for ties. Both champions' mean Training percentile was near the **57th percentile**. The mean winner exceeded its seed's median Selection candidate by **30.56 pp** for AlphaGPT and **32.79 pp** for Random. Mean champion Selection returns were **34.67%** and **36.51%**. These are selected maxima from 2018–2020. Their difference from the later period mixes selection effects and changes in market conditions.

| Seed | Alpha champion attempt (batch) | Alpha Training Reward (rank / eligible) | Alpha Selection net | Random champion attempt | Random Training Reward (rank / eligible) | Random Selection net |
| --- | --- | --- | ---: | ---: | --- | ---: |
| 42 | 41 (2) | +0.361 (88 / 191) | +33.33% | 46 | +0.349 (86 / 192) | +40.43% |
| 43 | 168 (6) | +0.690 (16 / 191) | +33.71% | 18 | +0.655 (36 / 192) | +41.87% |
| 44 | 235 (8) | +0.191 (95 / 191) | +28.16% | 177 | −2.842 (191 / 191) | +29.67% |
| 45 | 76 (3) | −1.343 (164 / 192) | +29.54% | 135 | +0.847 (5 / 192) | +47.47% |
| 46 | 48 (2) | +0.744 (26 / 189) | +40.67% | 7 | +0.753 (23 / 190) | +34.44% |
| 47 | 181 (6) | −0.235 (116 / 190) | +28.39% | 68 | +0.670 (41 / 190) | +29.62% |
| 48 | 7 (1) | +0.346 (96 / 189) | +44.28% | 28 | −0.854 (121 / 191) | +29.68% |
| 49 | 175 (6) | +0.700 (35 / 192) | +39.47% | 150 | +0.704 (32 / 190) | +44.89% |
| 50 | 85 (3) | −1.424 (177 / 191) | +29.25% | 106 | −1.071 (136 / 191) | +36.46% |
| 51 | 39 (2) | +0.696 (23 / 192) | +39.91% | 53 | −1.345 (163 / 191) | +30.55% |

The proxy uses target weights times forward log price returns, with approximate linear costs and extra score terms. The Selection and Development ledger has actual traded notional at the next open, post-fee equity, rebalancing as the invested weight drifts, compounded cash and units, and a terminal liquidation fee. The weak Training-to-Selection rank relation documents poor transfer of the proxy ranking across both the objective and the period. Training-period account ledgers and decomposed per-candidate reward terms were omitted from the run artifacts, so these two sources of the gap cannot be isolated here. [Proxy scoring](../../../model_core/backtest.py) · [Account engine](../../../backtest_viz/engine.py)

## 3. Economics of the frozen formulas

### Costs and churn

At 3 bp one-way, mean AlphaGPT turnover was **71.43×** starting equity and fees **2.14%** of starting equity. Random averaged **61.75×** and **1.85%**. The stored fee totals equal turnover × the one-way rate, including terminal liquidation, for every saved scenario, prefix and method. The cost totals are cash paid in initial-equity units. The difference between the net returns at two recorded rates measures the realized compound sensitivity on the frozen strategy.

| One-way cost | AlphaGPT primary net | Random primary net | Primary Δ (pp) | Fixed-attempt Δ (pp) |
| --- | ---: | ---: | ---: | ---: |
| 1.5 bp | +2.47% | +3.77% | −1.30 | −0.62 |
| 3 bp | +1.35% | +2.83% | −1.47 | −0.75 |
| 6 bp | −0.82% | +0.98% | −1.80 | −0.99 |

Increasing cost from 1.5 to 6 bp reduced the mean by **3.29 pp** for AlphaGPT and **2.78 pp** for Random. The 1.5 bp estimate still favored Random. Seed 47 and 50 AlphaGPT champions each closed 104 long runs in Development and produced **46.3%** of the arm's turnover across the ten seeds. They also ranked around the **98th percentile** of AlphaGPT Selection candidate turnover in their own seeds.

| AlphaGPT seed | Final operator | Selection → Development turnover | Development fees / initial equity | Development net at 1.5 / 3 / 6 bp |
| --- | --- | --- | ---: | --- |
| 47 | `GATE` | 189.20× → 173.01× | 5.19% | +1.67% / −1.02% / −6.19% |
| 50 | `IF_GT` | 178.36× → 157.52× | 4.73% | +5.90% / +3.42% / −1.38% |

Both formulas combine conditional output with rolling inputs. Seed 47 uses `TS_STD_10`, `TS_ARG_MIN_5` and `TS_ARG_MAX_5` before `GATE`. Seed 50 uses `CS_RANK` and `TS_QUANTILE_10` before `IF_GT`. The aggregate turnover establishes persistent churn for these two. Exact branch switches, threshold crossings and weight changes are unrecorded. AlphaGPT had greater turnover in three of ten pairs and its median was **52.91×** versus **71.31×** for Random. Across the other eight pairs the means were **47.98×** versus **68.07×**. Frequent rebalancing is a plausible cost mechanism in particular formulas. Instability under perturbations remains untested. [Conditional operators](../../../model_core/ops.py)

### Exposure and holding periods

Formula targets are continuous long/cash weights from 0 to 1. The ledger applies `tanh` and the 0.05 deadband, then clamps negative weights to zero. The stored exposure is the mean invested weight across 751 holding intervals. The mean uninvested weight was **71.54%** for AlphaGPT and **73.20%** for Random. Each reported trade is a completed contiguous long run. Its entry and exit give two allocation changes, with additional size rebalances possible during a run. [Position function](../../../strategy_manager/signal.py) · [Trade accounting](../../../backtest_viz/engine.py) · [Reported exposure and turnover](../../../studies/baseline_research.py)

The saved accounts include aggregate trade count and turnover and the primary formula return paths. Per-open weights, fills, fee journals and trade durations were omitted. A bound is possible using those saved fields. With `N = 751`, mean weight `e`, closed runs `T` and nonzero return intervals `Z`, the held interval count is at least `max(T, ceil(N × e), Z − T)` and at most `min(N − T + 1, floor(N × e / 0.05))`. A cash interval can show a fee at entry, and positive weights are at least 0.05. One zero-weight interval separates consecutive long runs. Dividing the held count by runs bounds mean holding duration.

| Arm | Mean invested weight | Mean completed runs | Bound on mean share of fully flat intervals | Bound on mean hold per run (sessions) |
| --- | ---: | ---: | --- | --- |
| AlphaGPT | 28.46% | 46.6 | 6.07–53.98% | 10.43–23.35 |
| Random Formula Search | 26.80% | 35.8 | 6.54–58.72% | 13.13–47.89 |

These are means of per-account bounds. The high-churn AlphaGPT champions give tighter duration bounds of **3.35–6.23 sessions** for seed 47 and **3.60–6.23** for seed 50. Exact median holding periods, calendar time in cash, and the allocation of turnover between entries, exits and resizing require the missing journals.

### Chronological concentration

Each saved holding return is assigned to the year of its ending open, using the frozen, hash-matched pre-2024 session calendar. Year returns compound the original intervals from the saved paths with positions and fees carried through year boundaries.

| Ending-open year | Intervals | Mean AlphaGPT net | Mean Random net | AlphaGPT positive seeds | Random positive seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2021 | 250 | +2.14% | +6.15% | 6/10 | 9/10 |
| 2022 | 251 | −6.71% | −6.89% | 0/10 | 1/10 |
| 2023 | 250 | +6.32% | +4.05% | 10/10 | 9/10 |

The biggest relative shortfall was in 2021. Both arms lost most consistently in 2022, and AlphaGPT recovered more in 2023. The year rows compound within each account before averaging and therefore cannot be added to reconstruct the cohort's full-period simple return. Within each account, the ten best and ten worst intervals contributed on average **+19.26 and −22.40 log percentage points** for AlphaGPT and **+19.91 and −22.92** for Random. Concentration on both tails is large compared with mean full-path log gains of **+1.05** and **+2.45**. The calendar slices show variation across periods. A market up/down or volatility attribution would require saved aligned market and weight paths. The classical daily paths were omitted.

## 4. Classical strategy comparison

All rows use the same price-only account conventions and 3 bp rate. Formula rows average ten accounts. Classical results match across seeds. Cash earns zero interest in this ledger. Sharpe and Sortino use the saved account-period return convention, including fees and a zero benchmark return. Drawdown is the peak-to-trough equity loss magnitude. [Benchmark rules](../../../studies/baseline_research.py) · [Risk metrics](../../../backtest_viz/metrics.py)

| Method | Cumulative net | CAGR | Sharpe | Sortino | Max drawdown | Exposure | Turnover | Fees / initial equity | Completed runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cash | 0.00% | 0.00% | 0.00 | 0.00 | 0.00% | 0.00% | 0.00× | 0.00% | 0 |
| Buy & Hold | 29.37% | 9.03% | 0.58 | 0.82 | 27.13% | 100.00% | 2.29× | 0.07% | 1 |
| Momentum 20 | 12.15% | 3.92% | 0.40 | 0.54 | 15.27% | 60.85% | 68.96× | 2.07% | 34 |
| Mean Reversion 20 | 18.01% | 5.72% | 0.48 | 0.69 | 17.30% | 38.48% | 89.95× | 2.70% | 40 |
| Random Formula Search | 2.83% | 0.86% | 0.12 | 0.19 | 13.65% | 26.80% | 61.75× | 1.85% | 35.8 |
| AlphaGPT | 1.35% | 0.39% | 0.09 | 0.13 | 13.61% | 28.46% | 71.43× | 2.14% | 46.6 |

- **Buy & Hold** captured the entire rise from first to last execution open at the cost of a single round trip and the largest drawdown. Its realized Sharpe and Sortino also led the cohort. It held all 751 intervals.
- **Momentum 20** held when the close exceeded its level 20 sessions earlier. It held 457 intervals, spent 294 fully in cash and averaged 13.44 sessions per completed run. It had the smaller drawdown of the two timing benchmarks.
- **Mean Reversion 20** held when the close was below its 20-session simple trailing mean. It held 289 intervals, spent 462 fully in cash and averaged 7.225 sessions per run. It earned more than Momentum with lower exposure, higher fee drag and a 2.03 pp larger drawdown. Its realized exposure timing was more profitable on this path.
- **Formula champions** had lower mean drawdowns than the three invested classical strategies and smaller net returns and risk-adjusted ratios. Cash recorded zero drawdown and zero return, with risk ratios set to zero by convention.

For the binary classical strategies, each completed run multiplies gross wealth by `(1 − c) / (1 + c)` at cost rate `c`. Dividing out this multiplier once per run gives the same gross returns from all three saved rates. Buy & Hold, Momentum and Mean Reversion earned gross **29.45%**, **14.46%** and **20.88%**, with 3 bp compound cost drag of **0.08**, **2.31** and **2.87 pp** respectively. This puts the timing difference between Momentum and Mean Reversion in the price moves they captured, with costs reducing the gap. For the fractional formula accounts the observed cost-rate sweep gives the direct comparison.

A descriptive scaling divides each account's `log(1 + net return)` by `751 × mean invested weight` and expresses the result in bp per full-exposure-equivalent session. Buy & Hold, Momentum and Mean Reversion yield **3.43**, **2.51** and **5.73 bp**. AlphaGPT and Random average **0.14** and **0.26 bp** after scaling each seed. Cash has a zero denominator. The measure includes realized fees and describes return intensity under each account's actual timing.

## 5. Evaluation integrity and evidence limits

Training covered 2,258 eligible signals from 2008-12-12 through 2017-11-30. Selection Validation covered 736 signals from 2018-01-02 through 2020-12-02. Development Evaluation covered 751 signals from 2021-01-04 through 2023-12-27, with last maturity and liquidation on 2023-12-29. The runs used causal warmup, two 20-session purges and two-bar label maturity. The Development Evaluation is now **exposed** for research decisions. Future confirmatory splits must exclude the 2021–2023 window. The Final Holdout from 2024 onward stayed sealed.

CRSP Tier B supplies a historical opening proxy with unknown annual release and without a saved independent opening-print reconciliation. The results use price-only accounts with zero cash interest and exclude dividends. Performance claims apply to this instrument, sample and ledger. The diagnostics read only the experiment artifacts, the checked-out source used to interpret them, and two hash-pinned metadata files (`bundle.json` and `sessions.csv`) to date the saved returns. All calculations were post hoc summaries of frozen results.

The receipt, study manifest, frozen-cohort selection hashes, per-seed result and checkpoint chains, and source digests were verified. The audit reconciled the ten attempt journals against saved Training records and recomputed terminal return, CAGR, Sharpe, Sortino and drawdown from all twenty primary formula paths. All **78** files in the private report directory matched their initial SHA-256 snapshot.

| Frozen artifact | SHA-256 |
| --- | --- |
| Study manifest | `b67110c70af807ed6821f07a626b96122f31cd74e3e05b94ce3675b55fab863b` |
| Frozen cohort | `b7d7ff5bc8d5c5cf337f37b19cbe3c510ad3e98e855e4df8940d2c4eae5fcd2e` |
| Study result | `b6d8c11bc236ede8750f2838a3f2f7eeb5a504b8b8a89c9634728232fd719a87` |

To reproduce the checks from the run directory, join `seed_*/attempts.jsonl` to `training.json` by arm and attempt. End each common prefix at the 192nd call and rank the successful `selection.json` candidate accounts by descending `metrics.total_return` and ascending attempt. For the paired tables, read `seed_*/result.json` under `cost_scenarios[rate][prefix]`. For time-path checks, use `primary_holding_period_returns`, apply the registered bootstrap and map each return to the second through last execution opens. The private data and checkpoint contents remain in the original storage location.

## 6. Ranked diagnostic hypotheses

| Rank | Hypothesis | Frozen evidence and remaining test |
| ---: | --- | --- |
| 1 | Eight steps may change the policy without materially improving the quality of its fresh proposals. | Parameter movement is verified. The +0.041 fresh-reward drift and the initial-policy winner in seed 48 leave the causal effect open. Test with a frozen initialization and fixed-checkpoint probes. |
| 2 | The Training score is a weak guide to Selection quality. | Both arms have low Training-to-Selection rank correlations. Successful candidates with low Training ranks sometimes win Selection. A Training-only exact-ledger objective can help distinguish scoring mismatch from temporal instability. |
| 3 | Temporal transfer and winner selection dominate the observed arm gap. | Both arms' Selection winners sit far above their candidate medians and their Development returns fall sharply. The paired lead changes across calendar years. Evaluate on unseen assets and locked earlier chronological regimes. |
| 4 | Replay may raise the logged mean while contributing little to fresh proposal quality. | Replay accounts for roughly 84% of the mixed-reward rise. An eight-update, matched-call replay-off arm would test the fresh-proposal effect. |
| 5 | High churn can erase gains from promising signals. | Two AlphaGPT champions generated 46% of its turnover and were sensitive to 3–6 bp costs. The frozen cost ladder quantifies sensitivity. An exact-ledger reward would test whether candidate economics improve. |
| 6 | Conditional grammar and entropy can shape diversity without improving account quality. | Syntactic variety was high in both arms and conditional endings were common in both. Raw entropy stayed far above the floor. Measure behavioral diversity before changing the grammar or floor. |

The checked budgets, selection, optimizer steps, costs and uncertainty calculation reconciled. The identified issues are instrumentation gaps and research hypotheses. A correctness defect would need independent evidence.

## 7. Proposed preregistration for the next experiment

**Owner approval required.** This is a draft protocol with proposed seeds, windows and decision thresholds. Lock the approved protocol, source digests, code revision and analysis script before the first real-data run.

1. **Register a new, outcome-blind pre-2024 panel.** A proposed roster is IWM, EFA and IEF, subject to license, data coverage, opening evidence and documented prior-exposure checks by a custodian. The proposed chronology is eligible Training through 2010 after the pinned causal warmup, Selection Validation in 2011–2013, and a sealed Test in 2014–2020. Freeze calendar boundaries, two-bar label maturity, two 20-session purges and eligibility rules by instrument. Record the two Test strata 2014–2016 and 2017–2020 for descriptive reporting. If provenance or coverage fails, revise the registration before any outcomes are opened. Keep SPY 2021–2023 as exposed development evidence and keep all 2024-onward data sealed.
2. **Run the smallest causal comparison first.** Pair 30 prespecified seeds (100–129) per instrument for the original eight-update online policy, AlphaGPT with its initialization frozen, and uniform-legal-token Random Formula Search. Use the same grammar, scoring and account rules. Initialize both neural arms identically within each pair and match sampling mode, RNG rules, and the 24 fresh and eight replay slots per batch. Preserve feedback, replay selection and likelihood computation in the frozen arm and bypass parameter updates. Give each arm identical ceilings of 192 distinct Training calls, 256 attempts, 60 process CPU seconds and 120 wall seconds on the same single-worker CPU configuration. Charge all applicable initialization, sampling, scoring, cache, replay and update time. Score early failures against the budget. Select from the common attained first-call prefix across all three arms and log successes, attempts, compute and the separate Selection/Test ledger time. Predeclare that any pair below 180 matched calls, missing an arm or breaching isolation invalidates the confirmatory readout. Retain those receipts. The panel permits up to 51,840 Training calls across 270 arm runs. Equal ceilings delimit the comparison even when actual usage differs. Validate the proposed caps on a synthetic engineering fixture before approval.
3. **Freeze once and specify the decision rule.** Confine optimizer feedback and replay bookkeeping to Training scores. Rank all successful in-prefix candidates on the locked Selection Validation window by 3 bp net cumulative return, then earliest attempt. Hash candidates, checkpoints, timing ledgers and the whole cohort before the custodian gives one Test readout. Use mean paired compounded 3 bp net Test return difference with equal instrument and seed weights. Register the two trained-minus-control contrasts, a proposed practical point threshold of **+1 pp** for each and require both multiplicity-adjusted intervals to exclude zero on the positive side. Use 97.5% two-sided intervals per contrast, 5,000 paired draws with a pinned bootstrap seed of 421, paired seed resampling and synchronized 20-session circular time blocks across the arms and panel on the aligned session calendar. Register 40-session blocks as a sensitivity. The inference covers the registered panel and seed protocol. Record per-instrument and per-stratum outcomes, drawdown, risk ratios, costs and exposure as secondary diagnostics. If the joint rule fails, report each interval and whether it rules out the proposed practical gain.
4. **Probe optimizer dose before expanding the search.** Under a separately approved diagnostic registration, save checkpoints at steps 0, 2, 4, 8 and 16 on the Training partition. Sample an independent, fixed-budget 96-call probe from each frozen checkpoint using registered proposal seeds. Keep probe feedback outside training and log optimizer and probe budgets separately. Plot fresh-reward tails, normalized entropy, distinct signal and weight-path counts, and Selection quality at fixed call count. Interpret the dose curve with the registered ten-step EMA warmup in view. Any new candidate policy selected after a Test readout requires a different previously unexposed Test.
5. **Test mechanisms one at a time if warranted.** Prioritize the replay contrast and a Training-only exact-ledger objective at 3 bp. Replay-off can keep eight updates and 24 fresh slots per update with the eight replay slots unused, matching fresh-call and compute ceilings. Log the changed advantage mix. Compare the original proxy with `log(final Training account equity)` using the same cost and terminal rules and fixed Selection ranking. An explicit turnover penalty, if later needed, gets its own registered scale and comparison. Test the entropy bonus separately with the floor fixed and instrumented. Defer a floor ablation until the floor contributes in a registered diagnostic. Measure exact token diversity, duplicate Training weight paths and their association with Selection quality before changing which candidates qualify.
6. **Preserve enough evidence to explain the result.** Write per-step optimizer state and parameter summaries, fresh versus cached reward distributions, entropy relative to legal support and fixed checkpoint probe results. Save hash-pinned timestamped target weights, units, equity, traded notional, costs and entry/exit journals for frozen accounts and classical benchmarks. Retain gross P&L and fees separately to relate Training proxy components to realized account performance. Save the audit ledger for test access and owner sign-off.

Return the diagnosis and draft preregistration for owner review. A new experiment requires separate authorization.
