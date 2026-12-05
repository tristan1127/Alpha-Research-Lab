# V1.0 verified evidence · 2026-12-04

## Synthetic engineering demonstration

The default CLI run used Python 3.11.18, NumPy 2.4.6 and pandas 3.1.1; 320
synthetic sessions, eight assets, seed 42 and initial cash 100,000. It selected
Ridge alpha 10 and symbolic expression `reversal momentum MUL` using only
training/validation data. Train ended 2020-08-12, validation 2020-12-02 and
synthetic test began 2020-12-03. Two dates were purged per boundary.

| Test-period result | Long only | Long-short |
| --- | ---: | ---: |
| Account dates / valued dates | 80 / 80 | 80 / 80 |
| Final NAV | 99,857.05344566457 | 98,558.47299960008 |
| Total return | -0.142947% | -1.441527% |
| Maximum drawdown | 3.590977% | 2.989047% |
| Sharpe | -0.060866 | -1.379220 |
| Sortino | -0.085851 | -1.778102 |
| Fills | 383 | 632 |
| Commission | 277.358223 | 278.743384 |
| Slippage | 554.713280 | 557.486751 |

Each of five model evaluations has 78 matured test dates. Long-only paper replay
produced 383 unique fills, exactly zero final NAV difference, no pending orders,
and a persisted enabled kill switch. Missing returns imputed: zero. These figures
are deterministic engineering evidence, not market performance or profitability.

The automated suite covers causal prefixes, untouched-test model selection,
ingestion, arithmetic, long/short constraints, missing marks, order replay,
freshness, kill/cancel/flatten, state corruption, persistence rollback, all-stage
resume, an injected mid-execution interruption and manifest tampering. Browser
checks exercise the real synthetic API, report resume, five model rows, two
portfolios, English/Chinese and 1440/390-pixel layouts. Final suite counts are
recorded in the release handoff.

## Completed Phase 5A-7 historical diagnostics

The owner completed all 30 cells and audited the six shareable files. Research
commit: `60935e4a45b0feb49f4aac7821503fda1cb2fff1`. Run:
`~/QuantData/Alpha-Research-Lab/runs/phase5a7-diversity-owner-v1/`.
The five payload SHA-256 hashes were rechecked against `report-commit.json` during
this engineering session. No report was regenerated or overwritten.

- 49,675 broad candidate VM evaluations and 5,181 diagnostic evaluations.
- AlphaGPT mean correlation-greedy capacity: 9.3 at T32, 82.5 at T256 and 617.9
  at T1024. Top-20 feasibility recovered from 0/10 to 10/10 seeds.
- Primary breadth contrast: +10.7 capped capacity; Holm-adjusted p=0.0078125.
- Broader caches retain substantial semantic diversity; reward-ranked candidate
  concentration persists. Maximizing diversity alone substantially degrades
  observed economic performance.
- No statistically established economic superiority over random search.
- All findings are exploratory Selection diagnostics, not fresh confirmation.

## Why 383 of 736 dates survive

All 4,138 successful ensemble rows report 383 complete portfolio dates. A
single read-only reconstruction of the frozen Selection support, with zero
formula evaluations, reproduced the saved return-support mask exactly.

The fixed-roster proxy intersects every asset's eligibility, finite returns and
identical signal/entry intervals. Five assets' missing support covers 353 union
dates. Their individual unavailable-date counts are 163, 156, 156, 128 and 1
(overlapping counts, not additive). There were **zero interval disagreements
among otherwise eligible assets**. This is causal-support loss, not a NAV cash
book or bootstrap arithmetic error.

Targeted inspection found four assets affected by the existing large-move review
flag (absolute close move over 50%, quality bit 256), at five source observations.
The existing pipeline excludes unreviewed observations and their dependent
relative features. A single such event breaks 21 feature observations; the
134-observation common dependency window for every legal length-eight formula
extends that exclusion. Label maturity and overlapping events then explain the
long unsupported spans. The fifth asset contributes one overlapping unavailable
label date and no additional union-date loss. Source flags and per-asset detail
remain private; no raw prices or return vectors are included in this release.

The saved complete-date mask has two supported runs (257 and 126 dates) and two
unsupported runs (163 and 190 dates). Using the unchanged circular block generator,
2,000 replicates, seed 5707 and minimum support 128:

| Block length | Minimum complete dates in a draw | Draws below 128 |
| --- | ---: | ---: |
| 20 | 173 | 0 / 2,000 |
| 60 | 65 | 7 / 2,000 |

The report requires **every** replicate to be supported. Those seven invalid
draws explain `unavailable_resampled_support` for all 264 otherwise available
60-day return contrasts. Dropping failed draws or filling dates would change
the frozen protocol. Neither was done.

The new portfolio engine therefore separates signal eligibility from account
valuation: existing holdings always need a current mark, and unavailable marks
stop the account. It does not reinterpret the historical 383-date proxy as an
investable 736-date NAV. Source quality review and a certified execution calendar
remain prerequisites for any future owner-run historical portfolio study.
