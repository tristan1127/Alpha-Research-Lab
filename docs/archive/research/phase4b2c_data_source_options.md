> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# Phase 4B-2C SPY data source options

The provider-specific intake and two evidence profiles are ready for read-only preflight. Real-data execution remains blocked by the absence of a licensed, documented SPY bundle and its trusted manifest checksum. The workspace inventory found the previously identified SPY parquet and older development partition. Their filenames do not establish provenance or permission, and their price rows were left unread.

## Source comparison

| Source | Coverage and price definition | Access and recommendation |
| --- | --- | --- |
| NTU Singapore WRDS / CRSP | CRSP documents Arca opening prices from March 8, 2006. Its CIZ `DlyOpen` is the first price after the market opens. SPY's first usable row, historical venue, and full OHLCV coverage depend on the licensed release and security identity. | NTU Library lists CRSP through WRDS for current NTU staff and students, with a WRDS account or Day Pass and an NBS subscription. **First choice for Tier A** if the owner confirms eligibility, local research-use rights and sufficient independent evidence. [NTU Library CRSP entry](https://libguides.ntu.edu.sg/az/databases) · [CRSP historical open coverage](https://www.crsp.org/crsp_pdf/crsp-us-stock-indexes-databases-data-descriptions-guide-crspaccess/) · [CRSP CIZ field guide](https://www.crsp.org/wp-content/uploads/guides/CRSP_Cross_Reference_Guide_1.0_to_2.0.pdf) |
| Owner-supplied CSV or Parquet | Coverage, adjustment, venue and revision lineage come from the original provider and documented export. A file extension or ticker filename establishes none of these. | **First choice for Tier B** if an existing, legitimately obtained export has adequate history and the owner can document permitted use and authentic price fields. It can qualify for Tier A with the additional independent checks. |
| Yahoo Finance / yfinance | Yahoo publishes historical OHLCV and separates `Adj Close`, which includes split and dividend adjustments. This adapter uses the source's documented split-only quote columns. Full pre-seal SPY coverage and historical vintages were unverified. | Tier B fallback for an already authorized export. Yahoo documents CSV download as a Gold feature subject to instrument availability. Its Singapore terms require express prior permission for automated collection. The yfinance library supplies no access rights. [Yahoo download policy](https://help.yahoo.com/kb/finance/historical-prices-adjusted-close-sln2311.html) · [Yahoo adjusted-close definition](https://in.help.yahoo.com/kb/adjusted-close-sln28256.html) · [Yahoo Singapore terms](https://legal.yahoo.com/sg/en/yahoo/terms/otos/index.html) · [yfinance adjustment and repair settings](https://ranaroussi.github.io/yfinance/reference/yfinance.price_history.html) |
| Massive Stocks Custom Bars | The documented full-history tier reaches 2003. The native JSON envelope identifies split adjustment, and `adjusted=false` gives unadjusted bars. Aggregate opens derive from qualifying trades. | Tier A alternative when an appropriately licensed complete export and opening, vintage and corporate-action evidence are already available. The earlier strict bundle remains supported. [Massive Custom Bars](https://massive.com/docs/rest/stocks/aggregates/custom-bars) · [Massive adjustment policy](https://massive.com/knowledge-base/article/is-massives-stock-data-adjusted-for-splits-or-dividends) |
| Tiingo EOD | Product-wide historical coverage reaches 1962 and includes ETFs. The API documents raw and adjusted OHLCV, cash dividends and split factors. Full SPY dates, publication evidence and the relevant entitlement require confirmation. | Conditional alternative through the local-file adapter if suitable history and usage rights are already available. [Tiingo EOD coverage](https://www.tiingo.com/products/end-of-day-stock-price-data) · [Tiingo EOD field definitions](https://www.tiingo.com/documentation/end-of-day) |

State Street identifies the fund as SPY on NYSE Arca. That is current listing evidence. Before fixing the CRSP start, the owner should verify SPY's historical security and venue mapping by PERMNO, the first nonmissing native `DlyOpen`, and uninterrupted session coverage in the specific CIZ release. March 8, 2006 is documented venue coverage, not a measured SPY row. [State Street SPY fund identification](https://www.ssga.com/us/en/intermediary/etfs/state-street-spdr-sp-500-etf-trust-spy)

## Evidence profiles and opening prices

- **Tier A · Verified Research Data.** Requires licensed native unadjusted OHLCV, a versioned calendar and source release, independent corporate-action coverage, regular-session open definitions, and publication/revision evidence. The price reference must cover every admitted session. Its definition, source version and comparison rationale are supplied before selection, along with a nonnegative absolute USD tolerance. All nonzero differences are counted, with a maximum and up to ten examples. Deviations beyond the locked tolerance block the bundle. An unresolved split also blocks unadjusted-price accounting.
- **Tier B · Exploratory Historical Development.** Requires a licensed, identifiable export, delivery date, explicit native price convention, and a versioned calendar. It records any supplied corporate actions and revision lineage. Its receipt labels the limits on opening-price verification, historical revisions and point-in-time vintages. The next-open fill is a historical simulation at the provider's Open. Split-only prices may embed retrospective adjustments. Dividend-adjusted OHLC is ineligible for price-only accounting.

A first trade, a vendor aggregate open and an official opening auction print can have different definitions. Tier A's reconciliation assesses the supplied source price against a comparable independent regular-session reference. The rationale must address event definitions and the economic size of the tolerance. The v2 profiles retain the source prices, label the fills as proxies, and use scheduled core openings for UTC session labels. The prior Massive v1 path retains its exact equality check and verified execution timestamps. Both tiers use the existing ledger's price-only return convention, excluding cash distributions and interest. A dividend-aware ledger would require a separate protocol.

## Versioned chronology

| Registered window | First required session | Total-bar floor | Training minimum | Selection minimum | Development minimum |
| --- | --- | ---: | ---: | ---: | ---: |
| `spy_2004_2023_v1` | 2004-01-02 for v2 | 4,500 | 2,000 | 600 | 600 |
| `spy_arca_20060308_2023_v1` | 2006-03-08 | 3,940 | 2,000 | 600 | 600 |

Both windows end with the 2023-12-29 session and exclude 2024 onward. Training retains the 698 unscored causal warm-up bars and ends before the 20-session purge into the first 2018 session. Selection Validation covers 2018–2020 with a 20-session purge into 2021. Independent Development Evaluation covers 2021–2023. Two bars provide label maturity at each boundary. The March 2006 floor adds 698 warm-up bars, two 20-session purges, two terminal maturity bars, and the three minimum signal counts. Each segment's minimum is separately enforced.

| Validation evidence | Total sessions | Training signals | Selection signals | Development signals |
| --- | ---: | ---: | ---: | ---: |
| 2004 window, generated test calendar | 4,955 | 2,750 | 725 | 740 |
| March 2006 window, generated test calendar | 4,415 | 2,210 | 725 | 740 |
| Actual SPY source coverage | Pending | Pending | Pending | Pending |

The two generated calendars exercise the arithmetic and do not represent historical exchange sessions. Read-only preflight derives actual counts and boundaries from the source's verified session calendar joined one-to-one to genuine prices. A further change to the start date would require a separately registered window.

## Intake and custody

[`spy_preflight.py`](../../../studies/spy_preflight.py) selects Massive, CRSP, local, or Yahoo and verifies an explicitly chosen tier and window. Each adapter interprets only its source fields. A common gate validates the seal, schedules, complete opens, maturity, windows and hashes. [`spy_development.py`](../../../studies/spy_development.py) records the adapter, evidence profile and window in the preflight, study manifests, seed artifacts and study receipt. Preflight records source metadata as supplied, raw-file hashes, the canonical digest and independent digests of the three causal prefixes.

1. Provide a **physically pre-seal** directory with `bundle.json` and its trusted SHA-256. The v2 top-level keys are `schema=spy_source_bundle_v2`, `source_adapter`, `evidence_tier=A|B`, `evidence_profile`, `study_window`, `symbol=SPY`, `exchange=ARCX`, `currency=USD`, `frequency=D1`, `start`, `end_exclusive=2024-01-01`, `bars_file`, `source_metadata`, and `files`. The profile IDs are `verified_research_data_v1` and `exploratory_historical_development_v1`. The `files` mapping pins the exact evidence bytes.
2. Supply `sessions.csv` with `session,close_et` using the actual exchange calendar. Use original Massive JSON envelopes for Massive. For CRSP use CSV or Parquet with `PERMNO,DlyCalDt,DlyOpen,DlyHigh,DlyLow,DlyClose,DlyVol`. For a local file use `session` or `date` with `open,high,low,close,volume`. Yahoo uses `Date,Open,High,Low,Close,Volume`; any separate `Adj Close` is left out of the canonical data. File names are `massive_bars.json`, `bars.csv`, or `bars.parquet` as appropriate. If an older vendor file needs a field-name export, retain the original source checksum and describe the export in its provenance.
3. In `source_metadata`, document `provider`, `dataset_id`, `delivered_utc`, `license_reference`, `licensed_for_study`, `acquisition_method`, `calendar_source_version`, `open_definition`, `adjustment_reference`, and `price_adjustment` (`unadjusted` or `split_adjusted`). Include `source_version` and `revision_reference` when available. The named providers are `Massive Stocks Custom Bars`, `CRSP`, and `Yahoo Finance`. CRSP requires `permno`, `security_identity_reference`, and the release version. Yahoo accepts `licensed_provider_export` or `authorized_yfinance` with prior permission evidence, tool version, and explicit false `auto_adjust`, `back_adjust` and `repair`. The loader performs no download or repair.
4. For Tier A add `custodian`, `source_version`, `revision_reference`, `availability_reference`, `corporate_action_source_version` and independently supported attestations `verified_complete_preseal_session_coverage`, `verified_as_published_before_next_open`, `verified_corporate_action_coverage` and `verified_regular_session_open_definition`. Supply `opening_prints.csv` with `session,price,open_utc,bar_available_utc` and a top-level `reconciliation` object with `independent_source_version`, `reference_open_definition`, `comparison_rationale`, and decimal-string `tolerance_usd`. Supply `actions.csv` with `session,kind,value` for dividends and any documented splits. Tier B can supply the actions file when available. Retain the supporting license, release and evidence records privately.

The trusted hash binds custody evidence to the reviewed export. The loader checks file bytes, identifiers, calendar coverage, date uniqueness and price integrity. Licensing and independent evidence must come from the owner or authorized custodian. Both tiers reject missing opens, extra sessions, and bundled post-seal rows without imputing prices or truncating mixed-date input. The original [Massive v1 bundle contract](phase4b2c_data_preflight.md) has its own compatibility path.

The AlphaGPT and Random Formula Search code, fixed-empty Training pool, sign-safe objective, long-only accounting, three-basis-point one-way cost, CPU/seed limits and matched comparison prefixes are inherited. Development Evaluation still opens after the full cohort's selection is frozen. Historical B2-C receipts keep their original protocol identifiers. The v2 path maintains distinct vocabulary, feature, objective and accounting versions.

## Verification and next input

The focused and regression selection passed **106 tests with zero failures, skips or deselections**, including 22 new cases. Fixtures exercise each adapter, both tiers, native adjustment handling, wrong source or tier, missing/duplicate opens, independent open reconciliation, source/manifest hashes, post-seal rejection, and immutability of earlier inputs under Development Evaluation price perturbation. The earlier Massive exact-match tests passed.

```bash
phase_python=$HOME/Quant-Lab/AlphaMaster/.venv/bin/python
export MPLCONFIGDIR=/private/tmp/alpha-b2c-data-mpl
export HYPOTHESIS_STORAGE_DIRECTORY=/private/tmp/alpha-b2c-data-hypothesis
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1 PYTHONDONTWRITEBYTECODE=1

"$phase_python" -m pytest -p no:cacheprovider -q --tb=short \
  tests/unit/test_spy_source_adapters.py tests/unit/test_spy_development.py \
  tests/unit/test_alphagpt_pilot.py tests/unit/test_baseline_research.py \
  tests/unit/test_phase4b16_golden_prefix.py tests/unit/test_phase4b16_math_and_provenance.py
```

Two read-only CLI checks ran from implementation commit `c5bbe4c98fa6e2bf554d37f64bac5b3b7710f0a4`. Both verified the prior pilot at its original executed revision `67bf884f39f1b679f076198b7545cae1e17e2941` and returned code 2 for missing input.

| Source and profile | Receipt under `research_runs/phase4b2c_data` | SHA-256 |
| --- | --- | --- |
| CRSP Tier A, March 2006 | `crsp_a/preflight.json` | `4bdd9273969b4daf74adc7d21bde6a1467eb71168489e6a1818fa7b5370051e8` |
| Local Tier B, 2004 | `local_b/preflight.json` | `c2853c7d61df7887275ab9ca5732bf3001b345fcc207fa3e3ee5255f1d48648a` |

For Tier A, confirm NTU/WRDS export and local research-use rights with the institution, then stage a bounded CRSP CIZ release with the opening and vintage evidence. For Tier B, identify an already permitted local export and document its source, license, calendar and adjustment basis. An authorized Yahoo export is a fallback subject to the same coverage check. Once the owner supplies the bundle and trusted digest, run a fresh **read-only** preflight with the selected source, tier and window.

```bash
"$phase_python" spy_development.py \
  --source crsp --tier a --study-window spy_arca_20060308_2023_v1 \
  --bundle "$spy_bundle_dir" --bundle-sha256 "$spy_bundle_digest" \
  --pilot-run /private/tmp/alpha-research-lab-phase-4b-2-b/research_runs/phase4b2b/synthetic_416_seed42 \
  --output research_runs/phase4b2c_data/crsp_read_only
```

The exact remaining blocker is a qualifying source export with permission and the corresponding trusted custody manifest. No real-data seed ran and the Final Holdout stayed sealed.
