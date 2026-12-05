# V1.0 research and simulated trading

This release connects ingestion, causal features, bounded symbolic discovery,
cross-sectional baselines, predictive evaluation, portfolio construction,
accounting, risk controls and durable local execution. Its acceptance data is
synthetic. It does not establish a profitable strategy or validate a live broker.

## Architecture

```mermaid
flowchart LR
    A[Explicit CSV or seeded synthetic panel] --> B[Causal cross-sectional features]
    B --> C[Momentum / reversal / volatility]
    B --> D[NumPy Ridge]
    B --> E[Bounded symbolic search]
    C & D & E --> F[Purged temporal selection and Rank IC / quantiles]
    F --> G[Close-time target weights]
    G --> H[Next-open portfolio backtest]
    H --> I[Shared cash and holdings ledger]
    H --> J[Local simulated broker replay]
    J --> I
    J --> K[Atomic state / reconciliation / kill switch]
    F & H & K --> L[Hash-checked report and existing web console]
```

| Module | Responsibility |
| --- | --- |
| `research_platform/data.py` | Validated panels, explicit CSV input, deterministic synthetic generation |
| `cross_section.py` | Causal features, named symbolic interface, chronological model selection and evaluation |
| `accounting.py` | Shared signed fractional-unit ledger, adverse fill costs and exposure checks |
| `portfolio.py` | Target construction, next-open atomic baskets, daily marked NAV and metrics |
| `execution.py` | Broker protocol, local orders, lifecycle, risk admission, persistence and reconciliation |
| `demo.py`, `__main__.py` | Frozen configuration, source/runtime provenance, stage receipts and CLI |
| `web/platform.py`, `web/static/platform.js` | Synthetic-only endpoints and an extension to the existing Backtests page |

Historical `model_core`, joint research, anatomy and diversity protocols are
unchanged. Existing `backtest_viz.metrics` and immutable artifact utilities are
reused. The new named symbolic grammar does not reinterpret historical VM token
IDs or change its normalization or production weights.

## Data and temporal validation

The explicit CSV schema is `date,symbol,open,close,eligible`, with eligibility
encoded as 0/1. Duplicate identities, invalid prices, infinity and malformed
axes are rejected. Absent symbol/date rows become ineligible with missing
prices. This does not supply an exchange calendar: the caller must include
every intended session and provide authorized prices and point-in-time membership.
`Panel` eligibility means membership at signal time, not future tradability.
Separate price availability controls valuation and execution.

Momentum uses 20-session returns, reversal uses negative 5-session returns and
low volatility uses negative 20-session return standard deviation. Cross-sectional
average ranks use only that date's eligible assets. Explicit gaps break rolling
windows; prices and returns are never forward-filled. A label for close t is
`open[t+2] / open[t+1] - 1`, with both opens required. Future membership changes
do not censor an outcome after an eligible signal; this is not a delisting model.

The default demo has 320 business-day observations and eight fictional assets,
seed 42. Train occupies the first half, validation the next quarter and test
the final quarter. Labels must mature inside the training/validation boundary:
two signal dates are purged at each boundary. No test data chooses models.
All returned trading scores before test are NaN.

Ridge alpha is selected from 0.1, 1 and 10 on validation Rank IC, then refitted
using only labels matured by validation end. The symbolic search evaluates
24 formulas from named features and NEG/ADD/SUB/MUL, keeps six training finalists
and chooses on validation. It is a bounded reusable engineering baseline, not
AlphaGPT retraining or a new formal research phase.

Rank IC is daily Spearman correlation using average ranks. ICIR is mean daily
IC divided by sample standard deviation, without annualization. Constant or
insufficient cross-sections are unavailable, not assigned invented IC values.
Three quantiles retain score ties in the same bin; bins may be empty. Their
uncosted mean returns and top-minus-bottom spread are predictive diagnostics,
not investable portfolio results. The last two test dates lack matured labels.

## Portfolio accounting and risk

Targets at close t execute only at open t+1. The upper half of scores is
equal-weighted in long-only mode; long-short gives equal gross to the two tails.
Position caps and unavailable scores leave capital unused. Constant scores
produce cash. The demo fixes Ridge as its portfolio model before seeing test
results, targets gross exposure 0.8, and uses 0.20 target position caps against
0.25 admission limits. This headroom accommodates sequential paper-order checks.

The engine solves post-cost target equity, executes signed fractional units,
deducts commissions from cash and applies adverse slippage to fill prices.
Default single-side costs are 1 bp commission and 2 bp slippage. NAV equals
cash plus signed holdings at current prices. Short proceeds enter cash and
short liabilities remain in NAV. There is no free reset of holdings at gaps.

Every held position needs a fresh open and close mark. Requested fills need a
valid open. Missing marks/fills stop the run with a dated error; unheld missing
quotes are harmless. No dynamic universe shrinkage or missing-return imputation
is used to manufacture a continuous NAV. Final positions are marked at close,
without a fictitious liquidation.

Opening baskets must satisfy post-cost gross, net, long-only and per-position
limits. Close-time breaches due to price drift are explicitly reported; the
next opening basket must restore compliance. There is no intraday margin model.
Standalone broker orders must pass limits individually and may reject an atomic
backtest basket's intermediate state, particularly at exact caps. Rejections
remain visible and stop the demo instead of weakening risk limits.

Returns are successive close NAV changes. Sharpe and Sortino use 252 periods
per year, zero risk-free rate, population standard deviation and the RMS of
negative returns respectively. Undefined ratios follow the reused metric
helper's zero convention. Maximum drawdown includes initial capital; turnover
is one-way absolute traded reference notional divided by pretrade opening NAV.
Cash, holdings, fills, commissions, slippage, gross/net exposure and leverage
are retained for every session.

## Execution and resume

`Broker` is an independent protocol; `SimBroker` never imports a live adapter.
Order states are accepted, pending, filled, cancelled and rejected. Stable
client IDs are idempotent across restarts; a different payload with a reused
ID is rejected. Freshness, future-time, monotonic account clock, order-notional,
position, gross/net and cash checks run before fills. There is one pending
order per account; multiple pending orders would require reservations.

The kill switch rejects new orders and cancels pending ones. Explicit flattening
can close existing holdings while killed, requires fresh quotes, applies costs
and bypasses the order-size cap only for liquidation. It does not submit live
orders. File locks serialize writers. Atomic state replacement, checksums and
fill replay validate cash/holdings and lifecycle consistency; checksums are
corruption detection, not authentication against an attacker who can rewrite files.

The demo replays the long-only backtest's orders through the same ledger, then
reconciles final NAV and persists the kill switch as enabled. Long-short is
tested in the backtest and broker unit tests; the integrated replay is long-only.
Stages are data → research → portfolio → execution → complete. Each commit
records artifact hashes; resume requires an unbroken stage prefix, unchanged
configuration/source/runtime and matching artifact bytes. An interrupted paper
stage safely retries stable IDs. `--stop-after` exercises stage recovery.

## Limits and next integration boundary

This is a complete offline engineering demonstration, not production deployment.
Real data requires reviewed native prices, exchange calendars, instrument and
corporate-action handling, authorization, delistings and point-in-time membership.
V1 has one currency, fractional units, market fills, no partial fills, liquidity,
FX, borrowing availability/fees, financing or corporate actions. The local broker
is single-account and POSIX file-lock based. The legacy UI's other workflows
remain available, but the V1 demo endpoint accepts no user data paths or broker
credentials. Optional IBKR integration is deferred; no live validation is claimed.

Any formal historical experiment requires a separately frozen owner-run protocol.
SPY from 2024-01-01 remains sealed; historical artifacts and research weights are
unchanged. Do not push the inherited history as a release without the repository's
restricted-data/history review.
