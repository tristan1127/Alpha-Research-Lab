# V1.0 engineering contracts

Status: implementation contract, 2026-12-04. Historical research modules and
artifacts remain unchanged. New code lives in `research_platform/`; no new
dependencies, network calls, training or broker credentials are needed.

## Data and research

- `data.Panel(open, close, eligible, provenance="synthetic")`: three pandas
  DataFrames with identical increasing, unique DatetimeIndex and unique symbol
  columns. Prices are positive finite numbers or explicit NaN; eligibility is
  boolean point-in-time membership, never derived from future availability.
- `data.validate_panel(panel)` rejects malformed axes/prices/masks.
- `cross_section.build_features(panel)` returns named date-by-symbol frames.
  Close-time features use only the observed prefix; gaps remain missing.
- `cross_section.forward_returns(panel)` labels signal t with
  `open[t+2] / open[t+1] - 1`, never filled across missing sessions.
- `cross_section.run_research(panel, *, train_end, validation_end, seed=42)`
  returns `scores` (model-name to full aligned DataFrame), `evaluation`
  (JSON-safe out-of-sample Rank IC/ICIR/quantiles), and `selection` (frozen
  symbolic formula, training/validation bounds, Ridge settings). Train, choose
  on validation, then evaluate after validation; labels crossing each boundary
  are purged. No selection using the reported test interval.

## Accounting and portfolio

- `accounting.TradingCosts(commission_bps=1.0, slippage_bps=2.0)` uses single-side
  basis points; adverse slippage changes the fill price, commission changes cash.
- `accounting.RiskLimits(long_only=True, max_gross=1.0, min_net=0.0,
  max_net=1.0, max_position=0.25)` validates finite exposure bounds.
- `accounting.Ledger(initial_cash)` owns `cash`, `holdings` (symbol to signed
  fractional units), `fills` (JSON-safe records). `nav(prices)` requires fresh
  marks for every nonzero holding. `execute(symbol, quantity, price, costs,
  *, order_id, timestamp)` applies one signed fill and returns its record;
  callers validate risk before executing. `check_risk(prices, limits)` rejects
  nonpositive NAV or excessive realized exposures.
- `portfolio.weights_from_scores(scores, eligible, *, mode="long_only",
  gross=0.9, max_position=0.25)` returns aligned target weights, with insufficient
  assets retained as cash and tied scores handled deterministically.
- `portfolio.backtest(panel, targets, *, initial_cash=100000.0, costs=None,
  limits=None)` returns `ledger` (dated DataFrame), `fills`, `metrics`, and
  explicit execution/support metadata. Targets decided at close t execute only
  at open t+1. Missing quotes for a held position fail closed; an unavailable
  target cannot be treated as a free fill. No implicit return imputation.

## Simulated execution

- `execution` provides a broker-independent order contract and local `SimBroker`
  using the SAME accounting Ledger and cost/risk contracts. Orders carry a
  stable client order ID; retries cannot duplicate fills. Persist orders,
  holdings, cash and the kill switch atomically; reconcile on resume.
- Validate stale/future timestamps, finite quantities/prices, position and
  gross/net limits, outstanding orders, and cash/exposure after costs.
  Expose rejected, accepted, filled and cancelled states with reasons.
- Kill switch rejects new orders and cancels pending ones; flattening is an
  explicit operation and may fail if quotes are unavailable. No live adapter
  is required for V1.0; never call the legacy MT5 execution path.

## Integration

`python -B -m research_platform demo --output DIRECTORY [--resume]` creates
deterministic synthetic data, frozen configuration, selected research models,
portfolio ledgers, paper-order receipts and a JSON report. Resume verifies
configuration/input/artifact hashes. Extend the existing web console with a
synthetic-only demonstration and read-only report views. Distinguish research
diagnostics, simulated NAV and actual broker evidence in all outputs.
