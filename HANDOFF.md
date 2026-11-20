# AlphaMaster research audit handoff — 2026-11-18

- Branch `research/backtest-audit-holdout`; HEAD `666c20829c439f4947b0f4138ff622c8fda3a538`.
  Uncommitted work preserved; no push/merge/reset. User's `model_core/config.py` 20/32 edit
  and `.before-demo` backup are pre-existing and must remain untouched.
- P0 `cash_units_v2`: cash/units ledger, actual-notional friction, terminal close,
  reconciled trades, date-based metrics and 3 baselines. Training uses explicitly
  diagnostic `approximate_log_pnl_v4_train_only_search`. Transformer/vocab unchanged.
- P1: strict schema/Unix seconds, causal VM, fixed train/validation + 20-bar purge;
  train-only reward/IC/EMA/pools/restarts/annualization. Frozen one-time final receipt.
- New `research.py validate` reuses the final account reporter but opens only development
  data and scores Validation; E2E confirms it works with Holdout physically unavailable.
  Default smoke <=20/Batch32; explicit comparison flag allows only 100/500. Web uses fresh runs.
- Real SPY experiment `research_runs/SPY_audit_20261117/`: split only, 4,743 development
  rows and 722 Holdout rows; no new real-SPY training or evaluation. Explicit D1 /1000
  timestamp repair recorded; originals preserved. 2024+ was exposed by old demo,
  so it is not a pristine independent holdout.
- Reports: `docs/research_audit_final_report.md` (full file list/math/failure ledger/latest
  verification) and `docs/offline_research_workflow.md` (copyable commands). Quickstart links updated.
- Final **new** verification: 320 passed/19 failed/2 warnings (31.38s); freshly rerun
  pristine HEAD275 passed/same19 failed (6.08s); 180 Python blobs verified against HEAD.
  Core tests62 passed; synthetic E2E1 passed (2/8); five synthetic CSV imports passed.
  Actual localhost Web home/static/idle status all HTTP200, then stopped.
  18 stale assertions/fixtures/contracts, 1 legacy Config.INPUT_DIM issue; no new failures.
  Logs `/tmp/alphamaster-handoff-{suite,head,focused,e2e,web}.log`; exact commands in report.
- Protection snapshot: `/tmp/alphamaster-audit-originals-20261117.json`. Check original
  data/strategy/checkpoint/config hashes plus Web settings before completing a new task.
- Stop after final acceptance. Next user decision: manual source/adjustment verification,
  then a predeclared 20/100/500-step development plan. Do not consume real SPY Final Holdout
  or begin larger training merely because this handoff exists.
