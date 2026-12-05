> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../RESEARCH_INDEX.md).

# macOS AlphaMaster offline research quickstart

Use the existing Python 3.11 `.venv` in `$HOME/Quant-Lab/AlphaMaster`.
Local OHLCV only: no broker, credentials, MT5, or trading execution. Do not use `run.py`.
The full accounting definitions, failure ledger and comparison workflow are in
[research_audit_final_report.md](research_audit_final_report.md); copyable research steps
are in [offline_research_workflow.md](offline_research_workflow.md).

## Synthetic verification (no real SPY data)

```bash
cd $HOME/Quant-Lab/AlphaMaster
MPLCONFIGDIR=/tmp/alphamaster-matplotlib .venv/bin/python -m pytest -q \
  tests/unit/test_research_accounting.py \
  tests/unit/test_research_causality.py \
  tests/unit/test_research_isolation.py \
  tests/unit/test_research_web_training.py \
  tests/unit/test_walk_forward_gap.py
```

This includes synthetic split → 2-step/Batch-8 Training → one-time synthetic Final
Holdout evaluation. It never consumes SPY Holdout. The broad suite still has 19
reproduced legacy failures; see the audit.

## Prepare a separate real-data smoke experiment

These commands are instructions, not jobs run during the audit. The existing
`research_runs/SPY_audit_20261117/` split remains untrained and unevaluated.

```bash
.venv/bin/python research.py split \
  --data-file data/SPY_D1.parquet \
  --experiment research_runs/SPY_smoke_v1 \
  --holdout-start 2024-01-01 --time-repair daily-seconds-div1000 \
  --prior-exposure demo_exposed --commission 0.02 --slippage 0.01

.venv/bin/python research.py train \
  --experiment research_runs/SPY_smoke_v1 \
  --from-scratch --steps 2 --batch-size 8 --seed 42
```

The timestamp repair applies only to the original damaged D1 file; omit it for
correctly imported CSVs. Existing experiment directories are never overwritten.
Smoke training permits 1–20 steps and Batch 2–32. No old strategy/checkpoint is resumed.
Final evaluation is a separate explicit command, not part of routine smoke testing.
The old demo already used SPY 2024+; that interval is not a pristine independent test.

## Existing Web UI

```bash
.venv/bin/python run_web.py --port 8765
```

Open `http://127.0.0.1:8765` and choose the split **train_validation** Parquet, not
original damaged SPY or sealed Holdout. Every Web start writes a new
`research_runs/web/run_*/` directory, capped at 20 steps/Batch 32. Progress and strategy
export follow that run. Web artifacts are development-only, ineligible for formal
final evaluation. The layout is unchanged.

## Manually downloaded daily CSV

```bash
.venv/bin/python scripts/import_stooq_csv.py \
  --input $HOME/Downloads/spy_us_d.csv \
  --symbol SPY --output data/imported_20261118/SPY_D1.parquet
```

Use a new output directory. Required columns: `Date,Open,High,Low,Close,Volume`.
HTML verification pages and duplicate dates are rejected. Unix-second UTC date
labels and OHLCV are validated; source hashes are saved in a sidecar manifest.
Verify split/dividend adjustments separately: this is not certified total-return data.
No network download, additional dependency or system security change is needed.
