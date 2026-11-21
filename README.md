# Alpha Research Lab

Alpha Research Lab is an offline research toolkit for discovering and evaluating interpretable quantitative factors. A Transformer searches over formula tokens, a stack machine evaluates those formulas on OHLCV features, and a separate account simulator reports their performance under explicit timing and cost assumptions.

## Capabilities

- Validate one instrument at a time from local Parquet. Import an existing daily Stooq CSV or generate synthetic bars for setup checks.
- Search for factor formulas with AlphaGPT and replay the selected formula with StackVM. Frozen strategies record the token vocabulary version.
- Evaluate a strategy against buy-and-hold, 20-bar long-or-cash momentum, and cash in separate accounts. Research reports include equity, drawdown, returns, risk metrics, and trading costs.
- Inspect development runs, strategy files, and backtest reports in a local FastAPI console.

## Architecture

```mermaid
flowchart LR
    bars["Local OHLCV"] --> split["Validate and split"]
    split --> dev["Development data"]
    split --> holdout["Sealed Final Holdout"]
    dev --> search["Causal features, AlphaGPT search, StackVM"]
    search --> frozen["Frozen formula selected on Validation"]
    frozen --> report["Cash and units backtest"]
    dev -->|Validation and past context| report
    holdout -->|Explicit final evaluation| report
```

[`research.py`](research.py) orchestrates the protocol. [`data_pipeline/`](data_pipeline/) validates input schema and time order. [`model_core/`](model_core/) builds features, proposes token sequences, and executes formulas. [`backtest_viz/`](backtest_viz/) models the account.

Signals formed at close `t` are executed at open `t+1`. Equity is cash plus the value of units at each open. The account charges commission and modeled slippage on traded notional and closes the position at the last execution open. The training reward is a separate approximate log P&L objective.

## Research Integrity

| Partition | Role |
| --- | --- |
| **Train** | The earlier portion of development data. It drives the search reward, gradients, and replay. |
| **Validation** | The later development interval, separated by a 20-bar purge under the default protocol. It is used for candidate selection and development reporting, so it remains exposed to selection bias. |
| **Final Holdout** | A separately stored partition at or after a declared date. Training and Validation reporting neither open nor hash it. |

The split records source and partition hashes, boundaries, and cost and shorting assumptions. Training records the Git commit, code hash, seed, configuration, vocabulary version, and frozen strategy.

Explicit final evaluation verifies the frozen artifacts and writes a one-time receipt before opening the holdout. Earlier bars provide feature context. The final report scores only the holdout execution interval. The receipt blocks retries and further development for the same experiment. This guard cannot establish that the data was never used elsewhere.

The SPY history discussed in the [research audit](docs/research_audit_final_report.md) was already exposed in an earlier demo. The audit records the split without claiming an independent out-of-sample result.

## Getting Started

Use a Git checkout, Python 3.10 or later, and a virtual environment. Python 3.11 was used for the audit. From the repository root:

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or `\.venv\Scripts\Activate.ps1` in Windows PowerShell. For local research or the Web console, install the packages listed in [`requirements-research-macos.txt`](requirements-research-macos.txt) into that environment. The list leaves out MetaTrader5 and optional live data integrations.

The broader [`requirements.txt`](requirements.txt) includes platform-specific and online integrations, including Windows-only MetaTrader5. Use it only for a compatible environment that needs those integrations.

With the dependencies available, `python research.py --help` lists the research commands without starting a run.

## Research Workflow

For your own data, supply `{SYMBOL}_{TIMEFRAME}.parquet` with `time` in Unix seconds, `open`, `high`, `low`, `close`, and `volume` or `tick_volume`. Timestamps must be strictly increasing. The [Stooq importer](scripts/import_stooq_csv.py) converts an existing local daily CSV and records source metadata without downloading data.

The following example generates and splits **synthetic data** in a new temporary directory. It exercises input validation and partition creation without running training or backtests.

```sh
demo_dir="$(mktemp -d)"
python scripts/make_synthetic_parquet.py --output "$demo_dir/DEMO_H1.parquet" --bars 2000
python research.py split --data-file "$demo_dir/DEMO_H1.parquet" \
  --experiment "$demo_dir/experiment" --holdout-start 2023-03-01
```

For a planned research run, `research.py train` requires a fresh experiment run and an explicit `--from-scratch`. After training, `research.py validate` scores the frozen strategy only on the fixed Validation interval. `research.py evaluate` requires `--final-evaluate` and is reserved for a predeclared final assessment. See the [offline workflow](docs/offline_research_workflow.md) for protocol details and historical examples.

[`run_backtest.py`](run_backtest.py) is the ordinary offline backtest CLI. It uses local Parquet and a strategy JSON and can score the supplied development interval. Use `research.py validate` when you need the protocol's fixed Validation window.

## Web Interface

[`run_web.py`](run_web.py) listens only on loopback. On a fresh checkout with no saved realtime watches, start it with `python run_web.py --host 127.0.0.1 --port 8765` and open [localhost:8765](http://127.0.0.1:8765). Existing installations can restore saved watches at startup. Check that the watch list is empty before using the console offline.

The console offers Parquet and strategy file pickers, development training progress, strategy import and export, and offline backtest charts. Web training uses [`train_file.py`](train_file.py) in a fresh `research_runs/web/` run directory with at most 20 steps and batch size 32. Use `research.py` to create the receipts required by the formal evaluation protocol. The realtime panels are outside the audited offline workflow.

## Repository Structure

| Path | Purpose |
| --- | --- |
| [`research.py`](research.py), [`config.py`](config.py) | Offline experiment CLI and shared configuration |
| [`model_core/`](model_core/), [`data_pipeline/`](data_pipeline/), [`backtest_viz/`](backtest_viz/) | Formula search and execution, data processing, and account simulation |
| [`web/`](web/), [`run_web.py`](run_web.py) | Local console and launcher |
| [`scripts/`](scripts/), [`tools/`](tools/), [`tests/`](tests/) | Workflow helpers, research utilities, and automated tests |
| [`legacy/`](legacy/), [`strategy_manager/`](strategy_manager/), [`execution/`](execution/) | Historical workflows and execution infrastructure outside the default offline workflow |
| [`docs/`](docs/) | Workflow, audit, and [repository organization](docs/repository_structure.md) |

## Testing and Limitations

The safe test run on `cb6fa41` recorded **328 passed, 19 failed, and 3 deselected**. The excluded tests run synthetic training or final evaluation. The [audit report](docs/research_audit_final_report.md) documents the known failures, including stale assertions, fixtures, and legacy configuration metadata. Use explicit test paths because `scripts/` also contains manual integration scripts.

```sh
python -m pytest -q --noconftest tests/unit/test_file_dialog.py tests/unit/test_run_web.py
```

Synthetic data tests verify mechanics only. Validation results are subject to selection bias. Price adjustment and corporate actions are unverified unless checked against the source. The account simulator models execution at observed opens with a notional cost charge. It omits order book effects, borrow and financing costs, and dividend cash flows. Research outputs do not establish live trading readiness.

## License and Attribution

Alpha Research Lab is independently maintained and derived from [AlphaMaster](https://github.com/rosemarycox5334-debug/AlphaMaster). The original formula-discovery architecture and upstream code are credited to the original AlphaMaster contributors.

The project retains the original [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE) and notices. Research changes include backtest accounting, data validation, experiment isolation, and reproducibility tooling, with AI-assisted implementation and review.
