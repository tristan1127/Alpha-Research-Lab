# Alpha Research Lab

Alpha Research Lab is an offline quantitative research platform for searching interpretable formulas, evaluating them under fixed data boundaries, and freezing strategies for later use. The current baseline is Phase 4B-2H, with CRSP Data Engine V2, ensemble selection, and the frozen QQQ Strategy Artifact v1.

## Setup and smoke test

Use Python 3.11. The owner’s current environment is `~/Quant-Lab/AlphaMaster/.venv/bin/python`. For an independent macOS environment from this checkout:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-research-macos.txt
```

Set `lab_python` to the Python interpreter for the chosen environment and run from the repository root. This smoke test generates and splits synthetic bars in a new directory.

```sh
lab_python="$HOME/Quant-Lab/AlphaMaster/.venv/bin/python"
demo_dir="$(mktemp -d)"
"$lab_python" scripts/make_synthetic_parquet.py --output "$demo_dir/DEMO_H1.parquet" --bars 2000
"$lab_python" research.py split --data-file "$demo_dir/DEMO_H1.parquet" \
  --experiment "$demo_dir/experiment" --holdout-start 2023-03-01
"$lab_python" -m pytest -q tests
```

For an owner-run experiment, use `research.py --help` and its `split`, `train` and `validate` subcommands. Local Parquet inputs use Unix-second `time`, OHLC, and `volume` or `tick_volume` with strictly increasing timestamps. Training requires an explicit `--from-scratch` and can record steps, batch size and seed. The split and training receipts bind the input hashes, time boundaries, cost assumptions and frozen strategy to the experiment. Use a new directory under `~/QuantData/Alpha-Research-Lab/runs/` for each formal run. [Offline protocol](docs/archive/research/offline_research_workflow.md)

Train drives search. Validation selects and scores candidates within the registered Development interval. The protocol reserves `evaluate --final-evaluate` for an explicitly authorized one-time final evaluation. SPY from 2024-01-01 remains sealed. Signals use information at close and execute at the next open in the cash-and-units simulator.

## Web console

```sh
"$lab_python" run_web.py --host 127.0.0.1 --port 8765
```

The console provides local data selection, strategy import and export, training progress, and backtest charts. It restores watch definitions at startup and starts the realtime worker only on explicit action. Web experiment outputs go to `research_runs/web/`. [Open the local console](http://127.0.0.1:8765)

## Source and storage

| Path | Responsibility |
| --- | --- |
| `research.py`, `config.py` | Offline experiment protocol and lifecycle |
| `data_pipeline/`, `crsp_panel.py`, `crsp_engine_v2.py` | Data validation, asset admission and corporate actions |
| `model_core/` | Feature construction, AlphaGPT training, formula vocabulary and StackVM execution |
| `backtest_viz/`, `run_backtest.py` | Cash-and-units accounting, evaluation and reports |
| `ensemble_research.py`, `forward_research.py`, `strategy_manager/` | Ensemble selection and the frozen strategy interface |
| `web/`, `run_web.py`, `tests/` | Local UI and offline regression tests |
| `legacy/`, `docs/archive/` | Historical entry points and original research reports |
| `tools/`, `scripts/` | Data intake, synthetic fixtures and archive management |

Use the [research index](docs/RESEARCH_INDEX.md) for phase evidence and recovery, the [data catalog](docs/DATA_CATALOG.md) for data access and partition boundaries, and the [storage policy](docs/STORAGE_POLICY.md) for retention and archive commands. [Current handoff](HANDOFF.md) · [Roadmap](docs/ROADMAP.md)

Alpha Research Lab is independently maintained and derived from [AlphaMaster](https://github.com/rosemarycox5334-debug/AlphaMaster). The original formula-discovery architecture and upstream code are credited to the original AlphaMaster contributors. The project retains the [GNU Affero General Public License v3.0](LICENSE) and notices.
