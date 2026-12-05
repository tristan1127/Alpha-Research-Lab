# Alpha Research Lab

Alpha Research Lab V1.0 connects causal cross-sectional research, symbolic factor discovery, Ridge and traditional baselines, predictive evaluation, multi-asset portfolio accounting, risk controls and durable local simulated trading. The end-to-end acceptance demo uses synthetic data. Historical AlphaGPT research and frozen artifacts remain intact in private storage. This distribution contains source and reviewed narrative documentation; it contains no market datasets, saved models or account settings.

## Run the V1.0 demo

Use Python 3.11 and create an independent research/UI environment from this checkout:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-research-macos.txt
```

Set `lab_python` to the chosen interpreter and run from the repository root. Use a new private run directory, then `--resume` for verified continuation.

```sh
lab_python="$PWD/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
demo_dir="$HOME/QuantData/Alpha-Research-Lab/runs/v1-synthetic-owner-v1"
"$lab_python" -B -m research_platform demo --output "$demo_dir"
"$lab_python" -B -m research_platform demo --output "$demo_dir" --resume
"$lab_python" -B -m pytest -q tests
```

Outputs include frozen configuration/source/runtime identity, explicit synthetic CSV, model scores, research diagnostics, daily cash/holdings/NAV, fills, broker state and `report.json`. Resume checks artifact hashes and stable order IDs. `--stop-after data|research|portfolio|execution` exercises recovery. No data download, training or broker connection occurs.

Verified default: 80/80 test account dates, 383 long-only paper fills and zero NAV reconciliation difference. The previous engineering acceptance recorded **751 passed, 1 existing xfailed**; current release checks are recorded in [release notes](docs/RELEASE.md). Both portfolio modes and all five predictive baselines are reported; synthetic results do not establish profitability. [Verified results and historical support investigation](docs/V1_VERIFICATION.md)

## Web console

```sh
"$lab_python" -B run_web.py --host 127.0.0.1 --port 8765
```

Open [the local console](http://127.0.0.1:8765), select **Backtests**, then **Run or resume synthetic demo**. The existing bilingual dashboard now shows model Rank IC/ICIR, quantile spread, long-only/long-short NAV, costs, risk metrics and paper reconciliation. Web demo runs are versioned under ignored `research_runs/web/v1-synthetic/`. GET `/api/v1/report` only reads verified results; POST `/api/v1/demo` explicitly runs/resumes the fixed synthetic configuration. Existing training and monitoring views are preserved.

## Methodology and boundaries

Close-time signals execute at the next open. Training/validation labels are purged at maturity boundaries; test data never selects the model. Held positions require current marks: missing returns are never silently filled. Gross/net and position limits apply after costs. Local orders persist with idempotent IDs, reconciliation, stale-data checks and a kill switch.

The simulator uses one currency and fractional units. Corporate actions, FX, borrow/funding costs, liquidity, partial fills and live broker validation remain outside V1.0. The integrated broker replay is long-only; long-short accounting and risk paths have numerical tests. [Architecture, methodology and limitations](docs/V1_METHODOLOGY.md) · [Interface contracts](docs/V1_CONTRACTS.md)

Phase 5A-7 is complete: 49,675 broad and 5,181 diagnostic evaluations; broader AlphaGPT caches restore Top-20 feasibility but do not establish economic superiority over random search. All findings are exploratory Selection diagnostics. SPY from 2024-01-01 remains sealed. Formal historical experiments remain owner-run under a separately frozen protocol; see `research.py --help` and the [offline protocol](docs/archive/research/offline_research_workflow.md).

## Release status

This is a sanitized, independent V1.0 source snapshot. The existing remote legacy history requires separate owner remediation; merging it into this branch would defeat the release boundary. See [release scope and verification](docs/RELEASE.md). Phase 5B-1 diagnostic code is included from the existing workspace; Phase 5B-2 remains an unrun protocol proposal.

## Source and storage

| Path | Responsibility |
| --- | --- |
| `research_platform/` | V1.0 causal models, portfolio ledger, simulated broker and resumable synthetic CLI |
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
