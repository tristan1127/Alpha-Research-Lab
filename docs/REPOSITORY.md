# Repository map

Use `install.sh`, `start.sh` and `python -m research_platform demo` for independent local deployment. Documentation starts with the English/Chinese quick starts linked from the root README.

| Scope | Paths | Status |
| --- | --- | --- |
| Distribution | `install.sh`, `start.sh`, `requirements/`, `deploy/`, `.github/workflows/ci.yml` | Current installation and release surface |
| Synthetic V1 platform | `research_platform/`, `web/platform.py`, `run_web.py` | Current demo/API; no private inputs |
| Dashboard | `web/`, `web/static/` | Current bilingual interface; provider tools are optional |
| Shared research implementation | `model_core/`, `data_pipeline/`, `backtest_viz/`, `strategy_manager/` | Imported by current code; preserved interfaces and semantics |
| Frozen phase tooling | `joint_research/`, `factor_anatomy/`, `candidate_diversity/`, `research.py`, `spy_*.py`, `phase4b2*.py`, `crsp_*.py`, `configs/` | Requires explicit owner protocols/data for historical work; unchanged by distribution packaging |
| Legacy commands/integrations | `legacy/`, `main.py`, `run.py`, `live_trade.py`, root `train_*`, `fetch_*`, `download_*`, `backtest_*` scripts, older `scripts/` utilities | Compatibility and historical recovery; not quick-start commands |
| Historical narrative | `docs/archive/`, older phase documents | Dated context, not current release acceptance |
| Local output | `research_runs/`, `data/`, `checkpoints/`, `logs/`, `.venv/` | Ignored; never part of the publication snapshot or Docker build context |

Moving the old research files would alter imports, source fingerprints and documented recovery paths. V1.0.1 consolidates installation, dependency scopes, deployment and user documentation while preserving that layout. Do not start a legacy root command to launch the dashboard. `start_web.bat` now explains the WSL2 route instead of trying a machine-specific Windows directory.

The current entry points contain no owner-specific filesystem paths. Historical source defaults remain part of frozen/legacy compatibility; `start.sh` explicitly directs the optional local kline cache to this checkout's ignored `data/cache/`, respecting an existing `KLINE_CACHE_DIR` override.
