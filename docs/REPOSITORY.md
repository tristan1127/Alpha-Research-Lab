# Repository map

Start with [the demo](../README.md#run-the-demo). The three Python files at the root contain shared configuration (`config.py`), the offline research entry point (`research.py`) and the dashboard launcher (`run_web.py`).

| Area | Where to look |
| --- | --- |
| Installation | [install.sh](../install.sh), [start.sh](../start.sh), [requirements](../requirements/), [Docker](../deploy/) and [CI](../.github/workflows/ci.yml) |
| Synthetic demo | [research_platform](../research_platform/) contains signal evaluation, portfolio accounting, execution and checkpoints. |
| Dashboard | [web](../web/) serves the bilingual UI and [synthetic API](../web/platform.py). |
| Shared code | [model_core](../model_core/), [data_pipeline](../data_pipeline/), [backtest_viz](../backtest_viz/) and [strategy_manager](../strategy_manager/) |
| CLI tools | [tools](../tools/) contains the dashboard workers, feature pruning, data utilities, diagnostics and distribution checks. |
| Earlier experiments | [studies](../studies/) contains the baseline, AlphaGPT, SPY and CRSP modules. Later stages live in [joint_research](../joint_research/), [factor_anatomy](../factor_anatomy/) and [candidate_diversity](../candidate_diversity/). |
| Optional commands | [legacy](../legacy/) separates training, backtesting, data integrations, trading and research reports. These commands can require provider accounts or licensed inputs. |
| Verification | [Tests](../tests/), [methodology](V1_METHODOLOGY.md) and [archived research notes](archive/) |

## Running older commands

Run modules from the repository root. For example, `python baseline_research.py --help` is now `python -m studies.baseline_research --help`. The web workers are now `tools/train_file.py` and `tools/run_backtest.py`. The legacy training entry point is `legacy/training/main.py`. Use `./start.sh` for the dashboard.

Archived reports and preregistrations describe the code at the time of each experiment. Preserve the recorded revision and environment to reproduce one. Moving modules changes source fingerprints, so start a fresh output directory for new runs. The dashboard chooses a separate directory for each source version.

Generated data, logs, checkpoints and local settings stay outside version control. See the [storage policy](STORAGE_POLICY.md) and [dependency scopes](../requirements/README.md).
