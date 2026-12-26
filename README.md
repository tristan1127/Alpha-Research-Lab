# Alpha Research Lab

A local Python workbench for testing trading signals. Compare simple rules, Ridge regression and symbolic formulas on the same data, then replay the portfolio through a simulated broker to check the accounting.

[Quick start](docs/QUICKSTART.md) · [中文快速开始](docs/QUICKSTART.zh-CN.md) · [Methodology](docs/V1_METHODOLOGY.md) · [Results and limitations](docs/V1_VERIFICATION.md) · [Repository map](docs/REPOSITORY.md)

[![Dashboard comparing long-only and long-short portfolios on synthetic data](docs/screenshots/dashboard.png)](docs/screenshots/v101-demo-en.png)

The default demo generates **320 sessions for 8 assets**. Replaying **383 simulated fills** produced the same final net asset value as the long-only backtest. This checks the accounting on synthetic data. It provides no evidence of live profitability.

[Full dashboard](docs/screenshots/v101-demo-en.png) · [中文移动端预览](docs/screenshots/v101-demo-zh.png)

## Run the demo

Use Python 3.11 on Apple Silicon macOS or supported Linux systems. Windows users can use WSL2. The demo needs no market data, broker account or API key.

```sh
git clone https://github.com/tristan1127/Alpha-Research-Lab.git
cd Alpha-Research-Lab
./install.sh
./start.sh
```

Open [the local dashboard](http://127.0.0.1:8765) and choose **Backtests → Run or resume synthetic demo**. The installer creates a project-local environment and checks dependency hashes.

<details>
<summary>Run and resume from the command line</summary>

From the repository root after installation, run

```sh
.venv/bin/python -B -m research_platform demo --output research_runs/my-first-demo
.venv/bin/python -B -m research_platform demo --output research_runs/my-first-demo --resume
```

Inspect `report.json` in the output directory. Resume checks the code, runtime, configuration and saved artifacts. If any have changed, keep the old run and choose a new output directory.

</details>

[Platform support](docs/PLATFORMS.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [CPU Docker setup](deploy/README.md) · [Dependency locks](requirements/README.md)

## How the experiment works

| Stage | What to inspect |
| --- | --- |
| [Signal evaluation](research_platform/cross_section.py) | Compute features from available observations and select models before evaluating on the test period. |
| [Portfolio accounting](research_platform/portfolio.py) | Compare long-only and long-short portfolios with next-open execution, commissions and slippage. |
| [Execution replay](research_platform/execution.py) | Persist simulated orders and fills, then reconcile the account against the backtest. |
| [Reproducibility](research_platform/demo.py) | Record hashes at each stage and reject incompatible checkpoints. |
| [Verification](tools/distribution_smoke.py) | Compare fresh runs, resume a completed run and exercise the dashboard API. |

The [dashboard](web/), [tests](tests/) and [interface contracts](docs/V1_CONTRACTS.md) cover the current demo. Earlier [studies](studies/) and [legacy integrations](legacy/) have separate data and environment requirements.

## Research limits

The historical AlphaGPT experiments remain exploratory. Phase 5A-7 did not establish an economic advantage over random search. The SPY final holdout from **2024-01-01** remains sealed. See the [research index](docs/RESEARCH_INDEX.md) for the protocols and negative results.

The simulator does not model all corporate actions, delistings, financing, liquidity or partial fills. Optional providers require separate data rights. Third-party market data is excluded from the source license.

[Data sources](docs/DATA_CATALOG.md) · [Storage policy](docs/STORAGE_POLICY.md) · [Roadmap](docs/ROADMAP.md) · [V1.0.1 release notes](docs/RELEASE_V1.0.1.md)

## License and attribution

Alpha Research Lab is independently maintained and derived from [AlphaMaster](https://github.com/rosemarycox5334-debug/AlphaMaster). The original formula-discovery architecture and upstream code are credited to the original AlphaMaster contributors. The project retains the [GNU Affero General Public License v3.0](LICENSE), upstream attribution and vendored chart-library notices.
