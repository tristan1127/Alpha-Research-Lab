# Alpha Research Lab · V1.0.1

A local research dashboard with a reproducible **synthetic-data demo**: causal factors, traditional/Ridge/symbolic baselines, predictive evaluation, portfolio accounting and durable simulated execution. No private dataset, API key, saved model or existing Python environment is needed.

[English quick start](docs/QUICKSTART.md) · [中文快速开始](docs/QUICKSTART.zh-CN.md) · [Supported platforms](docs/PLATFORMS.md) · [Troubleshooting](docs/TROUBLESHOOTING.md)

## Install and run

With Python 3.11 installed, open a terminal in the downloaded project:

```sh
./install.sh
./start.sh
```

Open **http://127.0.0.1:8765**, choose **Backtests**, then **Run or resume synthetic demo**. The installer creates its own `.venv` and selects hash-checked CPU dependencies for macOS Apple Silicon or Linux. Windows users should use WSL2. See the platform page for actual test coverage and untested targets.

Command-line equivalent:

```sh
.venv/bin/python -B -m research_platform demo --output research_runs/my-first-demo
.venv/bin/python -B -m research_platform demo --output research_runs/my-first-demo --resume
```

The report records source/configuration/runtime hashes and reconciles simulated fills against portfolio NAV. Resume refuses incompatible or altered artifacts. This is engineering evidence, **not a profitability claim or live-trading certification**. No external financial data download or real broker order occurs in this demo.

![English dashboard with generated synthetic results](docs/screenshots/v101-demo-en.png)

[中文移动端截图](docs/screenshots/v101-demo-zh.png) — both screenshots contain synthetic acceptance results only.

## Explore the project

| Start here | Purpose |
| --- | --- |
| `install.sh`, `start.sh` | Independent environment and local dashboard |
| `research_platform/` | Synthetic research, portfolio accounting and local simulated broker |
| `web/`, `web/static/` | Existing bilingual dashboard; local assets, no CDN required |
| `requirements/` | Direct dependency inputs, complete hash locks, separate optional integrations |
| `tools/distribution_smoke.py`, `tests/` | Fresh demo/resume/API acceptance and offline regression |
| `deploy/` | Optional CPU-only Docker deployment with localhost host exposure |
| `docs/` | Quick starts, methods, contracts, evidence, platform limits and publication plan |

[Module map and legacy boundaries](docs/REPOSITORY.md) · [Architecture and methodology](docs/V1_METHODOLOGY.md) · [Interface contracts](docs/V1_CONTRACTS.md) · [Verified evidence and negative results](docs/V1_VERIFICATION.md)

Historical research modules and root scripts retain their original paths because imports and frozen protocols depend on them. They are not required entry points for new users. Provider SDKs, data downloads, live-trading scripts and legacy report tools are excluded from the default install. See [dependency scopes](requirements/README.md).

## Research boundaries

Historical AlphaGPT findings remain exploratory; Phase 5A-7 did not establish economic superiority over random search. Missing observations are not silently filled. SPY from **2024-01-01 remains sealed**. Frozen protocols and existing source gates are unchanged. A new distribution environment is not a substitute for the archived environment needed to reproduce a frozen historical study.

The simulator does not certify corporate actions, native execution prices, PIT membership, delistings, FX, borrow/funding, liquidity, partial fills or live broker behavior. Optional external integrations require their own credentials and data rights. The source license does not grant redistribution rights to third-party financial data.

[Research index](docs/RESEARCH_INDEX.md) · [Data sources and restrictions](docs/DATA_CATALOG.md) · [Retention policy](docs/STORAGE_POLICY.md) · [Roadmap](docs/ROADMAP.md)

## Release and attribution

[V1.0.1 release notes and actual test results](docs/RELEASE_V1.0.1.md) · [Separate distribution repository recommendation](docs/PUBLICATION.md) · [CPU Docker instructions](deploy/README.md)

Alpha Research Lab is independently maintained and derived from [AlphaMaster](https://github.com/rosemarycox5334-debug/AlphaMaster). The original formula-discovery architecture and upstream code are credited to the original AlphaMaster contributors. The project retains the [GNU Affero General Public License v3.0](LICENSE), upstream attribution and vendored chart-library notices.
