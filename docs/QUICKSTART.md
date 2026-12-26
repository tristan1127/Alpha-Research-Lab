# Quick start · V1.0.1

[简体中文](QUICKSTART.zh-CN.md) · [Platform support](PLATFORMS.md) · [Troubleshooting](TROUBLESHOOTING.md)

Alpha Research Lab runs locally. The built-in demo creates synthetic data and uses a local simulated broker. No account, API key, market dataset, saved model or upstream checkout is required. Internet access is needed only to download Python packages during installation.

## Requirements

- Python **3.11** (tested patch version: **3.11.18**), Bash, a modern browser and a writable project directory.
- macOS **14+ on Apple Silicon**, or 64-bit Linux with glibc **2.28+** (x86_64/aarch64). Windows users should use WSL2; native Windows and Intel Macs are not supported by these locks.
- Budget **4 GB RAM and 3 GB free disk** for the app/environment; allow more space for pip caches or Docker images. These are practical planning allowances, not measured minimums. No GPU is required.
- Git is optional if you download and extract the source ZIP. Historical research commands may require Git, optional provider tools, private licensed data or archived environments; they are outside this quick start.

On macOS, `brew install python@3.11` supplies the interpreter if you use Homebrew. On Debian 12, install `python3.11` and `python3.11-venv` through your package manager. On other distributions, obtain Python 3.11 first; do not point the installer at Python 3.12/3.13/3.14.

## Install and launch

Clone [Alpha Research Lab](https://github.com/tristan1127/Alpha-Research-Lab) or extract its source ZIP. In the project directory, run

```sh
python3.11 --version
./install.sh
./start.sh
```

Open **http://127.0.0.1:8765**. Stop with Ctrl+C. A different local port is supported: `./start.sh --port 8766`. The launcher rejects non-loopback hosts. It works from a project directory containing spaces and does not require virtual-environment activation.

The installer creates a project-local `.venv`, selects the architecture's hash-checked Python 3.11 lock, and runs `pip check`. It does not install MetaTrader5, TqSdk, Tushare, TradingView or GPU/CUDA packages. `ARL_PYTHON=/path/to/python3.11 ./install.sh` selects another Python 3.11 executable. Do not reuse an environment inherited from another project.

## Run the synthetic demo

Select **Backtests → Run or resume synthetic demo** in the dashboard, or run:

```sh
.venv/bin/python -B -m research_platform demo --output research_runs/my-first-demo
.venv/bin/python -B -m research_platform demo --output research_runs/my-first-demo --resume
```

Use a new output directory for a fresh run. A successful report has `scope: synthetic_only`, a local simulated broker, an enabled kill switch and a near-zero backtest/replay NAV difference. `report.json`, `config.json` and `checkpoint.json` record the result, actual runtime/source identity and artifact hashes. The default acceptance records 383 long-only fills; these are engineering checks, not evidence of investment returns.

Dashboard artifacts live under ignored `research_runs/web/v1-synthetic/`, separated by source identity. CLI output remains in the directory you choose. Resume deliberately refuses a changed runtime, source, configuration or artifact: preserve the old directory and start a new run.

## Developer verification

```sh
./install.sh --dev
.venv/bin/python -B -m pytest -q tests
.venv/bin/python -B tools/distribution_smoke.py
```

The smoke check compares two fresh demos, verifies resume, starts a local dashboard, exercises the synthetic API and stops its server. It also leaves a versioned synthetic dashboard run under `research_runs/web/`. Tests generate synthetic fixtures; no external financial data or real broker is needed. `zstd` is optional for the archive-tool test, which skips when the executable is unavailable.

[Optional CPU Docker deployment](../deploy/README.md) · [Architecture](V1_METHODOLOGY.md) · [V1.0.1 release notes](RELEASE_V1.0.1.md)
