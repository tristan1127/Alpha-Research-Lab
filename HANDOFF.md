# Alpha Research Lab · 2026-12-26

- The [README](README.md) now opens with the synthetic dashboard and links to the [repository map](docs/REPOSITORY.md). Run the demo with `./install.sh` and `./start.sh`.
- Moved 25 optional commands to `legacy/`, 14 study modules to `studies/` and three workers to `tools/`. Updated imports, launch paths, Docker inputs, source fingerprints, tests and documentation. The root keeps `config.py`, `research.py` and `run_web.py`.
- Historical preregistrations, strategy calculations and the sealed SPY holdout are unchanged. Start runs with a fresh output directory after source changes. Use the recorded revision and environment for historical replay.
- Local Python 3.11 validation covered 751 passing tests including 11 targeted reruns after path fixes, plus one expected failure. The offline smoke check reproduced 14 artifacts, resumed without changes and reconciled 383 simulated fills with zero NAV difference. The dashboard preview uses these synthetic results.
- CI allows an available Python 3.11 patch on macOS. The prefix test checks exact invariance to future changes at fixed shape and allows float32 rounding across shapes. Next, review the [hosted matrix](https://github.com/tristan1127/Alpha-Research-Lab/actions/workflows/ci.yml) before tagging a release. Optional live integrations remain unverified.
