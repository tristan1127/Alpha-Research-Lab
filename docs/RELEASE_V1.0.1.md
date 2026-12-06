# V1.0.1 distribution candidate · 2026-12-06

Publication baseline: `48e610a4dfe5386822168d6cc8270735ed86c861`. This local candidate prepares independent Python 3.11 installation and synthetic dashboard use. It has not been published, tagged on GitHub or run through hosted Actions. The existing remote repository is unchanged.

## Changes

- Hash-locked research/UI dependencies, with separate optional legacy/provider and report dependencies. Linux uses official CPU-only Torch wheels.
- `install.sh` creates an independent `.venv`; `start.sh` launches the loopback dashboard from a portable project path. Native Windows launch explains the WSL2 route.
- English/Chinese quick starts, platform requirements, troubleshooting, a module map and screenshots captured from synthetic results.
- GitHub Actions for fresh installation, the full test suite and synthetic/API acceptance on macOS ARM64 and Linux x86_64/aarch64. No publishing automation.
- CPU Docker image, non-root execution, a source-only build context and verified loopback-only host publication.
- Current entry-point/API/notification branding says Alpha Research Lab. Upstream AlphaMaster attribution, AGPL licensing and vendored MIT notices are retained.

The research implementation, configurations, frozen preregistrations, refined dashboard assets and Final Holdout restrictions are byte-identical to the baseline. Existing research modules retain their paths. No formal training, formula search, historical backtest or market-data download was performed.

## Actual validation

All checks below ran on 2026-12-06 with Python 3.11.18. The macOS environment was newly created with the documented installer, without inheriting owner/system site packages. Linux installations were independently created in clean Debian 12 containers; they did not mount owner data, credentials, checkpoints or an existing environment.

| Check | Actual result |
| --- | --- |
| macOS 26.7.3, Apple Silicon, `./install.sh --dev` | Passed; dependency hashes verified; `pip check` clean |
| macOS focused distribution/API checks | 41 passed, 13 warnings, 30.67 seconds |
| macOS complete suite | **751 passed, 1 existing xfailed**, 19 warnings, 278.02 seconds |
| Linux aarch64, Debian 12, `./install.sh --dev` | Passed in a fresh venv; `pip check` clean |
| Linux aarch64 complete suite | **751 passed, 1 existing xfailed**, 19 warnings, 236.15 seconds; container network disconnected |
| Linux x86_64, Debian 12 under Docker Desktop emulation, `./install.sh` | Passed in a fresh venv; `pip check` clean; full x86_64 suite not run locally |
| Fresh-venv CLI/resume/dashboard smoke, all three installations | Passed: 14 identical artifacts, resume unchanged, 383 simulated fills, NAV difference **0.0** |
| CPU Docker images, aarch64 and emulated x86_64 | Built; same CLI/resume/dashboard smoke passed with `--network none`; CPU Torch imports verified |
| Docker Compose dashboard, Linux aarch64 image on Docker Desktop | Passed: host binding `127.0.0.1:8899`, non-root user, dropped capabilities, synthetic run/resume and foreign Host rejection |
| Chrome dashboard, English/Chinese, 1440/390-pixel viewports | Passed; actual synthetic API, 383 fills, zero reconciliation difference; two included screenshots visually checked |
| Launcher from a directory containing spaces | Passed on macOS, bound to loopback |
| Platform-marked root requirements alternative | macOS hash-locked pip dry run passed against the installed environment |
| Hosted GitHub Actions | Configured, **not run**; publication approval is required first |

The suite has six fewer tests than V1.0 because ten old dependency-list expectations were replaced with four checks for the three platform locks and optional integration separation. No research regression tests were removed. Warnings concern existing FastAPI lifespan hooks, the new dependency's OpenTelemetry API deprecation, and pandas' deprecated `float_precision` argument. They do not fail the checks; changing frozen parser behavior is outside this release.

macOS regression used an OS sandbox denying network and access to the owner checkout/data; dashboard checks allowed loopback only. Linux synthetic runtime checks used disconnected networks. No real broker orders or external financial data downloads occurred. Public Python packages and container bases were downloaded for installation/build only.

## Support boundaries

- Supported distribution targets: macOS 14+ Apple Silicon and glibc 2.28+ Linux x86_64/aarch64. Actual local environments are the ones listed above; older macOS versions and native Ubuntu hosts have not been exercised here.
- WSL2 is the documented Windows route, but an actual Windows/WSL2 machine has not been tested. Native Windows is unsupported because required `fcntl` locking and Unix resource/process semantics need separate implementation and validation. Intel macOS, 32-bit and Alpine/musl are outside these locks.
- The optional Docker image and Compose dashboard are validated. Compose uses the owner-approved ordinary bridge network: host access is bound to `127.0.0.1`, while outbound networking remains enabled. The demo also passes with all container networking disabled. Docker Engine 28+ is required for documented localhost publication behavior; the actual host used Docker Desktop 4.88.1 / Engine 29.7.2.
- Optional provider/live-trading SDKs and legacy report environments are not installed or certified. Desktop file pickers require tkinter/display support; Docker is headless.
- These dependency locks reproduce this distribution acceptance environment, not an archived historical study's runtime. Historical results still require their original source, versions, data rights and frozen protocol.

## Publication and data review

The publication candidate is derived only from the independent sanitized V1.0 history. Review covers all reachable objects, comparison against known historical credential values without printing them, source/ignore boundaries, binary inventory, new screenshots and unchanged research files. No market rows, private configurations, model checkpoints, generated experiment payloads or owner virtual environments are included. Regex matches from baseline synthetic test credentials, license attribution and fictitious path examples are reviewed rather than treated as real secrets.

Source licensing does not grant redistribution rights to CRSP/WRDS, Stooq or other third-party data. Those payloads remain outside the candidate. Three pre-existing broken relative links in hash-bound Phase 4B preregistration documents are retained with their original bytes; current installation/release links resolve.

The original remote retains historical credential concerns. This clean candidate does not revoke those credentials or remove old remote objects; owner credential rotation and remote-history remediation remain separate unresolved actions. See the [separate repository and formal Release recommendation](PUBLICATION.md).

## Install

```sh
./install.sh
./start.sh
```

Open `http://127.0.0.1:8765`, then run the synthetic demo from Backtests. For a repeatable command-line acceptance check:

```sh
./install.sh --dev
.venv/bin/python -B tools/distribution_smoke.py
```

See [English quick start](QUICKSTART.md), [中文快速开始](QUICKSTART.zh-CN.md), [platform details](PLATFORMS.md) and [dependency audit](../requirements/README.md).
