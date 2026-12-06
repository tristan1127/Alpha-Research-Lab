# Platform support

Target runtime: Python 3.11.18, NumPy 2.4.6, pandas 3.1.1, PyArrow 26.0.1 and PyTorch 2.15.0 (official `+cpu` wheels on Linux). Installation is architecture-specific and hash checked. The final [release validation table](RELEASE_V1.0.1.md) distinguishes tests actually run from CI coverage merely configured.

| Platform | Distribution route | Boundary |
| --- | --- | --- |
| macOS 14+, Apple Silicon | `./install.sh` | Native CPU runtime; no GPU required |
| Linux x86_64 / aarch64, glibc 2.28+ | `./install.sh` or CPU Docker | Debian 12 container acceptance; native Ubuntu CI configured |
| Windows with WSL2 | Run the Linux installer inside WSL2 | Recommended Windows route; no native Windows validation claim |
| Native Windows | Unsupported | `start_web.bat` explains WSL2 and exits |
| Intel macOS, 32-bit OS, Alpine/musl | Unsupported by these locks | Installer stops; no silent substitute or source build |

## Why native Windows is deferred

`research_platform/demo.py` uses nonblocking `fcntl.flock` to protect a run; `research_platform/execution.py` uses a blocking lock around durable broker state. Both are required for replay and concurrent-writer safety. `joint_research/runner.py` also uses Unix `resource` accounting; historical runners use additional POSIX process/locking behavior. Python documents [fcntl](https://docs.python.org/3.11/library/fcntl.html) and [resource](https://docs.python.org/3.11/library/resource.html) as Unix modules.

A Windows implementation would need independently tested interprocess locking, crash/release behavior, atomic-file and process semantics. Skipping locks or wrapping them in a no-op would weaken correctness. V1.0.1 keeps those source files and all frozen research fingerprints unchanged. No platform abstraction is introduced.

## WSL2

Follow Microsoft's [WSL installation instructions](https://learn.microsoft.com/en-us/windows/wsl/install). In PowerShell, `wsl --install` installs WSL and a Linux distribution; restart if requested. Inside the Linux shell, install Python 3.11, put the project on the Linux filesystem (for example `~/src/Alpha-Research-Lab`), and follow [Quick start](QUICKSTART.md).

A newly installed Ubuntu distribution may ship a different Python minor version: verify `python3.11 --version` before proceeding. Do not create the environment using Windows Python and do not share a Windows `.venv` with WSL. Open the dashboard from Windows at `http://localhost:8765`; if localhost forwarding is disabled, consult the WSL networking documentation rather than exposing the service on `0.0.0.0`.

Native file pickers are desktop conveniences: Linux requires tkinter and a display session; WSL may require WSLg. The synthetic dashboard/demo does not need a file picker. Docker is headless and does not provide host native file browsing.

GitHub Actions is configured for `macos-15`, `ubuntu-24.04` and `ubuntu-24.04-arm`, using [documented hosted-runner labels](https://docs.github.com/en/actions/reference/runners/github-hosted-runners). It has not run remotely until the owner approves publication.
