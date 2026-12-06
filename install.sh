#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --dev ) ]]; then
  echo 'Usage: ./install.sh [--dev]' >&2
  exit 2
fi
arl_python="${ARL_PYTHON:-python3.11}"
if ! command -v "$arl_python" >/dev/null 2>&1; then
  echo 'Python 3.11 is required. Install it first; see docs/QUICKSTART.md.' >&2
  exit 1
fi
"$arl_python" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Use Python 3.11"'
case "$(uname -s):$("$arl_python" -c 'import platform; print(platform.machine())')" in
  Darwin:arm64) arl_lock=requirements/macos-arm64.lock.txt ;;
  Linux:x86_64) arl_lock=requirements/linux-x86_64.lock.txt ;;
  Linux:aarch64) arl_lock=requirements/linux-aarch64.lock.txt ;;
  *) echo 'Supported targets: macOS Apple Silicon and Linux x86_64/aarch64. Windows: use WSL2. See docs/PLATFORMS.md.' >&2; exit 1 ;;
esac
if [[ ! -d .venv ]]; then "$arl_python" -m venv .venv; fi
.venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 11) and sys.prefix != sys.base_prefix, "Use a project Python 3.11 virtual environment"'
if ! grep -qi '^include-system-site-packages = false' .venv/pyvenv.cfg; then
  echo 'Refusing a virtual environment that inherits system packages. Use a fresh project .venv.' >&2
  exit 1
fi
export PYTHONNOUSERSITE=1
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple 'pip==26.2.2'
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple --require-hashes --only-binary=:all: -r "$arl_lock"
if [[ "${1:-}" == --dev ]]; then
  .venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple --require-hashes --only-binary=:all: -r requirements/test.lock.txt
fi
.venv/bin/python -m pip check
printf '\nInstalled. Launch: ./start.sh\nSynthetic demo: .venv/bin/python -m research_platform demo --output research_runs/my-first-demo\n'
