# Dependency scopes and lock provenance

Use `./install.sh` for the runtime, or `./install.sh --dev` for tests. `requirements.txt` is a hash-locked, platform-marked alternative for Python 3.11; the installer also rejects unsupported Python/OS/CPU combinations. `requirements-research-macos.txt` remains a compatibility alias for the Apple Silicon lock.

| Scope | Files | Included |
| --- | --- | --- |
| Research/UI | `runtime.in`, `runtime.lock.txt`, `*-arm64.lock.txt`, `linux-*.lock.txt` | NumPy/pandas/PyArrow, CPU Torch, SciPy, plotting, FastAPI/Uvicorn, local ingestion/logging dependencies |
| Tests | `test.in`, `test.lock.txt` | pytest, Hypothesis and their dependency closure |
| Optional legacy integrations | `legacy-integrations.txt`, root `requirements-optional.txt` | Provider SDKs and optional Windows credential helpers; never installed by the default scripts or CI |
| Optional legacy reports | `legacy-research.txt` | Seaborn, document export and older browser capture tooling |

Dependency audit: the dashboard eagerly imports the shared research stack, so Torch/SciPy/plotting are required even for a clean UI. `python-multipart` supports the existing upload routes; Pydantic is a direct model dependency. Requests is used by optional source modules exercised by tests. Seaborn is used only by `lord/experiment.py`, python-docx only by legacy document export, and cryptography only by the optional Windows credential-provider path. Those are outside the default lock. Browser regression uses the existing Node Playwright Core tooling separately; it is not needed to run the app.

No default package list includes MetaTrader5, TqSdk, Tushare, TradingView, curl_cffi, zzshare, CUDA or NVIDIA packages. Optional integration ranges are deliberately **not** represented as a tested/reproducible environment; isolate and review those integrations separately. Installing a provider SDK does not grant data rights or certify live trading.

## Reproducibility

The shared transitive closure was resolved with **Python 3.11.18, pip 26.2.2 and pip-tools 7.7.0**. Every installed distribution has an exact version and approved SHA-256 wheel hashes. Platform wrappers select a specific Python 3.11 CPU Torch wheel: PyPI's Apple Silicon wheel or the official PyTorch Linux CPU wheel. Linux CPU metadata was checked against the shared closure; its setuptools runtime requirement is explicitly pinned. Actual installation and `pip check` on each tested target validate the closure rather than assuming it transfers unchanged between platforms.

The scripts use `--require-hashes --only-binary=:all:` with the public PyPI index and explicit official Linux Torch URLs. Unsupported wheels fail instead of triggering a source build or falling back to CUDA. The shared lock contains hashes for multiple published wheels of the same versions; the selected wheel must still be compatible with the current interpreter/platform. The bootstrap installer also pins pip 26.2.2.

To review a dependency update in a separate Python 3.11 tooling environment:

```sh
python -m pip install pip==26.2.2 pip-tools==7.7.0
CUSTOM_COMPILE_COMMAND='See requirements/README.md' python -m piptools compile \
  --generate-hashes --allow-unsafe --strip-extras \
  --no-emit-index-url --no-emit-trusted-host \
  --output-file /tmp/arl-runtime-full.lock.txt \
  requirements/runtime.in requirements/torch-macos.in
CUSTOM_COMPILE_COMMAND='See requirements/README.md' python -m piptools compile \
  --generate-hashes --allow-unsafe --strip-extras \
  --no-emit-index-url --no-emit-trusted-host \
  --output-file /tmp/arl-test.lock.txt requirements/test.in
```

Review the generated closure before replacing the committed files. The shared runtime lock excludes the Torch record; each platform wrapper supplies the reviewed wheel/hash. Compare official Linux wheel metadata again when changing Torch. Re-run installation, `pip check`, regression and synthetic/API acceptance on every supported target. The [pip-tools documentation](https://pip-tools.readthedocs.io/en/stable/) explains compilation and cross-environment constraints.

These distribution locks do not replace an old experiment's frozen runtime. Historical artifacts continue to require their original source, versions, protocol IDs and data hashes.
