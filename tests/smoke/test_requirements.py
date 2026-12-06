"""The default distribution installs offline dependencies, never broker SDKs."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("platform", ["macos-arm64", "linux-x86_64", "linux-aarch64"])
def test_distribution_lock_is_pinned_and_offline(platform):
    text = ((ROOT / f"requirements/{platform}.lock.txt").read_text()
            + (ROOT / "requirements/runtime.lock.txt").read_text()).lower()
    assert "--hash=sha256:" in text
    for package in ("torch", "numpy", "pandas", "fastapi", "uvicorn", "pyarrow"):
        assert f"{package}==" in text or f"{package} @ https://" in text
    for package in ("metatrader5", "tqsdk", "tushare", "tvdatafeed", "curl-cffi", "zzshare"):
        assert package not in text
    assert "nvidia-" not in text


def test_optional_integrations_stay_separate():
    assert "metatrader5" in (ROOT / "requirements/legacy-integrations.txt").read_text().lower()
    assert "legacy-integrations" not in (ROOT / "install.sh").read_text()
