import importlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from utils.data_credentials import require_tqsdk_credentials, require_tushare_token
from web import settings
from web.data_sources.base import DataSourceUnavailable
from web.data_sources.domestic_futures_source import DomesticFuturesSource


@pytest.mark.parametrize("missing", ["TQSDK_USER", "TQSDK_PASSWORD"])
def test_tqsdk_requires_both_environment_values(monkeypatch, missing):
    monkeypatch.setenv("TQSDK_USER", "fixture-user")
    monkeypatch.setenv("TQSDK_PASSWORD", "fixture-password")
    monkeypatch.delenv(missing)
    monkeypatch.setitem(sys.modules, "tqsdk", None)

    source = DomesticFuturesSource()
    assert source.available()[0] is False
    with pytest.raises(DataSourceUnavailable, match=missing):
        source.fetch_bars("沪铜主连", "5m", 5)


def test_tqsdk_uses_explicit_credentials_and_redacts_sdk_errors(monkeypatch):
    monkeypatch.setenv("TQSDK_USER", " fixture-user ")
    monkeypatch.setenv("TQSDK_PASSWORD", " fixture-password ")
    auth = Mock()
    sdk = SimpleNamespace(TqApi=Mock(side_effect=RuntimeError("SDK echoed input")), TqAuth=auth, TqSim=Mock())
    monkeypatch.setitem(sys.modules, "tqsdk", sdk)

    assert DomesticFuturesSource().available()[0] is True
    with pytest.raises(DataSourceUnavailable, match="tqsdk 请求失败") as error:
        DomesticFuturesSource().fetch_bars("沪铜主连", "5m", 5)
    auth.assert_called_once_with(*require_tqsdk_credentials())
    assert auth.call_args.args == ("fixture-user", " fixture-password ")
    assert "SDK echoed input" not in str(error.value)


def test_legacy_web_credentials_are_neither_loaded_nor_used(monkeypatch):
    old_settings = {"tqsdk_user": "old-fixture-user", "tqsdk_password": "old-fixture-password"}
    original = json.dumps({**old_settings, "debug_mode": True})
    settings.SETTINGS_PATH.write_text(original, encoding="utf-8")
    monkeypatch.delenv("TQSDK_USER", raising=False)
    monkeypatch.delenv("TQSDK_PASSWORD", raising=False)

    assert settings.load_settings()["debug_mode"] is True
    assert old_settings.keys().isdisjoint(settings.load_settings())
    assert settings.SETTINGS_PATH.read_text(encoding="utf-8") == original
    with pytest.raises(RuntimeError, match="TQSDK_USER"):
        require_tqsdk_credentials()
    assert old_settings.keys().isdisjoint(settings.save_settings({"debug_mode": False, **old_settings}))
    assert old_settings.keys().isdisjoint(json.loads(settings.SETTINGS_PATH.read_text(encoding="utf-8")))


def test_tushare_requires_explicit_nonempty_token(monkeypatch):
    monkeypatch.setenv("TUSHARE_TOKEN", "   ")
    with pytest.raises(RuntimeError, match="TUSHARE_TOKEN"):
        require_tushare_token()
    monkeypatch.setenv("TUSHARE_TOKEN", " fixture-token ")
    assert require_tushare_token() == "fixture-token"


def test_legacy_commands_can_be_imported_without_provider_sdks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "tqsdk", None)
    monkeypatch.setitem(sys.modules, "MetaTrader5", None)
    monkeypatch.delenv("TQSDK_USER", raising=False)
    monkeypatch.delenv("TQSDK_PASSWORD", raising=False)
    commands = (
        "_test_tqsdk_login", "download_pvc_5m", "fetch_all_domestic_futures",
        "fetch_rubber_data", "fetch_rubber_full", "legacy.integrations.probe_tqsdk_limits",
        "run_v1_backtest", "save_metals_best", "verify_data_integrity",
    )
    for command in commands:
        assert callable(importlib.import_module(command).main)
    assert not list(tmp_path.iterdir())
