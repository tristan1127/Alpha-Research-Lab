"""Exercise the UI-facing boundary without starting jobs or loading user settings."""
import asyncio
import importlib
import json
from types import SimpleNamespace


def test_web_startup_restores_watches_without_starting_worker(tmp_path, monkeypatch):
    web = importlib.import_module("web.app")
    realtime = importlib.import_module("web.realtime_manager")
    manager = realtime.RealtimeManager()
    strategy = tmp_path / "best_TEST.json"
    strategy.write_text(json.dumps({"symbol": "TEST", "formula": [0]}))
    watch = {"source": "mt5", "symbol": "TEST", "timeframe": "1h", "strategy_file": str(strategy)}
    monkeypatch.setattr(realtime, "load_settings", lambda: {"realtime_watches": [watch]})
    monkeypatch.setattr(realtime, "get_source", lambda _: SimpleNamespace(supported_timeframes=lambda: ["1h"]))
    monkeypatch.setattr(web, "realtime_manager", manager)
    scheduled = []

    def start_worker():
        scheduled.append(True)
        manager._running = True

    monkeypatch.setattr(manager, "_ensure_thread", start_worker)
    async def check_startup():
        async with web.app.router.lifespan_context(web.app):
            assert web.api_realtime_status()["count"] == 1
            assert not web.api_realtime_status()["running"]
            assert scheduled == []
            assert web.api_realtime_start()["running"]
            assert scheduled == [True]

    asyncio.run(check_startup())


def test_console_settings_responses_redact_credentials(tmp_path, monkeypatch):
    web = importlib.import_module("web.app")
    settings = {
        "ai_api_key": "synthetic-ai-token",
        "feishu_webhook_url": "https://fixture.invalid/secret-url",
        "feishu_secret": "synthetic-signing-key",
        "feishu_enabled": True,
        "tqsdk_password": "fixture-only",
    }
    monkeypatch.setattr(web, "load_settings", lambda: dict(settings))
    monkeypatch.setattr(web, "save_settings", lambda updates: {**settings, **updates})
    monkeypatch.setattr(web, "set_debug_mode", lambda enabled: None)
    monkeypatch.setattr(web, "debug_snapshot", lambda _: {
        "server_log": str(tmp_path / "server.log"), "error_log": str(tmp_path / "errors.log"),
    })

    public_config = web.api_config(redact=True)
    assert public_config["has_ai_api_key"] is True
    assert "ai_api_key" not in public_config
    assert web.api_config()["ai_api_key"] == settings["ai_api_key"]
    assert web.api_put_settings(web.SettingsRequest(debug_mode=True), redact=True) == {
        "ok": True, "debug_mode": True,
    }
    assert web.api_realtime_feishu_get(redact=True) == {"enabled": True}
    assert web.api_realtime_feishu_put(web.FeishuSettingsRequest(enabled=False), redact=True) == {
        "ok": True, "enabled": False,
    }
    assert web.api_realtime_feishu_get()["secret"] == settings["feishu_secret"]
