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


def test_console_settings_responses_redact_credentials(monkeypatch):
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


def test_audit_summarizes_log_tails_without_returning_or_changing_raw_entries(tmp_path, monkeypatch):
    web = importlib.import_module("web.app")
    logs = importlib.import_module("web.server_log")
    error_path = tmp_path / "errors.log"
    server_path = tmp_path / "server.log"
    error_log = (
        "[2026-11-20 04:02:00 UTC] GET /favicon.ico -> HTTP 404\n"
        "[2026-11-20 04:03:00 UTC] GET /fixture-private-path -> HTTP 401\n"
        "[2026-11-20 04:04:00 UTC] POST /api/realtime/feishu/test HTTP 400: fixture-private-url\n"
        "[2026-11-20 04:05:00 UTC] Client exception: fixture-private-header\n"
        "RuntimeError: fixture-private-traceback\n"
    )
    server_log = "2026-11-21 21:05:00,000 [INFO] GET /api/overview -> 200 (0.5ms)\n"
    error_path.write_text(error_log)
    server_path.write_text(server_log)
    monkeypatch.setattr(logs, "ERROR_LOG", error_path)
    monkeypatch.setattr(logs, "SERVER_LOG", server_path)
    monkeypatch.setattr(logs, "_debug_mode", True)

    snapshot = web.api_debug_logs(lines=120)

    assert snapshot["error_tail"] == [
        "[2026-11-20 04:02:00 UTC] GET /favicon.ico → HTTP 404",
        "[2026-11-20 04:03:00 UTC] GET → HTTP 401",
        "[2026-11-20 04:04:00 UTC] POST /api/realtime/feishu/test → HTTP 400",
        "[2026-11-20 04:05:00 UTC] …",
    ]
    assert snapshot["server_tail"] == ["2026-11-21 21:05:00,000 [INFO] GET /api/overview → HTTP 200"]
    assert "fixture-private-" not in json.dumps(snapshot)
    assert error_path.read_text() == error_log
    assert server_path.read_text() == server_log
