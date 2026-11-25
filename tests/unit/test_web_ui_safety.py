"""Exercise the UI-facing boundary without starting jobs or loading user settings."""
import asyncio
import importlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

from starlette.requests import Request
from starlette.responses import Response

from model_core.vocab import artifact_versions


def test_web_startup_restores_watches_without_starting_worker(tmp_path, monkeypatch):
    web = importlib.import_module("web.app")
    realtime = importlib.import_module("web.realtime_manager")
    manager = realtime.RealtimeManager()
    strategy = tmp_path / "best_TEST.json"
    strategy.write_text(json.dumps({"symbol": "TEST", "formula": [0], **artifact_versions()}))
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
    }
    monkeypatch.setattr(web, "load_settings", lambda: dict(settings))
    monkeypatch.setattr(web, "save_settings", lambda updates: {**settings, **updates})
    monkeypatch.setattr(web, "set_debug_mode", lambda enabled: None)

    public_config = web.api_config()
    assert public_config["has_ai_api_key"] is True
    assert "ai_api_key" not in public_config
    assert web.api_get_settings() == {"feishu_enabled": True, "has_ai_api_key": True}
    assert web.api_put_settings(web.SettingsRequest(debug_mode=True)) == {
        "ok": True, "debug_mode": True, "feishu_enabled": True, "has_ai_api_key": True,
    }
    assert web.api_put_settings(web.SettingsRequest(debug_mode=True), redact=True) == {
        "ok": True, "debug_mode": True,
    }
    assert web.api_realtime_feishu_get() == {"enabled": True}
    assert web.api_realtime_feishu_put(web.FeishuSettingsRequest(enabled=False)) == {
        "ok": True, "enabled": False,
    }


def test_web_boundary_allows_local_clients_and_writes_safe_error_records(tmp_path, monkeypatch):
    web = importlib.import_module("web.app")
    logs = importlib.import_module("web.server_log")
    error_path = tmp_path / "errors.log"
    server_logger = Mock()
    monkeypatch.setattr(logs, "ERROR_LOG", error_path)
    monkeypatch.setattr(logs, "get_logger", lambda: server_logger)
    monkeypatch.setattr(web, "is_debug_mode", lambda: False)

    def request(host, **headers):
        return Request({
            "type": "http", "scheme": "http", "path": "/api/health",
            "method": "GET", "headers": [
                (key.replace("_", "-").encode(), value.encode())
                for key, value in {"host": host, **headers}.items()
            ],
        })

    async def ok(_):
        return Response(status_code=204)

    for host in ("127.0.0.1:8765", "localhost:8765", "[::1]:8765"):
        assert asyncio.run(web.log_requests(request(host, origin=f"http://{host}"), ok)).status_code == 204
    for host, origin in (("localhost:80", "http://localhost"), ("[::1]", "http://[::1]:80")):
        assert asyncio.run(web.log_requests(request(host, origin=origin), ok)).status_code == 204
    assert asyncio.run(web.log_requests(request("fixture.invalid"), ok)).status_code == 400
    assert asyncio.run(web.log_requests(request("localhost:8765", origin="https://fixture.invalid"), ok)).status_code == 403
    assert asyncio.run(web.log_requests(request("localhost:8765", sec_fetch_site="cross-site"), ok)).status_code == 403

    async def fail(_):
        raise RuntimeError("fixture-private-exception")

    response = asyncio.run(web.log_requests(request("localhost"), fail))
    assert response.status_code == 500
    assert json.loads(response.body) == {"detail": "Internal server error"}
    web.api_client_log(web.ClientLogRequest(message="fixture-private-message", context={"token": "fixture-private-context"}))
    errors = error_path.read_text()
    assert "RuntimeError" in errors
    assert "HTTP 500" in errors
    assert "fixture-private" not in errors
    assert "fixture-private" not in str(server_logger.error.call_args_list)


def test_feishu_rejection_omits_provider_message(monkeypatch):
    feishu = importlib.import_module("web.feishu_notify")

    class Denied:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self):
            return b'{"code":19021,"msg":"fixture-private-provider-message"}'

    monkeypatch.setattr(feishu.urllib.request, "urlopen", lambda *_args, **_kwargs: Denied())
    ok, message = feishu.send_text("fixture message", webhook_url="https://fixture.invalid")
    assert not ok
    assert "19021" in message
    assert "fixture-private" not in message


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


def test_credential_bearing_ai_url_is_hidden_and_rejected(monkeypatch):
    import pytest

    web = importlib.import_module("web.app")
    invalid_url = "https://fixture.invalid/v1?auth=fixture-private-query"
    monkeypatch.setattr(web, "load_settings", lambda: {"ai_base_url": invalid_url})
    save = Mock()
    monkeypatch.setattr(web, "save_settings", save)

    assert web.api_get_settings()["ai_base_url"] == ""
    assert web.api_config()["ai_base_url"] == ""
    with pytest.raises(web.HTTPException) as error:
        web.api_put_settings(web.SettingsRequest(ai_base_url=invalid_url))
    assert error.value.status_code == 400
    assert "fixture-private" not in error.value.detail
    save.assert_not_called()
