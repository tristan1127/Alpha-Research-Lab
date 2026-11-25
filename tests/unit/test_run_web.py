import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import run_web


@pytest.mark.parametrize(("args", "host"), [
    ([], "127.0.0.1"),
    (["--host", "localhost"], "127.0.0.1"),
    (["--host", "::1"], "::1"),
])
def test_web_launcher_binds_to_loopback(monkeypatch, capsys, args, host):
    serve = Mock()
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=serve))
    monkeypatch.setitem(sys.modules, "web.settings", SimpleNamespace(load_settings=lambda: {}))
    monkeypatch.setattr(sys, "argv", ["run_web.py", *args])

    run_web.main()

    assert capsys.readouterr().out.splitlines()[1].strip() == "Alpha Research Lab"
    serve.assert_called_once()
    assert serve.call_args.kwargs["host"] == host


@pytest.mark.parametrize("host", ["0.0.0.0", "::"])
def test_web_launcher_rejects_non_loopback(monkeypatch, host):
    serve = Mock()
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=serve))
    monkeypatch.setitem(sys.modules, "web.settings", None)
    monkeypatch.setattr(sys, "argv", ["run_web.py", "--host", host])

    with pytest.raises(SystemExit) as exc:
        run_web.main()
    assert exc.value.code == 2
    serve.assert_not_called()
