import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from web import file_dialog


@pytest.fixture
def mac_picker(monkeypatch):
    monkeypatch.setattr(file_dialog, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(file_dialog, "_pick_with_tkinter", Mock(side_effect=AssertionError("Tk on macOS")))
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    return run


@pytest.mark.parametrize(("pick", "suffix", "title"), [
    (file_dialog.pick_parquet_file, ".parquet", "选择 K 线 Parquet 文件"),
    (file_dialog.pick_strategy_file, ".json", "选择策略 JSON 文件"),
])
def test_macos_picker_returns_path_verbatim(mac_picker, pick, suffix, title):
    path = f"/Users/test/研究 数据/引号 ' 和空格{suffix} "
    mac_picker.return_value = SimpleNamespace(stdout=f"{path}\n".encode())

    assert pick() == path

    command, = mac_picker.call_args.args
    assert command[:2] == ["/usr/bin/osascript", "-e"]
    assert command[3:] == ["--", title]
    assert "choose file with prompt (item 1 of argv)" in command[2]
    assert title not in command[2]
    assert mac_picker.call_args.kwargs.get("shell", False) is False
    assert mac_picker.call_args.kwargs["check"] is True


def test_macos_picker_returns_none_on_cancel(mac_picker):
    # AppleScript maps error -128 to an empty successful result.
    mac_picker.return_value = SimpleNamespace(stdout=b"\n")

    assert file_dialog.pick_parquet_file() is None
    assert "on error number -128" in mac_picker.call_args.args[0][2]


@pytest.mark.parametrize(("error", "message"), [
    (FileNotFoundError(), "无法启动"),
    (subprocess.CalledProcessError(1, ["osascript"]), "运行失败"),
])
def test_macos_picker_reports_error_without_tk(mac_picker, error, message):
    mac_picker.side_effect = error

    with pytest.raises(RuntimeError, match=message) as exc:
        file_dialog.pick_strategy_file()
    assert exc.value.__cause__ is error


def test_windows_picker_still_uses_comdlg32(monkeypatch):
    monkeypatch.setattr(file_dialog, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(file_dialog, "_pick_with_tkinter", Mock(side_effect=AssertionError("unexpected Tk")))
    pick = Mock(return_value=None)
    monkeypatch.setattr(file_dialog, "_pick_with_win32", pick)

    assert file_dialog.pick_parquet_file() is None
    pick.assert_called_once()
