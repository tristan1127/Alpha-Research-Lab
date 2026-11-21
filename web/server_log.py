"""File logging for the training web UI."""
from __future__ import annotations

import logging
import re
import traceback
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

SERVER_LOG = LOG_DIR / "web_server.log"
ERROR_LOG = LOG_DIR / "web_errors.log"

_logger: logging.Logger | None = None
_debug_mode: bool = False
_LOG_RECORD = re.compile(
    r"(?P<prefix>\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC\]|"
    r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} \[(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\]) (?P<message>.*)"
)
_HTTP_RECORD = re.compile(r"(GET|HEAD|POST|PUT|PATCH|DELETE|OPTIONS) (\S+) (?:-> (?:HTTP )?|HTTP )([1-5]\d\d)(?=[: ]|$)")


def is_debug_mode() -> bool:
    return _debug_mode


def set_debug_mode(enabled: bool) -> None:
    """Toggle verbose INFO logging. Default off."""
    global _debug_mode
    _debug_mode = bool(enabled)
    logger = get_logger()
    level = logging.INFO if _debug_mode else logging.WARNING
    for handler in logger.handlers:
        handler.setLevel(level)
    if _debug_mode:
        logger.info("Debug mode enabled")


def apply_debug_mode_from_settings() -> bool:
    from web.settings import load_settings

    enabled = bool(load_settings().get("debug_mode", False))
    set_debug_mode(enabled)
    return enabled


def setup_logging() -> logging.Logger:
    global _logger
    if _logger is not None:
        return _logger

    logger = logging.getLogger("alphamaster.web")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(SERVER_LOG, encoding="utf-8")
    fh.setLevel(logging.WARNING)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setLevel(logging.WARNING)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    _logger = logger
    apply_debug_mode_from_settings()
    return logger


def get_logger() -> logging.Logger:
    return _logger or setup_logging()


def log_error(message: str, exc: BaseException | None = None) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [f"[{ts}] {message}"]
    if exc is not None:
        lines.append("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    block = "\n".join(lines) + "\n"

    with open(ERROR_LOG, "a", encoding="utf-8") as f:
        f.write(block)

    get_logger().error(message, exc_info=exc)


def tail_file(path: Path, lines: int = 200) -> list[str]:
    if not path.exists():
        return []
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return content.splitlines()[-lines:]


def _summarize_log(lines: list[str], paths: set[str]) -> list[str]:
    # Allowlist fields at the API boundary. Free-form messages and traceback
    # continuations can contain credentials in formats we cannot predict.
    summaries = []
    for line in lines:
        record = _LOG_RECORD.fullmatch(line)
        if not record:
            continue
        prefix, message = record.group("prefix", "message")
        request = _HTTP_RECORD.match(message)
        if request:
            method, path, status = request.groups()
            target = f" {path}" if path in paths else ""
            summaries.append(f"{prefix} {method}{target} → HTTP {status}")
        else:
            summaries.append(f"{prefix} …")
    return summaries


def debug_snapshot(lines: int, paths: set[str]) -> dict:
    server_tail: list[str] = []
    if is_debug_mode():
        server_tail = _summarize_log(tail_file(SERVER_LOG, lines), paths)
    return {
        "debug_mode": is_debug_mode(),
        "server_log": str(SERVER_LOG),
        "error_log": str(ERROR_LOG),
        "server_tail": server_tail,
        "error_tail": _summarize_log(tail_file(ERROR_LOG, lines), paths),
    }
