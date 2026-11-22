"""Explicit credentials for optional market data providers."""

import os


def require_tqsdk_credentials() -> tuple[str, str]:
    user = os.getenv("TQSDK_USER", "").strip()
    password = os.getenv("TQSDK_PASSWORD", "")
    if not user or not password.strip():
        raise RuntimeError("请同时设置 TQSDK_USER 和 TQSDK_PASSWORD 环境变量")
    return user, password


def require_tushare_token() -> str:
    token = os.getenv("TUSHARE_TOKEN", "").strip()
    if not token:
        raise RuntimeError("请设置 TUSHARE_TOKEN 环境变量")
    return token


def require_mt5_credentials() -> tuple[int, str, str]:
    account = os.getenv("MT5_LOGIN", "").strip()
    try:
        login = int(account) if account.isascii() and account.isdecimal() else 0
    except ValueError:
        login = 0
    password = os.getenv("MT5_PASSWORD", "")
    server = os.getenv("MT5_SERVER", "").strip()
    if login <= 0 or not password.strip() or not server:
        raise ConnectionError("Set MT5_LOGIN, MT5_PASSWORD and MT5_SERVER before connecting to MT5")
    return login, password, server


def connect_mt5(mt5) -> None:
    login, password, server = require_mt5_credentials()
    try:
        if mt5.initialize(login=login, password=password, server=server):
            return
        code = mt5.last_error()[0]
    except Exception:
        code = None
    detail = f" (code {code})" if type(code) is int else ""
    raise ConnectionError(f"MT5 connection failed{detail}")
