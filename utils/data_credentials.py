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
