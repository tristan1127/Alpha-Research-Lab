# -*- coding: utf-8 -*-
"""探索 tqsdk get_kline_serial 的周期和 data_length 上限。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from utils.data_credentials import require_tqsdk_credentials


def main():
    user, pwd = require_tqsdk_credentials()
    from tqsdk import TqApi, TqAuth, TqSim

    try:
        api = TqApi(TqSim(), auth=TqAuth(user, pwd), disable_print=True)
    except Exception:
        raise SystemExit("tqsdk 请求失败，请检查配置或网络") from None

    symbol = "KQ.m@SHFE.ru"

    # 测试各种周期
    test_durations = [
        (60, "1m"),
        (180, "3m"),
        (300, "5m"),
        (900, "15m"),
        (1800, "30m"),
        (3600, "1h"),
        (7200, "2h"),
        (14400, "4h"),
        (86400, "1d"),
        (604800, "1w"),
    ]

    print("=" * 70)
    print("tqsdk 周期 & data_length 上限测试")
    print("=" * 70)

    for dur, name in test_durations:
        # 先试 8000
        try:
            df = api.get_kline_serial(symbol, dur, data_length=8000, adj_type="F")
            got_8000 = len(df)
        except Exception:
            got_8000 = "ERROR: tqsdk 请求失败"
            df = None

        # 再试 50000
        try:
            df2 = api.get_kline_serial(symbol, dur, data_length=50000, adj_type="F")
            got_50000 = len(df2)
        except Exception:
            got_50000 = "ERROR: tqsdk 请求失败"

        # 再试 100000
        try:
            df3 = api.get_kline_serial(symbol, dur, data_length=100000, adj_type="F")
            got_100000 = len(df3)
        except Exception:
            got_100000 = "ERROR: tqsdk 请求失败"

        print(f"{name:>4s} (dur={dur:>6d}):  len_8000={got_8000}  len_50000={got_50000}  len_100000={got_100000}")

    api.close()
    print("done")


if __name__ == "__main__":
    main()
