# -*- coding: utf-8 -*-
"""验证 tqsdk 账户能否登录并获取行情数据"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from utils.data_credentials import require_tqsdk_credentials


def main():
    user, password = require_tqsdk_credentials()
    from tqsdk import TqApi, TqAuth

    try:
        api = TqApi(auth=TqAuth(user, password))
        print("[OK] 登录成功!")

        # 获取行情
        quote = api.get_quote("SHFE.cu2509")
        # 等待数据到达
        while quote.datetime == "":
            api.wait_update()

        print(f"合约代码: {quote.instrument_id}")
        print(f"最新价: {quote.last_price}")
        print(f"买一价: {quote.bid_price1}")
        print(f"卖一价: {quote.ask_price1}")
        print(f"开盘价: {quote.open}")
        print(f"最高价: {quote.high}")
        print(f"最低价: {quote.low}")
        print(f"更新时间: {quote.datetime}")
        print("\n[OK] 账户有效, 行情数据获取成功!")

        api.close()
    except Exception:
        print("[FAIL] tqsdk 请求失败，请检查配置或网络")
        sys.exit(1)


if __name__ == "__main__":
    main()
