"""
run_web.py — 启动训练 Web 控制台

用法:
    python run_web.py
    python run_web.py --port 8765

浏览器打开 http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Alpha Research Lab local dashboard")
    parser.add_argument("--host", default="127.0.0.1", choices=("127.0.0.1", "localhost", "::1"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError:
        print("Run ./install.sh first (Python 3.11); see docs/QUICKSTART.md.")
        sys.exit(1)

    from web.settings import load_settings

    host = "127.0.0.1" if args.host == "localhost" else args.host
    url_host = "[::1]" if host == "::1" else host
    debug = bool(load_settings().get("debug_mode", False))

    print("\n  Alpha Research Lab")
    print(f"  → http://{url_host}:{args.port}")
    print(f"  调试模式: {'开启' if debug else '关闭（默认）'}\n")

    uvicorn.run(
        "web.app:app",
        host=host,
        port=args.port,
        reload=False,
        log_level="debug" if debug else "warning",
        access_log=False,  # The app logs route templates without query strings.
    )


if __name__ == "__main__":
    main()
