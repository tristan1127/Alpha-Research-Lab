"""Offline demo/resume and loopback dashboard acceptance; no private inputs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from research_platform.demo import run_demo

    def hashes(folder):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in folder.iterdir() if p.is_file() and p.name != ".lock"}

    with tempfile.TemporaryDirectory(prefix="arl-distribution-") as temporary:
        root = Path(temporary)
        report = run_demo(root / "first")
        original = hashes(root / "first")
        run_demo(root / "second")
        assert hashes(root / "second") == original, "Fresh demos differ"
        run_demo(root / "first", resume=True)
        assert hashes(root / "first") == original, "Resume changed artifacts"
        execution = report["execution"]
        assert execution["broker"] == "local_simulation"
        assert execution["kill_switch"] and not execution["reconciliation"]["pending"]
        assert abs(execution["backtest_nav_difference"]) < 1e-7

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        env = {key: os.environ[key] for key in ("PATH", "TMPDIR", "LANG") if key in os.environ}
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        with (root / "server.log").open("w+") as log:
            server = subprocess.Popen([sys.executable, "-B", "run_web.py", "--port", str(port)],
                                      cwd=ROOT, env=env, stdout=log, stderr=log)
            try:
                for _ in range(600):
                    if server.poll() is not None:
                        log.seek(0)
                        raise AssertionError(log.read())
                    try:
                        with urlopen(base, timeout=1) as response:
                            assert b"Alpha Research Lab" in response.read()
                        break
                    except (URLError, TimeoutError):
                        time.sleep(.1)
                else:
                    raise AssertionError("Dashboard did not start within sixty seconds")
                with urlopen(base + "/api/v1/report", timeout=10) as response:
                    assert json.load(response)["scope"] == "synthetic_only"
                results = []
                for _ in range(2):
                    with urlopen(Request(base + "/api/v1/demo", method="POST"), timeout=120) as response:
                        results.append(json.load(response)["execution"])
                assert results[0] == results[1], "API resume changed execution"
                assert results[0]["kill_switch"] and abs(results[0]["backtest_nav_difference"]) < 1e-7
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
        print(json.dumps({"status": "passed", "scope": "synthetic_only",
                          "identical_artifacts": len(original), "resume_unchanged": True,
                          "fills": execution["fills"], "nav_difference": execution["backtest_nav_difference"],
                          "dashboard": "loopback run/read/resume passed"}))


if __name__ == "__main__":
    main()
