"""Offline pipeline restart, reconciliation and web boundary checks."""
import json
from copy import deepcopy

import numpy as np
import pytest

from research_platform.data import Panel, load_csv, make_synthetic_panel, save_csv
from research_platform.demo import DEFAULT_CONFIG, load_report, run_demo
from research_platform.execution import SimBroker


def test_restart_each_stage_and_mid_execution_without_duplicate_fills(tmp_path, monkeypatch):
    cfg = {**DEFAULT_CONFIG, "periods": 160, "assets": 4}
    root = tmp_path / "demo"
    for stage in ("data", "research", "portfolio"):
        assert run_demo(root, config=cfg, resume=stage != "data", stop_after=stage)["stage"] == stage
    submit = SimBroker.submit
    calls = 0

    def interrupt(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise RuntimeError("synthetic interruption")
        return submit(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(SimBroker, "submit", interrupt)
        with pytest.raises(RuntimeError, match="synthetic interruption"):
            run_demo(root, config=cfg, resume=True)
    report = run_demo(root, config=cfg, resume=True)
    assert abs(report["execution"]["backtest_nav_difference"]) < 1e-7
    assert report["execution"]["reconciliation"]["kill_switch"] is True
    fills = report["portfolios"]["long_only"]["fills"]
    assert report["execution"]["fills"] == len(fills) == len({f["order_id"] for f in fills})
    for mode in ("long_only", "long_short"):
        assert len(report["portfolios"][mode]["ledger"]) == 40
        assert report["portfolios"][mode]["support"]["returns_imputed"] == 0
    assert all(v["observations"] == 38 for v in report["evaluation"].values())
    before = {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
    assert run_demo(root, config=cfg, resume=True) == report == load_report(root)
    assert before == {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="Run exists"):
        run_demo(root, config=cfg)
    with pytest.raises(ValueError, match="configuration"):
        run_demo(root, config={**cfg, "seed": 43}, resume=True)
    receipt = json.loads((root / "checkpoint.json").read_text())
    altered = deepcopy(receipt)
    altered["artifacts"].pop("input.csv")
    (root / "checkpoint.json").write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="manifest"):
        run_demo(root, config=cfg, resume=True)
    (root / "checkpoint.json").write_text(json.dumps(receipt))
    with (root / "input.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="integrity"):
        load_report(root)


def test_panel_roundtrip_precision_and_complex_price_rejection(tmp_path):
    panel = make_synthetic_panel(periods=60, assets=4)
    path = tmp_path / "input.csv"
    save_csv(panel, path)
    restored = load_csv(path, provenance="synthetic")
    np.testing.assert_array_equal(panel.open.to_numpy(), restored.open.to_numpy())
    np.testing.assert_array_equal(panel.close.to_numpy(), restored.close.to_numpy())
    with pytest.raises(ValueError, match="numeric"):
        Panel(panel.open.astype(complex), panel.close, panel.eligible)


def test_web_v1_is_read_only_until_explicit_demo(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from web import platform
    calls = []
    monkeypatch.setattr(platform, "DEMO_ROOT", tmp_path)
    monkeypatch.setattr(platform, "run_demo", lambda *args, **kwargs: calls.append((args, kwargs)) or {"status": "complete"})
    assert platform.report() == {"status": "not_run", "scope": "synthetic_only"}
    assert not calls
    assert platform.demo() == {"status": "complete"}
    assert calls[0][1] == {"resume": True}
    directory = platform.demo_directory()
    directory.mkdir()
    (directory / "report.json").write_text('{}')
    with pytest.raises(HTTPException) as exc:
        platform.report()
    assert exc.value.status_code == 409
