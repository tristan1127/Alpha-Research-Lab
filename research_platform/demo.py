"""Bounded synthetic pipeline with hash-checked, restartable stage receipts."""
from __future__ import annotations

import fcntl
import json
import os
import platform
from pathlib import Path

import pandas as pd
import numpy as np

from data_pipeline.sources.common import digest, encoded, save_json

DEFAULT_CONFIG = {"schema": "arl_v1_synthetic_demo", "seed": 42, "periods": 320,
                  "assets": 8, "initial_cash": 100000.0, "model": "ridge",
                  "commission_bps": 1.0, "slippage_bps": 2.0,
                  "target_gross": 0.8, "max_position": 0.25}
STAGE_FILES = {
    "data": ["input.csv"],
    "research": ["research.json", *[f"scores-{name}.csv" for name in
                    ("momentum", "reversal", "low_volatility", "ridge", "symbolic")]],
    "portfolio": ["portfolio.json"],
    "execution": ["paper-state.json", "execution.json"],
    "complete": ["report.json"],
}


def source_identity():
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "research_platform").glob("*.py")) + [
        root / "backtest_viz/metrics.py", root / "model_core/versions.py", root / "data_pipeline/sources/common.py"]
    return {str(p.relative_to(root)): digest(p) for p in paths}


def _atomic_json(path, value):
    temporary = path.with_suffix(".pending")
    with temporary.open("wb") as stream:
        stream.write(encoded(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _frame_rows(frame):
    rows = frame.reset_index(names="date")
    rows["date"] = rows["date"].astype(str)
    return json.loads(rows.to_json(orient="records", double_precision=15))


def _check_receipt(root, receipt):
    if not isinstance(receipt, dict) or set(receipt) != {"stages", "artifacts"}:
        raise ValueError("Malformed checkpoint")
    stages, artifacts = receipt["stages"], receipt["artifacts"]
    if not isinstance(stages, dict) or not isinstance(artifacts, dict):
        raise ValueError("Malformed checkpoint stages/artifacts")
    expected_stages = set(list(STAGE_FILES)[:len(stages)])
    if set(stages) != expected_stages or any(v is not True for v in stages.values()):
        raise ValueError("Checkpoint stages must be a completed prefix")
    if set(artifacts) != {name for stage in stages for name in STAGE_FILES[stage]}:
        raise ValueError("Incomplete checkpoint artifact manifest")
    for name, sha in artifacts.items():
        if not (root / name).is_file() or digest(root / name) != sha:
            raise ValueError(f"Artifact integrity mismatch: {name}")


def load_report(output):
    """Read a completed, unchanged run; never launch work from a GET request."""
    root = Path(output)
    identity = json.loads((root / "config.json").read_text())
    if identity["source_sha256"] != source_identity():
        raise ValueError("Report belongs to a different source version")
    receipt = json.loads((root / "checkpoint.json").read_text())
    _check_receipt(root, receipt)
    if "complete" not in receipt["stages"]:
        raise ValueError("Demo is incomplete; resume it first")
    report = json.loads((root / "report.json").read_text())
    if report["config"] != identity["config"] or report["source_sha256"] != identity["source_sha256"]:
        raise ValueError("Report identity mismatch")
    return report


def run_demo(output, *, resume=False, config=None, stop_after=None):
    """Only synthetic generation is accepted; there is no market-data path option."""
    from .data import make_synthetic_panel, load_csv, save_csv, Panel
    from .cross_section import run_research
    from .accounting import TradingCosts, RiskLimits
    from .portfolio import weights_from_scores, backtest
    from .execution import SimBroker, Order, Quote

    cfg = dict(DEFAULT_CONFIG if config is None else config)
    if set(cfg) != set(DEFAULT_CONFIG) or cfg["schema"] != DEFAULT_CONFIG["schema"]:
        raise ValueError("Use the complete versioned synthetic demo configuration")
    if cfg["model"] not in {"ridge", "symbolic", "momentum", "reversal", "low_volatility"}:
        raise ValueError("Unknown model")
    if (type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32
            or type(cfg["periods"]) is not int or not 160 <= cfg["periods"] <= 1000
            or type(cfg["assets"]) is not int or not 4 <= cfg["assets"] <= 20
            or not 0 < cfg["target_gross"] < 1):
        raise ValueError("Demo is bounded to 160–1000 sessions and 4–20 synthetic assets")
    if stop_after not in {None, "data", "research", "portfolio", "execution"}:
        raise ValueError("Unknown checkpoint stage")
    costs = TradingCosts(cfg["commission_bps"], cfg["slippage_bps"])
    root = Path(output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    # ponytail: one local writer per run; OS lock is released on crash.
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process owns this demo directory") from exc
        identity = {"config": cfg, "source_sha256": source_identity(),
                    "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}}
        identity_path = root / "config.json"
        if identity_path.exists():
            if not resume:
                raise ValueError("Run exists; use --resume or a new directory")
            if json.loads(identity_path.read_text()) != identity:
                raise ValueError("Frozen configuration or source changed")
        else:
            if any(p.name != ".lock" for p in root.iterdir()):
                raise ValueError("Output directory must be empty")
            save_json(identity_path, identity)
        checkpoint_path = root / "checkpoint.json"
        receipt = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else {"stages": {}, "artifacts": {}}
        _check_receipt(root, receipt)

        def commit(stage, names):
            receipt["stages"][stage] = True
            receipt["artifacts"].update({name: digest(root / name) for name in names})
            _atomic_json(checkpoint_path, receipt)

        if "data" not in receipt["stages"]:
            panel = make_synthetic_panel(seed=cfg["seed"], periods=cfg["periods"], assets=cfg["assets"])
            save_csv(panel, root / "input.csv")
            commit("data", ["input.csv"])
        if stop_after == "data":
            return {"status": "checkpoint", "stage": "data"}
        panel = load_csv(root / "input.csv", provenance="synthetic")
        dates = panel.open.index
        train_end, validation_end = (str(dates[i].date()) for i in (len(dates)//2-1, len(dates)*3//4-1))
        if "research" not in receipt["stages"]:
            research = run_research(panel, train_end=train_end, validation_end=validation_end, seed=cfg["seed"])
            save_json(root / "research.json", {"selection": research["selection"], "evaluation": research["evaluation"]})
            for name, scores in research["scores"].items():
                scores.to_csv(root / f"scores-{name}.csv", float_format="%.17g", index_label="date")
            commit("research", ["research.json", *[f"scores-{name}.csv" for name in research["scores"]]])
        if stop_after == "research":
            return {"status": "checkpoint", "stage": "research"}
        research = json.loads((root / "research.json").read_text())
        scores = pd.read_csv(root / f"scores-{cfg['model']}.csv", index_col="date", parse_dates=True, float_precision="round_trip")
        test = dates > pd.Timestamp(validation_end)
        evaluation_panel = Panel(panel.open.loc[test], panel.close.loc[test], panel.eligible.loc[test], "synthetic")
        scores = scores.loc[test]
        mode_limits = {"long_only": RiskLimits(max_position=cfg["max_position"]),
                       "long_short": RiskLimits(long_only=False, min_net=-1, max_net=1, max_position=cfg["max_position"])}
        if "portfolio" not in receipt["stages"]:
            portfolios = {}
            for mode, limits in mode_limits.items():
                targets = weights_from_scores(scores, evaluation_panel.eligible, mode=mode,
                                              gross=cfg["target_gross"], max_position=0.8 * cfg["max_position"])
                # Keep 20% position headroom for sequential paper orders. Atomic
                # backtest baskets at the exact cap can fail intermediate risk checks.
                result = backtest(evaluation_panel, targets, initial_cash=cfg["initial_cash"], costs=costs, limits=limits)
                result["ledger"] = _frame_rows(result["ledger"])
                portfolios[mode] = result
            save_json(root / "portfolio.json", portfolios)
            commit("portfolio", ["portfolio.json"])
        if stop_after == "portfolio":
            return {"status": "checkpoint", "stage": "portfolio"}
        portfolios = json.loads((root / "portfolio.json").read_text())
        if "execution" not in receipt["stages"]:
            broker = SimBroker(root / "paper-state.json", initial_cash=cfg["initial_cash"], costs=costs,
                               limits=mode_limits["long_only"], max_order_notional=cfg["initial_cash"])
            for fill in portfolios["long_only"]["fills"]:
                date = pd.Timestamp(fill["timestamp"])
                now = float(date.timestamp())
                quotes = {s: Quote(float(p), now) for s,p in evaluation_panel.open.loc[date].items() if pd.notna(p)}
                order = Order(fill["order_id"], fill["symbol"], fill["quantity"], now)
                record = broker.submit(order, quotes, now=now)
                if record["state"] != "filled":
                    raise ValueError(f"Paper replay rejected backtest fill: {record}")
            last = evaluation_panel.close.iloc[-1]
            now = float(evaluation_panel.close.index[-1].timestamp()) + 1
            quotes = {s: Quote(float(p), now) for s,p in last.items() if pd.notna(p)}
            broker.set_kill_switch(True, now=now)
            reconciliation = broker.reconcile(quotes, now=now)
            actual_nav = broker.ledger.nav(last.to_dict())
            expected_nav = portfolios["long_only"]["ledger"][-1]["nav"]
            if abs(actual_nav-expected_nav) > 1e-7:
                raise ValueError("Backtest and paper ledger disagree")
            # Idempotency and safety are exercised in the automated suite; the demo
            # finishes with persisted order entry disabled for an explicit resume.
            save_json(root / "execution.json", {"broker": "local_simulation", "live_broker_validated": False,
                      "fills": len(broker.ledger.fills), "nav": actual_nav,
                      "backtest_nav_difference": actual_nav-expected_nav,
                      "reconciliation": reconciliation, "kill_switch": True})
            commit("execution", ["paper-state.json", "execution.json"])
        if stop_after == "execution":
            return {"status": "checkpoint", "stage": "execution"}
        if "complete" not in receipt["stages"]:
            report = {"schema": "arl_v1_report", "status": "complete", "scope": "synthetic_only",
                      "config": cfg, "input_sha256": digest(root / "input.csv"),
                      "source_sha256": identity["source_sha256"], "selection": research["selection"],
                      "runtime": identity["runtime"],
                      "evaluation": research["evaluation"], "portfolios": portfolios,
                      "execution": json.loads((root / "execution.json").read_text()),
                      "limitations": ["Synthetic engineering evidence, not economic superiority or deployment validation.",
                        "Single currency, fractional shares, no corporate actions, borrow fees, financing or liquidity model.",
                        "A held position without a fresh price stops accounting; missing returns are never silently filled.",
                        "Frozen Phase 5A-7 diagnostics remain exploratory; SPY Final Holdout remains sealed."]}
            save_json(root / "report.json", report)
            commit("complete", ["report.json"])
        return json.loads((root / "report.json").read_text())
