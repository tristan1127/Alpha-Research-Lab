"""Bounded Phase 5B-1 validation; no training, search, broker or native-price claim."""
from __future__ import annotations

if __name__ == "__main__":
    from joint_research.offline import enforce
    enforce()

import argparse
import csv
import json
import math
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd
import pyarrow

from data_pipeline.sources.common import digest, read_json, save_json, private_dir
from data_pipeline.sources.datasets import checked_manifest, iter_long, verify_id
from .accounting import Ledger, RiskLimits, TradingCosts
from .cross_section import build_features, forward_returns, symbolic_scores
from .data import Panel
from .demo import source_identity
from .portfolio import backtest, weights_from_scores

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/phase5b1_validation.json"


def historical_support(protocol_path):
    """Read committed Selection evidence only; never regenerate a historical result."""
    root = Path(protocol_path).resolve().parent
    commit = read_json(root / "shareable/report-commit.json")
    if commit["protocol_id"] != read_json(CONFIG)["source_protocol_id"]:
        raise ValueError("Historical report belongs to another protocol")
    bound = {root / "shareable" / name: sha for name, sha in commit["files"].items()}
    cell = root / "select/A-seed42/result.json"
    result = read_json(cell)
    verify_id(result, "result_id")
    if result["protocol_id"] != commit["protocol_id"]:
        raise ValueError("Historical cell protocol mismatch")
    name = sorted(result["arrays"])[0]
    array = cell.parent / name
    bound[array] = result["arrays"][name]
    verification = root.parent / "v1-synthetic-engineering-20261204/verification"
    release = read_json(verification / "release.json")
    for name in ("arl-v1-support-audit.json", "arl-v1-support-causes.json"):
        bound[verification / name] = release["evidence_sha256"][name]
    for path, sha in bound.items():
        if digest(path) != sha:
            raise ValueError(f"Historical evidence changed: {path.name}")
    with np.load(array, allow_pickle=False) as saved:
        dates, supported = saved["dates"], np.isfinite(saved["net"])
        if not ((dates >= "2018-01-01") & (dates <= "2020-12-31")).all():
            raise ValueError("Historical array outside Selection")
        assert len(dates) == 736 and supported.sum() == 383
        assert np.array_equal(supported, np.isfinite(saved["adjusted"]))
    with (root / "shareable/ensemble-summary.csv").open() as stream:
        successful = [row for row in csv.DictReader(stream) if row["status"] == "ok"]
    assert len(successful) == 4138 and {int(row["portfolio_days"]) for row in successful} == {383}
    audit = read_json(verification / "arl-v1-support-audit.json")
    return {"direct_saved_mask_check": {"calendar_dates": len(dates), "complete_dates": int(supported.sum()),
            "successful_summary_rows": len(successful)}, "prior_release_support_reconstruction": audit,
            "new_formula_evaluations": 0, "historical_files_sha256": {str(p): sha for p, sha in bound.items()},
            "interpretation": "Different support contract; V1 does not repair or overwrite the historical proxy"}


def approved_panel(protocol_path, config):
    """Authorize symbols/partitions BEFORE opening price payloads; preserve NaNs."""
    protocol = read_json(protocol_path)
    verify_id(protocol, "protocol_id")
    if protocol["protocol_id"] != config["source_protocol_id"]:
        raise ValueError("Unapproved source protocol")
    source = protocol["source"]
    symbols, heldout = source["selection_assets"], source["holdout_assets"]
    if (len(symbols) != 233 or len(set(symbols)) != 233 or len(heldout) != 58
            or set(symbols) & set(heldout) or symbols != source["training_assets"]):
        raise ValueError("Approved 233/58 split required")
    if not "2017-01-01" <= config["context_start"] < config["start"] <= config["end"] <= "2020-12-31":
        raise ValueError("Validation requires bounded previously exposed Selection dates")
    if digest(source["manifest"]) != config["manifest_sha256"] or source["manifest_sha256"] != config["manifest_sha256"]:
        raise ValueError("Manifest binding changed")
    _, manifest = checked_manifest(source["manifest"])
    selected = [p for p in manifest["partitions"] if p["symbol"] in symbols
                and p["layer"] == "standardized" and p["start"] <= config["end"]
                and p["end"] >= config["context_start"]]
    if not selected or any(p["end"] >= "2024-01-01" for p in selected):
        raise ValueError("Unsafe partition boundary")
    columns = ["date", "symbol", "open", "close", "membership", "valid", "review_required",
               "open_valid", "close_valid", "known_at", "label_valid", "label_maturity_time", "label"]
    frame = pd.concat(iter_long(source["manifest"], symbols=symbols,
        start=config["context_start"], end=config["end"], columns=columns), ignore_index=True)
    if (set(frame.symbol) != set(symbols) or frame.date.ge("2024-01-01").any()
            or frame.duplicated(["date", "symbol"]).any()):
        raise ValueError("Unexpected price identities")
    usable = frame.valid & ~frame.review_required
    for name in ("open", "close"):
        frame[name] = frame[name].where(usable & frame[f"{name}_valid"])
    def wide(name):
        result = frame.pivot(index="date", columns="symbol", values=name).reindex(columns=symbols)
        result.index = pd.DatetimeIndex(result.index)
        return result.sort_index()
    panel = Panel(wide("open"), wide("close"), wide("membership").fillna(False).astype(bool), config["scope"])
    evidence = {"manifest": source["manifest"], "manifest_sha256": config["manifest_sha256"],
        "source_protocol_sha256": digest(protocol_path), "symbols": symbols,
        "holdout_price_partitions_opened": 0, "sealed_date_partitions_opened": 0,
        "partitions": {p["path"]: p["sha256"] for p in selected},
        "capabilities": manifest["capabilities"], "rows": len(frame),
        "publication_timestamps_present": int(frame.known_at.notna().sum()),
        "quality_excluded_rows": int((~usable).sum()),
        "missing_open_cells": int(panel.open.isna().sum().sum()),
        "missing_close_cells": int(panel.close.isna().sum().sum())}
    return panel, evidence


def reference_equity(before, old, weights, costs):
    """Independent piecewise-linear analytic solution, not the engine's bisection."""
    c, s = costs.commission_bps / 10000, costs.slippage_bps / 10000
    breaks = sorted({0.0, before, *(float(o / w) for o, w in zip(old, weights)
                                  if w and 0 < o / w < before)})
    for low, high in zip(breaks, breaks[1:]):
        signs = np.sign(weights * ((low + high) / 2) - old)
        slope = signs * (s + c * (1 + signs * s))
        equity = (before + float(slope @ old)) / (1 + float(slope @ weights))
        if low - 1e-8 <= equity <= high + 1e-8:
            return equity
    raise ValueError("Reference account cannot fund target")


def reference_account(panel, targets, costs, initial_cash, *, buy_hold=False):
    """Pure array arithmetic: independent fills, cash, units, NAV and turnover."""
    cash, units, rows = initial_cash, np.zeros(len(panel.open.columns)), []
    fills = []
    previous, peak = cash, cash
    for i, date in enumerate(panel.open.index):
        op, cl = panel.open.iloc[i].to_numpy(), panel.close.iloc[i].to_numpy()
        commission = slippage = turnover = 0.0
        if i:
            if not np.isfinite(op[units != 0]).all():
                raise ValueError(f"{date} missing reference opening mark")
            before = cash + float(units[units != 0] @ op[units != 0])
            if not buy_hold or i == 1:
                weights = targets.iloc[i - 1].to_numpy()
                active = (units != 0) | (weights != 0)
                if not np.isfinite(op[active]).all():
                    raise ValueError(f"{date} missing reference execution quote")
                after = reference_equity(before, units[active] * op[active], weights[active], costs)
                desired = np.zeros_like(units)
                desired[active] = weights[active] * after / op[active]
                delta = desired - units
                for j in np.flatnonzero(delta):
                    price = op[j] * (1 + np.sign(delta[j]) * costs.slippage_bps / 10000)
                    fee = abs(delta[j] * price) * costs.commission_bps / 10000
                    slip = abs(delta[j]) * op[j] * costs.slippage_bps / 10000
                    cash -= delta[j] * price + fee
                    commission += fee
                    slippage += slip
                    turnover += abs(delta[j] * op[j]) / before
                    fills.append({"timestamp": date.isoformat(), "symbol": panel.open.columns[j],
                                  "quantity": float(delta[j]), "price": float(price), "commission": float(fee)})
                units = desired
        if not np.isfinite(cl[units != 0]).all():
            raise ValueError(f"{date} missing reference closing mark")
        notionals = units[units != 0] * cl[units != 0]
        nav = cash + float(notionals.sum())
        peak = max(peak, nav)
        rows.append({"cash": cash, "nav": nav, "return": nav / previous - 1,
                     "commission": commission, "slippage": slippage, "turnover": turnover,
                     "gross_exposure": float(np.abs(notionals).sum() / nav),
                     "net_exposure": float(notionals.sum() / nav), "drawdown": 1 - nav / peak,
                     "holdings": dict(zip(panel.open.columns[units != 0], units[units != 0]))})
        previous = nav
    return pd.DataFrame(rows, index=panel.open.index), fills


def buy_and_hold(panel, targets, costs, initial_cash, limits):
    """Use the existing engine for entry, then its Ledger for fixed units.

    Constant target weights would rebalance, and future-open-derived weights
    would look ahead. No new portfolio interface is needed for this diagnostic.
    """
    first = Panel(panel.open.iloc[:2], panel.close.iloc[:2], panel.eligible.iloc[:2], panel.provenance)
    entry = backtest(first, targets.iloc[:2], costs=costs, initial_cash=initial_cash, limits=limits)
    ledger = Ledger(initial_cash)
    ledger.cash = float(entry["ledger"].cash.iloc[-1])
    ledger.holdings = entry["ledger"].holdings.iloc[-1].copy()
    rows = entry["ledger"].to_dict("records")
    previous, peak = rows[-1]["nav"], max(initial_cash, rows[-1]["nav"])
    for i in range(2, len(panel.open)):
        date = panel.open.index[i].isoformat()
        try:
            if ledger.nav(panel.open.iloc[i].to_dict()) <= 0:
                raise ValueError("Nonpositive opening NAV")
        except ValueError as exc:
            raise ValueError(f"{date} open: {exc}") from exc
        try:
            nav = ledger.nav(panel.close.iloc[i].to_dict())
            if nav <= 0:
                raise ValueError("Nonpositive closing NAV")
        except ValueError as exc:
            raise ValueError(f"{date} close: {exc}") from exc
        peak = max(peak, nav)
        notionals = [q * panel.close.iloc[i][s] for s, q in ledger.holdings.items()]
        breach = None
        try:
            ledger.check_risk(panel.close.iloc[i].to_dict(), limits)
        except ValueError as exc:
            breach = str(exc)
        rows.append({"cash": ledger.cash, "nav": nav, "return": nav / previous - 1,
                     "holdings": ledger.holdings.copy(), "commission": 0., "slippage": 0., "turnover": 0.,
                     "gross_exposure": math.fsum(map(abs, notionals)) / nav,
                     "leverage": math.fsum(map(abs, notionals)) / nav,
                     "net_exposure": math.fsum(notionals) / nav, "drawdown": 1 - nav / peak,
                     "risk_breach": breach})
        previous = nav
    return {"ledger": pd.DataFrame(rows, index=panel.open.index), "fills": entry["fills"]}


def compare_accounts(actual, expected, expected_fills):
    history = actual["ledger"]
    errors = {}
    for name in ("cash", "nav", "return", "commission", "slippage", "turnover", "gross_exposure", "net_exposure", "drawdown"):
        np.testing.assert_allclose(history[name], expected[name], rtol=1e-12, atol=1e-8)
        errors[name] = float(np.max(np.abs(history[name] - expected[name])))
    for got, want in zip(history.holdings, expected.holdings):
        keys = sorted(set(got) | set(want))
        np.testing.assert_allclose([got.get(k, 0) for k in keys], [want.get(k, 0) for k in keys], rtol=1e-10, atol=1e-8)
    # Tiny floating residual orders can differ between analytic and iterative solves.
    def meaningful(fills):
        return {(f["timestamp"], f["symbol"]): f for f in fills if abs(f["quantity"] * f["price"]) > 1e-7}
    got, want = meaningful(actual["fills"]), meaningful(expected_fills)
    if got.keys() != want.keys():
        raise AssertionError("Independent fill identities differ")
    for key in got:
        for name in ("quantity", "price", "commission"):
            np.testing.assert_allclose(got[key][name], want[key][name], rtol=1e-10, atol=1e-8)
    return errors


def validate_panel_accounts(panel, config):
    features = build_features(panel)
    cut = len(panel.open) - 5
    prefix = Panel(panel.open.iloc[:cut], panel.close.iloc[:cut], panel.eligible.iloc[:cut], panel.provenance)
    for name, value in build_features(prefix).items():
        pd.testing.assert_frame_equal(value, features[name].iloc[:cut])
    labels = forward_returns(panel)
    np.testing.assert_allclose(labels.iloc[:-2], (panel.open.to_numpy()[2:] / panel.open.to_numpy()[1:-1] - 1)
        * np.where(panel.eligible.to_numpy()[:-2], 1., np.nan), equal_nan=True)
    assert labels.iloc[-2:].isna().all().all()
    begin = panel.open.index.searchsorted(pd.Timestamp(config["start"])) - 1
    if begin < 0:
        raise ValueError("Prior close required")
    sample = Panel(panel.open.iloc[begin:], panel.close.iloc[begin:], panel.eligible.iloc[begin:], panel.provenance)
    zero = pd.DataFrame(0., sample.open.index, sample.open.columns)
    equal = (sample.eligible & sample.close.notna()).astype(float) * min(
        config["target_position_cap"], config["target_gross"] / len(sample.open.columns))
    scores = {"momentum": features["momentum"], "symbolic": symbolic_scores(config["symbolic_formula"], features)}
    targets = {"cash": zero, "buy_hold": equal, "equal_weight": equal}
    targets.update({name: weights_from_scores(score.iloc[begin:], sample.eligible,
        gross=config["target_gross"], max_position=config["target_position_cap"]) for name, score in scores.items()})
    costs = TradingCosts(config["commission_bps"], config["slippage_bps"])
    limits = RiskLimits(max_position=config["target_position_cap"])
    results, artifacts = {}, {}
    for name, target in targets.items():
        try:
            runner = buy_and_hold if name == "buy_hold" else backtest
            result = runner(sample, target, costs=costs, initial_cash=config["initial_cash"], limits=limits)
            reference, fills = reference_account(sample, target, costs, config["initial_cash"], buy_hold=name == "buy_hold")
            errors = compare_accounts(result, reference, fills)
            h = result["ledger"]
            results[name] = {"status": "reconciled_adjusted_units", "dates": len(h),
                "final_diagnostic_nav": float(h.nav.iloc[-1]), "fills": len(result["fills"]),
                "commission": float(h.commission.sum()), "slippage": float(h.slippage.sum()),
                "turnover": float(h.turnover.sum()), "max_gross": float(h.gross_exposure.max()),
                "close_risk_breaches": int(h.risk_breach.notna().sum()), "max_errors": errors}
            records = [{"date": d.isoformat(), **r} for d, r in zip(h.index, h.to_dict("records"))]
            for row in records:
                # pandas string columns use NaN for absent diagnostics, never for valid NAV.
                if pd.isna(row["risk_breach"]):
                    row["risk_breach"] = None
            artifacts[name] = {"ledger": records,
                               "fills": result["fills"]}
        except ValueError as exc:
            # Fail closed: publish the failure, never a truncated performance series.
            results[name] = {"status": "unavailable", "reason": str(exc)}
    return {"prefix_causality": "passed", "next_open_labels": "passed", "returns_imputed": 0,
            "first_signal": sample.open.index[0].isoformat(), "last_mark": sample.open.index[-1].isoformat(),
            "portfolios": results}, artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-protocol", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = read_json(CONFIG)
    output = Path(args.output).expanduser().resolve()
    storage = Path.home() / "QuantData/Alpha-Research-Lab/runs"
    if output.parent != storage.resolve() or not output.name.startswith("phase5b1-") or output.exists():
        parser.error("Use a NEW phase5b1-* directory directly under the private runs directory")
    panel, evidence = approved_panel(args.source_protocol, config)
    stress_config = {**config, **config["stress_window"]}
    stress_panel, stress_evidence = approved_panel(args.source_protocol, stress_config)
    support = historical_support(args.source_protocol)
    identity = {"config": config, "config_sha256": digest(CONFIG), "input": evidence, "stress_input": stress_evidence,
        "source_sha256": {**source_identity(), **{name: digest(ROOT / name) for name in
            ("data_pipeline/sources/datasets.py", "data_pipeline/sources/stooq.py", "joint_research/offline.py")}},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "libraries": {"python": platform.python_version(), "numpy": np.__version__,
                      "pandas": pd.__version__, "pyarrow": pyarrow.__version__}}
    private_dir(output)
    save_json(output / "frozen-input.json", identity)
    report, artifacts = validate_panel_accounts(panel, config)
    stress, stress_artifacts = validate_panel_accounts(stress_panel, stress_config)
    report["known_quality_event_stress"] = stress
    artifacts.update({f"stress-{name}": value for name, value in stress_artifacts.items()})
    for name, artifact in artifacts.items():
        save_json(output / f"{name}.json", artifact)
    report.update(scope=config["scope"], native_accounting="blocked_source_capabilities",
                  historical_support=support,
                  config_sha256=digest(CONFIG), input_sha256=digest(output / "frozen-input.json"))
    for path, sha in support["historical_files_sha256"].items():
        if digest(path) != sha:
            raise ValueError("Historical evidence changed during validation")
    save_json(output / "report.json", report)
    save_json(output / "receipt.json", {p.name: digest(p) for p in sorted(output.glob("*.json"))})
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
