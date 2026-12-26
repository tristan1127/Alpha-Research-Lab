"""Hash-bound Phase 4B-2H Strategy Artifact v1 and an offline daily account interface."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from studies import alphagpt_pilot as pilot
from studies import baseline_research as baseline
from studies.crsp_engine_v2 import NativeAccount, integer_column
from data_pipeline.validation import validate_ohlcv
from studies import ensemble_research as ensemble
from model_core.vocab import artifact_versions, verify_artifact_versions
from model_core.vm import StackVM
from studies import phase4b2g as prior
from studies import phase4b2h as study
from research import code_version, now, read_json, sha256, write_json
from studies.spy_preflight import digest, development_path
from strategy_manager.signal import _min_trade_exposure

SCHEMA = "strategy_artifact_v1"
SYMBOL, PERMNO, SEED, DOSE = "QQQ", 86755, 42, 32
GROUPS = {"A.orig20": "alphagpt", "D.orig20": "random", "C.orig20": "untrained"}
METHODS = {*GROUPS.values(), "exposure_matched", *ensemble.CLASSICAL}


def canonical(body):
    return json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def program_hashes():
    names = ("studies/ensemble_research.py", "studies/forward_research.py", "studies/crsp_engine_v2.py", "model_core/vm.py",
             "strategy_manager/signal.py")
    return {name: sha256(study.ROOT / name) for name in names}


def instant(text):
    timestamp = datetime.fromisoformat(text)
    if timestamp.tzinfo is None:
        raise ValueError("Expected timezone-aware ISO time")
    return timestamp.astimezone(timezone.utc).timestamp()


def issue(history, output):
    manifest = read_json(history / "manifest.json")
    if (manifest["mode"] != "history" or manifest["protocol"] != study.PROTOCOL
            or manifest["registration"] != sha256(study.REGISTRATION)
            or manifest["proof"]["code"] != study.fingerprints()):
        raise ValueError("Unexpected historical selection experiment")
    names = study.names_for(study.jobs_for("history", "selection", manifest["windows"]["history"]))
    frozen = prior.verify_stage(history, "selection", names)
    path = history / "selection" / f"{SYMBOL}_{SEED}" / "selection.json"
    chosen = read_json(path)[str(DOSE)]
    variants = chosen["variants"]
    rules = {
        target: {"kind": "ensemble", "members": [
            {"tokens": member["formula"], "weight": variants[source]["weight"], "attempt": member["attempt"]}
            for member in variants[source]["members"]
        ], "arm": source[0], "first_call_prefix": chosen["K"],
            "optimizer_updates": DOSE if source[0] == "A" else 0}
        for source, target in GROUPS.items()
    }
    rules["exposure_matched"] = {"kind": "constant", "weight": variants["A.orig20"]["training_exposure"]}
    rules.update({name: {"kind": "classical", "rule": name} for name in ensemble.CLASSICAL})
    frozen_utc = now()
    selected_utc = read_json(history / f"selection_freeze.json")["frozen_utc"]
    info = {
        "schema": SCHEMA, "frozen_utc": frozen_utc, "eligible_open_strictly_after": frozen_utc,
        "selection_frozen_utc": selected_utc, "symbol": SYMBOL, "permno": PERMNO,
        "data_cutoff": manifest["windows"]["history"][SYMBOL]["selection"]["maturity_day"],
        "seed": SEED, "dose": DOSE, "protocol_sha256": manifest["registration"],
        "source_selection_sha256": frozen, "source_seed_selection_sha256": sha256(path),
        "source_training_sha256": manifest["proof"]["source_receipts"]["2g_panel_training"],
        "historical_git_commit": manifest["execution_commit"], "git_commit": code_version()["git_commit"],
        "code_sha256": code_version()["code_sha256"], "files_sha256": program_hashes(),
        "versions": artifact_versions(), "warmup_sessions": 698,
        "accounting": {"mode": "price_only", "starting_equity": 1., "single_side_cost": .0003,
                       "target_min": 0., "target_max": 1., "deadband": .05, "execution": "next_open"},
        "intake": {"frequency": "D1", "calendar": "approved_us_equities_core_sessions",
                   "allowed_actions": ["none", "ordinary_cash"], "availability": "after_scheduled_close"},
        "strategies": rules,
    }
    verify_body(info)
    write_json(output, {"data": info, "sha256": digest(canonical(info))})


def verify_body(info):
    verify_artifact_versions(info["versions"])
    if (info["schema"] != SCHEMA or info["symbol"] != SYMBOL or info["permno"] != PERMNO
            or info["files_sha256"] != program_hashes() or info["code_sha256"] != code_version()["code_sha256"]
            or (info["seed"], info["dose"], info["warmup_sessions"]) != (SEED, DOSE, 698)
            or instant(info["selection_frozen_utc"]) > instant(info["frozen_utc"])
            or info["eligible_open_strictly_after"] != info["frozen_utc"]
            or info["accounting"] != {"mode": "price_only", "starting_equity": 1., "single_side_cost": .0003,
                                      "target_min": 0., "target_max": 1., "deadband": .05, "execution": "next_open"}
            or _min_trade_exposure() != .05):
        raise ValueError("Incompatible frozen strategy, code or portfolio policy")
    strategies = info["strategies"]
    if set(strategies) != METHODS:
        raise ValueError("Strategy set differs from the frozen roster")
    sampler = baseline.formula_sampler(StackVM())
    for source, method in GROUPS.items():
        record = strategies[method]
        members = record["members"]
        if (record["kind"] != "ensemble" or record["arm"] != source[0] or len(members) != 20
                or not 1 <= record["first_call_prefix"] <= 768
                or record["optimizer_updates"] != (32 if source[0] == "A" else 0)
                or any(member["weight"] != .05 for member in members)):
            raise ValueError("Invalid frozen ensemble")
        for member in members:
            baseline._check_formula(tuple(member["tokens"]), sampler)
    static = strategies["exposure_matched"]
    if static["kind"] != "constant" or not 0 <= static["weight"] <= 1:
        raise ValueError("Invalid frozen exposure benchmark")
    if any(strategies[name] != {"kind": "classical", "rule": name} for name in ensemble.CLASSICAL):
        raise ValueError("Unexpected classical benchmark")


def load(path, expected_file_sha):
    blob = Path(path).read_bytes()
    if digest(blob) != expected_file_sha:
        raise ValueError("Strategy artifact file differs from the trusted SHA-256")
    package = json.loads(blob)
    info = package["data"]
    if package["sha256"] != digest(canonical(info)):
        raise ValueError("Invalid strategy content signature")
    verify_body(info)
    return info


def aligned_tape(info, bars, calendar, as_of):
    opening, closing = (integer_column(calendar, name) for name in ("time", "close_time"))
    times, known = (integer_column(bars, name) for name in ("time", "known_at"))
    count = len(times)
    if (count < 1 or count > len(opening) or (np.diff(opening) <= 0).any()
            or (closing <= opening).any() or (closing[:-1] >= opening[1:]).any()
            or not np.array_equal(opening[:count], times)):
        raise ValueError("Tape must be a consecutive chronological prefix of the verified calendar")
    frozen = instant(info["eligible_open_strictly_after"])
    if (times[0] <= frozen or (known < closing[:count]).any()
            or (known > as_of).any() or (known[:-1] >= times[1:]).any()
            or (integer_column(bars, "permno") != info["permno"]).any() or (bars["ticker"] != info["symbol"]).any()):
        raise ValueError("Pre-freeze, wrong-asset or unavailable forward bar")
    if not bars["action_flag"].isin(info["intake"]["allowed_actions"]).all():
        raise ValueError("Unsupported corporate-action session in prospective price-only tape")
    frame = validate_ohlcv(bars.assign(time=times))
    if (frame.volume <= 0).any():
        raise ValueError("Prospective daily bar requires positive volume")
    return frame, known, opening


def weights_at_close(info, prefix):
    families = {name: {"members": [{"formula": member["tokens"]} for member in rule["members"]]}
                for name, rule in info["strategies"].items() if rule["kind"] == "ensemble"}
    raw = pilot._prefix(prefix, {"causal_prefix_stop": len(prefix)})
    _, paths = ensemble.positions(raw, families)
    weights = {method: float(path[:, -1].mean(dtype=np.float64)) for method, path in paths.items()}
    weights.update({name: float(values[-1]) for name, values in ensemble.classical(prefix.close.to_numpy()).items()})
    weights["exposure_matched"] = info["strategies"]["exposure_matched"]["weight"]
    return weights


def close_signal(info, bars, calendar, as_of):
    frame, known, opens = aligned_tape(info, bars, calendar, as_of)
    if len(frame) <= info["warmup_sessions"]:
        return {"ready": False, "remaining_sessions": info["warmup_sessions"] + 1 - len(frame)}
    if len(frame) >= len(opens) or opens[len(frame)] <= known[-1]:
        raise ValueError("Supply the next approved open strictly after the published close")
    return {"ready": True, "prior_open": int(frame.time.iloc[-1]), "known_at": int(known[-1]),
            "next_open": int(opens[len(frame)]), "targets": weights_at_close(info, frame)}


def open_accounts(accounts, stamp, native_price, pending, rate):
    if (pending is None or not pending["ready"] or stamp != pending["next_open"] or stamp <= pending["known_at"]):
        raise ValueError("Account execution requires the scheduled next open of an earlier completed signal")
    if set(accounts) != set(pending["targets"]):
        raise ValueError("Signal roster does not match the open accounts")
    updated = deepcopy(accounts)
    receipts = {name: account.open(stamp, native_price, pending["targets"][name], rate)
                for name, account in updated.items()}
    accounts.update(updated)
    return receipts


def simulate(info, bars, calendar, as_of, *, liquidate=False):
    frame, known, opens = aligned_tape(info, bars, calendar, as_of)
    rate = info["accounting"]["single_side_cost"]
    accounts = {rule: NativeAccount() for rule in info["strategies"]}
    start = info["warmup_sessions"]
    pending, receipts = None, []
    for index in range(start, len(frame)):
        stamp = int(frame.time.iloc[index])
        if pending is not None:
            if liquidate and index == len(frame) - 1:
                pending = {**pending, "targets": dict.fromkeys(accounts, 0.)}
            at_open = open_accounts(accounts, stamp, float(frame.open.iloc[index]), pending, rate)
            receipts.append({"open": stamp, "signal_known_at": pending["known_at"], "accounts": at_open})
        pending = {"ready": True, "known_at": int(known[index]),
                   "next_open": int(opens[index + 1]) if index + 1 < len(opens) else None,
                   "targets": weights_at_close(info, frame.iloc[:index + 1])}
    return {"receipts": receipts, "next_close_signal": pending, "warmup_sessions": start,
            "bars": len(frame), "liquidated_at_last_open": bool(liquidate and receipts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("issue", "signal", "simulate"))
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--artifact-sha256")
    parser.add_argument("--calendar", type=Path)
    parser.add_argument("--calendar-sha256")
    parser.add_argument("--tape", type=Path)
    parser.add_argument("--tape-sha256")
    parser.add_argument("--as-of")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "issue":
        if not args.history:
            parser.error("--history must point to the completed historical Selection cohort")
        issue(args.history, args.artifact)
        print(sha256(args.artifact))
        return
    if not all((args.artifact_sha256, args.calendar, args.calendar_sha256, args.tape,
                args.tape_sha256, args.as_of, args.output)):
        parser.error("Require the trusted artifact and input hashes, --as-of, and --output")
    info = load(args.artifact, args.artifact_sha256)
    paths = (development_path(args.tape), development_path(args.calendar))
    if any(sha256(path) != expected for path, expected in zip(paths, (args.tape_sha256, args.calendar_sha256), strict=True)):
        raise ValueError("Forward tape or approved calendar differs from its trusted hash")
    tape, calendar = [pd.read_csv(path) for path in paths]
    with pilot._deterministic_cpu():
        method = close_signal if args.command == "signal" else simulate
        result = method(info, tape, calendar, instant(args.as_of))
    write_json(args.output, result)


if __name__ == "__main__":
    main()
