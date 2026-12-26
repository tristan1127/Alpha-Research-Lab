"""Run the frozen Phase 4B-2F stages in separate, scope-limited workers."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import date
from itertools import islice
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from studies import alphagpt_pilot as pilot
from studies import baseline_research as baseline
from studies import spy_development as study
from studies import spy_preflight as gate
from studies import spy_training_dose as dose
from backtest_viz.engine import BacktestEngine
from backtest_viz.metrics import holding_period_returns
from model_core import features
from model_core.vm import StackVM
from model_core.vocab import FORMULA_VOCAB, artifact_versions
from research import code_version, now, read_json, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = ROOT / "docs/phase4b2f_reward_alignment_preregistration.md"
PROTOCOL = "spy_reward_alignment_v1"
BASE = "f633169c4a75663ed2010359acb5d8a5a0d134ba"
ARMS = ("A", "B", "C", "D")
SEEDS = dose.SEEDS
STEPS, FRESH, REPLAY, PROBES = 32, 24, 8, 96
MIN_OK = 87
RATE, RATES = 0.0003, (0.00015, 0.0003, 0.0006)
STAGES = ("training", "selection", "development")
LIMITS = {"training": (300, 14_400), "selection": (300, 7200), "development": (60, 1800)}
WINDOWS = {
    "training": dose.TRAIN,
    "selection": {"signal_start": 2976, "signal_stop": 3712, "causal_prefix_stop": 3714},
    "development": {"signal_start": 3732, "signal_stop": 4483, "causal_prefix_stop": 4485},
}
END_DATES = dict(zip(STAGES, map(date.fromisoformat, ("2017-12-04", "2020-12-04", "2023-12-29")), strict=True))
PREFIX_SHA = {
    "training": dose.CANONICAL,
    "selection": "820a198308eb743eebce0ee5a2b2de2c1f98e50db438b63a9aee37eabfaa5414",
    "development": "29d9f8938994818d5d544eccc96ac95e1c77b7b672ed36edc46b648f8b9a096c",
}
PENALTIES = {"invalid_syntax": -5.0, "none": -5.0, "const": -2.0}
CLASSICAL = ("cash", "buy_and_hold", "momentum_20", "mean_reversion_sma_20")
MIN_FREE_BYTES = 1024**3


def fingerprints():
    files = ("studies/spy_reward_alignment.py", "studies/spy_reward_alignment_report.py", "studies/spy_training_dose.py",
             "studies/alphagpt_pilot.py", "studies/baseline_research.py", "studies/spy_development.py", "studies/spy_preflight.py",
             "tests/unit/test_spy_reward_alignment.py")
    return {"core": code_version()["code_sha256"], **{name: sha256(ROOT / name) for name in files}}


def require_registration():
    blob = REGISTRATION.read_bytes()
    registered = json.loads(blob.decode("utf-8").split("\n```json\n", 1)[1].split("\n```", 1)[0])
    actual = fingerprints()
    if registered != actual:
        raise ValueError("Code fingerprint mismatch")
    committed = subprocess.check_output(["git", "show", f"HEAD:{REGISTRATION.relative_to(ROOT)}"], cwd=ROOT)
    if committed != blob:
        raise ValueError("The protocol must be committed before execution")
    runtime = (platform.python_version(), str(torch.__version__), np.__version__, pd.__version__)
    if runtime != ("3.11.18", "2.15.0", "2.4.6", "3.1.1"):
        raise ValueError(f"Unregistered Python/runtime {runtime}")
    return actual


def prefix_lines(root, name, count):
    path = gate.development_path(root / name)
    if path.parent != root or path.name != name or not path.is_file():
        raise ValueError("Expected a regular evidence file inside the bundle")
    # Unbuffered physical-line reads stop at the registered prefix, including its CSV header.
    with path.open("rb", buffering=0) as stream:
        lines = list(islice(stream, count + 1))
    if len(lines) != count + 1 or any(not line.endswith(b"\n") for line in lines):
        raise ValueError("Source ended before the registered CSV prefix")
    return b"".join(lines)


def load_window(bundle, stage):
    if stage == "training":
        return dose.load_training(bundle)
    root, manifest = gate._locked_manifest(bundle, dose.BUNDLE)
    metadata = gate._source_metadata(manifest, "crsp", "b")
    count = WINDOWS[stage]["causal_prefix_stop"]
    blobs = {name: prefix_lines(root, name, count) for name in ("bars.csv", "sessions.csv")}
    if stage == "development" and any(gate.digest(blob) != manifest["files"][name] for name, blob in blobs.items()):
        raise ValueError("Full pre-seal market input digest mismatch")
    scheduled = gate._calendar(blobs["sessions.csv"], dose.SOURCE_FIRST)
    bars = gate._table_bars(blobs["bars.csv"], "bars.csv", "crsp", metadata, dose.SOURCE_FIRST)
    days = sorted(scheduled)
    if (len(days) != count or days[0] != dose.SOURCE_FIRST or days[-1] != END_DATES[stage]
            or days[-1] >= gate.SEAL or bars.keys() != scheduled.keys()):
        raise ValueError("Market sessions crossed the registered boundary")
    frame = gate._canonical_frame(bars, days, [scheduled[day][0] for day in days])
    if gate.frame_digest(frame) != PREFIX_SHA[stage]:
        raise ValueError("Canonical market prefix digest mismatch")
    return frame


def ledger_log(account):
    final = float(account.equity[-1])
    if not math.isfinite(final) or final <= 0:
        raise ValueError("The finalized ledger must have positive finite equity")
    if not math.isclose(final - 1.0, account.total_return, rel_tol=1e-10, abs_tol=1e-11):
        raise ValueError("Account equity and reported net return disagree")
    return math.log(final)  # Initial equity is 1 before the entry fee.


def penalty(status):
    value = PENALTIES[status]
    return {"status": status, "original": value, "exact": value, "ledger_log": None}


def dual_scorer(raw, window, vm):
    original, periods = pilot._training_scorer(raw, window, vm, RATE)
    series = {name: value[0] for name, value in raw.items()}
    ledger = BacktestEngine([], RATE, periods)

    def score(number, tokens):
        started = pilot._clock()
        scored = original(number, tokens)
        original_time = pilot._elapsed(started)
        status, reward = scored["status"], scored["reward"]
        if not math.isfinite(reward):
            raise ValueError(f"Nonfinite proxy score at attempt {number}")
        if status in ("const", "none"):
            if reward != PENALTIES[status]:
                raise ValueError("Inconsistent proxy penalty")
            return {**penalty(status), "proxy_time": original_time}
        if status != "ok":
            raise ValueError(f"Unexpected scorer failure at attempt {number}")
        started = pilot._clock()
        account = pilot._ledger_result(ledger, series, window, scored["res"][0], symbol="SPY")
        exact = ledger_log(account)
        ledger_time = pilot._elapsed(started)
        weights = account.position[:-1].astype("<f4")
        return {
            "status": status, "original": reward, "exact": exact, "ledger_log": exact,
            "turnover": baseline._account_metrics(account)["turnover"], "exposure": float(weights.mean(dtype=np.float64)),
            "cost": float(account.transaction_costs.sum()), "weight_sha256": gate.digest(weights.tobytes()),
            "long_sha256": gate.digest((weights > 0).tobytes()), "proxy_time": original_time, "ledger_time": ledger_time,
        }
    return score


def save_policy(path, state, arm, seed):
    with path.open("xb") as stream:
        torch.save({"protocol": PROTOCOL, "arm": arm, "seed": seed, "alphagpt": state}, stream)
    path.chmod(0o400)
    return sha256(path)


def check_policy(state, expected):
    optimizer = state["optimizer_state_dict"]["state"]
    if (state["optimizer_steps"] != expected or state["reward_ema_step"] != expected
            or bool(optimizer) != bool(expected) or any(v["step"].item() != expected for v in optimizer.values())
            or not all(torch.isfinite(x).all() for x in state["model_state_dict"].values())
            or not all(torch.isfinite(x).all() for v in optimizer.values() for x in v.values() if torch.is_tensor(x))):
        raise ValueError("Incorrect optimizer steps or nonfinite checkpoint")


def batch_record(row, batch, policy):
    record = {**row, "sampling_batch": len(policy.updates)}
    for label, subset in (("fresh", batch[:FRESH]), ("replay", batch[FRESH:])):
        record[label] = {
            key: float(np.mean([entry["scores"][key] for entry in subset])) for key in ("original", "exact")
        }
        record[label]["entropy_fraction"] = dose.entropy_ratio([e for entry in subset for e in entry["entropy_by_token"]])
        record[label]["statuses"] = dict(Counter(entry["scores"]["status"] for entry in subset))
        record[label]["unique_formulas"] = len({tuple(entry["formula"]) for entry in subset if entry["formula"] is not None})
    elite = policy.state()["training_elite_pool"]
    record["elite"] = {"size": len(elite), "scores": sorted(float(entry[0]) for entry in elite),
                       "ages": sorted(len(policy.updates) - 1 - entry[3] for entry in elite)}
    if policy.freeze_weights:
        return record
    rewards = torch.tensor([entry["training_reward"] if entry["training_reward"] is not None else -5.0
                            for entry in batch], dtype=torch.float32)
    raw = rewards - row["reward_baseline"]
    std = rewards.std()
    grads = [p.grad for p in policy._engine.model.parameters() if p.grad is not None]
    postclip = math.sqrt(sum(g.detach().double().square().sum().item() for g in grads))
    if not grads or not math.isfinite(postclip) or postclip > 1.000001:
        raise ValueError("Unusable post-clip gradient")
    return {
        **record, "reward_ema_after": policy.state()["reward_ema"], "raw_reward_std": std.item(),
        "std_floor_active": bool(std < 0.1), "raw_advantage": raw.tolist(),
        "standard_advantage": (raw / (std.clamp(min=0.1) + 1e-5)).tolist(),
        "penalty_status": [entry["scores"]["status"] if entry["scores"]["status"] != "ok" else None for entry in batch],
        "gradient_norm_postclip": postclip,
    }


def score_probes(proposals, sampler, score):
    rows = []
    for attempt, proposal in enumerate(proposals, 1):
        try:
            baseline._check_formula(proposal.tokens, sampler)
        except ValueError:
            result = penalty("invalid_syntax")
        else:
            result = score(attempt, proposal.tokens)
        rows.append({
            **result, "attempt": attempt, "formula": list(proposal.tokens),
            "entropy_by_token": [asdict(point) for point in proposal.entropy],
        })
    if len(rows) != PROBES:
        raise ValueError("Probe draw budget mismatch")
    return rows


def train_arm(folder, seed, arm, score, sampler, *, steps=STEPS):
    start = pilot._clock()
    policy = None
    if arm == "D":
        source = baseline.RandomFormulaSource(seed, sampler)
    else:
        policy = source = pilot.AlphaGPTCandidateSource(seed, steps=8, batch_size=FRESH + REPLAY,
                                                        study=True, freeze_weights=(arm == "C"))
        # ponytail: as in 2E, extend the isolated pilot cap without entering the restart loop.
        policy.max_steps = steps
        check_policy(policy.state(), 0)
        initial = {name: value.clone() for name, value in policy.state()["model_state_dict"].items()}
        initial_hash = save_policy(folder / "initial.pt", policy.state(), arm, seed)
    channel = "exact" if arm == "B" else "original"
    scored, batch, batches = {}, [], []

    def evaluate(number, tokens):
        values = score(number, tokens)
        scored[number] = values
        return {"status": values["status"], "reward": values[channel]}

    def audit(event, row):
        if event == "scored":
            reference = row.get("duplicate_of", row["attempt"])
            row["scores"] = penalty("invalid_syntax") if row["status"] == "invalid_syntax" else scored[reference]
            if policy is not None:
                batch.append(row)
        if event == "optimizer_batch_finished":
            if len(batch) != FRESH + REPLAY or any(p["origin"] != "policy" for p in batch[:FRESH]):
                raise ValueError("Unregistered proposal schedule")
            if any(p["origin"] not in ("bootstrap_replay", "elite_replay")
                   or p["training_score_called"] or not p["reward_reused"] for p in batch[FRESH:]):
                raise ValueError("Replay requested an uncached Training score")
            detail = batch_record(row, batch, policy)
            batches.append(detail)
            batch.clear()
            event, row = "sampling_batch_finished", detail
        study._journal(folder / "attempts.jsonl", event, record=row)

    search = pilot._search(source, sampler, evaluate, max_attempts=steps * (FRESH + REPLAY),
                           max_unique=steps * FRESH, audit=audit)
    if len(scored) != search["training_scoring_calls"] or search["attempted"] > steps * (FRESH + REPLAY):
        raise ValueError("Training scorer meter mismatch")
    if search["training_scoring_calls"] < 1:
        raise ValueError("No legal Training scorer calls")
    milestone = {}
    if policy is None:
        write_json(folder / "rng.json", {"seed": seed, "state": source.rng.getstate()})
        updates = 0
    else:
        updates = 0 if arm == "C" else steps
        state = policy.state()
        check_policy(state, updates)
        if len(batches) != steps or search["attempted"] != steps * (FRESH + REPLAY):
            raise ValueError("Incomplete registered neural sampling schedule")
        move = dose.parameter_delta(initial, state["model_state_dict"])
        if arm == "C" and move["changed_values"]:
            raise ValueError("The untrained policy changed weights")
        final_hash = save_policy(folder / "final.pt", state, arm, seed)
        milestone = {"initial_sha256": initial_hash, "final_sha256": final_hash, "parameter_delta": move}
    training_time = pilot._elapsed(start)
    write_json(folder / "online.json", {
        **milestone, "arm": arm, "seed": seed, "channel": channel, "optimizer_steps": updates,
        "sampling_batches": len(batches), "batches": batches, "search": search, "time": training_time,
    })
    started = pilot._clock()
    if policy is None:
        probe_source = baseline.RandomFormulaSource(46000 + seed, sampler)
        proposals = [probe_source.propose() for _ in range(PROBES)]
    else:
        if sha256(folder / "final.pt") != final_hash:
            raise ValueError("Saved weights changed before independent probing")
        frozen = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
        proposals = dose.policy_proposals(frozen["alphagpt"]["model_state_dict"], seed)
    probes = score_probes(proposals, sampler, score)
    write_json(folder / "probe.json", {"rows": probes, "time": pilot._elapsed(started),
                                     "stream": (46000 if arm == "D" else 44000) + seed})


def training_phase(raw, directory, clock):
    vm = StackVM()
    score = dual_scorer(raw, WINDOWS["training"], vm)
    sampler = baseline.formula_sampler(vm)
    for seed in SEEDS:
        for arm in ARMS:
            folder = directory / f"seed_{seed}" / arm
            folder.mkdir(parents=True)
            with clock.pair(f"{seed}:{arm}"):
                train_arm(folder, seed, arm, score, sampler)
            print(f"Training and fixed probe complete {seed} {arm}", flush=True)


def first_calls(search, k):
    return [row for row in search["attempts"] if row["training_score_called"]][:k]


def pick(candidates):
    return max((row for row in candidates if "metrics" in row),
               key=lambda row: (row["metrics"]["total_return"], -row["attempt"]), default=None)


def evaluation_inputs(raw):
    return {name: value[0] for name, value in raw.items()}, baseline._features(raw)


def selection_phase(raw, directory, clock):
    window = WINDOWS["selection"]
    series, feat = evaluation_inputs(raw)
    vm, ledger = StackVM(), BacktestEngine([], RATE)
    for seed in SEEDS:
        searches = {arm: read_json(directory.parent / "training" / f"seed_{seed}" / arm / "online.json")["search"]
                    for arm in ARMS}
        common = min(search["training_scoring_calls"] for search in searches.values())
        by_arm = {}
        for arm in ARMS:
            started = pilot._clock()
            with clock.pair(f"{seed}:{arm}"):
                candidates = []
                eligible = first_calls(searches[arm], common)
                for row in eligible:
                    if row["status"] != "ok":
                        continue
                    item = {key: row[key] for key in ("attempt", "formula", "scores")}
                    factor = vm.execute(row["formula"], feat)
                    if factor is None:
                        item["selection_error"] = "vm_none"
                    else:
                        account = pilot._ledger_result(ledger, series, window, factor[0], symbol="SPY")
                        ledger_log(account)
                        item["metrics"] = baseline._account_metrics(account)
                    candidates.append(item)
                champion = pick(candidates)
                if champion is None:
                    raise ValueError(f"No eligible Selection champion for seed {seed} arm {arm}")
                by_arm[arm] = {"candidates": candidates, "champion": champion, "time": pilot._elapsed(started),
                               "common_training_calls": len(eligible)}
        write_json(directory / f"seed_{seed}.json", {"seed": seed, "K": common, "arms": by_arm})
        print(f"Selection champions frozen {seed}", flush=True)


def account_record(account):
    net_log = ledger_log(account)
    pnl = holding_period_returns(account.pnl)
    weights = account.position[:-1]
    market = account.open[1:] / account.open[:-1] - 1
    exposure = float(weights.mean())
    gross = float(np.log1p(weights * market).sum())
    static = float(np.log1p(exposure * market).sum())
    peak = np.maximum.accumulate(np.r_[1.0, account.equity])[1:]
    holds = [trade.exit_bar - trade.entry_bar for trade in account.trades]
    if not math.isclose(net_log, float(np.log1p(pnl).sum()), rel_tol=1e-10, abs_tol=1e-11):
        raise ValueError("Holding-period and exact-equity P&L disagree")
    return {
        "metrics": {
            **baseline._account_metrics(account), "average_hold_sessions": float(account.avg_hold_bars),
            "median_hold_sessions": float(np.median(holds)) if holds else 0.0,
            "cash_fraction": float(np.mean(weights == 0)), "near_full_fraction": float(np.mean(weights >= 0.95)),
            "market_beta": float(np.cov(pnl, market, ddof=0)[0, 1] / market.var()) if market.var() > 0 else None,
            "net_log_wealth": net_log, "static_exposure_log": static,
            "gross_timing_log": gross - static, "fee_effect_log": net_log - gross,
        },
        "holding_returns": pnl.tolist(), "equity": account.equity.tolist(),
        "drawdown": (1.0 - account.equity / peak).tolist(), "target_weights": weights.tolist(),
        "trades": [{"entry_open": trade.entry_time, "exit_open": trade.exit_time,
                    "hold_sessions": trade.exit_bar - trade.entry_bar} for trade in account.trades],
    }


def development_phase(raw, directory, clock):
    window = WINDOWS["development"]
    series, feat = evaluation_inputs(raw)
    vm = StackVM()
    weights = baseline.classical_weights(series["close"].numpy())
    empty = torch.zeros_like(series["close"])
    classical = {}
    for rate in RATES:
        ledger = BacktestEngine([], rate)
        classical[str(rate)] = {
            name: account_record(pilot._ledger_result(ledger, series, window, empty, weights=weights[name], symbol="SPY"))
            for name in CLASSICAL
        }
    start, stop = window["signal_start"] + 1, window["causal_prefix_stop"]
    write_json(directory / "classical.json", classical)
    write_json(directory / "dates.json", series["time"][start:stop].tolist())
    for seed in SEEDS:
        with clock.pair(str(seed)):
            champions = read_json(directory.parent / "selection" / f"seed_{seed}.json")["arms"]
            factors = {arm: vm.execute(champions[arm]["champion"]["formula"], feat) for arm in ARMS}
            if any(value is None for value in factors.values()):
                raise ValueError(f"A frozen formula cannot execute in Development for seed {seed}")
            result = {}
            for rate in RATES:
                ledger = BacktestEngine([], rate)
                result[str(rate)] = {
                    arm: account_record(pilot._ledger_result(ledger, series, window, value[0], symbol="SPY"))
                    for arm, value in factors.items()
                }
            write_json(directory / f"seed_{seed}.json", result)
        print(f"Development account journals complete {seed}", flush=True)


def file_hashes(directory):
    return {str(path.relative_to(directory)): sha256(path)
            for path in sorted(directory.rglob("*")) if path.is_file()}


def verify_stage(folder, stage):
    manifest_path = folder / f"{stage}_freeze.json"
    receipt = read_json(folder / f"{stage}_receipt.json")
    if receipt["status"] != "completed" or receipt["freeze_sha256"] != sha256(manifest_path):
        raise ValueError(f"{stage} was not completed and frozen")
    frozen = read_json(manifest_path)
    if (frozen["protocol"] != PROTOCOL or frozen["stage"] != stage
            or frozen["root_manifest_sha256"] != sha256(folder / "manifest.json")
            or not frozen["files"] or frozen["files"] != file_hashes(folder / stage)):
        raise ValueError(f"{stage} artifact hash verification failed")
    return frozen


def worker(folder, bundle, stage, code):
    manifest = read_json(folder / "manifest.json")
    if manifest["code"] != code or manifest["preregistration_sha256"] != sha256(REGISTRATION):
        raise ValueError("Run manifest code or protocol was changed")
    # Admission checks happen before opening a later market prefix.
    parents = {prior: verify_stage(folder, prior) for prior in STAGES[:STAGES.index(stage)]}
    directory = folder / stage
    directory.mkdir()
    unit_cap, study_cap = LIMITS[stage]
    clock = study.StudyClock(pair_seconds=unit_cap, study_seconds=study_cap)
    try:
        with pilot._deterministic_cpu():
            if features._ACTIVE_FEATURES is not None or torch.get_num_interop_threads() != 8:
                raise ValueError("Expected the full vocabulary and the registered Torch thread configuration")
            frame = load_window(bundle, stage)
            window = WINDOWS[stage]
            raw = pilot._prefix(frame, window)
            write_json(directory / "access.json", {"market_role": stage, "window": window,
                       "last_maturity_day": str(END_DATES[stage]), "canonical_sha256": PREFIX_SHA[stage],
                       "opened_utc": now(), "prior_frozen_stages": list(parents)})
            handler = {"training": training_phase, "selection": selection_phase, "development": development_phase}
            handler[stage](raw, directory, clock)
        write_json(folder / f"{stage}_freeze.json", {
            "protocol": PROTOCOL, "stage": stage, "files": file_hashes(directory),
            "root_manifest_sha256": sha256(folder / "manifest.json"), "units_time": clock.pairs,
            "time": pilot._elapsed(clock.start), "frozen_utc": now(),
        })
    finally:
        clock.finish()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=STAGES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    bundle, folder = map(gate.development_path, (args.bundle, args.output))
    if bundle == folder or bundle in folder.parents:
        parser.error("Output must be outside the verified data bundle")
    code = require_registration()
    os.umask(0o077)
    if args.worker:
        return worker(folder, bundle, args.worker, code)
    if shutil.disk_usage(folder.parent).free < MIN_FREE_BYTES:
        parser.error("Expected at least 1 GiB free for the registered artifacts")
    folder.mkdir(mode=0o700, exist_ok=False)
    write_json(folder / "manifest.json", {
        "protocol": PROTOCOL, "base": BASE, **code_version(), **artifact_versions(), "code": code,
        "preregistration_sha256": sha256(REGISTRATION), "bundle_sha256": dose.BUNDLE,
        "prefixes": PREFIX_SHA, "windows": WINDOWS, "seeds": SEEDS, "arms": ARMS, "steps": STEPS,
        "fresh": FRESH, "replay": REPLAY, "probes": PROBES, "min_successful_probes": MIN_OK,
        "primary_cost": RATE, "cost_rates": RATES, "clock_limits": LIMITS, "grammar": FORMULA_VOCAB.token_names,
        "created_utc": now(), "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
        "numpy": np.__version__, "pandas": pd.__version__, "torch_intraop": 1, "torch_interop": 8, "device": "cpu"},
    })
    for stage in STAGES:
        started = now()
        try:
            proc = subprocess.run([sys.executable, "-m", __spec__.name, *sys.argv[1:], "--worker", stage],
                                  check=False, timeout=LIMITS[stage][1])
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = -signal.SIGALRM
        status = "completed" if code == 0 else "budget_stop" if code in (-signal.SIGALRM, -signal.SIGXCPU) else "failed"
        write_json(folder / f"{stage}_receipt.json", {
            "stage": stage, "status": status, "worker_return_code": code, "started_utc": started, "ended_utc": now(),
            "freeze_sha256": sha256(folder / f"{stage}_freeze.json") if code == 0 else None,
        })
        print(f"{stage} {status}", flush=True)
        if code:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
