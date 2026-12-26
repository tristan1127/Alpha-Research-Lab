"""Run registered Phase 4B-2H candidate reuse and causal walk-forward research."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, timezone
from io import BytesIO
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
import torch

from studies import alphagpt_pilot as pilot
from studies import baseline_research as baseline
from studies import crsp_panel as panel
from studies import ensemble_research as ensemble
from model_core.vm import StackVM
from studies import phase4b2g as prior
from research import code_version, now, read_json, sha256, write_json
from studies import spy_preflight as gate
from studies import spy_reward_alignment as shared
from studies import spy_training_dose as dose

ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = ROOT / "docs/phase4b2h_preregistration.md"
PROTOCOL = "phase4b2h_robust_ensemble_v1"
SEEDS = prior.SEEDS
DOSES = (32, 64, 128, 256)
WALK_ASSETS = ("SPY", "JPM")
WALK_YEARS = (2021, 2022, 2023)
WALK_ARMS = ("A", "C", "D")
SOURCE = {
    "2g_panel_training": "db2f2766e15387451938b60654fd539c6eef4f695dba3425a87a4f412149d79b",
    "2g_panel_selection": "e5014a5a115a9a7d27d38d81f0b7bd19c5531c6dd66d42dc94aa7dffa05e93d0",
    "2g_scaling_training": "2b5b53bcbfbc789d1276bee208c0e4b1fae2bd770afc7ac7218b61d5ded45f4f",
    "2g_scaling_selection": "b1002b4739af5f68254a1ee925ac68b35271903094ce5dd3d423712caa9e011d",
    "2f_training": "229fa02efdc5ea0b531436518e717836125880aab14d5303d2f26bc2580fbdcb",
    "2f_selection": panel.FROZEN_2F,
}


def session(stamp):
    return datetime.fromtimestamp(int(stamp), timezone.utc).date()


def annotated(frame, start, stop):
    if not 0 <= start < stop or stop + 2 > len(frame):
        raise ValueError("Invalid role or absent two-open label")
    prefix = frame.iloc[:stop + 2]
    last = session(prefix.time.iloc[-1])
    if last >= gate.SEAL:
        raise ValueError("Pre-2024 seal crossed")
    return {"signal_start": start, "signal_stop": stop, "causal_prefix_stop": stop + 2,
            "signals": stop - start, "first_signal": str(session(prefix.time.iloc[start])),
            "last_signal": str(session(prefix.time.iloc[stop - 1])), "maturity_day": str(last),
            "prefix_sha256": gate.frame_digest(prefix)}


def walk_windows(frame, year, *, warmup=panel.WARMUP):
    days = [session(stamp) for stamp in frame.time]
    s, e, end = (int(np.searchsorted(days, date(y, 1, 1))) for y in (year - 3, year, year + 1))
    roles = {"training": annotated(frame, warmup, s - panel.PURGE),
             "selection": annotated(frame, s, e - panel.PURGE),
             "development": annotated(frame, e, end - 2)}
    if any(role["signals"] < minimum for role, minimum in zip(roles.values(), (900, 600, 200), strict=True)):
        raise ValueError("Walk-forward window has inadequate history")
    return roles


def prepare(g, bundle, output):
    inputs = g / "inputs"
    prior.registration(inputs)
    assets = read_json(inputs / "inventory.json")["assets"]
    frames = {s: panel.load_slice(inputs, s, "development", a["windows"]) for s, a in assets.items()}
    frames["SPY"] = shared.load_window(bundle, "development")
    history = {}
    for symbol, frame in frames.items():
        windows = shared.WINDOWS if symbol == "SPY" else assets[symbol]["windows"]
        history[symbol] = {key: annotated(frame, w["signal_start"], w["signal_stop"])
                           for key, w in windows.items()}
        known = shared.PREFIX_SHA if symbol == "SPY" else {key: w["prefix_sha256"] for key, w in windows.items()}
        if {key: w["prefix_sha256"] for key, w in history[symbol].items()} != known:
            raise ValueError("Historical role provenance mismatch")
    walks = {str(year): {s: walk_windows(frames[s], year) for s in WALK_ASSETS} for year in WALK_YEARS}
    for symbol in WALK_ASSETS:
        if any(walks["2021"][symbol][stage] != history[symbol][stage] for stage in ("training", "selection")):
            raise ValueError("First walk window cannot reuse the historical training pool")
    write_json(output, {"history": history, "walk": walks})


def market_prefix(g, bundle, symbol, role):
    """Open exactly the registered prefix, including on a partially reused shard."""
    count = role["causal_prefix_stop"]
    if symbol == "SPY":
        root, manifest = gate._locked_manifest(bundle, dose.BUNDLE)
        metadata = gate._source_metadata(manifest, "crsp", "b")
        bars = gate._table_bars(shared.prefix_lines(root, "bars.csv", count), "bars.csv", "crsp", metadata, dose.SOURCE_FIRST)
        calendar = gate._calendar(shared.prefix_lines(root, "sessions.csv", count), dose.SOURCE_FIRST)
        days = sorted(calendar)
        if set(bars) != set(days):
            raise ValueError("SPY calendar and bars differ")
        frame = gate._canonical_frame(bars, days, [calendar[d][0] for d in days])
    else:
        inputs = g / "inputs"
        source = read_json(inputs / "inventory.json")["assets"][symbol]["windows"]
        frames, read = [], 0
        for level in shared.STAGES:
            take = min(count, source[level]["causal_prefix_stop"]) - read
            blob = shared.prefix_lines(inputs / symbol, f"{level}.csv", take)
            frames.append(pd.read_csv(BytesIO(blob), float_precision="round_trip"))
            read += take
            if read == count:
                break
        frame = pd.concat(frames, ignore_index=True)
    if (len(frame) != count or session(frame.time.iloc[-1]).isoformat() != role["maturity_day"]
            or gate.frame_digest(frame) != role["prefix_sha256"]):
        raise ValueError("Read prefix disagrees with frozen role")
    return pilot._prefix(frame, role)


def fingerprints():
    names = ("studies/ensemble_research.py", "studies/phase4b2h.py", "tests/unit/test_phase4b2h.py")
    return {"core": code_version()["code_sha256"], **{name: sha256(ROOT / name) for name in names}}


def require_registration(g, historical, windows):
    blob = REGISTRATION.read_bytes()
    if blob != subprocess.check_output(["git", "show", f"HEAD:{REGISTRATION.relative_to(ROOT)}"], cwd=ROOT):
        raise ValueError("Commit the preregistration before experimental scoring")
    pinned = json.loads(blob.decode().split("\n```json\n", 1)[1].split("\n```", 1)[0])
    if pinned != {"code": fingerprints(), "windows_sha256": sha256(windows), "source_receipts": SOURCE}:
        raise ValueError("Registration, source files or role binding changed")
    prior.registration(g / "inputs")
    for name in ("panel", "scaling"):
        root = g / name
        manifest = read_json(root / "manifest.json")
        if (manifest["execution_commit"] != "342e448c9a135996cfb9837c66f8ef61951dcc1c"
                or manifest["code"] != prior.fingerprints()):
            raise ValueError("Wrong 2G execution provenance or candidate code")
        jobs = [f"{s}_{seed}" for s in manifest["symbols"] for seed in SEEDS]
        for stage in ("training", "selection"):
            if prior.verify_stage(root, stage, jobs) != SOURCE[f"2g_{name}_{stage}"]:
                raise ValueError("Wrong 2G candidate or selection receipt")
    for stage in ("training", "selection"):
        if sha256(historical / f"{stage}_freeze.json") != SOURCE[f"2f_{stage}"]:
            raise ValueError("Wrong 2F source freeze")
        shared.verify_stage(historical, stage)
    return pinned


def first_pool(search, k):
    first = shared.first_calls(search, k)
    if len(first) != k or len({tuple(r["formula"]) for r in first}) != k:
        raise ValueError("First-call candidate order not recoverable")
    return [row for row in first if row["status"] == "ok"]


def old_candidates(g, historical, symbol, seed):
    folder = g / ("scaling" if symbol == "SPY" else "panel")
    name = f"{symbol}_{seed}"
    arms = prior.SCALE_ARMS if symbol == "SPY" else prior.ARMS
    online = {arm: read_json(folder / "training" / name / arm / "online.json") for arm in arms}
    choice = read_json(folder / "selection" / name / "selection.json")["doses"]
    if symbol == "SPY":
        online["B"] = read_json(historical / "training" / f"seed_{seed}" / "B" / "online.json")
        old_four = read_json(historical / "selection" / f"seed_{seed}.json")
    else:
        old_four = None
    return online, choice, old_four


def pool_at(online, depth, doses, old_four):
    available = prior.ARMS if depth == 32 else prior.SCALE_ARMS
    largest_common = min(online[arm]["search"]["training_scoring_calls"] for arm in available)
    if "256" in doses:
        steps = online["A"]["step_counts"]
        k = min(largest_common, steps[str(depth)])
    else:
        k = largest_common
    if old_four and depth == 32:
        if k != old_four["K"]:
            raise ValueError("2F and 2G SPY 32 calls disagree")
        legacy = {arm: sorted((r for r in info["candidates"] if "metrics" in r),
                              key=lambda r: (-r["metrics"]["total_return"], r["attempt"]))
                  for arm, info in old_four["arms"].items()}
    else:
        legacy = {arm: doses[str(depth)][arm]["top20"] for arm in available}
        if any(doses[str(depth)][arm]["bookkeeping"]["calls"] != k for arm in available):
            raise ValueError("2G prefix is not the first-call budget registered here")
    return k, {arm: first_pool(online[arm]["search"], k) for arm in available}, legacy


def fast_training_scorer(raw, window, vm):
    original, _ = pilot._training_scorer(raw, window, vm, shared.RATE)
    lo, hi = window["signal_start"], window["signal_stop"]
    opens = raw["open"][0, lo + 1:hi + 2].numpy()

    def score(attempt, tokens):
        result = original(attempt, tokens)
        if result["status"] in ("const", "none"):
            return shared.penalty(result["status"])
        if result["status"] != "ok" or not math.isfinite(result["reward"]):
            raise ValueError("Invalid original Training score")
        weight = prior.compute_target_positions_stateless(result["res"][0]).clamp(min=0)[lo:hi].numpy()
        exact = float(ensemble.net_log_many(weight[None], opens)[0])
        return {"status": "ok", "original": result["reward"], "exact": exact,
                "ledger_log": exact, "exposure": float(weight.mean(dtype=np.float64))}
    return score


def job(root, g, historical, bundle, mode, stage, symbol, seed, year, previous):
    ident = f"{year}_{symbol}_{seed}" if year else f"{symbol}_{seed}"
    target = root / stage / ident
    manifest_sha = sha256(root / "manifest.json")
    if target.exists():
        prior.verify_job(target, manifest_sha)
        return ident
    for name, digest in previous.items():
        if sha256(root / f"{name}_freeze.json") != digest:
            raise ValueError("Earlier cohort not frozen")
    required = {"history": {"selection": (), "transfer": ("selection",), "development": ("selection", "transfer")},
                "walk": {"training": (), "selection": ("training",), "development": ("training", "selection")}}
    if tuple(previous) != required[mode][stage]:
        raise ValueError("Incorrect earlier cohort receipt set")
    manifest = read_json(root / "manifest.json")
    windows = manifest["windows"]["walk"][str(year)][symbol] if year else manifest["windows"]["history"][symbol]
    path = Path(tempfile.mkdtemp(prefix=f"{stage}_{ident}_", dir=root / ".partial"))
    role = "training" if stage == "transfer" else stage
    started = pilot._clock()
    if torch.get_num_interop_threads() != 8:
        torch.set_num_interop_threads(8)
    with pilot._deterministic_cpu():
        raw = market_prefix(g, bundle, symbol, windows[role])
        write_json(path / "access.json", {"mode": mode, "job": ident, "role": role, "window": windows[role],
                                          "opened_utc": now(), "previous": previous})
        if stage == "training":
            vm = StackVM()
            scorer = fast_training_scorer(raw, windows[role], vm)
            sampler = baseline.formula_sampler(vm)
            for arm in WALK_ARMS:
                dest = path / arm
                dest.mkdir()
                prior.train_search(dest, seed, arm, scorer, sampler, steps=32)
        if stage == "selection":
            if mode == "history":
                online, old, old_four = old_candidates(g, historical, symbol, seed)
                sets = {str(depth): pool_at(online, depth, old, old_four)
                        for depth in (DOSES if symbol == "SPY" else (32,))}
            else:
                if year == 2021:
                    online, _, _ = old_candidates(g, historical, symbol, seed)
                else:
                    online = {arm: read_json(root / "training" / ident / arm / "online.json") for arm in WALK_ARMS}
                scores = {arm: online[arm]["search"] for arm in WALK_ARMS}
                k = min(v["training_scoring_calls"] for v in scores.values())
                if year == 2021 and symbol == "SPY":
                    k = min(k, online["A"]["step_counts"]["32"])
                sets = {"32": (k, {arm: first_pool(search, k) for arm, search in scores.items()}, None)}
            weights = {}
            selection = {key: {"K": k, **ensemble.select(raw, windows[role], pools, legacy=legacy, cache=weights)}
                         for key, (k, pools, legacy) in sets.items()}
            write_json(path / "selection.json", selection)
        if stage == "transfer":
            choice = read_json(root / "selection" / f"SPY_{seed}" / "selection.json")["32"]["variants"]
            matching = {key: choice[key] for key in ensemble.MATCHES}
            write_json(path / "exposure.json", ensemble.target_training_exposure(raw, windows[role], matching))
        if stage == "development":
            selected = read_json(root / "selection" / ident / "selection.json")
            results = {key: ensemble.evaluate(raw, windows[role], choice["variants"], symbol,
                                              include_classical=seed == SEEDS[0])
                       for key, choice in selected.items()}
            if mode == "history" and symbol != "SPY":
                choices = read_json(root / "selection" / f"SPY_{seed}" / "selection.json")["32"]["variants"]
                matching = read_json(root / "transfer" / ident / "exposure.json")
                results["transfer"] = ensemble.evaluate(raw, windows[role], choices, symbol,
                                                        include_classical=seed == SEEDS[0], matching=matching)
            write_json(path / "evaluation.json", results)
    write_json(path / "complete.json", {"manifest_sha256": manifest_sha, "time": pilot._elapsed(started),
                                       "files": shared.file_hashes(path), "finished_utc": now()})
    path.rename(target)
    return ident


def jobs_for(mode, stage, symbols):
    if mode == "history":
        return [(s, seed, None) for seed in SEEDS for s in symbols if stage != "transfer" or s != "SPY"]
    return [(s, seed, year) for seed in SEEDS for year in WALK_YEARS for s in WALK_ASSETS
            if stage != "training" or year != 2021]


def names_for(jobs):
    return [f"{y}_{s}_{seed}" if y else f"{s}_{seed}" for s, seed, y in jobs]


def run(root, g, historical, bundle, windows, mode, workers):
    proof = require_registration(g, historical, windows)
    if not 1 <= workers <= 4 or shutil.disk_usage(root.parent).free < 2 * 2**30:
        raise ValueError("Require one to four workers and at least 2 GiB free")
    spec = read_json(windows)
    symbols = tuple(spec["history"])
    stages = ("selection", "transfer", "development") if mode == "history" else shared.STAGES
    identity = {"protocol": PROTOCOL, "mode": mode, "registration": sha256(REGISTRATION), "proof": proof,
                "windows": spec, "workers": workers, "execution_commit": code_version()["git_commit"]}
    if not root.exists():
        root.mkdir(mode=0o700)
        (root / ".partial").mkdir()
        write_json(root / "manifest.json", identity)
    if read_json(root / "manifest.json") != identity:
        raise ValueError("Cannot resume with a changed execution or registration")
    prior.configure_threads()
    previous = {}
    for stage in stages:
        tasks = jobs_for(mode, stage, symbols)
        names = names_for(tasks)
        marker = root / f"{stage}_freeze.json"
        if not marker.exists():
            (root / stage).mkdir(exist_ok=True)
            started = pilot._clock()
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                pending = [pool.submit(job, root, g, historical, bundle, mode, stage, s, seed, y, previous)
                           for s, seed, y in tasks]
                for i, future in enumerate(as_completed(pending), 1):
                    name = future.result()
                    if i % 5 == 0 or i == len(tasks):
                        print(f"{mode} {stage} {i}/{len(tasks)} {name}", flush=True)
            write_json(marker, {"manifest_sha256": sha256(root / "manifest.json"), "frozen_utc": now(),
                                "time": pilot._elapsed(started), "jobs": {
                name: sha256(root / stage / name / "complete.json") for name in names}})
        previous[stage] = prior.verify_stage(root, stage, names)
    print(f"{mode} complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "history", "walk"))
    parser.add_argument("--study-2g", type=Path, required=True)
    parser.add_argument("--study-2f", type=Path)
    parser.add_argument("--spy-bundle", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "prepare":
        prepare(args.study_2g, args.spy_bundle, args.windows)
    else:
        if not args.output or not args.study_2f:
            parser.error("Supply --output and --study-2f for experiment runs")
        run(args.output, args.study_2g, args.study_2f, args.spy_bundle, args.windows, args.mode, args.workers)


if __name__ == "__main__":
    main()
