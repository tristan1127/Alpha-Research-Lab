"""Offline multi-asset generalization and matched SPY search-scaling runner."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
import torch

from studies import alphagpt_pilot as pilot
from studies import baseline_research as baseline
from backtest_viz.engine import BacktestEngine
from studies import crsp_panel as panel
from model_core.vm import StackVM
from research import code_version, now, read_json, sha256, write_json
from studies import spy_preflight as gate
from studies import spy_reward_alignment as shared
from studies import spy_reward_alignment_report as stats
from studies import spy_training_dose as dose
from strategy_manager.signal import compute_target_positions_stateless

ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = ROOT / "docs/phase4b2g_preregistration.md"
PROTOCOL = "phase4b2g_generalization_scaling_v1"
DOSES = (0, 8, 16, 32, 64, 128, 256)
SEEDS, ARMS, STAGES = shared.SEEDS, shared.ARMS, shared.STAGES
FRESH, REPLAY, PROBES = shared.FRESH, shared.REPLAY, shared.PROBES
BATCH = FRESH + REPLAY
CLASSICAL = (*shared.CLASSICAL, "weight_25", "weight_50")
SCALE_ARMS = ("A", "C", "D")


def fingerprints():
    names = ("studies/crsp_panel.py", "studies/phase4b2g.py", "studies/alphagpt_pilot.py", "studies/baseline_research.py",
             "studies/spy_preflight.py", "studies/spy_reward_alignment.py", "studies/spy_training_dose.py", "studies/spy_reward_alignment_report.py",
             "tests/unit/test_phase4b2g.py")
    return {"core": code_version()["code_sha256"], **{name: sha256(ROOT / name) for name in names}}


def registration(inputs):
    blob = REGISTRATION.read_bytes()
    committed = subprocess.check_output(["git", "show", f"HEAD:{REGISTRATION.relative_to(ROOT)}"], cwd=ROOT)
    if committed != blob:
        raise ValueError("Phase 4B-2G preregistration must be committed")
    locked = json.loads(blob.decode().split("\n```json\n", 1)[1].split("\n```", 1)[0])
    if locked != {"code": fingerprints(), "inventory_sha256": sha256(inputs / "inventory.json")}:
        raise ValueError("Code or population inventory differs from the registration")
    if (platform.python_version(), str(torch.__version__), np.__version__, pd.__version__) != (
        "3.11.18", "2.15.0", "2.4.6", "3.1.1",
    ):
        raise ValueError("Unregistered Python/runtime")
    return locked


def build_policy(seed, arm, steps):
    policy = pilot.AlphaGPTCandidateSource(seed, steps=8, batch_size=BATCH, study=True, freeze_weights=arm == "C")
    # This pilot does not enter the production engine's entropy-restart loop.
    policy.max_steps = steps
    return policy


def train_search(folder, seed, arm, scorer, sampler, *, steps, checkpoints=(), match=None):
    """Use the shared evaluator meter and training source with an optional checkpoint schedule."""
    started = pilot._clock()
    policy = None if arm == "D" else build_policy(seed, arm, steps)
    source = policy if policy is not None else baseline.RandomFormulaSource(seed, sampler)
    channel = "exact" if arm == "B" else "original"
    first_scores, batch, batches, snapshots = {}, [], [], {}
    step_counts = {0: 0}
    if policy is not None:
        state = policy.state()
        shared.check_policy(state, 0)
        initial = {name: value.clone() for name, value in state["model_state_dict"].items()}

    def save(step):
        state = policy.state()
        shared.check_policy(state, step)
        path = folder / f"checkpoint_{step:03d}.pt"
        with path.open("xb") as file:
            torch.save({"protocol": PROTOCOL, "seed": seed, "arm": arm, "alphagpt": state}, file)
        path.chmod(0o400)
        snapshots[step] = {"file": path.name, "sha256": sha256(path), "calls": len(first_scores)}

    def score(attempt, tokens):
        values = scorer(attempt, tokens)
        first_scores[attempt] = values
        return {"status": values["status"], "reward": values[channel]}

    def audit(event, row):
        if event == "scored":
            row["online_elapsed"] = pilot._elapsed(started)
            if row["training_score_called"]:
                row["scores"] = first_scores[row["attempt"]]
            if policy is not None:
                batch.append(row)
        if event == "optimizer_batch_finished":
            if ([item["origin"] for item in batch[:FRESH]] != ["policy"] * FRESH
                    or len(batch) != BATCH
                    or any(item["origin"] not in ("bootstrap_replay", "elite_replay")
                           or item["training_score_called"] or not item["reward_reused"] for item in batch[FRESH:])):
                raise ValueError("Unregistered proposal schedule or uncached replay")
            step = len(policy.updates)
            step_counts[step] = len(first_scores)
            for item in batch:
                if "scores" not in item:
                    item["scores"] = (shared.penalty("invalid_syntax") if item["status"] == "invalid_syntax"
                                      else first_scores[item["duplicate_of"]])
            detail = shared.batch_record(row, batch, policy)
            detail["online_elapsed"] = pilot._elapsed(started)
            batches.append(detail)
            batch.clear()
            if step in checkpoints:
                save(step)
            if match is not None and len(first_scores) >= match:
                policy.max_steps = step

    if 0 in checkpoints:
        save(0)
    max_attempts = steps * BATCH
    max_unique = steps * FRESH
    if arm == "D" and match is not None:
        max_attempts, max_unique = match + 512, match
    search = pilot._search(source, sampler, score, max_attempts=max_attempts, max_unique=max_unique, audit=audit)
    elapsed = pilot._elapsed(started)
    if search["training_scoring_calls"] != len(first_scores) or not first_scores:
        raise ValueError("Training first-scoring meter mismatch")
    if match is not None and len(first_scores) < match:
        raise ValueError("Matched control ran out of calls")
    if policy is not None:
        updates = 0 if arm == "C" else steps
        last = policy.state()
        shared.check_policy(last, updates)
        move = dose.parameter_delta(initial, last["model_state_dict"])
        if len(batches) != policy.max_steps or search["attempted"] != len(batches) * BATCH:
            raise ValueError("Incomplete neural proposal schedule")
        if arm == "C" and move["changed_values"]:
            raise ValueError("Frozen control weights changed")
        if arm in ("A", "B") and steps not in snapshots:
            save(steps)
        weights = last["model_state_dict"]
    else:
        updates, move, weights = 0, None, None

    for row in search["attempts"]:
        row.pop("entropy_by_token")
        if not row["training_score_called"]:
            row.pop("scores", None)
    online = {"arm": arm, "seed": seed, "updates": updates, "batches": batches, "step_counts": step_counts,
              "checkpoints": snapshots, "parameter_delta": move, "search": search, "time": elapsed}
    write_json(folder / "online.json", online)

    def probe(params):
        start = pilot._clock()
        if params is None:
            sampler_d = baseline.RandomFormulaSource(46000 + seed, sampler)
            proposals = [sampler_d.propose() for _ in range(PROBES)]
        else:
            proposals = dose.policy_proposals(params, seed)
        rows = shared.score_probes(proposals, sampler, scorer)
        return {"time": pilot._elapsed(start), "rows": rows}

    if checkpoints:
        probes = {}
        for step, checkpoint in snapshots.items():
            path = folder / checkpoint["file"]
            if sha256(path) != checkpoint["sha256"]:
                raise ValueError("Diagnostic checkpoint hash mismatch")
            frozen = torch.load(path, map_location="cpu", weights_only=True)["alphagpt"]
            shared.check_policy(frozen, step)
            probes[step] = probe(frozen["model_state_dict"])
    else:
        probes = {updates: probe(weights)}
    write_json(folder / "probes.json", probes)
    return online


def slices(search, counts):
    rows = search["attempts"]
    first = shared.first_calls(search, search["training_scoring_calls"])
    if len(first) != search["training_scoring_calls"]:
        raise ValueError("First-call ordering is incomplete")
    return {k: (first[:k], rows[:first[k - 1]["attempt"]]) if k else ([], []) for k in set(counts)}


def select_candidates(rows, series, feat, vm, ledger, window, symbol, cache):
    output = []
    for row in rows:
        if row["status"] != "ok":
            continue
        tokens = tuple(row["formula"])
        if tokens not in cache:
            score = pilot._formula_account(ledger, series, window, vm, feat, tokens, symbol=symbol)
            if not math.isfinite(score["total_return"]):
                raise ValueError("Nonfinite Selection score")
            cache[tokens] = score
        output.append({"attempt": row["attempt"], "formula": tokens, "score": row["scores"],
                       "metrics": cache[tokens]})
    return sorted(output, key=lambda row: (-row["metrics"]["total_return"], row["attempt"]))


def selection_record(ranked, first, attempts):
    if not ranked:
        raise ValueError("No qualifying candidate in a matched Selection prefix")
    scores = [row["metrics"]["total_return"] for row in ranked]
    return {"champion": ranked[0], "top20": ranked[:20], "eligible": len(ranked),
            "selection": stats.distribution(scores), "training_original": stats.distribution(
                [r["scores"]["original"] for r in first]),
            "training_best": max(row["scores"]["original"] for row in first),
            "training_to_selection_spearman": stats.spearman([r["score"]["original"] for r in ranked], scores),
            "bookkeeping": {
                "calls": len(first), "attempts": len(attempts),
                "fresh": sum(row["origin"] in ("policy", "random") for row in attempts),
                "replay": sum(row["origin"] in ("elite_replay", "bootstrap_replay") for row in attempts),
                "legal_attempts": sum(row["status"] != "invalid_syntax" for row in attempts),
                "last_call_elapsed": first[-1]["online_elapsed"],
            }}


def formula_exposure(tokens, series, feat, vm, ledger, window, symbol):
    return pilot._formula_account(ledger, series, window, vm, feat, tokens, symbol=symbol)["position_exposure"]


def selection_job(folder, seed, symbol, raw, window, previous, transfer):
    series, feat = shared.evaluation_inputs(raw)
    vm, ledger = StackVM(), BacktestEngine([], shared.RATE)
    arms = SCALE_ARMS if symbol == "SPY" else ARMS
    online = {arm: read_json(previous / arm / "online.json") for arm in arms}
    searches = {arm: online[arm]["search"] for arm in arms}
    if symbol == "SPY":
        counts = {step: online["A"]["step_counts"][str(step)] for step in DOSES if step}
    else:
        counts = {shared.STEPS: min(item["training_scoring_calls"] for item in searches.values())}
    cache, result = {}, {str(step): {} for step in counts}
    for arm in arms:
        prefixes = slices(searches[arm], counts.values())
        first, _ = prefixes[max(counts.values())]
        ordered = select_candidates(first, series, feat, vm, ledger, window, symbol, cache)
        for step, k in counts.items():
            first, attempts = prefixes[k]
            ranked = [row for row in ordered if row["attempt"] <= first[-1]["attempt"]]
            if symbol == "SPY" and arm == "A":
                attempts = searches[arm]["attempts"][:step * BATCH]
            record = selection_record(ranked, first, attempts)
            if symbol == "SPY" and arm == "A":
                record["bookkeeping"]["checkpoint_elapsed"] = online["A"]["batches"][step - 1]["online_elapsed"]
            result[str(step)][arm] = record
    if symbol == "SPY":
        transfer_exposure = {}
        empty = torch.zeros_like(series["close"])
        for key, arms_at_step in result.items():
            members = arms_at_step["A"]["top20"]
            for size in (5, 20):
                weights = ensemble_weights(vm, feat, members[:size])
                if len(members) < size:
                    raise ValueError("Incomplete ensemble or unexpected weight path")
                arms_at_step["A"][f"top{size}_selection"] = pilot._account(
                    ledger, series, window, empty, weights=weights, symbol=symbol)
    else:
        transfer_exposure = {
            arm: formula_exposure(tokens, series, feat, vm, ledger, window, symbol)
            for arm, tokens in transfer[str(seed)].items()
        }
    write_json(folder / "selection.json", {"doses": result, "transfer_selection_exposure": transfer_exposure})


def strategy_weights(vm, feat, tokens):
    factors = vm.execute(tokens, feat)
    if factors is None:
        raise ValueError("A frozen formula could not be executed")
    return compute_target_positions_stateless(factors[0]).clamp(min=0).numpy()


def ensemble_weights(vm, feat, ordered):
    return np.mean([strategy_weights(vm, feat, row["formula"]) for row in ordered], axis=0, dtype=np.float64)


def evaluation_job(folder, seed, symbol, raw, window, previous, transfer):
    frozen = read_json(previous / "selection.json")
    series, feat = shared.evaluation_inputs(raw)
    vm = StackVM()
    empty = torch.zeros_like(series["close"])
    start, stop = window["signal_start"] + 1, window["causal_prefix_stop"]
    dates = series["time"][start:stop].tolist()
    base = baseline.classical_weights(series["close"].numpy())
    base.update(weight_25=np.full(len(empty), .25), weight_50=np.full(len(empty), .50))
    accounts = {}

    def evaluate(name, formulae, matched):
        paths = {arm: strategy_weights(vm, feat, tokens) for arm, tokens in formulae.items()}
        paths.update({f"match_{arm}": np.full(len(empty), exposure) for arm, exposure in matched.items()})
        evaluate_paths(name, paths)

    def evaluate_paths(name, paths):
        accounts[name] = {}
        for rate in shared.RATES:
            ledger = BacktestEngine([], rate)
            accounts[name][str(rate)] = {
                method: shared.account_record(pilot._ledger_result(
                    ledger, series, window, empty, weights=weights, symbol=symbol,
                )) for method, weights in paths.items()
            }

    if seed == SEEDS[0]:
        evaluate_paths("classical", base)
    for step, by_arm in frozen["doses"].items():
        champions = {arm: row["champion"] for arm, row in by_arm.items()}
        evaluate(step, {arm: row["formula"] for arm, row in champions.items()},
                 {arm: row["metrics"]["position_exposure"] for arm, row in champions.items()})
        if symbol == "SPY":
            evaluate_paths(f"{step}_ensembles", {
                f"top{n}": ensemble_weights(vm, feat, by_arm["A"]["top20"][:n]) for n in (5, 20)
            })
    if symbol != "SPY":
        evaluate("transfer", transfer[str(seed)], frozen["transfer_selection_exposure"])
    write_json(folder / "evaluation.json", {"open_times": dates, "accounts": accounts})


def verify_job(job, manifest_sha):
    receipt = read_json(job / "complete.json")
    files = shared.file_hashes(job)
    del files["complete.json"]
    if (receipt["manifest_sha256"] != manifest_sha or not files or receipt["files"] != files):
        raise ValueError(f"Job integrity check failed for {job}")


def run_job(root, inputs, bundle, stage, symbol, seed, previous):
    manifest = read_json(root / "manifest.json")
    manifest_sha = sha256(root / "manifest.json")
    required = STAGES[:STAGES.index(stage)]
    if (list(previous) != list(required)
            or any(sha256(root / f"{level}_freeze.json") != previous[level] for level in required)):
        raise ValueError("The prior cohort freeze is required before opening market data")
    if symbol not in manifest["symbols"] or seed not in manifest["seeds"]:
        raise ValueError("Unregistered study job")
    name = f"{symbol}_{seed}"
    target = root / stage / name
    if target.exists():
        verify_job(target, manifest_sha)
        return name
    folder = Path(tempfile.mkdtemp(prefix=f"{stage}_{name}_", dir=root / ".incomplete"))
    started = pilot._clock()
    if torch.get_num_interop_threads() != 8:
        torch.set_num_interop_threads(8)
    with pilot._deterministic_cpu():
        if symbol == "SPY":
            window = shared.WINDOWS[stage]
            frame = shared.load_window(bundle, stage)
            maturity, canonical = str(shared.END_DATES[stage]), shared.PREFIX_SHA[stage]
        else:
            windows = manifest["assets"][symbol]["windows"]
            window = windows[stage]
            frame = panel.load_slice(inputs, symbol, stage, windows)
            maturity, canonical = window["maturity_day"], window["prefix_sha256"]
        raw = pilot._prefix(frame, window)
        write_json(folder / "access.json", {"stage": stage, "symbol": symbol, "opened_utc": now(),
                   "maturity_day": maturity, "window": window, "prefix_sha256": canonical, "previous": previous})
        if stage == "training":
            vm = StackVM()
            scorer = shared.dual_scorer(raw, window, vm)
            sampler = baseline.formula_sampler(vm)
            last = None
            for arm in SCALE_ARMS if symbol == "SPY" else ARMS:
                path = folder / arm
                path.mkdir()
                scaling = symbol == "SPY"
                online = train_search(path, seed, arm, scorer, sampler,
                                      steps=(DOSES[-1] + (16 if arm == "C" else 0)) if scaling else shared.STEPS,
                                      checkpoints=DOSES if scaling and arm == "A" else (),
                                      match=last if scaling and arm != "A" else None)
                if arm == "A":
                    last = online["search"]["training_scoring_calls"]
        else:
            transfer = read_json(root / "transfer.json") if symbol != "SPY" else {}
            prior = root / STAGES[STAGES.index(stage) - 1] / name
            fn = selection_job if stage == "selection" else evaluation_job
            fn(folder, seed, symbol, raw, window, prior, transfer)
    write_json(folder / "complete.json", {"manifest_sha256": manifest_sha, "time": pilot._elapsed(started),
               "finished_utc": now(), "files": shared.file_hashes(folder)})
    folder.rename(target)
    return name


def verify_stage(root, stage, names):
    manifest_sha = sha256(root / "manifest.json")
    path = root / f"{stage}_freeze.json"
    receipt = read_json(path)
    current = {"manifest_sha256": manifest_sha, "jobs": {
        name: sha256(root / stage / name / "complete.json") for name in names}}
    if current != {key: receipt[key] for key in current}:
        raise ValueError(f"The {stage} cohort freeze is incomplete or was changed")
    for name in names:
        verify_job(root / stage / name, manifest_sha)
    return sha256(path)


def configure_threads():
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                      MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")


def run(root, inputs, bundle, historical, study, workers):
    locked = registration(inputs)
    if not 1 <= workers <= 4:
        raise ValueError("Choose one to four deterministic worker processes per study")
    if shutil.disk_usage(root.parent).free < 2 * 1024**3:
        raise ValueError("At least 2 GiB of free disk is required")
    inventory = read_json(inputs / "inventory.json")
    symbols = inventory["panel"] if study == "panel" else ["SPY"]
    if not symbols:
        print("No qualifying panel assets. The SPY scaling study can run independently.", flush=True)
        return
    transfer = panel.prior_champions(historical) if study == "panel" else {}
    identity = {"protocol": PROTOCOL, "study": study, "symbols": symbols, "seeds": SEEDS,
                "assets": inventory["assets"] if study == "panel" else {}, "workers": workers,
                "source_bundle": dose.BUNDLE, "code": locked["code"], "inventory_sha256": locked["inventory_sha256"],
                "preregistration_sha256": sha256(REGISTRATION), "prior_2f_selection": panel.FROZEN_2F if transfer else None}
    if not root.exists():
        root.mkdir(mode=0o700)
        (root / ".incomplete").mkdir()
        if transfer:
            write_json(root / "transfer.json", transfer)
        write_json(root / "manifest.json", {**identity, "execution_commit": code_version()["git_commit"],
                   "started_utc": now(), "transfer_sha256": sha256(root / "transfer.json") if transfer else None})
    manifest = read_json(root / "manifest.json")
    if any(manifest[key] != value for key, value in json.loads(json.dumps(identity)).items()):
        raise ValueError("Cannot continue a run under a changed registration")
    if transfer and (manifest["transfer_sha256"] != sha256(root / "transfer.json")
                     or transfer != read_json(root / "transfer.json")):
        raise ValueError("The frozen transfer roster changed")

    configure_threads()
    names = [f"{symbol}_{seed}" for seed in SEEDS for symbol in symbols]
    previous = {}
    for stage in STAGES:
        started = pilot._clock()
        path = root / f"{stage}_freeze.json"
        if not path.exists():
            (root / stage).mkdir(exist_ok=True)
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                pending = [pool.submit(run_job, root, inputs, bundle, stage, symbol, seed, previous)
                           for seed in SEEDS for symbol in symbols]
                for index, future in enumerate(as_completed(pending), 1):
                    name = future.result()
                    if index % 5 == 0 or index == len(pending):
                        print(f"{study} {stage} {index}/{len(pending)} {name}", flush=True)
            write_json(path, {"manifest_sha256": sha256(root / "manifest.json"), "frozen_utc": now(),
                       "time": pilot._elapsed(started), "jobs": {
                name: sha256(root / stage / name / "complete.json") for name in names}})
        previous[stage] = verify_stage(root, stage, names)
    print(f"{study} complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("panel", "scaling"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--spy-bundle", type=Path, required=True)
    parser.add_argument("--historical-2f", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    os.umask(0o077)
    run(args.root.resolve(), args.inputs.resolve(), args.spy_bundle, args.historical_2f,
        args.study, args.workers)


if __name__ == "__main__":
    main()
