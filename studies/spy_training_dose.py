"""Run the preregistered Phase 4B-2E SPY Training-only diagnostic."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import date
import json
import math
import os
from pathlib import Path
import platform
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
from model_core import features
from model_core.engine import AlphaEngine
from model_core.vm import StackVM
from model_core.vocab import FORMULA_VOCAB, artifact_versions
from research import code_version, read_json, sha256, write_json
from strategy_manager.signal import compute_target_positions_stateless

ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = ROOT / "docs/phase4b2e_training_dose_preregistration.md"
PROTOCOL = "spy_training_dose_v1"
SEEDS = tuple(range(42, 52))
STEPS = (0, 2, 4, 8, 16, 32)
FRESH, REPLAY, PROBE_CALLS = 24, 8, 96
RATE, WALL_LIMIT = 0.0003, 1200
BOOTSTRAP_SEED, RESAMPLES = 421, 10_000
RANDOM = "random"
TRAIN = {"signal_start": 698, "signal_stop": 2956, "causal_prefix_stop": 2958}
BUNDLE = "10625cc953616059692a8174957ced87e0daa23f8e09dccf72ba18d51686d641"
CANONICAL = "c3b2c11a4c252727a07b1027cc6ffeede523f598234d6093cefedaa2d4372fa7"
PREFIXES = {
    "bars.csv": (220081, "3078874eabdad804abbb7b160d7f26b3529ec24f5b37a41c081d375bb32df2d4"),
    "sessions.csv": (50303, "af21368a392e537ffd11821f9be65d76f239d0b6932b865a2d3e42ffa19f3b54"),
}
SOURCE_FIRST, SOURCE_LAST = date(2006, 3, 8), date(2017, 12, 4)


def fingerprints():
    files = ("studies/spy_training_dose.py", "studies/spy_training_dose_report.py", "studies/spy_preflight.py",
             "studies/spy_development.py", "studies/alphagpt_pilot.py", "studies/baseline_research.py")
    return {"research_core": code_version()["code_sha256"], **{name: sha256(ROOT / name) for name in files}}


def require_registration():
    registered = json.loads(REGISTRATION.read_text(encoding="utf-8").split("\n```json\n", 1)[1].split("\n```", 1)[0])
    if registered != fingerprints():
        raise ValueError("Executed code differs from the preregistered fingerprints")
    committed = subprocess.check_output(["git", "show", f"HEAD:{REGISTRATION.relative_to(ROOT)}"], cwd=ROOT)
    if committed != REGISTRATION.read_bytes():
        raise ValueError("Preregistration must be committed before running")
    return registered


def read_prefix(root, name, length, expected):
    path = gate.development_path(root / name)
    if path.parent != root or path.name != name or not path.is_file():
        raise ValueError(f"Expected regular evidence file {name} inside the approved bundle")
    # FileIO reads exactly the registered byte range without buffered read-ahead.
    with path.open("rb", buffering=0) as stream:
        blob = stream.read(length)
    if len(blob) != length or gate.digest(blob) != expected:
        raise ValueError(f"Training prefix SHA-256 mismatch for {name}")
    return blob


def load_training(bundle):
    root, manifest = gate._locked_manifest(bundle, BUNDLE)
    expected = {
        **gate.study_identity("crsp", "b", gate.ARCA_WINDOW),
        "schema": gate.CRSP_EXPLORATORY_BUNDLE_SCHEMA, "symbol": "SPY", "exchange": "ARCX",
        "currency": "USD", "frequency": "D1", "start": str(SOURCE_FIRST),
        "end_exclusive": str(gate.SEAL), "bars_file": "bars.csv",
    }
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("Bundle identity differs from the approved CRSP Tier B SPY source")
    metadata = gate._source_metadata(manifest, "crsp", "b")
    blobs = {name: read_prefix(root, name, *prefix) for name, prefix in PREFIXES.items()}
    scheduled = gate._calendar(blobs["sessions.csv"], SOURCE_FIRST)
    bars = gate._table_bars(blobs["bars.csv"], "bars.csv", "crsp", metadata, SOURCE_FIRST)
    days = sorted(scheduled)
    start = TRAIN["signal_start"]
    stop = TRAIN["signal_stop"]
    warmup = features.MT5FeatureEngineer._NORM_WINDOW + StackVM.NORMALIZATION_WINDOW - 2
    if (len(days) != TRAIN["causal_prefix_stop"] or stop + pilot.MATURITY != len(days) or start != warmup
            or days[0] != SOURCE_FIRST or days[-1] != SOURCE_LAST or bars.keys() != scheduled.keys()):
        raise ValueError("Training calendar, warmup or label maturity differs from the registered prefix")
    frame = gate._canonical_frame(bars, days, [scheduled[day][0] for day in days])
    if gate.frame_digest(frame) != CANONICAL:
        raise ValueError("Canonical Training prefix differs from the approved preflight")
    return frame


def checkpoint(folder, alpha, seed, step):
    path = folder / f"checkpoint_{step:02d}.pt"
    with path.open("xb") as stream:
        torch.save({"protocol": PROTOCOL, "seed": seed, "alphagpt": alpha.state()}, stream)
    path.chmod(0o400)
    return {"step": step, "file": path.name, "sha256": sha256(path)}


def entropy_ratio(points):
    raw = sum(p["raw_entropy"] for p in points)
    support = sum(p["max_entropy"] for p in points)
    return raw / support if support else 0.0


def train(folder, seed, score, sampler):
    started = pilot._clock()
    alpha = pilot.AlphaGPTCandidateSource(seed, steps=8, batch_size=FRESH + REPLAY, study=True)
    # ponytail: extend the local cap on the pilot adapter. It never calls the restart loop.
    alpha.max_steps = STEPS[-1]
    counts = Counter(attempts=0, fresh_attempts=0, fresh_score_calls=0, replay_hits=0)
    steps, batch = [], []
    checkpoints = [{**checkpoint(folder, alpha, seed, 0), **counts, "time": pilot._elapsed(started)}]

    def audit(event, row):
        study._journal(folder / "attempts.jsonl", event, record=row)
        if event == "scored":
            if row["status"] in {"error", "invalid_syntax"} or row["training_reward"] is None:
                raise ValueError(f"Unusable Training feedback at attempt {row['attempt']}")
            batch.append(row)
            fresh = row["origin"] == "policy"
            counts.update(attempts=1, fresh_attempts=int(fresh),
                          fresh_score_calls=int(row["training_score_called"]),
                          replay_hits=int(not fresh and row["reward_reused"]))
        if event == "optimizer_batch_finished":
            step = row["optimizer_step"]
            if len(batch) != FRESH + REPLAY or not all(item["origin"] == "policy" for item in batch[:FRESH]):
                raise ValueError("Unexpected optimizer batch")
            fresh, replay = batch[:FRESH], batch[FRESH:]
            if any(p["origin"] == "policy" or p["training_score_called"] or not p["reward_reused"] for p in replay):
                raise ValueError("Replay must use only cached Training feedback")
            gradients = [p.grad for p in alpha._engine.model.parameters() if p.grad is not None]
            postclip = math.sqrt(sum(g.detach().double().square().sum().item() for g in gradients))
            if not gradients or not math.isfinite(postclip) or postclip > 1.000001:
                raise ValueError("Unusable post-clip gradient norm")
            steps.append({
                **row, **counts, "gradient_norm_postclip": postclip,
                "fresh_mean_reward": sum(p["training_reward"] for p in fresh) / FRESH,
                "replay_mean_reward": sum(p["training_reward"] for p in replay) / REPLAY,
                "fresh_entropy_fraction": entropy_ratio([e for p in fresh for e in p["entropy_by_token"]]),
                "replay_entropy_fraction": entropy_ratio([e for p in replay for e in p["entropy_by_token"]]),
                "time": pilot._elapsed(started),
            })
            batch.clear()
            if step in STEPS:
                checkpoints.append({**checkpoint(folder, alpha, seed, step), **counts, "time": pilot._elapsed(started)})

    run = pilot._search(alpha, sampler, score, max_attempts=STEPS[-1] * (FRESH + REPLAY),
                        max_unique=STEPS[-1] * FRESH, audit=audit)
    if ([row["step"] for row in checkpoints] != list(STEPS) or len(steps) != STEPS[-1]
            or run["attempted"] != counts["attempts"] or run["training_scoring_calls"] != counts["fresh_score_calls"]
            or counts["replay_hits"] != STEPS[-1] * REPLAY):
        raise ValueError("Optimizer, checkpoint or Training budget incomplete")
    write_json(folder / "training.json", {
        "model": alpha.model_metadata(), "steps": steps, "checkpoints": checkpoints, "search": run,
    })
    return checkpoints


def checked_state(folder, entry, seed):
    path = folder / entry["file"]
    if sha256(path) != entry["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    snapshot = state["alphagpt"]
    step = entry["step"]
    optimizer = snapshot["optimizer_state_dict"]["state"]
    if (state["protocol"] != PROTOCOL or state["seed"] != seed
            or snapshot["optimizer_steps"] != step or snapshot["reward_ema_step"] != step
            or bool(optimizer) != bool(step) or any(v["step"].item() != step for v in optimizer.values())
            or not all(torch.isfinite(t).all() for t in snapshot["model_state_dict"].values())):
        raise ValueError("Checkpoint state does not match the registered optimizer milestone")
    return snapshot["model_state_dict"]


def policy_proposals(weights, seed):
    rows = []
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        engine = AlphaEngine()
        engine.model.load_state_dict(weights)
        engine.model.train()
        torch.manual_seed(44000 + seed)
        for _ in range(PROBE_CALLS // FRESH):
            counts = []
            tokens, _, entropy = engine._sample_formula_batch(FRESH, legal_counts=counts)
            for formula, entropies, legal in zip(
                    tokens.tolist(), torch.stack(entropy, dim=1).tolist(), zip(*counts), strict=True):
                rows.append(baseline.Proposal(tuple(formula), tuple(
                    baseline.TokenEntropy(value, count, math.log(count))
                    for value, count in zip(entropies, legal, strict=True)
                )))
    return rows


def score_probe(proposals, sampler, score, window):
    rows = []
    for number, proposal in enumerate(proposals, 1):
        tokens = proposal.tokens
        baseline._check_formula(tokens, sampler)
        result = score(number, tokens)
        reward, status = result["reward"], result["status"]
        if status not in {"ok", "const", "none"} or not math.isfinite(reward):
            raise ValueError(f"Unusable diagnostic score at call {number}")
        row = {"formula": list(tokens), "training_reward": reward, "status": status,
               "entropy_by_token": [asdict(e) for e in proposal.entropy]}
        if status == "ok":
            factors = result["res"][:, window["signal_start"]:window["signal_stop"]]
            weights = compute_target_positions_stateless(factors).clamp(min=0).reshape(-1).cpu().numpy().astype("<f4")
            turnover = float(np.abs(np.diff(weights, prepend=np.float32(0))).mean())
            row.update(weight_sha256=gate.digest(weights.tobytes()), long_sha256=gate.digest((weights > 0).tobytes()),
                       mean_abs_weight_change=turnover, mean_cost_proxy=RATE * turnover)
        rows.append(row)
    if len(rows) != PROBE_CALLS:
        raise ValueError("Diagnostic call budget incomplete")
    return rows


def parameter_delta(initial, weights):
    norm = sum(v.double().square().sum().item() for v in initial.values())
    diff = {name: v.double() - initial[name].double() for name, v in weights.items()}
    return {
        "relative_l2": math.sqrt(sum(v.square().sum().item() for v in diff.values()) / norm),
        "changed_values": sum(v.count_nonzero().item() for v in diff.values()),
        "parameter_values": sum(v.numel() for v in diff.values()),
    }


def probe(folder, seed, checkpoints, score, sampler):
    outputs = {}
    started = pilot._clock()
    initial = checked_state(folder, checkpoints[0], seed)
    for entry in checkpoints:
        if entry["step"] != 0:
            started = pilot._clock()
        weights = checked_state(folder, entry, seed) if entry["step"] else initial
        rows = score_probe(policy_proposals(weights, seed), sampler, score, TRAIN)
        outputs[str(entry["step"])] = {
            "checkpoint_sha256": entry["sha256"], "rows": rows, "parameter_delta": parameter_delta(initial, weights),
            "stream": 44000 + seed, "time": pilot._elapsed(started),
        }
    started = pilot._clock()
    random = baseline.RandomFormulaSource(46000 + seed, sampler)
    rows = score_probe([random.propose() for _ in range(PROBE_CALLS)], sampler, score, TRAIN)
    outputs[RANDOM] = {"rows": rows, "stream": 46000 + seed, "time": pilot._elapsed(started)}
    write_json(folder / "probes.json", outputs)


def run_worker(bundle, folder):
    clock = study.StudyClock()
    try:
        code = require_registration()
        frame = load_training(bundle)
        with pilot._deterministic_cpu():
            write_json(folder / "manifest.json", {
                "protocol": PROTOCOL, **code_version(), **artifact_versions(), "grammar": FORMULA_VOCAB.token_names,
                "code": code, "preregistration_sha256": sha256(REGISTRATION),
                "bundle_sha256": BUNDLE, "canonical_training_sha256": CANONICAL, "source_prefixes": PREFIXES,
                "train_window": TRAIN, "training_first_session": str(SOURCE_FIRST),
                "training_last_maturity_session": str(SOURCE_LAST), "cost_proxy": RATE,
                "seeds": SEEDS, "steps": STEPS, "batch": [FRESH, REPLAY], "probe_calls": PROBE_CALLS,
                "wall_limit": WALL_LIMIT, "pair_seconds": study.PAIR_SECONDS, "study_seconds": study.STUDY_SECONDS,
                "runtime": {"python": platform.python_version(), "torch": str(torch.__version__), "pandas": pd.__version__,
                            "numpy": np.__version__, "device": "cpu", "torch_threads": torch.get_num_threads(),
                            "torch_interop_threads": torch.get_num_interop_threads(),
                            "deterministic": torch.are_deterministic_algorithms_enabled()},
            })
            if features._ACTIVE_FEATURES is not None:
                raise ValueError("Training dose requires the full vocabulary")
            vm = StackVM()
            sampler = baseline.formula_sampler(vm)
            score, _ = pilot._training_scorer(pilot._prefix(frame, TRAIN), TRAIN, vm, RATE)
            artifacts = {}
            for seed in SEEDS:
                path = folder / f"seed_{seed}"
                path.mkdir()
                with clock.pair(seed):
                    checkpoints = train(path, seed, score, sampler)
                    probe(path, seed, checkpoints, score, sampler)
                artifacts[str(seed)] = {name: sha256(path / name) for name in ("attempts.jsonl", "training.json", "probes.json")}
                print(f"Seed {seed} complete", flush=True)
            write_json(folder / "cohort.json", {"seeds": artifacts, "per_seed_time": clock.pairs,
                                               "study_time": pilot._elapsed(clock.start)})
    finally:
        clock.finish()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    bundle, folder = map(gate.development_path, (args.bundle, args.output))
    if bundle == folder or bundle in folder.parents:
        parser.error("Output must be outside the custodian bundle")
    os.umask(0o077)
    if args.worker:
        if not folder.is_dir() or any(folder.iterdir()):
            parser.error("Worker needs a newly allocated empty study directory")
        return run_worker(bundle, folder)
    require_registration()
    folder.mkdir(mode=0o700, exist_ok=False)
    try:
        child = subprocess.run([sys.executable, "-m", __spec__.name, *sys.argv[1:], "--worker"],
                               timeout=WALL_LIMIT, check=False)
        status = child.returncode
    except subprocess.TimeoutExpired:
        status = -signal.SIGALRM
    state = ("completed" if status == 0 else "budget_stop" if status in (-signal.SIGALRM, -signal.SIGXCPU) else "failed")
    receipt = {"protocol": PROTOCOL, "status": state, "worker_return_code": status}
    if status == 0:
        receipt.update(manifest_sha256=sha256(folder / "manifest.json"), cohort_sha256=sha256(folder / "cohort.json"))
    write_json(folder / "receipt.json", receipt)
    print(f"{state} {folder}", flush=True)
    return 0 if status == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
