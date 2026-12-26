"""Frozen A/C/D/S protocol, bounded REINFORCE, stage gates and atomic resume."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import signal
import subprocess
import tempfile
import time
import uuid

import numpy as np
import pandas as pd
import pyarrow
import torch

from studies.baseline_research import RandomFormulaSource
from data_pipeline.sources.common import digest, encoded, fingerprint, private_dir, read_json, save_json
from data_pipeline.sources.datasets import checked_manifest, verify_id
from model_core.alphagpt import AlphaGPT, LoopedTransformer, MTPHead, RMSNorm
from model_core.config import ModelConfig
from model_core.engine import AlphaEngine, ConstrainedSampler
from model_core.vocab import FORMULA_VOCAB
from .features import (ALLOWED_IDS, BLOCKED_OPS, FEATURES, FEATURE_REVIEW, FEATURE_VERSION,
                       OP_HISTORY, STAGE_END, load_panels)
from .scoring import JointScorer, REWARD_DEFAULTS

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "phase5a1_joint_exploratory_v1"
MODEL = {"d_model": 96, "nhead": 4, "num_layers": 3, "dim_feedforward": 192, "num_loops": 3, "dropout": .1}
# Freeze every ModelConfig value consumed by the reused sampling/REINFORCE/replay
# kernels. No ambient web-training settings enter the research objective.
RL = {"ELITE_POOL_SIZE": 60, "ELITE_REWARD_SCALE": 1.2, "ELITE_DECAY": True, "ELITE_DECAY_HALF_LIFE": 300,
      "REWARD_EMA_BASELINE": True, "REWARD_EMA_WARMUP": 10, "REWARD_EMA_DECAY": .95,
      "ENTROPY_COEFF_MAX": 1., "ENTROPY_COEFF_POWER": 1., "ENTROPY_FLOOR": True,
      "ENTROPY_FLOOR_THRESH": 1., "ENTROPY_FLOOR_LAMBDA": 5.}
DEFAULTS = {"universe_size": 20, "batch_size": 32, "updates": 8, "seeds": [42, 43], "arms": ["A", "C", "D", "S"],
            "single_asset": "AAPL.US", "holdout_fraction": .2, "split_seed": 501,
            "asset_batch_size": 20, "formula_length": 8, "shortlist": 32, "replay_fraction": .25,
            "learning_rate": .001, "threads": 4, "device": "cpu", "model": MODEL, "reward": REWARD_DEFAULTS,
            "budget": {"formula_attempts": None, "scorer_calls": None, "formula_asset_time": None}}


def source_hash():
    files = list((ROOT / "joint_research").glob("*.py"))
    files += list((ROOT / "model_core").glob("*.py"))
    files += list((ROOT / "data_pipeline/sources").glob("*.py"))
    files += [ROOT / "studies/baseline_research.py", ROOT / "studies/crsp_panel.py"]
    return fingerprint({str(p.relative_to(ROOT)): digest(p) for p in sorted(files)})


def libraries():
    return {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
            "pandas": pd.__version__, "pyarrow": pyarrow.__version__}


def peak_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == "Darwin" else 1024)


def output_dir(path):
    p = Path(path).expanduser().resolve()
    roots = [Path.home() / "QuantData/Alpha-Research-Lab/runs", Path(tempfile.gettempdir()).resolve(), Path("/tmp").resolve()]
    if not any(p.is_relative_to(r) and p != r for r in roots):
        raise ValueError("Use a new private ~/QuantData/Alpha-Research-Lab/runs/ directory (or temporary synthetic output)")
    return private_dir(p)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(encoded(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def config_checked(config):
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("Joint protocol requires float32 model initialization")
    if set(config) - set(DEFAULTS):
        raise ValueError(f"Unknown configuration fields: {sorted(set(config) - set(DEFAULTS))}")
    c = {**copy.deepcopy(DEFAULTS), **config}
    for key, defaults in (("model", MODEL), ("reward", REWARD_DEFAULTS), ("budget", DEFAULTS["budget"])):
        if not isinstance(c[key], dict) or set(c[key]) - set(defaults):
            raise ValueError(f"Unknown {key} fields")
        c[key] = {**defaults, **c[key]}
    for key in ("universe_size", "batch_size", "updates", "asset_batch_size", "formula_length", "shortlist", "threads"):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(f"Positive integer required: {key}")
    if c["batch_size"] < 2 or not 1 <= c["formula_length"] <= 8 or c["threads"] > 16:
        raise ValueError("Batch >=2, formula length <=8 and threads <=16 required")
    if not 0 < c["holdout_fraction"] < .5 or not 0 <= c["replay_fraction"] <= .5 or not 0 < c["learning_rate"] <= .01:
        raise ValueError("Invalid holdout/replay fraction or learning rate")
    if not c["seeds"] or len(set(c["seeds"])) != len(c["seeds"]) or any(type(s) is not int or not 0 <= s < 2**32 for s in c["seeds"]):
        raise ValueError("Unique integer seeds required")
    if type(c["split_seed"]) is not int or not isinstance(c["single_asset"], str):
        raise ValueError("Integer split seed and explicit single-asset symbol required")
    if not c["arms"] or len(set(c["arms"])) != len(c["arms"]) or not set(c["arms"]) <= set("ACDS"):
        raise ValueError("Choose unique A/C/D/S arms")
    m = c["model"]
    for k in ("d_model", "nhead", "num_layers", "dim_feedforward", "num_loops"):
        if type(m[k]) is not int or not 1 <= m[k] <= MODEL[k]:
            raise ValueError("Model expansion requires a new protocol; v1 permits only baseline or smaller models")
    if m["d_model"] % m["nhead"] or not 0 <= m["dropout"] < 1:
        raise ValueError("Invalid attention dimensions/dropout")
    if set(c["reward"]) != set(REWARD_DEFAULTS) or any(not math.isfinite(float(v)) or v < 0 for v in c["reward"].values()) or c["reward"]["min_observations"] < 2:
        raise ValueError("Invalid reward settings")
    for key in c["budget"]:
        value = c["budget"][key]
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("Budget caps must be positive integers")
    for key in ("formula_attempts", "scorer_calls"):
        if c["budget"][key] is None:
            c["budget"][key] = c["updates"] * c["batch_size"]
    if c["device"] == "auto":
        c["device"] = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if c["device"] not in {"cpu", "mps", "cuda"}:
        raise ValueError("Choose cpu/mps/cuda/auto")
    if c["device"] == "mps" and not torch.backends.mps.is_available() or c["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested device unavailable")
    return c


def freeze(manifest, config, output, *, references=None, analysis=None):
    c = config_checked(config)
    path, m = checked_manifest(manifest)
    if m["provider"] != "stooq" or m["configuration"]["frequency"] != "D1":
        raise ValueError("Phase 5A-1 requires daily exploratory Stooq")
    temporal = m["temporal_protocol"]
    if any(temporal.get(k) != v for k, v in {"warmup_observations": 698, "purge_observations": 20,
                                            "label_maturity_observations": 2, "sealed_since": "2024-01-01"}.items()):
        raise ValueError("Unexpected Phase 4C temporal protocol")
    universe = m["universe"]
    if universe["membership_effective"] >= "2018-01-01" or universe["selection_as_of"] > "2006-12-29":
        raise ValueError("This training protocol cannot backfill 2018 ETF/cross-asset membership")
    roster = [r["symbol"] for r in universe["members"]][:c["universe_size"]]
    if len(roster) != c["universe_size"] or c["single_asset"] not in roster or any(m["assets"][s]["asset_class"] != "equity" for s in roster):
        raise ValueError("Requested equity universe/single-asset control unavailable")
    n_hold = max(1, int(len(roster) * c["holdout_fraction"]))
    ranked = sorted((s for s in roster if s != c["single_asset"]), key=lambda s: fingerprint([c["split_seed"], s]))
    holdout = sorted(ranked[:n_hold])
    training = sorted(set(roster) - set(holdout))
    if not training:
        raise ValueError("Empty training roster")
    p = {"schema": PROTOCOL, "config": c, "manifest": str(path), "manifest_sha256": digest(path),
         "dataset_id": m["dataset_id"], "source_hash": source_hash(), "libraries": libraries(),
         "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
         "roster": roster, "training_assets": training, "selection_assets": training,
         "holdout_assets": holdout, "feature_version": FEATURE_VERSION,
         "vocab_version": FORMULA_VOCAB.version, "allowed_tokens": list(ALLOWED_IDS), "rl": RL,
         "sampling": "fixed full roster/full stage prefix; asset batches are execution chunks only",
         "historical_exposure": "All periods exploratory and previously exposed. Holdouts excluded from policy training/candidate selection; earlier own-history context opened by the runner only in Development. Engineering acceptance inspected permitted Training history of all 20/100/291 assets with fixed formulas, without model/search/score ranking. Snapshot universe selection used pre-2007 metadata for all assets; correlated securities are not independent holdouts.",
         "stage_ends": STAGE_END, "exploratory_only": True}
    if references is not None:
        from .scaling import extend_protocol
        extend_protocol(p, m, references, analysis=analysis)
    p["protocol_id"] = fingerprint(p)
    root = output_dir(output)
    save_json(root / "protocol.json", p)
    return p


def checked_protocol(path):
    p = read_json(path)
    verify_id(p, "protocol_id")
    if (p["schema"] not in {PROTOCOL, "phase5a5_asset_scaling_v1"} or p["source_hash"] != source_hash() or p["libraries"] != libraries()
            or p["vocab_version"] != FORMULA_VOCAB.version or digest(p["manifest"]) != p["manifest_sha256"]):
        raise ValueError("Protocol code/environment/vocabulary/data changed; use the frozen checkout/environment")
    config_checked(p["config"])
    checked_manifest(p["manifest"])
    return p


class JointSampler(ConstrainedSampler):
    def __init__(self):
        from .features import MaskedStackVM
        vm = MaskedStackVM()
        super().__init__(FORMULA_VOCAB.size, FORMULA_VOCAB.operator_offset, vm.arity_map, vm.positive_only_ids)

    def valid_mask(self, *args, **kwargs):
        mask = super().valid_mask(*args, **kwargs)
        allowed = torch.zeros_like(mask)
        allowed[list(ALLOWED_IDS)] = True
        mask &= allowed
        if not mask.any():
            raise ValueError("No legal continuation in the frozen token space")
        return mask


@contextmanager
def settings(c):
    values = {**RL, "DEVICE": torch.device(c["device"]), "MAX_FORMULA_LEN": c["formula_length"]}
    prior = {k: getattr(ModelConfig, k) for k in values}
    threads = torch.get_num_threads()
    try:
        for k, v in values.items():
            setattr(ModelConfig, k, v)
        torch.set_num_threads(c["threads"])
        yield
    finally:
        for k, v in prior.items():
            setattr(ModelConfig, k, v)
        torch.set_num_threads(threads)


class JointPolicy(AlphaEngine):
    """Reuse existing REINFORCE, entropy floor and elite replay; no web engine init."""
    def __init__(self, c, seed):
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        self.model = configured_model(c["model"]).to(c["device"])
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=c["learning_rate"])
        self.sampler = JointSampler()
        self.use_lord = False
        self._elite_pool, self._elite_counter = [], 0
        self._reward_ema, self._reward_ema_step = None, 0
        self.replay_rng = random.Random(seed)
        self.random_source = RandomFormulaSource(seed, self.sampler)

    def state(self):
        nr = np.random.get_state()
        return {"model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
                "elite_pool": self._elite_pool, "elite_counter": self._elite_counter,
                "reward_ema": self._reward_ema, "reward_ema_step": self._reward_ema_step,
                "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                "numpy_rng": (nr[0], nr[1].tolist(), nr[2], nr[3], nr[4]),
                "replay_rng": self.replay_rng.getstate(), "random_source_rng": self.random_source.rng.getstate(),
                "device_rng": torch.mps.get_rng_state() if next(self.model.parameters()).device.type == "mps" else
                              torch.cuda.get_rng_state_all() if next(self.model.parameters()).device.type == "cuda" else None}

    def restore(self, s):
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["optimizer"])
        self._elite_pool, self._elite_counter = s["elite_pool"], s["elite_counter"]
        self._reward_ema, self._reward_ema_step = s["reward_ema"], s["reward_ema_step"]
        torch.set_rng_state(s["torch_rng"])
        random.setstate(s["python_rng"])
        nr = s["numpy_rng"]
        np.random.set_state((nr[0], np.asarray(nr[1], dtype=np.uint32), *nr[2:]))
        self.replay_rng.setstate(s["replay_rng"])
        self.random_source.rng.setstate(s["random_source_rng"])
        if next(self.model.parameters()).device.type == "mps":
            torch.mps.set_rng_state(s["device_rng"])
        elif next(self.model.parameters()).device.type == "cuda":
            torch.cuda.set_rng_state_all(s["device_rng"])


def configured_model(config):
    # QQQ v1 binds the legacy source bytes: compose its existing modules here,
    # rather than changing AlphaGPT's constructor or weakening artifact checks.
    model = AlphaGPT()
    if config != MODEL:
        d = config["d_model"]
        model.d_model = d
        model.token_emb = torch.nn.Embedding(model.vocab_size, d)
        model.pos_emb = torch.nn.Parameter(torch.zeros(1, model._max_seq, d))
        model.blocks = LoopedTransformer(**config)
        model.ln_f = RMSNorm(d)
        model.mtp_head = MTPHead(d, model.vocab_size)
    return model


def weight_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_checkpoint(path, state, policy):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        torch.save({**state, "policy": policy.state()}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_checkpoint(path, p, arm, seed):
    s = torch.load(path, map_location="cpu", weights_only=True)
    if s["protocol_id"] != p["protocol_id"] or s["arm"] != arm or s["seed"] != seed:
        raise ValueError("Checkpoint protocol/arm/seed mismatch")
    return s


def panel_for(p, stage, symbols):
    return load_panels(p["manifest"], symbols, stage, asset_batch_size=p["config"]["asset_batch_size"],
                       formula_length=p["config"]["formula_length"])


def run_training(p, root, arm, seed, *, resume=False, stop_after=None, panels=None):
    c = p["config"]
    if arm not in c["arms"] or seed not in c["seeds"]:
        raise ValueError("Arm/seed was not preregistered")
    folder = output_dir(Path(root) / f"{arm}-seed{seed}")
    checkpoint, pending = folder / "checkpoint.pt", folder / "pending.json"
    if checkpoint.exists() and not resume:
        raise FileExistsError("Run already exists; use resume")
    if resume and not checkpoint.exists():
        raise ValueError("No checkpoint to resume")
    if resume:
        prior = read_checkpoint(checkpoint, p, arm, seed)
        if prior.get("status") in {"completed", "budget_exhausted_before_next_full_batch"}:
            # A completed checkpoint is immutable once Selection binds its hash.
            summary = {k: v for k, v in prior.items() if k not in {"cache", "logs", "policy"}}
            summary["exploratory_only"] = True
            if not (folder / "summary.json").exists():
                atomic_json(folder / "summary.json", summary)
            return summary
    started, cpu = time.perf_counter(), time.process_time()
    symbols = [c["single_asset"]] if arm == "S" else p["training_assets"]
    panels = panels if panels is not None else panel_for(p, "training", symbols)
    if sorted(s for panel in panels for s in panel.symbols) != sorted(symbols) or any(panel.stage != "training" for panel in panels):
        raise ValueError("Training panel differs from frozen roster/stage")
    stopped = False
    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True
    previous_handlers = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.signal(sig, request_stop)
        with settings(c):
            policy = JointPolicy(c, seed)
            if resume:
                s = read_checkpoint(checkpoint, p, arm, seed)
                policy.restore(s.pop("policy"))
            else:
                s = {"protocol_id": p["protocol_id"], "arm": arm, "seed": seed, "round": 0, "cache": {},
                     "initial_weights": weight_hash(policy.model.state_dict()), "counters": {"formula_attempts": 0,
                     "fresh_generated": 0, "replay_requests": 0, "optimizer_updates": 0, "unique_formulas": 0},
                     "logs": [], "wall_seconds": 0., "cpu_seconds": 0., "accounted_reservations": [],
                     "lost_work_upper_bound": {k: 0 for k in c["budget"]}}
                save_checkpoint(checkpoint, s, policy)
            scorer = JointScorer(panels, c["reward"], cache=s["cache"], counters=s["counters"], retain_assets=False)
            if pending.exists():
                lost = read_json(pending)
                if lost["round"] > s["round"] and lost["id"] not in s["accounted_reservations"]:
                    for k, value in lost["reservation"].items():
                        s["lost_work_upper_bound"][k] += value
                    s["accounted_reservations"].append(lost["id"])
                    save_checkpoint(checkpoint, s, policy)
                pending.unlink()
            replay_n = int(c["batch_size"] * c["replay_fraction"])
            fresh_n = c["batch_size"] - replay_n
            reason = "completed"
            while s["round"] < c["updates"]:
                if stopped or stop_after is not None and s["round"] >= stop_after:
                    reason = "paused_at_batch_boundary"
                    break
                reservation = {"formula_attempts": c["batch_size"], "scorer_calls": c["batch_size"],
                               "formula_asset_time": c["batch_size"] * scorer.cells}
                if any(cap is not None and s["counters"][k] + s["lost_work_upper_bound"][k] + reservation[k] > cap
                       for k, cap in c["budget"].items()):
                    reason = "budget_exhausted_before_next_full_batch"
                    break
                atomic_json(pending, {"id": uuid.uuid4().hex, "round": s["round"] + 1, "reservation": reservation})
                step_start = time.perf_counter()
                with torch.set_grad_enabled(arm in {"A", "S"}):
                    if arm == "D":
                        proposals = [policy.random_source.propose() for _ in range(fresh_n)]
                        fresh = [list(v.tokens) for v in proposals]
                        lp, ent = [], []
                        entropy = np.mean([e.raw_entropy for v in proposals for e in v.entropy])
                    else:
                        tokens, lp, ent = policy._sample_formula_batch(fresh_n)
                        fresh = tokens.tolist()
                        entropy = float(torch.stack(ent).mean().detach())
                    replay = policy._sample_elites(s["round"], replay_n, rng=policy.replay_rng)
                    replay = replay or fresh[:replay_n]
                    if arm in {"A", "S"} and replay:
                        _, replay_lp, replay_ent = policy._sample_formula_batch(len(replay), replay=replay)
                    else:
                        replay_lp, replay_ent = [], []
                    formulas = fresh + replay
                    previous_keys = set(scorer.cache)
                    results = [scorer.score(f) for f in formulas]
                    rewards = torch.tensor([r["reward"] for r in results], device=c["device"])
                    update = {"mean_reward": float(rewards.mean()), "mean_entropy": float(entropy)}
                    if arm in {"A", "S"}:
                        update = policy._reinforce_step(rewards, fresh_n, len(replay), lp, ent, replay_lp, replay_ent)
                        s["counters"]["optimizer_updates"] += 1
                for f, r in zip(formulas, results, strict=True):
                    policy._update_elite_pool(r["reward"], f, s["round"])
                s["round"] += 1
                s["counters"]["formula_attempts"] += len(formulas)
                s["counters"]["fresh_generated"] += len(fresh)
                s["counters"]["replay_requests"] += len(replay)
                s["counters"]["unique_formulas"] = len(scorer.cache)
                log = {**update, "round": s["round"], "target_rounds": c["updates"], "counters": dict(s["counters"]),
                       "fresh_token_entropy": float(entropy),
                       "fresh_batch_duplicate_rate": 1 - len({tuple(f) for f in fresh}) / len(fresh),
                       "fresh_seen_before_batch_rate": sum(",".join(map(str, f)) in previous_keys for f in fresh) / len(fresh),
                       "fresh_cumulative_duplicate_rate": 1 - len(scorer.cache) / s["counters"]["fresh_generated"],
                       "duplicate_rate": 1 - len(scorer.cache) / s["counters"]["formula_attempts"],
                       "batch_unique": len({tuple(f) for f in formulas}), "replay_pool": len(policy._elite_pool),
                       "best_reward": max(r["reward"] for r in scorer.cache.values()),
                       "batch_seconds": time.perf_counter() - step_start, "peak_rss_bytes": peak_bytes()}
                s["logs"].append(log)
                s["wall_seconds"] += time.perf_counter() - started
                s["cpu_seconds"] += time.process_time() - cpu
                started, cpu = time.perf_counter(), time.process_time()
                save_checkpoint(checkpoint, s, policy)
                pending.unlink()
                # Rebuild the small progress log from committed batches on resume.
                (folder / "progress.jsonl").write_bytes(b"".join(encoded(x) for x in s["logs"]))
                print(json.dumps({"arm": arm, "seed": seed, **log}, allow_nan=False), flush=True)
            s["status"] = reason
            s["final_weights"] = weight_hash(policy.model.state_dict())
            s["peak_rss_bytes"] = peak_bytes()
            s["wall_seconds"] += time.perf_counter() - started
            s["cpu_seconds"] += time.process_time() - cpu
            save_checkpoint(checkpoint, s, policy)
            summary = {k: v for k, v in s.items() if k not in {"cache", "logs"}}
            summary["exploratory_only"] = True
            atomic_json(folder / "summary.json", summary)
            plot_progress(folder, s["logs"])
            return {**summary, "stop_requested": stopped}
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def plot_progress(folder, logs):
    if not logs:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    rounds = [r["round"] for r in logs]
    ax[0].plot(rounds, [r["mean_reward"] for r in logs], label="batch mean")
    ax[0].plot(rounds, [r["best_reward"] for r in logs], label="best training proxy")
    ax[0].legend()
    ax[0].set_ylabel("Exploratory score")
    ax[1].plot(rounds, [r["mean_entropy"] for r in logs])
    ax[1].set(xlabel="Committed batch", ylabel="Token entropy (nats)")
    fig.tight_layout()
    fig.savefig(folder / "progress.png", dpi=120)
    plt.close(fig)


def run_selection(p, root, arm, seed):
    if "robustness" in p:
        from .scaling import select
        return select(p, root, arm, seed)
    folder = output_dir(Path(root) / f"{arm}-seed{seed}")
    s = read_checkpoint(folder / "checkpoint.pt", p, arm, seed)
    if s.get("status") not in {"completed", "budget_exhausted_before_next_full_batch"} or not s["cache"]:
        raise ValueError("Selection requires completed/budget-ended Training")
    target = folder / "selection.json"
    if target.exists():
        raise FileExistsError("Selection already frozen")
    shortlist = sorted(s["cache"].values(), key=lambda r: (-r["reward"], r["formula"]))[:p["config"]["shortlist"]]
    started, cpu = time.perf_counter(), time.process_time()
    with settings(p["config"]):
        scorer = JointScorer(panel_for(p, "selection", p["selection_assets"]), p["config"]["reward"])
        rows = [scorer.score(r["formula"]) for r in shortlist]
        selected = sorted(rows, key=lambda r: (-r["reward"], r["formula"]))[0]
        result = {"protocol_id": p["protocol_id"], "training_checkpoint_sha256": digest(folder / "checkpoint.pt"),
                  "selected": selected, "shortlist": rows, "counters": scorer.counters,
                  "baselines": scorer.baselines(selected["formula"]), "exploratory_only": True}
    result.update(wall_seconds=time.perf_counter() - started, cpu_seconds=time.process_time() - cpu, peak_rss_bytes=peak_bytes())
    result["selection_id"] = fingerprint(result)
    save_json(target, result)
    return result


def run_evaluation(p, root, arm, seed):
    if "robustness" in p:
        from .scaling import evaluate
        return evaluate(p, root, arm, seed)
    folder = output_dir(Path(root) / f"{arm}-seed{seed}")
    selection = read_json(folder / "selection.json")
    verify_id(selection, "selection_id")
    if selection["protocol_id"] != p["protocol_id"] or digest(folder / "checkpoint.pt") != selection["training_checkpoint_sha256"]:
        raise ValueError("Selection or Training changed after freeze")
    target = folder / "development.json"
    if target.exists():
        raise FileExistsError("Development diagnostic already exists; do not select again on these results")
    formula = selection["selected"]["formula"]
    result = {"protocol_id": p["protocol_id"], "selection_id": selection["selection_id"],
              "formula": formula, "exploratory_only": True}
    started, cpu = time.perf_counter(), time.process_time()
    correlations = {}
    with settings(p["config"]):
        for name, roster in (("common", p["selection_assets"]), ("asset_holdout", p["holdout_assets"])):
            scorer = JointScorer(panel_for(p, "development", roster), p["config"]["reward"])
            result[name] = {"score": scorer.score(formula), "baselines": scorer.baselines(formula), "counters": scorer.counters}
            for panel in scorer.panels:
                for i, symbol in enumerate(panel.symbols):
                    mask = panel.score_mask[i].numpy()
                    correlations[symbol] = pd.Series(np.expm1(panel.labels[i].numpy()[mask]), index=panel.dates[i, mask])
    corr = pd.DataFrame(correlations).corr(min_periods=p["config"]["reward"]["min_observations"])
    cross = corr.reindex(index=p["holdout_assets"], columns=p["training_assets"]).abs()
    finite = cross.to_numpy()[np.isfinite(cross.to_numpy())]
    result["holdout_correlation"] = {"period": "2021-2023 only; after formula selection", "metric": "absolute pairwise Pearson of adjusted open-return proxies",
                                     "mean": float(finite.mean()) if len(finite) else None,
                                     "maximum": float(finite.max()) if len(finite) else None,
                                     "finite_pairs": len(finite), "independent_assets_claim": False}
    result.update(wall_seconds=time.perf_counter() - started, cpu_seconds=time.process_time() - cpu, peak_rss_bytes=peak_bytes())
    save_json(target, result)
    return result


def inspect_results(p, root):
    root = output_dir(root)
    runs = []
    for arm in p["config"]["arms"]:
        for seed in p["config"]["seeds"]:
            folder = Path(root) / f"{arm}-seed{seed}"
            row = {"arm": arm, "seed": seed, "training": None, "selection": None, "development": None}
            if (folder / "summary.json").exists():
                row["training"] = read_json(folder / "summary.json")
            if (folder / "selection.json").exists():
                v = read_json(folder / "selection.json")
                row["selection"] = {"formula": v["selected"]["formula"], "reward": v["selected"]["reward"], "counters": v["counters"]}
            if (folder / "development.json").exists():
                v = read_json(folder / "development.json")
                row["development"] = {k: {"reward": v[k]["score"]["reward"], "counters": v[k]["counters"]}
                                      for k in ("common", "asset_holdout")}
            runs.append(row)
    result = {"protocol_id": p["protocol_id"], "exploratory_only": True, "runs": runs,
              "budget_interpretation": "Formula slots and actual Formula×Asset×Time reported separately. S has less data compute; this is not an equal-compute comparison.",
              "holdout_assets": p["holdout_assets"], "historical_exposure": p["historical_exposure"]}
    loads = Path(root) / "panel-loads.jsonl"
    result["shared_panel_loads"] = [json.loads(line) for line in loads.read_text().splitlines()] if loads.exists() else []
    atomic_json(Path(root) / "summary.json", result)
    return result


def benchmark(manifest, output, *, universe_size=20, batch_size=32, asset_batch_size=20, repeats=1, threads=4):
    """Fixed formulas only. No generation, optimizer, selection or return ranking."""
    if universe_size not in {20, 100, 291} or batch_size not in {2, 32, 128, 192} or not 1 <= repeats <= 3:
        raise ValueError("Acceptance benchmark is limited to 20/100/291 assets, fixed batches 2/32/128/192, 1..3 repeats")
    root = output_dir(output)
    _, meta = checked_manifest(manifest)
    roster = [m["symbol"] for m in meta["universe"]["members"]][:universe_size]
    if len(roster) != universe_size:
        raise ValueError("Universe unavailable")
    c = config_checked({"threads": threads, "asset_batch_size": asset_batch_size, "batch_size": batch_size})
    cpu, start = time.process_time(), time.perf_counter()
    with settings(c):
        panels = load_panels(manifest, roster, "training", asset_batch_size=asset_batch_size)
        load_seconds = time.perf_counter() - start
        formulas = [["RET20"], ["RET", "NEG"],
                    ["RET20", "TS_ZSCORE_20", "WINSORIZE", "DELTA_5", "RVOL", "ADD", "TS_RANK_20", "NEG"],
                    ["RET5", "RET20", "TS_CORR_10", "TS_STD_20", "ABS", "TS_MEAN_20", "SIGNED_LOG", "NEG"]]
        tokens = [[FORMULA_VOCAB.token_names.index(t) for t in f] for f in formulas]
        scorer = JointScorer(panels, retain_assets=False)
        timings = [{"tokens": names, "calls": 0, "seconds": 0.} for names in formulas]
        start_score = time.perf_counter()
        for i in range(batch_size * repeats):
            scorer.cache.clear()  # Measure actual VM throughput, not memoization.
            formula_start = time.perf_counter()
            scorer.score(tokens[i % len(tokens)])
            timings[i % len(tokens)]["calls"] += 1
            timings[i % len(tokens)]["seconds"] += time.perf_counter() - formula_start
        elapsed = time.perf_counter() - start_score
        score_peak = peak_bytes()
        # Fixed-token forward/backward measures batch activation memory. This is
        # not a candidate search: no token sampling, reward feedback or opt.step.
        policy = JointPolicy(c, 42)
        fixed = [FORMULA_VOCAB.token_names.index("RET20")] + [FORMULA_VOCAB.token_names.index("NEG")] * 7
        probe_start = time.perf_counter()
        _, log_probs, entropies = policy._sample_formula_batch(batch_size, replay=[fixed] * batch_size)
        (-torch.stack(log_probs).mean() - .01 * torch.stack(entropies).mean()).backward()
        policy_seconds = time.perf_counter() - probe_start
        result = {"schema": PROTOCOL, "kind": "fixed_formula_infrastructure_acceptance", "dataset_id": meta["dataset_id"],
                  "assets": universe_size, "batch_size": batch_size, "asset_batch_size": asset_batch_size,
                  "repeats": repeats, "threads": threads, "load_bridge_seconds": load_seconds,
                  "score_seconds": elapsed, "formulas_per_second": batch_size * repeats / elapsed,
                  "formula_asset_time_per_second": scorer.counters["formula_asset_time"] / elapsed,
                  "fixed_formula_timings": timings,
                  "counters": scorer.counters, "cpu_seconds": time.process_time() - cpu,
                  "score_peak_rss_bytes": score_peak, "peak_rss_bytes": peak_bytes(),
                  "policy_forward_backward_seconds": policy_seconds, "model_parameters": sum(p.numel() for p in policy.model.parameters()),
                  "optimizer_updates": 0, "candidate_generations": 0,
                  "memory_scope": "Process peak includes data bridge, fixed-formula VM and full-size fixed-token policy forward/backward; Adam moments not initialized. Separate process for each measurement.",
                  "source_hash": source_hash(), "libraries": libraries(),
                  "minimum_common_observations": min(int(n) for p in panels for n in p.score_mask.sum(1)),
                  "maximum_common_observations": max(int(n) for p in panels for n in p.score_mask.sum(1)),
                  "feature_cache_bytes": sum(p.values.numel()*4 + p.valid.numel() + p.score_mask.numel() + p.labels.numel()*8 for p in panels),
                  "exposure": "Engineering only: permitted Training history of ALL named assets, including later diagnostic holdouts. No model or selection; no scores exported.",
                  "exploratory_only": True}
    save_json(root / "benchmark.json", result)
    return result
