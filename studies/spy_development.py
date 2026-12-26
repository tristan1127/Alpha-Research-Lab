"""Offline SPY development experiment for explicitly registered sources and evidence tiers."""
import argparse
import json
import math
import os
import platform
import re
import resource
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from decimal import InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from studies import alphagpt_pilot as pilot
from studies import baseline_research as baseline
from studies import spy_preflight as gate
from backtest_viz.engine import BacktestEngine
from backtest_viz.metrics import holding_period_returns
from config import Config
from model_core import features
from model_core.config import ModelConfig
from model_core.vm import StackVM
from model_core.vocab import FORMULA_VOCAB
from research import sha256, write_json

SEEDS = tuple(range(42, 52))
PROPOSALS, UNIQUE, STEPS, BATCH_SIZE = 256, 256, 8, 32
PAIR_SECONDS, STUDY_SECONDS = 1_800, 18_000
RATES = (.0003, .00015, .0006)
METHODS = ("random_formula_search", "alphagpt")
PREFIXES = ("fixed_attempt", "common_unique")
BLOCK_LENGTH, RESAMPLES, BOOTSTRAP_SEED = 20, 2_000, 420


def preflight(bundle, bundle_sha256, pilot_run, output, source="massive", tier="a",
              study_window=gate.FULL_WINDOW) -> tuple[object, dict]:
    """Write the read-only gate receipt before any candidate source is initialized."""
    receipt = {
        **gate.provenance(), **gate.study_identity(source, tier, study_window), "runner_sha256": sha256(Path(__file__)),
        "market_access": "offline_preseal_custodian_bundle", "status": "blocked", "blockers": [],
    }
    frame = None
    try:
        receipt["historical_pilot"] = gate.verify_pilot(pilot_run)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        receipt["blockers"].append(f"Historical pilot verification: {exc}")
    if bundle is None or not re.fullmatch(r"[0-9a-f]{64}", bundle_sha256 or ""):
        if (source, tier, study_window) == ("massive", "a", gate.FULL_WINDOW):
            receipt["blockers"].append("Missing verified licensed pre-2024 SPY bundle and custodian bundle SHA-256")
        else:
            receipt["blockers"].append(f"Missing licensed pre-2024 SPY {source} bundle for Tier {tier.upper()} "
                                       f"and trusted bundle SHA-256 for {study_window}")
    else:
        try:
            frame, receipt["data"] = gate.load_bundle(bundle, bundle_sha256, source=source, tier=tier,
                                                      study_window=study_window)
        except (ValueError, OSError, KeyError, TypeError, InvalidOperation, OverflowError) as exc:
            receipt["blockers"].append(f"SPY bundle validation: {exc}")
    if not receipt["blockers"]:
        receipt["status"] = "passed"
    write_json(output / "preflight.json", receipt)
    return frame, receipt


def choose_prefixes(training, selection) -> dict:
    """Rank within the first K scored candidates, where K is attained in both arms."""
    scoring_attempts = {method: [row["attempt"] for row in training[method]["attempts"]
                                 if row["training_score_called"]] for method in METHODS}
    common = min(map(len, scoring_attempts.values()))
    chosen = {prefix: {} for prefix in PREFIXES}
    for method in METHODS:
        common_stop = scoring_attempts[method][common - 1] if common else 0
        last_attempt = training[method]["attempted"]
        for prefix, stop in zip(PREFIXES, (last_attempt, common_stop), strict=True):
            eligible = [item for item in selection[method]["candidates"] if item["attempt"] <= stop]
            champion = max((item for item in eligible if "metrics" in item),
                           key=lambda item: (item["metrics"]["total_return"], -item["attempt"]), default=None)
            chosen[prefix][method] = {
                "attempt_stop_inclusive": stop, "training_scoring_calls": sum(a <= stop for a in scoring_attempts[method]),
                "eligible_selection_accounts": len(eligible), "champion": champion,
            }
    return chosen


def _bootstrap(pairs) -> dict:
    if not pairs:
        return {"complete_pairs": 0}
    # One index path is shared by all seeds and both arms in each draw.
    random_pnl, alpha_pnl = (np.asarray(group, dtype=np.float64) for group in zip(*pairs, strict=True))
    if random_pnl.ndim != 2 or random_pnl.shape != alpha_pnl.shape or not random_pnl.shape[1]:
        raise ValueError("Bootstrap requires aligned, nonempty holding-period returns")
    per_seed = np.prod(1 + alpha_pnl, axis=1) - np.prod(1 + random_pnl, axis=1)
    n = random_pnl.shape[1]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    offsets = np.arange(BLOCK_LENGTH)
    differences = np.empty(RESAMPLES)
    for draw in range(RESAMPLES):
        starts = rng.integers(n, size=math.ceil(n / BLOCK_LENGTH))
        indices = ((starts[:, None] + offsets) % n).ravel()[:n]
        differences[draw] = (np.prod(1 + alpha_pnl[:, indices], axis=1)
                             - np.prod(1 + random_pnl[:, indices], axis=1)).mean()
    return {
        "complete_pairs": len(per_seed), "mean_paired_net_price_return_difference": float(per_seed.mean()),
        "seed_standard_deviation": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else None,
        "time_block_bootstrap_95_interval": np.quantile(differences, [.025, .975]).tolist(),
        "block_sessions": BLOCK_LENGTH, "resamples": RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
    }


def _journal(path, event, **details):
    # A separate line preserves the last fully written event after a hard budget signal.
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": event, "monotonic_seconds": time.perf_counter(),
                                 "process_cpu_seconds": time.process_time(), **details}, allow_nan=False) + "\n")


class StudyClock:
    """Kernel timers enforce deadlines even while scoring or Torch is in native code."""

    def __init__(self, *, pair_seconds=None, study_seconds=None):
        self.pair_seconds = PAIR_SECONDS if pair_seconds is None else pair_seconds
        self.study_seconds = STUDY_SECONDS if study_seconds is None else study_seconds
        self.start = pilot._clock()
        self.pairs = {}
        self.cpu_limit = resource.getrlimit(resource.RLIMIT_CPU)
        self.handlers = {sig: signal.signal(sig, signal.SIG_DFL) for sig in (signal.SIGALRM, signal.SIGXCPU)}
        self.arm()

    def arm(self, seed=None):
        total = pilot._elapsed(self.start)
        wall_remaining = self.study_seconds - total["wall_seconds"]
        cpu_now = time.process_time()
        cpu_deadline = self.study_seconds
        if seed is not None:
            prior = self.pairs.get(seed, {})
            wall_remaining = min(wall_remaining, self.pair_seconds - prior.get("wall_seconds", 0))
            cpu_deadline = min(cpu_deadline, cpu_now + self.pair_seconds - prior.get("process_cpu_seconds", 0))
        inherited_soft, hard = self.cpu_limit
        if inherited_soft != resource.RLIM_INFINITY:
            cpu_deadline = min(cpu_deadline, inherited_soft)
        # RLIMIT_CPU uses whole process seconds. Round down so admission is conservative.
        soft = math.floor(cpu_deadline)
        if soft <= cpu_now:
            os.kill(os.getpid(), signal.SIGXCPU)
        resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))
        signal.setitimer(signal.ITIMER_REAL, max(1e-6, wall_remaining))

    @contextmanager
    def pair(self, seed):
        started = pilot._clock()
        self.arm(seed)
        try:
            yield
        finally:
            current = pilot._elapsed(started)
            prev = self.pairs.get(seed, {})
            self.pairs[seed] = {key: prev.get(key, 0) + value for key, value in current.items()}
            if any(value >= self.pair_seconds for value in self.pairs[seed].values()):
                # Keep the elapsed limit binding when switching back to the global timer.
                expired = signal.SIGALRM if self.pairs[seed]["wall_seconds"] >= self.pair_seconds else signal.SIGXCPU
                os.kill(os.getpid(), expired)
            self.arm()

    def finish(self):
        signal.setitimer(signal.ITIMER_REAL, 0)
        resource.setrlimit(resource.RLIMIT_CPU, self.cpu_limit)
        for sig, handler in self.handlers.items():
            signal.signal(sig, handler)


def _spec():
    return {
        "seeds": SEEDS, "attempts_per_arm": PROPOSALS, "unique_training_calls_per_arm": UNIQUE,
        "optimizer_steps": STEPS, "batch_size": BATCH_SIZE, "fresh_slots": 24, "replay_slots": 8,
        "pair_wall_and_cpu_seconds": PAIR_SECONDS, "study_wall_and_cpu_seconds": STUDY_SECONDS,
        "workers": 1, "torch_intraop_threads": 1, "one_way_costs": RATES, "weights": [0, 1],
        "return_basis": "price_only", "correlation_pool": pilot.CORRELATION_POOL_POLICY,
        "ranking": "net Selection Validation return, then earliest attempt; selection-biased",
        "primary": "common_unique", "bootstrap": {
            "block_sessions": BLOCK_LENGTH, "resamples": RESAMPLES, "seed": BOOTSTRAP_SEED,
        },
    }


def _train_pair(seed, folder, raw, score, periods, vm, selection_window, base):
    sampler = baseline.formula_sampler(vm)
    init = pilot._clock()
    random_source = baseline.RandomFormulaSource(seed, sampler)
    alpha = pilot.AlphaGPTCandidateSource(seed, steps=STEPS, batch_size=BATCH_SIZE, study=True)
    first = pilot._save_state(folder / "initial_state.pt", alpha, random_source, base)
    write_json(folder / "manifest.json", {**base, "initial_state_sha256": first,
                                         "initialization_time": pilot._elapsed(init), "model": alpha.model_metadata()})
    base = {**base, "seed_manifest_sha256": sha256(folder / "manifest.json")}
    methods = {}
    for source in (random_source, alpha):
        def audit(event, row):
            _journal(folder / "attempts.jsonl", event, method=source.name, record=row)
        methods[source.name] = pilot._search(source, sampler, score, max_attempts=PROPOSALS, max_unique=UNIQUE, audit=audit)
    methods[alpha.name]["optimizer_updates"] = alpha.updates
    final = pilot._save_state(folder / "trained_state.pt", alpha, random_source, base)
    write_json(folder / "training.json", {**base, "trained_state_sha256": final, "methods": methods})
    candidates = pilot._select(raw, selection_window, methods, vm, BacktestEngine([], RATES[0], periods), symbol="SPY")
    selected = choose_prefixes(methods, candidates)
    write_json(folder / "selection.json", {
        **base, "selection_biased": True, "training_sha256": sha256(folder / "training.json"),
        "candidates": candidates, "prefixes": selected,
    })
    return {prefix: {method: (tuple(item["champion"]["formula"]) if item["champion"] else None)
                     for method, item in arms.items()} for prefix, arms in selected.items()}


def _evaluate(raw, window, frozen, periods, vm):
    series = {key: value[0] for key, value in raw.items()}
    feat = baseline._features(raw)
    classical = baseline.classical_weights(series["close"].numpy())
    empty_factor = torch.zeros_like(series["close"])
    formulas = {tokens: vm.execute(tokens, feat) for tokens in {t for arms in frozen.values() for t in arms.values() if t}}
    scenarios, primary_paths = {}, {}
    for rate in RATES:
        ledger = BacktestEngine([], rate, periods)
        by_prefix = {}
        classical_results = {}
        for method, weights in classical.items():
            account = pilot._ledger_result(ledger, series, window, empty_factor, weights=weights, symbol="SPY")
            classical_results[method] = {"status": "ok", "metrics": baseline._account_metrics(account)}
        for prefix, arms in frozen.items():
            symbolic = {}
            for method, tokens in arms.items():
                if tokens is None:
                    symbolic[method] = {"status": "no_selected_formula"}
                    continue
                try:
                    factors = formulas[tokens]
                    if factors is None:
                        raise ValueError("Frozen formula failed in Development Evaluation")
                    account = pilot._ledger_result(ledger, series, window, factors[0], symbol="SPY")
                    symbolic[method] = {"status": "ok", "metrics": baseline._account_metrics(account)}
                    if rate == RATES[0] and prefix == "common_unique":
                        primary_paths[method] = holding_period_returns(account.pnl).tolist()
                except ValueError as exc:
                    symbolic[method] = {"status": "error", "error": str(exc)}
            if all(symbolic[m]["status"] == "ok" for m in METHODS):
                difference = (symbolic["alphagpt"]["metrics"]["total_return"]
                              - symbolic["random_formula_search"]["metrics"]["total_return"])
            else:
                difference = None
            by_prefix[prefix] = {"methods": {**classical_results, **symbolic},
                                 "paired_net_price_return_difference": difference}
        scenarios[str(rate)] = by_prefix
    return scenarios, primary_paths


def _training_audit(path):
    fields = ("attempted", "training_scoring_calls", "successful_training_evaluations", "training_failures",
              "invalid_syntax", "duplicates", "replay", "cached_rewards_reused", "time")
    methods = json.loads(path.read_bytes())["methods"]
    metrics = {}
    for name, run in methods.items():
        calls = run["training_scoring_calls"]
        metrics[name] = {**{key: run[key] for key in fields},
                         "training_failure_rate": run["training_failures"] / calls if calls else None,
                         "optimizer_updates": len(run.get("optimizer_updates", []))}
    return metrics


def _run_worker(args, folder):
    clock = StudyClock()
    try:
        choice = (args.source, args.tier, args.study_window)
        frame, receipt = preflight(args.bundle, args.bundle_sha256, args.pilot_run, folder, *choice)
        if receipt["status"] != "passed":
            return 2
        if features._ACTIVE_FEATURES is not None:
            raise ValueError("Study requires the full installed Vocabulary")
        base = {**gate.provenance(), **gate.study_identity(*choice), "runner_sha256": sha256(Path(__file__)),
                "preflight_sha256": sha256(folder / "preflight.json")}
        stages = folder / "study_events.jsonl"
        with pilot._deterministic_cpu():
            write_json(folder / "manifest.json", {
                **base, "spec": _spec(), "data_preflight": receipt["data"], "grammar": FORMULA_VOCAB.token_names,
                "model_config_defaults": {k: str(v) if isinstance(v, torch.device) else v
                                          for k, v in vars(ModelConfig).items() if k.isupper()},
                "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                            "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform(),
                            "threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                            "deterministic": torch.are_deterministic_algorithms_enabled(), "device": "cpu"},
                "account": {"formula_deadband": Config.MIN_TRADE_EXPOSURE,
                            "timing": "Close[t] -> Open[t+1]", "terminal": "liquidate at last maturity open"},
            })
            base["study_manifest_sha256"] = sha256(folder / "manifest.json")
            roles = receipt["data"]["roles"]
            vm = StackVM()
            train_window = roles["training"]
            score, periods = pilot._training_scorer(pilot._prefix(frame, train_window), train_window, vm, RATES[0])
            selection_window = roles["selection_validation"]
            raw_selection = pilot._prefix(frame, selection_window)
            frozen = {}
            for seed in SEEDS:
                with clock.pair(seed):
                    _journal(stages, "selection_started", seed=seed)
                    run = folder / f"seed_{seed}"
                    run.mkdir()
                    frozen[seed] = _train_pair(seed, run, raw_selection, score, periods, vm, selection_window,
                                               {**base, "seed": seed})
                    _journal(stages, "selection_frozen", seed=seed)
            write_json(folder / "frozen_cohort.json", {
                **base, "selections_sha256": {str(seed): sha256(folder / f"seed_{seed}/selection.json") for seed in SEEDS},
            })
            base["frozen_cohort_sha256"] = sha256(folder / "frozen_cohort.json")
            window = roles["development_evaluation"]
            raw_development = pilot._prefix(frame, window)
            pairs, per_seed = [], {}
            for seed in SEEDS:
                with clock.pair(seed):
                    _journal(stages, "development_started", seed=seed)
                    scenarios, paths = _evaluate(raw_development, window, frozen[seed], periods, vm)
                    if set(paths) == set(METHODS):
                        pairs.append((paths[METHODS[0]], paths[METHODS[1]]))
                    write_json(folder / f"seed_{seed}/result.json", {
                        **base, "seed": seed, "return_basis": "price_only", "cost_scenarios": scenarios,
                        "training_audit": _training_audit(folder / f"seed_{seed}/training.json"),
                        "primary_holding_period_returns": paths,
                    })
                    per_seed[str(seed)] = {
                        "result_sha256": sha256(folder / f"seed_{seed}/result.json"),
                        "primary_net_price_return_difference":
                            scenarios[str(RATES[0])]["common_unique"]["paired_net_price_return_difference"],
                        "fixed_attempt_net_price_return_difference":
                            scenarios[str(RATES[0])]["fixed_attempt"]["paired_net_price_return_difference"],
                    }
                    _journal(stages, "development_completed", seed=seed)
            write_json(folder / "study_result.json", {
                **base, "per_seed": per_seed, "primary_uncertainty": _bootstrap(pairs), "pair_time": clock.pairs,
                "study_time": pilot._elapsed(clock.start),
            })
        return 0
    finally:
        clock.finish()


def _complete(folder, status, source="massive", tier="a", study_window=gate.FULL_WINDOW):
    def has_receipt(path):
        try:
            return isinstance(json.loads(path.read_bytes()), dict)
        except (FileNotFoundError, ValueError):
            return False

    seeds = {}
    for seed in SEEDS:
        run = folder / f"seed_{seed}"
        seeds[str(seed)] = ("development_completed" if has_receipt(run / "result.json")
                            else "selection_frozen" if has_receipt(run / "selection.json")
                            else "incomplete" if run.is_dir() else "not_started")
    write_json(folder / "study_receipt.json", {
        **gate.provenance(), **gate.study_identity(source, tier, study_window),
        "status": "completed" if status == 0 else "blocked" if status == 2 else
        "budget_stop" if status in (-signal.SIGALRM, -signal.SIGXCPU) else "incomplete",
        "worker_return_code": status, "seeds": seeds,
        "preflight_sha256": sha256(folder / "preflight.json") if (folder / "preflight.json").is_file() else None,
        "study_result_sha256": sha256(folder / "study_result.json") if status == 0 else None,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--bundle-sha256")
    parser.add_argument("--source", choices=gate.PROVIDERS, default="massive")
    parser.add_argument("--tier", choices=gate.TIERS, default="a")
    parser.add_argument("--study-window", choices=gate.WINDOWS, default=gate.FULL_WINDOW)
    parser.add_argument("--pilot-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    folder = gate.development_path(args.output)
    if args.worker:
        if not args.execute or not folder.is_dir() or any(folder.iterdir()):
            parser.error("Worker requires an empty allocated study directory and --execute")
        return _run_worker(args, folder)
    folder.mkdir(parents=True, exist_ok=False)
    if not args.execute:
        _, receipt = preflight(args.bundle, args.bundle_sha256, args.pilot_run, folder,
                               args.source, args.tier, args.study_window)
        print(f"{receipt['status']}: {folder / 'preflight.json'}")
        return 0 if receipt["status"] == "passed" else 2
    try:
        child = subprocess.run([sys.executable, "-m", __spec__.name, *sys.argv[1:], "--worker"],
                               check=False, timeout=STUDY_SECONDS)
        status = child.returncode
    except subprocess.TimeoutExpired:
        status = -signal.SIGALRM
    _complete(folder, status, args.source, args.tier, args.study_window)
    print(folder / "study_receipt.json")
    return 0 if status == 0 else 2 if status == 2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
