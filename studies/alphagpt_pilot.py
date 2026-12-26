"""Phase 4B-2B controlled synthetic pilot of AlphaGPT and Random Formula Search."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import re
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from studies import baseline_research as baseline
from backtest_viz.engine import BacktestEngine
from backtest_viz.metrics import cost_rate_from_percent
from studies.baseline_research import CandidateSource, Proposal, RandomFormulaSource, TokenEntropy, TrainingFeedback
from config import Config
from data_pipeline.data_manager import MT5DataManager
from data_pipeline.validation import DEFAULT_HOLDOUT_START, utc_timestamp, validate_ohlcv
from model_core import features
from model_core.backtest import MT5Backtest, estimate_periods_per_year
from model_core.config import ModelConfig
from model_core.engine import AlphaEngine
from model_core.vm import StackVM
from model_core.vocab import FORMULA_VOCAB, artifact_versions
from research import code_version, sha256, write_json

PROTOCOL_VERSION = "single_instrument_alphagpt_pilot_v1"
BARS, FIXTURE_SEED, INITIAL_SEED = 1600, 416, 42
STEPS, BATCH_SIZE = 2, 4
MAX_ATTEMPTS, MAX_TRAIN_EVALUATIONS = 8, 8
PURGE, MATURITY = 20, baseline.LABEL_MATURITY_BARS
COMMISSION, SLIPPAGE = .02, .01
MIN_SIGNALS = {"training": 256, "selection_validation": 100, "development_evaluation": 100}
CORRELATION_POOL_POLICY = "fixed_empty_training_reference_pool"
INVALID_REWARD = -5.0


@dataclass(frozen=True)
class AlphaGPTProposal(Proposal):
    origin: str = "policy"
    optimizer_batch: int = 0


class AlphaGPTCandidateSource:
    """Constrained AlphaGPT policy with batched, Training-only REINFORCE feedback."""

    name = "alphagpt"

    def __init__(self, seed: int, *, steps: int = STEPS, batch_size: int = BATCH_SIZE,
                 study: bool = False, freeze_weights: bool = False):
        if study:
            if seed not in range(42, 52) or steps != 8 or batch_size != 32:
                raise ValueError("SPY development requires a registered seed and the eight-step batch-32 budget")
        elif type(steps) is not int or type(batch_size) is not int or not 1 <= steps <= 2 or not 2 <= batch_size <= 4:
            raise ValueError("Pilot requires 1-2 optimizer steps and batch size 2-4")
        if (ModelConfig.DEVICE.type != "cpu" or ModelConfig.PARALLEL_EVAL
                or torch.get_default_dtype() != torch.float32):
            raise ValueError("Pilot requires CPU float32 and serial scoring")
        if not ModelConfig.ENTROPY_FLOOR or ModelConfig.ENTROPY_FLOOR_THRESH != 1.0:
            raise ValueError("The approved Entropy Floor threshold is 1.0")
        if ModelConfig.ENTROPY_COLLAPSE_STEPS <= steps:
            raise ValueError("Pilot budget must end before any entropy restart is possible")
        self.batch_size, self.max_steps = batch_size, steps
        self.freeze_weights = freeze_weights
        self.replay_size = max(1, int(batch_size * ModelConfig.ELITE_REPLAY_FRAC))
        self.fresh_size = batch_size - self.replay_size
        if study and self.replay_size != 8:
            raise ValueError("SPY development requires 24 fresh and eight replay slots")
        if not 1 <= self.replay_size <= self.fresh_size:
            raise ValueError("Pilot requires one or more Replay slots backed by policy samples")
        self._replay_rng = random.Random(seed)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            self._seeded_rng = torch.get_rng_state()
            self._engine = AlphaEngine()
            self._torch_rng = torch.get_rng_state()
        self._batch: list[AlphaGPTProposal] = []
        self._feedback: list[TrainingFeedback] = []
        self._awaiting_feedback = False
        self._attempts = 0
        self.updates: list[dict] = []
        self.audit = None

    @property
    def at_batch_boundary(self) -> bool:
        return not self._batch

    @property
    def finished(self) -> bool:
        return len(self.updates) == self.max_steps

    def _start_batch(self) -> None:
        step = len(self.updates)
        engine = self._engine
        new_counts, replay_counts = [], []
        with torch.random.fork_rng(devices=[]), torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_weights):
            torch.set_rng_state(self._torch_rng)
            new, lp_new, ent_new = engine._sample_formula_batch(self.fresh_size, legal_counts=new_counts)
            elites = engine._sample_elites(step, self.replay_size, rng=self._replay_rng)
            replay = elites or new[:self.replay_size].tolist()
            _, lp_replay, ent_replay = engine._sample_formula_batch(
                len(replay), replay=replay, legal_counts=replay_counts,
            )
            self._torch_rng = torch.get_rng_state()
        self._policy_tensors = (lp_new, ent_new, lp_replay, ent_replay)
        for formulas, counts, entropies, origin in (
            (new.tolist(), new_counts, ent_new, "policy"),
            (replay, replay_counts, ent_replay, "elite_replay" if elites else "bootstrap_replay"),
        ):
            entropy = torch.stack(entropies, dim=1).detach().tolist()
            for row, tokens in enumerate(formulas):
                diagnostics = tuple(
                    TokenEntropy(value, count, math.log(count))
                    for value, count in zip(entropy[row], (per_token[row] for per_token in counts), strict=True)
                )
                self._batch.append(AlphaGPTProposal(tuple(tokens), diagnostics, origin, step + 1))
        if self.audit is not None:
            self.audit("batch_proposed", {"optimizer_batch": step + 1, "first_attempt": self._attempts + 1,
                                          "proposals": [{"tokens": item.tokens, "origin": item.origin}
                                                        for item in self._batch]})

    def propose(self) -> Proposal | None:
        if self._awaiting_feedback:
            raise RuntimeError("The previous proposal requires Training feedback")
        if self.finished:
            return None
        if self.at_batch_boundary:
            self._start_batch()
        self._awaiting_feedback = True
        return self._batch[len(self._feedback)]

    def observe(self, feedback: TrainingFeedback) -> None:
        if not self._awaiting_feedback or feedback.attempt != self._attempts + 1:
            raise RuntimeError("Training feedback must correspond to the pending proposal")
        self._attempts += 1
        self._awaiting_feedback = False
        self._feedback.append(feedback)
        if len(self._feedback) != self.batch_size:
            return
        for proposal, item in zip(self._batch, self._feedback, strict=True):
            if item.status == "ok":
                self._engine._update_elite_pool(item.reward, list(proposal.tokens), len(self.updates))
        rewards = torch.tensor(
            [item.reward if item.reward is not None else INVALID_REWARD for item in self._feedback], device="cpu",
        )
        if self.freeze_weights:
            update = {"mean_reward": rewards.mean().item()}
        else:
            update = self._engine._reinforce_step(rewards, self.fresh_size, self.replay_size, *self._policy_tensors)
        support = [point.max_entropy for proposal in self._batch for point in proposal.entropy]
        self.updates.append({
            **update, "optimizer_step": 0 if self.freeze_weights else len(self.updates) + 1,
            "mean_reachable_entropy": sum(support) / len(support),
            "min_reachable_entropy": min(support), "max_reachable_entropy": max(support),
            "attempts": [item.attempt for item in self._feedback],
        })
        self._batch.clear()
        self._feedback.clear()
        del self._policy_tensors

    def state(self) -> dict:
        engine = self._engine
        return {
            "model_state_dict": engine.model.state_dict(), "optimizer_state_dict": engine.opt.state_dict(),
            "torch_cpu_rng_seeded_before_model_init": self._seeded_rng, "torch_cpu_rng": self._torch_rng,
            "python_replay_rng": self._replay_rng.getstate(), "optimizer_steps": 0 if self.freeze_weights else len(self.updates),
            "reward_ema": engine._reward_ema, "reward_ema_step": engine._reward_ema_step,
            "training_elite_pool": engine._elite_pool, "elite_counter": engine._elite_counter,
        }

    def model_metadata(self) -> dict:
        engine = self._engine
        return {
            "architecture": type(engine.model).__name__, "parameters": sum(p.numel() for p in engine.model.parameters()),
            "initialization": "fresh default AlphaGPT initialization",
            "optimizer": {"type": type(engine.opt).__name__, **engine.opt.defaults},
            "lord": {"decay_rate": engine.lord_opt.decay_rate, "iterations": engine.lord_opt.num_iterations,
                     "target_keywords": engine.lord_opt.target_keywords},
            "gradient_clip_norm": 1.0, "reward_for_missing_finite_training_score": INVALID_REWARD,
        }


def preflight(frame: pd.DataFrame) -> dict:
    """Register chronological windows using timestamps only, before any model initialization."""
    if "symbol" in frame and frame.symbol.nunique(dropna=False) != 1:
        raise ValueError("Pilot requires a single instrument")
    times = frame["time"].to_numpy()
    if not len(times) or not np.issubdtype(times.dtype, np.integer):
        raise ValueError("Pilot requires ordered Unix-second timestamps")
    if (times < 315532800).any() or (times[1:] <= times[:-1]).any():
        raise ValueError("Pilot requires ordered Unix-second timestamps")
    if times[-1] >= utc_timestamp(DEFAULT_HOLDOUT_START):
        raise ValueError("Development bars must precede the sealed cutoff")
    bars = len(times)
    feature_window, vm_window = features.MT5FeatureEngineer._NORM_WINDOW, StackVM.NORMALIZATION_WINDOW
    warmup = max(baseline.BASELINE_LOOKBACK, feature_window + vm_window - 2)
    selection_start, evaluation_start = 70 * bars // 100, 85 * bars // 100
    bounds = {
        "training": (warmup, selection_start - PURGE),
        "selection_validation": (selection_start, evaluation_start - PURGE),
        "development_evaluation": (evaluation_start, bars - MATURITY),
    }
    counts = {role: max(0, end - start) for role, (start, end) in bounds.items()}
    if any(counts[role] < minimum for role, minimum in MIN_SIGNALS.items()):
        raise ValueError(f"Insufficient scored signals after warm-up and purge: {counts}, minimum {MIN_SIGNALS}")

    def stamp(index):
        return datetime.fromtimestamp(int(times[index]), timezone.utc).isoformat()

    roles = {}
    for role, (start, stop) in bounds.items():
        last_maturity = stop - 1 + MATURITY
        roles[role] = {
            "signal_start": start, "signal_stop": stop, "effective_signals": counts[role],
            "first_signal_utc": stamp(start), "last_signal_utc": stamp(stop - 1),
            "first_execution_open_utc": stamp(start + 1), "last_label_and_liquidation_open_utc": stamp(last_maturity),
            "causal_prefix_stop": last_maturity + 1,
        }
    purges = [
        {"after": role, "signal_start": stop, "signal_stop": next_start,
         "first_utc": stamp(stop), "last_utc": stamp(next_start - 1)}
        for role, stop, next_start in (("training", bounds["training"][1], selection_start),
                                        ("selection_validation", bounds["selection_validation"][1], evaluation_start))
    ]
    return {
        "total_bars": bars, "feature_warmup_bars": feature_window, "vm_warmup_bars": vm_window,
        "combined_initial_unscored_bars": warmup, "minimum_effective_signals": MIN_SIGNALS.copy(),
        "roles": roles, "purges": purges, "purge_signal_bars_per_boundary": PURGE,
        "label_maturity_bars": MATURITY, "label": "log(open[t+2] / open[t+1])",
        "execution": "Close[t] -> Open[t+1]", "sealed_cutoff_utc": DEFAULT_HOLDOUT_START + "T00:00:00+00:00",
        "tail_without_mature_labels": {"signal_start": bars - MATURITY, "signal_stop": bars,
                                       "first_utc": stamp(bars - MATURITY), "last_utc": stamp(bars - 1)},
    }


def _clock() -> tuple[float, float]:
    return time.perf_counter(), time.process_time()


def _elapsed(started) -> dict:
    wall, cpu = _clock()
    return {"wall_seconds": wall - started[0], "process_cpu_seconds": cpu - started[1]}


@contextmanager
def _deterministic_cpu():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.set_num_threads(threads)


def _prefix(frame, window) -> dict[str, torch.Tensor]:
    prefix = validate_ohlcv(frame.iloc[:window["causal_prefix_stop"]])
    return {key: torch.from_numpy(prefix[key].to_numpy(copy=True)).unsqueeze(0) for key in prefix}


def _training_scorer(raw, window, vm, rate):
    bounds = {"train_start": window["signal_start"], "train_end": window["signal_stop"]}
    periods = estimate_periods_per_year(raw["time"][:, bounds["train_start"] + 1:])
    bt = MT5Backtest(rate, periods, allow_short=False)
    feat = baseline._features(raw)
    labels = MT5DataManager._compute_target_ret(raw["open"])

    def score(number, tokens):
        return AlphaEngine.score_formula(
            number, list(tokens), feat, labels, [bounds],
            vm=vm, bt=bt, corr_adjust=None, score_validation=False,
        )

    return score, periods


def _search(source: CandidateSource, sampler, score, *, max_attempts: int, max_unique: int, audit=None) -> dict:
    """Meter every proposal and permit only first-seen legal formulas to reach the scorer."""
    if not 1 <= max_unique <= max_attempts:
        raise ValueError("Training evaluation and attempt caps must be positive and ordered")
    started = _clock()
    attempts, cache = [], {}
    calls = 0
    stop = "attempt_cap"
    policy = source if isinstance(source, AlphaGPTCandidateSource) else None
    if policy is not None:
        policy.audit = audit
    while len(attempts) < max_attempts:
        if policy is None and calls == max_unique:
            stop = "training_evaluation_cap"
            break
        if policy is not None and policy.at_batch_boundary:
            if policy.finished:
                stop = "optimizer_step_cap"
                break
            # A full batch is admitted only when every attempt fits and each fresh draw could be unique.
            # Replay may finish this batch at the unique cap using its cached reward.
            if max_attempts - len(attempts) < policy.batch_size or max_unique - calls < policy.fresh_size:
                stop = "next_batch_exceeds_remaining_budget"
                break
        proposal_started = _clock()
        proposal = source.propose()
        proposal_time = _elapsed(proposal_started)
        if proposal is None:
            stop = "source_exhausted"
            break
        number, tokens = len(attempts) + 1, tuple(proposal.tokens)
        origin = proposal.origin if isinstance(proposal, AlphaGPTProposal) else "random"
        row = {
            "attempt": number, "formula": list(tokens) if all(type(t) is int for t in tokens) else None,
            "origin": origin, "optimizer_batch": proposal.optimizer_batch if isinstance(proposal, AlphaGPTProposal) else None,
            "training_reward": None, "training_score_called": False, "reward_reused": False,
            "proposal_time": proposal_time, "entropy_by_token": [asdict(point) for point in proposal.entropy],
        }
        if audit is not None:
            audit("proposal", row)
        try:
            baseline._check_formula(tokens, sampler)
        except ValueError as exc:
            row.update(status="invalid_syntax", error=str(exc))
        else:
            if tokens in cache:
                first = cache[tokens]
                row.update(status="duplicate", duplicate_of=first["attempt"], cached_status=first["status"],
                           training_reward=first["training_reward"], reward_reused=first["training_reward"] is not None)
            else:
                if origin in ("bootstrap_replay", "elite_replay") or calls >= max_unique:
                    raise RuntimeError("A proposal requested an unreserved Training scoring call")
                calls += 1
                if audit is not None:
                    audit("scoring_started", {"attempt": number})
                score_started = _clock()
                result = score(number, tokens)
                reward = result["reward"]
                row.update(status=result["status"], training_score_called=True, training_score_time=_elapsed(score_started))
                if math.isfinite(reward):
                    row["training_reward"] = reward
                    if result.get("error"):
                        row["error"] = result["error"]
                else:
                    row.update(status="error", error="Nonfinite Training Reward")
                cache[tokens] = row
        attempts.append(row)
        if audit is not None:
            audit("scored", row)
        feedback_started = _clock()
        source.observe(TrainingFeedback(number, row["status"], row["training_reward"]))
        row["feedback_time"] = _elapsed(feedback_started)
        if audit is not None and policy is not None and policy.at_batch_boundary:
            audit("optimizer_batch_finished", policy.updates[-1])
    successes = sum(row["status"] == "ok" for row in cache.values())
    replay = [row for row in attempts if row["origin"] in ("elite_replay", "bootstrap_replay")]
    return {
        "method": source.name, "stop": stop, "attempted": len(attempts), "training_scoring_calls": calls,
        "unique_training_evaluations": len(cache), "successful_training_evaluations": successes,
        "training_failures": calls - successes, "invalid_syntax": sum(row["status"] == "invalid_syntax" for row in attempts),
        "duplicates": sum(row["status"] == "duplicate" for row in attempts),
        "cached_rewards_reused": sum(row["reward_reused"] for row in attempts),
        "replay": {
            "elite_attempts": sum(row["origin"] == "elite_replay" for row in replay),
            "bootstrap_attempts": sum(row["origin"] == "bootstrap_replay" for row in replay),
            "policy_likelihood_evaluations": len(replay),
            "training_scoring_calls": sum(row["training_score_called"] for row in replay),
            "cached_rewards_reused": sum(row["reward_reused"] for row in replay),
        },
        "correlation_pool": CORRELATION_POOL_POLICY, "max_attempts": max_attempts,
        "max_unique_training_evaluations": max_unique, "attempts": attempts, "time": _elapsed(started),
    }


def _ledger_result(ledger, series, window, factors, *, weights=None, symbol=baseline.SYMBOL):
    return ledger._backtest_symbol(
        symbol, series, factors, target_weights=weights, allow_short=False,
        start_bar=window["signal_start"] + 1, end_bar=window["causal_prefix_stop"],
    )


def _account(ledger, series, window, factors, *, weights=None, symbol=baseline.SYMBOL):
    return baseline._account_metrics(_ledger_result(ledger, series, window, factors, weights=weights, symbol=symbol))


def _formula_account(ledger, series, window, vm, feat, tokens, *, symbol=baseline.SYMBOL):
    factors = vm.execute(tokens, feat)
    if factors is None:
        raise ValueError("StackVM could not execute the selected formula on this prefix")
    return _account(ledger, series, window, factors[0], symbol=symbol)


def _select(raw, window, training, vm, ledger, *, symbol=baseline.SYMBOL) -> dict:
    feat = baseline._features(raw)
    series = {key: value[0] for key, value in raw.items()}
    selection = {}
    for method, run in training.items():
        candidates = []
        for row in run["attempts"]:
            if row["status"] != "ok":
                continue
            started = _clock()
            candidate = {"attempt": row["attempt"], "formula": row["formula"], "training_reward": row["training_reward"]}
            try:
                candidate["metrics"] = _formula_account(ledger, series, window, vm, feat, row["formula"], symbol=symbol)
            except ValueError as exc:
                candidate["error"] = str(exc)
            candidate["time"] = _elapsed(started)
            candidates.append(candidate)
        ranked = (item for item in candidates if "metrics" in item)
        selection[method] = {
            "candidates": candidates, "evaluations": len(candidates),
            "failures": sum("error" in item for item in candidates),
            "champion": max(ranked, key=lambda item: (item["metrics"]["total_return"], -item["attempt"]), default=None),
        }
    return selection


def _evaluate(raw, window, frozen_formulas, vm, ledger) -> dict:
    feat = baseline._features(raw)
    series = {key: value[0] for key, value in raw.items()}
    outcomes = {}
    for name, weights in baseline.classical_weights(series["close"].numpy()).items():
        started = _clock()
        metrics = _account(ledger, series, window, torch.zeros_like(series["close"]), weights=weights)
        outcomes[name] = {"status": "ok", "metrics": metrics, "time": _elapsed(started)}
    for name, tokens in frozen_formulas.items():
        started = _clock()
        if tokens is None:
            outcomes[name] = {"status": "no_selected_formula"}
            continue
        try:
            metrics = _formula_account(ledger, series, window, vm, feat, tokens)
            outcomes[name] = {"status": "ok", "metrics": metrics, "time": _elapsed(started)}
        except ValueError as exc:
            outcomes[name] = {"status": "error", "error": str(exc), "time": _elapsed(started)}
    return outcomes


def _save_state(path, alpha, random_source, provenance) -> str:
    with path.open("xb") as stream:
        torch.save({**provenance, "alphagpt": alpha.state(), "random_formula_search_rng": random_source.rng.getstate()}, stream)
    return sha256(path)


def _manifest(provenance, preflight_report, data_digest, state_digest, alpha, rate) -> dict:
    return {
        **provenance, **code_version(), "runner_sha256": sha256(Path(__file__)),
        "b2a_helper_sha256": sha256(Path(baseline.__file__)),
        "runtime": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "torch": str(torch.__version__), "os": platform.platform(), "machine": platform.machine(), "device": "cpu",
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "data": {"source": "seeded_synthetic_daily_fixture", "file": "synthetic_ohlcv.csv", "sha256": data_digest,
                 "symbol": baseline.SYMBOL, "timeframe": "D1", "rng": "numpy.default_rng/PCG64"},
        "preflight": preflight_report,
        "methods": {
            "cash": "flat",
            "buy_and_hold": "fully invested from the first execution open",
            "momentum_20": "long if close[t] > close[t-20], else cash",
            "mean_reversion_sma_20": "long if close[t] is below the trailing 20-bar SMA, else cash",
            "random_formula_search": "uniform draw over legal tokens at each step",
            "alphagpt": "constrained AlphaGPT policy with Training-only REINFORCE and Elite Replay",
        },
        "seeds": {"fixture": FIXTURE_SEED, "alphagpt_init_torch_and_replay": INITIAL_SEED, "random_search": INITIAL_SEED},
        "grammar": {"ordered_tokens": FORMULA_VOCAB.token_names, "feature_count": FORMULA_VOCAB.feature_count,
                    "formula_length": ModelConfig.MAX_FORMULA_LEN, "mask": "ConstrainedSampler.valid_mask"},
        "features": {"selection": "full installed registry without supervised pruning", "dtype": "float32"},
        "model": alpha.model_metadata(), "initial_state_sha256": state_digest,
        "model_config_defaults": {key: str(value) if isinstance(value, torch.device) else value
                                  for key, value in vars(ModelConfig).items() if key.isupper()},
        "budget": {
            "per_method_attempt_cap": MAX_ATTEMPTS, "per_method_unique_training_evaluation_cap": MAX_TRAIN_EVALUATIONS,
            "alphagpt_optimizer_steps": STEPS, "alphagpt_batch_size": BATCH_SIZE,
            "alphagpt_fresh_slots_per_batch": alpha.fresh_size, "alphagpt_replay_slots_per_batch": alpha.replay_size,
            "invalid": "one attempt, no Training score",
            "duplicate": "one attempt, reuse the first Training result, no repeated score or selection slot",
            "replay": "one attempt per bootstrap or elite choice; teacher-forced policy loss; cached Training reward",
            "batch_admission": "reserve one attempted slot per batch member and one possible new score per fresh draw",
            "time": "perf_counter wall seconds and process_time CPU seconds; shared feature prep reported separately",
        },
        "training": {"scorer": "AlphaEngine.score_formula", "reward_mode": ModelConfig.REWARD_MODE,
                     "correlation_pool": CORRELATION_POOL_POLICY, "correlation_pool_size": 0,
                     "annualization": "estimated from Training execution opens only",
                     "adaptive_pool_ablation": "unexecuted"},
        "entropy": {"unit": "nats", "floor_threshold": ModelConfig.ENTROPY_FLOOR_THRESH,
                    "floor_lambda": ModelConfig.ENTROPY_FLOOR_LAMBDA, "known_support_max": math.log(2)},
        "account": {"commission_percent": COMMISSION, "slippage_percent": SLIPPAGE, "one_way_cost_rate": rate,
                    "weights": [0, 1], "formula_deadband": Config.MIN_TRADE_EXPOSURE,
                    "starting_cash": 1, "terminal_liquidation": "last maturity open in each role"},
        "selection": {"eligible": "one account per unique successful Training score",
                      "ranking": "highest net Selection Validation account return then earliest attempt",
                      "selection_biased": True, "model_selection": "one initialization and two-step cap; no checkpoint ranking"},
        "development_evaluation": "open the later causal prefix after persisting the frozen selection",
    }


def run_synthetic(output_dir: Path, run_id: str) -> dict:
    """Run the fixed CPU pilot and publish artifacts into a fresh directory."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("Invalid run identifier")
    output = (Path(output_dir) / run_id).resolve()
    if any(part.casefold() == "final_holdout" for part in output.parts):
        raise ValueError("Output must be outside the sealed partition")
    if features._ACTIVE_FEATURES is not None:
        raise ValueError("The pilot requires the full installed Vocabulary without a feature allowlist")
    frame = baseline.make_synthetic_ohlcv(FIXTURE_SEED, BARS)
    preflight_report = preflight(frame)
    roles = preflight_report["roles"]
    rate = cost_rate_from_percent(COMMISSION, SLIPPAGE)
    provenance = {"protocol": PROTOCOL_VERSION, "run_id": run_id, **artifact_versions()}
    started = _clock()
    output.mkdir(parents=True, exist_ok=False)
    csv = frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    with (output / "synthetic_ohlcv.csv").open("xb") as stream:
        stream.write(csv)
    with _deterministic_cpu():
        vm = StackVM()
        sampler = baseline.formula_sampler(vm)
        initialized = _clock()
        random_source = RandomFormulaSource(INITIAL_SEED, sampler)
        random_initialization = _elapsed(initialized)
        initialized = _clock()
        alpha = AlphaGPTCandidateSource(INITIAL_SEED)
        alpha_initialization = _elapsed(initialized)
        initial_digest = _save_state(output / "initial_state.pt", alpha, random_source, provenance)
        manifest = _manifest(provenance, preflight_report, hashlib.sha256(csv).hexdigest(), initial_digest, alpha, rate)
        write_json(output / "manifest.json", manifest)
        provenance["manifest_sha256"] = sha256(output / "manifest.json")

        prep_started = _clock()
        train_window = roles["training"]
        score, periods = _training_scorer(_prefix(frame, train_window), train_window, vm, rate)
        prep_time = _elapsed(prep_started)
        sources = (random_source, alpha)
        training = {
            source.name: _search(source, sampler, score, max_attempts=MAX_ATTEMPTS, max_unique=MAX_TRAIN_EVALUATIONS)
            for source in sources
        }
        training[random_source.name]["initialization_time"] = random_initialization
        training[alpha.name].update(initialization_time=alpha_initialization, optimizer_updates=alpha.updates)
        final_digest = _save_state(output / "trained_state.pt", alpha, random_source, provenance)
        write_json(output / "training.json", {
            **provenance, "role": "training", "shared_feature_and_label_prep_time": prep_time,
            "periods_per_year": periods, "trained_state_sha256": final_digest, "methods": training,
        })

        ledger = BacktestEngine([], rate, periods)
        selection_started = _clock()
        selection_window = roles["selection_validation"]
        selected = _select(_prefix(frame, selection_window), selection_window, training, vm, ledger)
        write_json(output / "selection.json", {
            **provenance, "role": "selection_validation", "selection_biased": True,
            "training_sha256": sha256(output / "training.json"), "trained_state_sha256": final_digest,
            "methods": selected, "time": _elapsed(selection_started),
        })
        selection_digest = sha256(output / "selection.json")
        frozen_formulas = {
            name: tuple(result["champion"]["formula"]) if result["champion"] else None
            for name, result in selected.items()
        }

        evaluation_started = _clock()
        evaluation_window = roles["development_evaluation"]
        outcomes = _evaluate(_prefix(frame, evaluation_window), evaluation_window, frozen_formulas, vm, ledger)
        random_result, alpha_result = (training[source.name] for source in sources)
        report = {
            **provenance, "role": "development_evaluation", "selection_sha256": selection_digest, "methods": outcomes,
            "achieved_budget_equality": {
                key: random_result[key] == alpha_result[key]
                for key in ("attempted", "unique_training_evaluations", "training_scoring_calls")
            },
            "evaluation_time": _elapsed(evaluation_started), "run_time": _elapsed(started),
        }
        write_json(output / "comparison.json", report)
    files = ("synthetic_ohlcv.csv", "manifest.json", "initial_state.pt", "trained_state.pt",
             "training.json", "selection.json", "comparison.json")
    write_json(output / "completed.json", {
        **provenance, "artifacts_sha256": {name: sha256(output / name) for name in files},
    })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(preflight(baseline.make_synthetic_ohlcv(FIXTURE_SEED, BARS)), indent=2))
        return
    if args.output_dir is None or args.run_id is None:
        parser.error("--output-dir and --run-id are required for the pilot")
    run_synthetic(args.output_dir, args.run_id)
    print(args.output_dir / args.run_id / "comparison.json")


if __name__ == "__main__":
    main()
