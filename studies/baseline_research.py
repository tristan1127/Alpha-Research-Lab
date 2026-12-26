"""Single-instrument synthetic development benchmarks for Phase 4B-2A."""
from __future__ import annotations

import argparse
import hashlib
import math
import platform
import random
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import torch

from backtest_viz.engine import BacktestEngine, SymbolResult
from backtest_viz.metrics import cost_rate_from_percent
from config import Config
from data_pipeline.data_manager import MT5DataManager
from data_pipeline.validation import DEFAULT_HOLDOUT_START, training_fold, utc_timestamp, validate_ohlcv
from model_core.backtest import MT5Backtest, estimate_periods_per_year
from model_core.config import ModelConfig
from model_core.engine import AlphaEngine, ConstrainedSampler
from model_core.features import MT5FeatureEngineer
from model_core.vm import StackVM
from model_core.vocab import FORMULA_VOCAB, artifact_versions, verify_strategy_artifact
from research import code_version, sha256, write_json

PROTOCOL_VERSION = "single_instrument_baselines_v1"
MIN_SCORED_TRAIN_BARS = 50
LABEL_MATURITY_BARS = 2
BASELINE_LOOKBACK = 20
SYMBOL = "SYNTH"


@dataclass(frozen=True)
class TokenEntropy:
    raw_entropy: float
    legal_token_count: int
    max_entropy: float

    @classmethod
    def from_logits(cls, logits: torch.Tensor, legal_mask: torch.Tensor) -> TokenEntropy:
        """Read diagnostics from a single current sampler decision without changing logits."""
        if (logits.ndim != 1 or logits.shape != legal_mask.shape
                or legal_mask.dtype != torch.bool):
            raise ValueError("Expected one logit vector and its boolean legal-token mask")
        legal_logits = logits.detach()[legal_mask]
        count = legal_logits.numel()
        if not count or not torch.isfinite(legal_logits).all():
            raise ValueError("Entropy requires a nonempty finite legal-token support")
        entropy = torch.distributions.Categorical(logits=legal_logits.double()).entropy().item()
        return cls(entropy, count, math.log(count))


@dataclass(frozen=True)
class Proposal:
    tokens: tuple[int, ...]
    entropy: tuple[TokenEntropy, ...] = ()


@dataclass(frozen=True)
class TrainingFeedback:
    attempt: int
    status: str
    reward: float | None


class CandidateSource(Protocol):
    """Future policy/ablation adapters receive only metered Train feedback."""

    name: str

    def propose(self) -> Proposal | None: ...

    def observe(self, feedback: TrainingFeedback) -> None: ...


def formula_sampler(vm: StackVM) -> ConstrainedSampler:
    vocab = FORMULA_VOCAB
    return ConstrainedSampler(vocab.size, vocab.operator_offset, vm.arity_map, vm.positive_only_ids)


class RandomFormulaSource:
    name = "random_formula_search"

    def __init__(self, seed: int, sampler: ConstrainedSampler):
        self.rng = random.Random(seed)
        self.sampler = sampler

    def propose(self) -> Proposal:
        tokens, diagnostics = [], []
        depth, infection = 0, 0
        for step in range(ModelConfig.MAX_FORMULA_LEN):
            mask = self.sampler.valid_mask(
                depth, step, ModelConfig.MAX_FORMULA_LEN, torch.device("cpu"),
                tokens[-1] if tokens else None, infection,
            )
            legal = mask.nonzero().flatten().tolist()
            token = self.rng.choice(legal)
            tokens.append(token)
            depth += self.sampler.delta[token]
            infection = self.sampler.update_infection(token, infection)
            max_entropy = math.log(len(legal))
            diagnostics.append(TokenEntropy(max_entropy, len(legal), max_entropy))
        return Proposal(tuple(tokens), tuple(diagnostics))

    def observe(self, feedback: TrainingFeedback) -> None:
        pass


def _check_formula(tokens: tuple[int, ...], sampler: ConstrainedSampler) -> None:
    FORMULA_VOCAB.verify_token_ids(tokens)
    if len(tokens) != ModelConfig.MAX_FORMULA_LEN:
        raise ValueError("Formula must use the configured fixed token count")
    depth, infection = 0, 0
    for step, token in enumerate(tokens):
        mask = sampler.valid_mask(
            depth, step, len(tokens), torch.device("cpu"), tokens[step - 1] if step else None, infection,
        )
        if not mask[token]:
            raise ValueError(f"Token is disallowed at step {step}")
        depth += sampler.delta[token]
        infection = sampler.update_infection(token, infection)
    if depth != 1:
        raise ValueError("Final stack depth must be one")


def make_synthetic_ohlcv(seed: int, bars: int) -> pd.DataFrame:
    """Seeded daily fixture, starting at 2010-01-01 UTC."""
    rng = np.random.default_rng(seed)
    opens = 100 * np.exp(np.cumsum(rng.normal(.0002, .012, bars)))
    close = opens * np.exp(rng.normal(0., .005, bars))
    return pd.DataFrame({
        "time": 1262304000 + np.arange(bars, dtype=np.int64) * 86400,
        "open": opens, "high": np.maximum(opens, close) * 1.002,
        "low": np.minimum(opens, close) * .998, "close": close,
        "volume": rng.integers(100, 1000, bars),
    })


def _development_frame(frame: pd.DataFrame, gap: int) -> tuple[pd.DataFrame, dict]:
    frame = validate_ohlcv(frame)
    if frame.time.iloc[-1] >= utc_timestamp(DEFAULT_HOLDOUT_START):
        raise ValueError("Development bars must precede the sealed cutoff")
    fold = training_fold(len(frame), gap)
    warmup = MT5FeatureEngineer._NORM_WINDOW + StackVM.NORMALIZATION_WINDOW - 2
    fold["train_start"] = max(BASELINE_LOOKBACK, warmup)
    if fold["train_end"] - fold["train_start"] < MIN_SCORED_TRAIN_BARS:
        raise ValueError("Too few scored Training bars after warm-up and purge")
    return frame, fold


def _features(raw: dict[str, torch.Tensor]) -> torch.Tensor:
    features = MT5FeatureEngineer.compute_features({k: v.float() if k != "time" else v
                                                    for k, v in raw.items()})
    FORMULA_VOCAB.verify_features(features)
    return features


def classical_weights(close: np.ndarray) -> dict[str, np.ndarray]:
    momentum = np.zeros(len(close))
    momentum[BASELINE_LOOKBACK:] = close[BASELINE_LOOKBACK:] > close[:-BASELINE_LOOKBACK]
    mean_reversion = np.zeros(len(close))
    if len(close) >= BASELINE_LOOKBACK:
        windows = np.lib.stride_tricks.sliding_window_view(close, BASELINE_LOOKBACK)
        mean_reversion[BASELINE_LOOKBACK - 1:] = windows[:, -1] < windows.mean(axis=1)
    return {
        "cash": np.zeros(len(close)), "buy_and_hold": np.ones(len(close)),
        "momentum_20": momentum, "mean_reversion_sma_20": mean_reversion,
    }


def _account_metrics(result: SymbolResult) -> dict:
    # A units change at this open is actual traded notional, even at zero cost.
    notional = np.abs(np.diff(result.units, prepend=0.0)) * result.open
    return {
        "total_return": result.total_return, "cagr": result.cagr, "sharpe": result.sharpe,
        "sortino": result.sortino, "max_drawdown": result.max_drawdown,
        "turnover": float(notional.sum()), "total_transaction_costs": float(result.transaction_costs.sum()),
        "n_trades": result.n_trades,
        "position_exposure": float(np.abs(result.position[:-1]).mean()),
        "first_execution_time": int(result.times[0]), "last_execution_time": int(result.times[-1]),
    }


def _compare(raw, fold, source: CandidateSource, *, rate, allow_short, max_attempts, max_unique):
    times = raw["time"]
    if times.ndim != 2 or times.shape[0] != 1 or any(t.shape != times.shape for t in raw.values()):
        raise ValueError("B2-A requires exactly one instrument and aligned bars")
    if (times >= utc_timestamp(DEFAULT_HOLDOUT_START)).any():
        raise ValueError("Development bars must precede the sealed cutoff")
    if not (0 <= fold["train_start"] < fold["train_end"] <= fold["val_start"] - LABEL_MATURITY_BARS
            and fold["val_start"] < fold["val_end"] <= times.shape[1] - LABEL_MATURITY_BARS):
        raise ValueError("Invalid fixed-fold boundaries or label maturity")
    started = time.perf_counter()
    vm = StackVM()
    sampler = formula_sampler(vm)
    start, end = fold["val_start"] + 1, fold["val_end"] + LABEL_MATURITY_BARS
    train_raw_end = fold["train_end"] + LABEL_MATURITY_BARS
    train_raw = {name: value[:, :train_raw_end] for name, value in raw.items()}
    periods = estimate_periods_per_year(train_raw["time"][:, fold["train_start"] + 1:])
    scorer = MT5Backtest(rate, periods, allow_short)
    train_features = _features(train_raw)
    train_labels = MT5DataManager._compute_target_ret(train_raw["open"])
    train_bounds = {key: fold[key] for key in ("train_start", "train_end")}

    attempts, unique = [], {}
    valid_attempts = 0
    for number in range(1, max_attempts + 1):
        proposal_started = time.perf_counter()
        proposal = source.propose()
        proposal_seconds = time.perf_counter() - proposal_started
        if proposal is None:
            break
        tokens = tuple(proposal.tokens)
        row = {
            "attempt": number, "formula": list(tokens) if all(type(t) is int for t in tokens) else None,
            "training_reward": None, "proposal_seconds": proposal_seconds,
            "training_eval_seconds": None, "entropy_by_token": [asdict(d) for d in proposal.entropy],
        }
        try:
            _check_formula(tokens, sampler)
        except ValueError as exc:
            row.update(status="invalid_syntax", error=str(exc))
        else:
            valid_attempts += 1
            if tokens in unique:
                first = unique[tokens]
                row.update(status="duplicate", duplicate_of=first["attempt"],
                           training_reward=first["training_reward"])
            else:
                eval_started = time.perf_counter()
                result = AlphaEngine.score_formula(
                    number, list(tokens), train_features, train_labels, [train_bounds],
                    vm=vm, bt=scorer, score_validation=False,
                )
                reward = result["reward"]
                row.update(status=result["status"], training_reward=reward if math.isfinite(reward) else None,
                           training_eval_seconds=time.perf_counter() - eval_started)
                if row["training_reward"] is None:
                    row.update(status="error", error="Nonfinite Training Reward")
                elif result.get("error"):
                    row["error"] = result["error"]
                unique[tokens] = row
        attempts.append(row)
        source.observe(TrainingFeedback(number, row["status"], row["training_reward"]))
        if len(unique) >= max_unique:
            break

    # The proposal budget is closed. No Validation result is sent to the source.
    full_features = _features(raw)
    ledger = BacktestEngine([], rate, periods)
    series = {key: value[0] for key, value in raw.items()}
    benchmarks = {}
    baseline_started = time.perf_counter()
    weights_by_name = classical_weights(series["close"].numpy())
    signal_seconds = time.perf_counter() - baseline_started
    for name, weights in weights_by_name.items():
        account_started = time.perf_counter()
        account = ledger._backtest_symbol(
            SYMBOL, series, torch.zeros_like(series["close"]), target_weights=weights,
            start_bar=start, end_bar=end, allow_short=False,
        )
        benchmarks[name] = {"validation": _account_metrics(account),
                            "account_seconds": time.perf_counter() - account_started}

    validated = []
    validation_failures = 0
    for tokens, row in unique.items():
        if row["status"] != "ok":
            continue
        eval_started = time.perf_counter()
        try:
            factors = vm.execute(tokens, full_features)
            if factors is None:
                raise ValueError("StackVM could not execute the Training-valid formula in Validation")
            account = ledger._backtest_symbol(
                SYMBOL, series, factors[0], start_bar=start, end_bar=end, allow_short=allow_short,
            )
            row["validation"] = _account_metrics(account)
            validated.append(row)
        except ValueError as exc:
            row["validation_error"] = str(exc)
            validation_failures += 1
        row["validation_eval_seconds"] = time.perf_counter() - eval_started

    champion = max(validated, key=lambda row: row["validation"]["total_return"], default=None)
    train_successes = sum(row["status"] == "ok" for row in unique.values())
    train_failures = len(unique) - train_successes
    return {
        "classical": benchmarks, "classical_signal_seconds": signal_seconds,
        "training_proxy_periods_per_year": periods,
        "symbolic": {
            "method": source.name, "attempted": len(attempts), "syntactically_valid": valid_attempts,
            "unique_syntactically_valid": len(unique), "unique_train_evaluated": len(unique),
            "unique_train_successful": train_successes, "training_failures": train_failures,
            "validation_evaluated": len(validated) + validation_failures,
            "validation_failures": validation_failures, "failed_evaluations": train_failures + validation_failures,
            "max_attempts": max_attempts, "max_unique_train_evaluations": max_unique,
            "champion": champion, "attempts": attempts,
        },
        "wall_seconds": time.perf_counter() - started,
    }


def run_synthetic(
    output_dir: Path, run_id: str, *, data_seed: int = 416, proposal_seed: int = 42,
    bars: int = 1000, gap: int = ModelConfig.WF_GAP, max_attempts: int = 16, max_unique: int = 12,
    commission: float = .02, slippage: float = .01, allow_short: bool = False,
) -> dict:
    """Execute a bounded synthetic comparison and publish fresh, versioned artifacts."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("Invalid run identifier")
    output = (Path(output_dir) / run_id).resolve()
    if any(part.casefold() == "final_holdout" for part in output.parts):
        raise ValueError("Output must be outside the sealed partition")
    if not 1 <= max_unique <= max_attempts <= 64 or not 1 <= bars <= 3000:
        raise ValueError("Synthetic limits require 1 <= unique <= attempts <= 64 and at most 3000 bars")
    if gap < LABEL_MATURITY_BARS:
        raise ValueError("Purge gap must cover both label-maturity bars")
    cost_rate = cost_rate_from_percent(commission, slippage)
    frame, fold = _development_frame(make_synthetic_ohlcv(data_seed, bars), gap)
    csv = frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    def iso_time(index):
        return datetime.fromtimestamp(int(frame.time.iloc[index]), timezone.utc).isoformat()

    def boundary(first, last):
        return {"first": iso_time(first), "last": iso_time(last)}

    manifest = {
        "protocol": PROTOCOL_VERSION, "run_id": run_id, "output_dir": str(output), **artifact_versions(),
        **code_version(), "runner_sha256": sha256(Path(__file__)),
        "dependencies": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "torch": str(torch.__version__), "device": "cpu",
                         "machine": platform.machine(), "torch_threads": torch.get_num_threads()},
        "data": {"source": "seeded_synthetic_daily_fixture", "file": "synthetic_ohlcv.csv",
                 "sha256": hashlib.sha256(csv).hexdigest(), "symbol": SYMBOL, "timeframe": "D1",
                 "bars": bars, "role": "train_validation", "sealed_cutoff": DEFAULT_HOLDOUT_START},
        "fold": {**fold, "label_maturity_bars": LABEL_MATURITY_BARS,
                 "label": "log(open[t+2] / open[t+1])", "execution": "Close[t] -> Open[t+1]",
                 "train_signals": boundary(fold["train_start"], fold["train_end"] - 1),
                 "train_label_last_open": iso_time(fold["train_end"] + 1),
                 "validation_signals": boundary(fold["val_start"], fold["val_end"] - 1),
                 "validation_execution_opens": boundary(fold["val_start"] + 1, fold["val_end"] + 1)},
        "features": {"ordered_names": FORMULA_VOCAB.feature_names,
                     "feature_normalization_window": MT5FeatureEngineer._NORM_WINDOW,
                     "vm_normalization_window": StackVM.NORMALIZATION_WINDOW,
                     "raw_warmup_bars": fold["train_start"], "dtype": "float32"},
        "methods": {
            "cash": "flat", "buy_and_hold": "fully invested after opening fill",
            "momentum_20": "long if close[t] > close[t-20], else cash",
            "mean_reversion_sma_20": "long if close[t] < mean(close[t-19:t+1]), else cash",
            "random_formula_search": "uniform draw over legal tokens at each step",
        },
        "seeds": {"fixture": data_seed, "random_proposals": proposal_seed},
        "grammar": {"fixed_length": ModelConfig.MAX_FORMULA_LEN,
                    "stack_and_infection_constraints": "ConstrainedSampler.valid_mask",
                    "final_stack_depth": 1, "operator_names": FORMULA_VOCAB.operator_names},
        "budget": {"max_attempts": max_attempts, "max_unique_train_evaluations": max_unique,
                   "validation_policy": "one account per unique successful Training evaluation"},
        "costs": {"commission_percent": commission, "slippage_percent": slippage,
                  "decimal_rate_single_side": cost_rate},
        "positions": {"symbolic_allow_short": allow_short, "classical_allow_short": False,
                      "symbolic_min_exposure": Config.MIN_TRADE_EXPOSURE,
                      "starts_from_cash": True, "terminal_liquidation": "last_validation_open",
                      "cash_interest_dividends_borrow": "absent"},
        "training_proxy": {"reward_mode": ModelConfig.REWARD_MODE,
                           "annualization": "estimated from Training execution opens only",
                           "correlation_reference_pool": "empty_for_standalone_candidate_scoring",
                           "reward_alpha": ModelConfig.REWARD_ALPHA,
                           "ic_threshold": ModelConfig.IC_GATE_THRESH,
                           "positive_ic_multiplier": ModelConfig.IC_GATE_MULT,
                           "negative_ic_multiplier": ModelConfig.IC_NEG_MULT},
        "entropy": {"unit": "nats", "floor_threshold": ModelConfig.ENTROPY_FLOOR_THRESH,
                    "floor_enabled": ModelConfig.ENTROPY_FLOOR, "floor_lambda": ModelConfig.ENTROPY_FLOOR_LAMBDA,
                    "known_legal_support": 2, "known_support_max_entropy": math.log(2)},
        "selection": "greatest net Validation account total return, earliest attempted formula breaks ties",
        "outputs": {"report": "comparison.json", "winner_if_available": "strategy.json",
                    "completion_receipt": "completed.json"},
    }
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = output / "manifest.json"
    write_json(manifest_path, manifest)
    with (output / manifest["data"]["file"]).open("xb") as stream:
        stream.write(csv)
    raw = {field: torch.from_numpy(frame[field].to_numpy(copy=True)).unsqueeze(0) for field in frame}
    source = RandomFormulaSource(proposal_seed, formula_sampler(StackVM()))
    report = _compare(raw, fold, source, rate=cost_rate, allow_short=allow_short,
                      max_attempts=max_attempts, max_unique=max_unique)
    manifest_digest = sha256(manifest_path)
    report.update(protocol=PROTOCOL_VERSION, run_id=run_id, manifest_sha256=manifest_digest, **artifact_versions())
    report_path = output / "comparison.json"
    write_json(report_path, report)
    winner = report["symbolic"]["champion"]
    strategy_digest = None
    if winner is not None:
        strategy_path = output / "strategy.json"
        strategy = verify_strategy_artifact({
            **artifact_versions(), "protocol": PROTOCOL_VERSION, "symbol": SYMBOL, "timeframe": "D1",
            "method": source.name, "formula": winner["formula"], "training_reward": winner["training_reward"],
            "validation": winner["validation"], "manifest_sha256": manifest_digest, "run_id": run_id,
        })
        write_json(strategy_path, strategy)
        strategy_digest = sha256(strategy_path)
    write_json(output / "completed.json", {
        **artifact_versions(), "protocol": PROTOCOL_VERSION, "run_id": run_id,
        "manifest_sha256": manifest_digest, "comparison_sha256": sha256(report_path),
        "strategy_sha256": strategy_digest,
    })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--data-seed", type=int, default=416)
    parser.add_argument("--proposal-seed", type=int, default=42)
    parser.add_argument("--bars", type=int, default=1000)
    parser.add_argument("--gap", type=int, default=ModelConfig.WF_GAP)
    parser.add_argument("--max-attempts", type=int, default=16)
    parser.add_argument("--max-unique", type=int, default=12)
    parser.add_argument("--commission", type=float, default=.02)
    parser.add_argument("--slippage", type=float, default=.01)
    parser.add_argument("--allow-short", action="store_true")
    args = parser.parse_args()
    run_synthetic(**vars(args))
    print(args.output_dir / args.run_id / "comparison.json")


if __name__ == "__main__":
    main()
