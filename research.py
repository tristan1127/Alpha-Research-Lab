"""Offline experiment CLI: split -> small from-scratch train -> one final evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from data_pipeline.parquet_manager import ParquetDataManager, _reject_sealed_holdout, parse_parquet_filename
from data_pipeline.validation import DEFAULT_HOLDOUT_START, validate_ohlcv, utc_timestamp, training_fold
from backtest_viz.metrics import cost_rate_from_percent, performance_metrics

ROOT = Path(__file__).resolve().parent
PROTOCOL = "offline_research_v1"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_version():
    files = [ROOT / name for name in ("research.py", "tools/run_backtest.py", "config.py", "strategy_manager/signal.py")]
    for folder in ("model_core", "data_pipeline", "backtest_viz"):
        files.extend((ROOT / folder).glob("*.py"))
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return {"git_commit": commit, "code_sha256": digest.hexdigest()}


def write_json(path, value):
    with open(path, "x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare_split(data_file, experiment, *, holdout_start=DEFAULT_HOLDOUT_START,
                  time_repair="none", commission=.02, slippage=.01,
                  allow_short=False, prior_exposure="unknown"):
    source, experiment = Path(data_file).resolve(), Path(experiment).resolve()
    symbol, timeframe = parse_parquet_filename(source)
    _reject_sealed_holdout(source)
    source_hash = sha256(source)
    df = pd.read_parquet(source)
    if time_repair == "daily-seconds-div1000":
        # Explicit recovery of floor(UTC-midnight Unix seconds / 1000).
        # This is valid only for daily dates, never for intraday observations.
        if timeframe != "D1" or "time" not in df:
            raise ValueError("Daily timestamp recovery requires a D1 file with time")
        t = df.time.to_numpy(dtype=float)
        restored = np.ceil(t * 1000 / 86400) * 86400
        if (not np.isfinite(t).all() or (t != np.floor(t)).any()
                or (restored - t * 1000 >= 1000).any()):
            raise ValueError("Input does not match truncated daily seconds/1000")
        df["time"] = restored.astype("int64")
    elif time_repair != "none":
        raise ValueError("Unknown timestamp repair")
    df = validate_ohlcv(df)
    cutoff = utc_timestamp(holdout_start)
    train, holdout = df[df.time < cutoff], df[df.time >= cutoff]
    fold = training_fold(len(train))
    if len(holdout) < 2:
        raise ValueError("Final Holdout needs at least two execution opens")
    cost = cost_rate_from_percent(commission, slippage)
    sidecar = source.with_suffix(".manifest.json")
    source_metadata = read_json(sidecar) if sidecar.exists() else {"source": "unknown", "adjustment": "unknown"}
    experiment.mkdir(parents=True, exist_ok=False)
    partitions = {}
    for role, frame in (("train_validation", train), ("final_holdout", holdout)):
        directory = experiment / role
        directory.mkdir()
        path = directory / f"{symbol}_{timeframe}.parquet"
        frame.to_parquet(path, index=False)
        write_json(path.with_suffix(".manifest.json"),
                   {"role": role, "protocol": PROTOCOL, "source_metadata": source_metadata})
        partitions[role] = {"path": str(path.relative_to(experiment)), "sha256": sha256(path),
                            "bars": len(frame), "first_time": int(frame.time.iloc[0]),
                            "last_time": int(frame.time.iloc[-1])}
    gaps = np.diff(df.time.to_numpy())
    manifest = {
        "protocol": PROTOCOL, "created_at": now(), **code_version(),
        "source_file": str(source), "source_sha256": source_hash,
        "source_metadata": source_metadata, "timestamp_repair": time_repair,
        "symbol": symbol, "timeframe": timeframe, "holdout_start": holdout_start,
        "prior_holdout_exposure": prior_exposure, "partitions": partitions,
        "train_validation_fold": fold,
        "costs": {"commission_percent": commission, "slippage_percent": slippage, "decimal_rate": cost},
        "allow_short": allow_short, "baselines": "long_only_buy_hold_momentum20_cash",
        "gaps": {"max_seconds": int(gaps.max()), "over_3_median": int((gaps > 3 * np.median(gaps)).sum())},
        "warnings": ["Price adjustment, dividends and splits are unverified; not verified total return.",
                     "Calendar gaps are reported, never filled; exchange calendar is not modeled.",
                     "Prior demo use of this holdout prevents claiming a pristine independent test."],
    }
    write_json(experiment / "manifest.json", manifest)
    return manifest


def checked_partition(experiment, manifest, role):
    item = manifest["partitions"][role]
    path = (experiment / item["path"]).resolve()
    if not path.is_relative_to(experiment):
        raise ValueError(f"Invalid {role} partition path")
    if role == "train_validation":
        if path.parent != experiment / role:
            raise ValueError("Development partition must be inside train_validation/")
        sidecar = read_json(path.with_suffix(".manifest.json"))
        if sidecar.get("role") != role or sidecar.get("protocol") != manifest["protocol"]:
            raise ValueError("Invalid development partition role or protocol")
    if sha256(path) != item["sha256"]:
        raise ValueError(f"Changed or invalid {role} partition")
    return path


def train_experiment(experiment, *, from_scratch=False, steps=20, batch_size=32, seed=42,
                     comparison_run=False):
    if not from_scratch:
        raise ValueError("Research requires --from-scratch; legacy strategies/checkpoints are not eligible")
    permitted_steps = steps in (100, 500) if comparison_run else 1 <= steps <= 20
    if not permitted_steps or not 2 <= batch_size <= 32:
        raise ValueError("Smoke: 1..20 steps; explicit --comparison-run: 100 or 500 steps; batch-size 2..32")
    experiment = Path(experiment).resolve()
    manifest = read_json(experiment / "manifest.json")
    if manifest["protocol"] != PROTOCOL or (experiment / "final_evaluation.json").exists():
        raise ValueError("Invalid protocol or Final Holdout already consumed")
    # Deliberately do not open/hash/load the holdout partition during training.
    path = checked_partition(experiment, manifest, "train_validation")
    manager = ParquetDataManager(path, role="train_validation")
    manager.load()
    from data_pipeline.validation import assert_training_only
    assert_training_only(manager, manifest["holdout_start"])
    from model_core.engine import AlphaEngine
    from model_core.config import ModelConfig
    from model_core.vocab import artifact_versions

    run = experiment / "training"
    run.mkdir(exist_ok=False)  # One frozen search per experiment; no overwrites/resume.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    ModelConfig.TRAIN_STEPS, ModelConfig.BATCH_SIZE = steps, batch_size
    ModelConfig.DEVICE = torch.device("cpu")
    ModelConfig.PARALLEL_EVAL = False
    ModelConfig.REWARD_MODE = "ftmo"
    config = {k: str(v) if isinstance(v, torch.device) else v
              for k, v in vars(ModelConfig).items() if k.isupper()}
    receipt = {"protocol": PROTOCOL, "started_at": now(), **code_version(),
               "manifest_sha256": sha256(experiment / "manifest.json"),
               "seed": seed, "comparison_run": comparison_run,
               "config": config, "costs": manifest["costs"],
               "allow_short": manifest["allow_short"], **artifact_versions(),
               "train_validation_fold": training_fold(manager.raw_dict["open"].shape[1], ModelConfig.WF_GAP)}
    write_json(run / "run_config.json", receipt)
    previous = Path.cwd()
    try:
        os.chdir(run)  # All legacy engine strategy/checkpoint/history writes stay here.
        engine = AlphaEngine(manager, target_symbol=manifest["symbol"], holdout_start=manifest["holdout_start"])
        engine.bt.cost_rate = manifest["costs"]["decimal_rate"]
        engine.bt.allow_short = manifest["allow_short"]
        engine.train(end_step=steps)
        if engine.best_formula is None:
            raise ValueError("Smoke search produced no valid champion; no Final Holdout evaluation is allowed")
        strategy = {"protocol": PROTOCOL, "formula": engine.best_formula,
                    "best_validation_score": engine.best_score, **artifact_versions(),
                    "symbol": manifest["symbol"], "data_file": str(path)}
        write_json(run / "frozen_strategy.json", strategy)
        receipt.update({"completed_at": now(), "strategy_sha256": sha256(run / "frozen_strategy.json"),
                        "run_config_sha256": sha256(run / "run_config.json")})
        write_json(run / "completed.json", receipt)
    finally:
        os.chdir(previous)
    return receipt


def checked_run(experiment):
    """Verify the frozen candidate before either development or final reporting."""
    manifest = read_json(experiment / "manifest.json")
    run = experiment / "training"
    receipt = read_json(run / "completed.json")
    strategy = read_json(run / "frozen_strategy.json")
    config_path = run / "run_config.json"
    from model_core.vocab import verify_artifact_versions, verify_strategy_artifact
    verify_artifact_versions(receipt)
    strategy = verify_strategy_artifact(strategy)
    if (receipt["protocol"] != PROTOCOL or strategy["protocol"] != PROTOCOL
            or receipt["strategy_sha256"] != sha256(run / "frozen_strategy.json")
            or receipt["manifest_sha256"] != sha256(experiment / "manifest.json")
            or receipt["run_config_sha256"] != sha256(config_path)
            or receipt["code_sha256"] != code_version()["code_sha256"]):
        raise ValueError("Frozen strategy, protocol, code or configuration changed after training")
    verify_artifact_versions(read_json(config_path))
    return manifest, receipt, strategy


def validation_evaluate(experiment):
    experiment = Path(experiment).resolve()
    if (experiment / "final_evaluation.json").exists():
        raise ValueError("Final Holdout already consumed; development is frozen")
    manifest, receipt, strategy = checked_run(experiment)
    # This path never opens/hashes the holdout partition, even for validation checks.
    train = validate_ohlcv(pd.read_parquet(checked_partition(experiment, manifest, "train_validation")))
    if (train.time >= utc_timestamp(manifest["holdout_start"])).any():
        raise ValueError("Development partition contains Final Holdout")
    fold = receipt["train_validation_fold"]
    # First validation signal is close[val_start], filled at open[val_start+1].
    return account_report(experiment / "validation", train, fold["val_start"] + 1,
                          "Validation", manifest, strategy, receipt)


def final_evaluate(experiment, *, explicit=False):
    if not explicit:
        raise ValueError("Final Holdout requires the explicit --final-evaluate flag")
    experiment = Path(experiment).resolve()
    manifest, receipt, strategy = checked_run(experiment)
    # Exclusive, permanent receipt: also blocks retries after a partial/failed evaluation.
    ledger = experiment / "final_evaluation.json"
    write_json(ledger, {"status": "consumed", "started_at": now(),
                        "strategy_sha256": receipt["strategy_sha256"]})
    train = validate_ohlcv(pd.read_parquet(checked_partition(experiment, manifest, "train_validation")))
    holdout = validate_ohlcv(pd.read_parquet(checked_partition(experiment, manifest, "final_holdout")))
    cutoff = utc_timestamp(manifest["holdout_start"])
    if (train.time >= cutoff).any() or (holdout.time < cutoff).any():
        raise ValueError("Partition violates the frozen date boundary")
    # Full past context preserves cumulative/recursive features; only holdout opens earn returns.
    frame = validate_ohlcv(pd.concat([train, holdout], ignore_index=True))
    return account_report(experiment / "final", frame, len(train),
                          "Final Holdout", manifest, strategy, receipt)


def account_report(output, frame, start_bar, role, manifest, strategy, receipt):
    """Same cash ledger and baselines for either explicitly bounded evaluation."""
    output.mkdir(exist_ok=False)
    raw = {k: torch.tensor(frame[k].to_numpy()).unsqueeze(0) for k in frame}
    from model_core.features import MT5FeatureEngineer
    from model_core.backtest import estimate_periods_per_year
    from model_core.vocab import artifact_versions
    from backtest_viz.engine import BacktestEngine
    from tools.run_backtest import export_equity_json, plot_equity_curves
    features = MT5FeatureEngineer.compute_features({k: v.float() if k != "time" else v for k, v in raw.items()})
    ppy = estimate_periods_per_year(raw["time"][:, start_bar:])
    engine = BacktestEngine(strategy["formula"], manifest["costs"]["decimal_rate"], ppy)
    symbol = manifest["symbol"]
    result = engine.run(raw, features, [symbol], start_bar=start_bar, allow_short=manifest["allow_short"])[0]
    baselines = engine.run_baselines(raw, [symbol], start_bar=start_bar)[symbol]
    accounts = {"strategy": result, **baselines}
    report = {"evaluation_role": role, "protocol": PROTOCOL,
              "strategy_sha256": receipt["strategy_sha256"],
              "run_config_sha256": receipt["run_config_sha256"],
              "code_sha256": receipt["code_sha256"],
              **{name: strategy[name] for name in artifact_versions()},
              "prior_holdout_exposure": manifest["prior_holdout_exposure"],
              "assumptions": {"strategy_shorting": manifest["allow_short"], "baselines": "long_only",
                              "borrow_interest_dividend_cashflows": "not modeled"},
              "costs": manifest["costs"], "warnings": manifest["warnings"],
              "first_time": int(result.times[0]), "last_time": int(result.times[-1]),
              "metrics": {name: {**performance_metrics(r.pnl, r.times, ppy),
                                  "n_trades": r.n_trades, "win_rate": r.win_rate,
                                  "profit_loss_ratio": r.profit_loss_ratio,
                                  "transaction_costs": float(r.transaction_costs.sum())}
                          for name, r in accounts.items()}}
    write_json(output / "report.json", report)
    # Export baselines as independent comparison accounts; do not mix them into a portfolio.
    for name, r in accounts.items():
        directory = output / name
        directory.mkdir()
        data = {symbol: {"pnl": r.pnl, "cum_pnl": r.cum_pnl, "total_return": r.total_return,
                         "sharpe": r.sharpe, "sortino": r.sortino, "profit_loss_ratio": r.profit_loss_ratio}}
        export_equity_json(data, str(directory), r.times, periods_per_year=ppy)
        plot_equity_curves(data, str(directory), r.times, periods_per_year=ppy)
    write_json(output / "completed.json", {"completed_at": now(), "report_sha256": sha256(output / "report.json")})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split")
    split.add_argument("--data-file", required=True)
    split.add_argument("--experiment", required=True)
    split.add_argument("--holdout-start", default=DEFAULT_HOLDOUT_START)
    split.add_argument("--time-repair", choices=["none", "daily-seconds-div1000"], default="none")
    split.add_argument("--commission", type=float, default=.02)
    split.add_argument("--slippage", type=float, default=.01)
    split.add_argument("--allow-short", action="store_true")
    split.add_argument("--prior-exposure", choices=["unknown", "demo_exposed", "not_previously_used"], default="unknown")
    train = commands.add_parser("train")
    train.add_argument("--experiment", required=True)
    train.add_argument("--from-scratch", action="store_true")
    train.add_argument("--steps", type=int, default=20)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--comparison-run", action="store_true",
                       help="Explicitly permit a pre-planned 100/500-step development comparison; never evaluates holdout")
    validation = commands.add_parser("validate", help="Report the fixed Validation interval without opening Final Holdout")
    validation.add_argument("--experiment", required=True)
    final = commands.add_parser("evaluate")
    final.add_argument("--experiment", required=True)
    final.add_argument("--final-evaluate", action="store_true")
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "split":
        result = prepare_split(**args)
        print(json.dumps({"partitions": result["partitions"], "warnings": result["warnings"]}, indent=2))
    elif command == "train":
        train_experiment(**args)
        print("Training complete. Use validate for development; Final Holdout remains sealed.")
    elif command == "validate":
        print(json.dumps(validation_evaluate(**args), indent=2))
    else:
        args["explicit"] = args.pop("final_evaluate")
        print(json.dumps(final_evaluate(**args), indent=2))


if __name__ == "__main__":
    main()
