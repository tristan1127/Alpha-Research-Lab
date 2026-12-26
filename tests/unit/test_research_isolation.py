import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from data_pipeline.parquet_manager import ParquetDataManager
from data_pipeline.validation import validate_ohlcv, training_fold, assert_training_only, utc_timestamp
from research import prepare_split, sha256, final_evaluate


def frame(bars=1200):
    dates = pd.bdate_range(end="2024-06-28", periods=bars, tz="UTC")
    rng = np.random.default_rng(123)
    p = np.exp(np.cumsum(rng.normal(.0003, .01, bars))) * 100
    return pd.DataFrame({"time": [int(d.timestamp()) for d in dates], "open": p,
                         "high": p * 1.02, "low": p * .98, "close": p * 1.001,
                         "volume": rng.uniform(1000, 2000, bars)})


@pytest.mark.parametrize("dirty", ["duplicate", "unsorted", "nan", "infinity", "ohlc", "zero_price", "negative_volume", "milliseconds", "small_time", "multiple_symbols"])
def test_reject_dirty_data(dirty):
    df = frame(4)
    if dirty == "duplicate": df.loc[1, "time"] = df.loc[0, "time"]
    if dirty == "unsorted": df = df.iloc[::-1]
    if dirty == "nan": df.loc[1, "close"] = np.nan
    if dirty == "infinity": df.loc[1, "volume"] = np.inf
    if dirty == "ohlc": df.loc[1, "high"] = 1
    if dirty == "zero_price": df.loc[1, "low"] = 0
    if dirty == "negative_volume": df.loc[1, "volume"] = -1
    if dirty == "milliseconds": df.time *= 1000
    if dirty == "small_time": df.time //= 1000
    if dirty == "multiple_symbols": df["symbol"] = ["A", "B", "A", "A"]
    with pytest.raises(ValueError): validate_ohlcv(df)


def test_split_and_label_boundary_no_original_mutation(tmp_path):
    source = tmp_path / "TEST_D1.parquet"
    df = frame()
    df.to_parquet(source)
    original = sha256(source)
    experiment = tmp_path / "experiment"
    manifest = prepare_split(source, experiment)
    train_path = experiment / manifest["partitions"]["train_validation"]["path"]
    manager = ParquetDataManager(train_path, role="train_validation")
    manager.load()
    assert_training_only(manager)
    assert (manager.raw_dict["time"] < utc_timestamp("2024-01-01")).all()
    assert not manager.target_ret[:, -2:].any()
    f = training_fold(manager.raw_dict["time"].shape[1])
    assert f["train_end"] - 1 + 2 < f["val_start"]
    assert f["val_end"] - 1 + 2 < manager.target_ret.shape[1]
    assert sha256(source) == original
    sealed = experiment / manifest["partitions"]["final_holdout"]["path"]
    with pytest.raises(ValueError, match="Sealed Final Holdout"):
        ParquetDataManager(sealed).load()
    with pytest.raises(FileExistsError): prepare_split(source, experiment)
    with pytest.raises(ValueError): final_evaluate(experiment)


def test_holdout_rejected_before_features_or_gradient(tmp_path):
    source = tmp_path / "TEST_D1.parquet"
    frame().to_parquet(source)
    manager = ParquetDataManager(source)
    manager.load()
    from model_core.engine import AlphaEngine
    # No model construction is needed: guard must be the first train action.
    engine = object.__new__(AlphaEngine)
    engine.data_manager = manager
    engine.holdout_start = "2024-01-01"
    with pytest.raises(ValueError, match="Final Holdout"):
        engine.train(end_step=1)
    manager.role = "final_holdout"
    with pytest.raises(ValueError, match="Final Holdout"):
        assert_training_only(manager)


def test_explicit_daily_timestamp_recovery(tmp_path):
    source = tmp_path / "TEST_D1.parquet"
    df = frame()
    correct = df.time.copy()
    df.time //= 1000
    df.to_parquet(source)
    with pytest.raises(ValueError, match="Unix seconds"):
        prepare_split(source, tmp_path / "bad")
    m = prepare_split(source, tmp_path / "good", time_repair="daily-seconds-div1000")
    train = pd.read_parquet(tmp_path / "good" / m["partitions"]["train_validation"]["path"])
    np.testing.assert_array_equal(train.time, correct.iloc[:len(train)])


def test_synthetic_generator_uses_unix_seconds():
    from scripts.make_synthetic_parquet import generate
    data = validate_ohlcv(generate(300))
    assert data.time.iloc[0] == utc_timestamp("2023-01-01")
    assert (np.diff(data.time) == 3600).all()


def test_comparison_budget_requires_explicit_flag(tmp_path):
    from research import train_experiment
    for steps in (100, 500, 9000):
        with pytest.raises(ValueError, match="Smoke"):
            train_experiment(tmp_path, from_scratch=True, steps=steps)
    with pytest.raises(ValueError, match="Smoke"):
        train_experiment(tmp_path, from_scratch=True, steps=9000, comparison_run=True)
    # The allowed comparison passes the budget guard, then fails on missing protocol.
    with pytest.raises(FileNotFoundError):
        train_experiment(tmp_path, from_scratch=True, steps=100, comparison_run=True)


def test_ordinary_backtest_cannot_expose_unsealed_holdout(tmp_path):
    from model_core.vocab import artifact_versions

    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "SMOKE_D1.parquet"
    frame().to_parquet(source)
    strategy = tmp_path / "strategy.json"
    strategy.write_text(json.dumps({"symbol": "SMOKE", "formula": [0], **artifact_versions()}))
    output = tmp_path / "results"
    result = subprocess.run([sys.executable, str(root / "tools/run_backtest.py"),
                             "--data-file", str(source), "--strategy-file", str(strategy),
                             "--output-dir", str(output)], cwd=tmp_path,
                            text=True, capture_output=True, timeout=30)
    assert result.returncode != 0
    assert "Final Holdout" in result.stderr
    assert not output.exists()


def test_web_entry_preserves_existing_training_history(tmp_path, monkeypatch):
    from tools.train_file import train_from_file
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "TEST_D1.parquet"
    data = frame()
    data[data.time < utc_timestamp("2024-01-01")].to_parquet(source)
    history = tmp_path / "training_history_TEST.json"
    history.write_text('{"preserve": true}')
    with pytest.raises(ValueError, match="Existing artifacts are protected"):
        train_from_file(str(source), from_scratch=True)
    assert history.read_text() == '{"preserve": true}'


def test_ic_already_forward_and_fold_entry_cost():
    from model_core.engine import AlphaEngine
    from model_core.backtest import MT5Backtest
    x = torch.tensor([[1., -1.] * 50])
    assert AlphaEngine._compute_ic(x, x * .01)[0].item() > .99
    bt = MT5Backtest(cost_rate=.01)
    assert bt._ts_ic_stability(x, x * .01) > 0
    captured = []
    bt._multi_objective = lambda f, r, pnl, p, eval_bars: captured.append(pnl.clone()) or torch.tensor(0.)
    bt.evaluate_fold(x.abs() * 10, torch.zeros_like(x), 0, 40, 60, 100)
    assert captured[0][0, 0] == pytest.approx(-.01)
    assert captured[1][0, 0] == pytest.approx(-.01)
    assert captured[1].sum() == pytest.approx(-.01)
    bt.allow_short = False
    assert not bt.positions(-torch.ones_like(x)).any()


def test_stooq_import_and_html_rejection(tmp_path):
    from scripts.import_stooq_csv import convert
    csv = tmp_path / "spy.csv"
    csv.write_text("Date,Open,High,Low,Close,Volume\n2024-01-03,100,110,90,105,1000\n2024-01-02,99,105,95,100,900\n")
    out = tmp_path / "SPY_D1.parquet"
    manifest = convert(csv, out, "SPY")
    assert manifest["bars"] == 2 and manifest["adjustment"] == "unknown"
    assert pd.read_parquet(out).time.iloc[0] == utc_timestamp("2024-01-02")
    with pytest.raises(FileExistsError): convert(csv, out, "SPY")
    csv.write_text("<!doctype html><html>Verify you are human</html>")
    with pytest.raises(ValueError, match="HTML"):
        convert(csv, tmp_path / "NEW_D1.parquet", "NEW")


def test_small_offline_cli_end_to_end(tmp_path):
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "SMOKE_D1.parquet"
    frame().to_parquet(source)
    experiment = tmp_path / "experiment"
    env = {**os.environ, "MPLCONFIGDIR": str(tmp_path / "matplotlib"), "OMP_NUM_THREADS": "2"}

    def cli(*args, expected=0):
        result = subprocess.run([sys.executable, str(root / "research.py"), *args],
                                cwd=tmp_path, env=env, text=True, capture_output=True, timeout=180)
        assert (result.returncode == 0) == (expected == 0), result.stdout[-2000:] + result.stderr[-2000:]
        return result

    cli("split", "--data-file", str(source), "--experiment", str(experiment))
    m = json.loads((experiment / "manifest.json").read_text())
    holdout = experiment / m["partitions"]["final_holdout"]["path"]
    hidden = holdout.with_suffix(".hidden")
    holdout.rename(hidden)  # Training must succeed while holdout is physically unavailable.
    cli("train", "--experiment", str(experiment), "--from-scratch", "--steps", "2", "--batch-size", "8")
    cli("validate", "--experiment", str(experiment))
    validation = json.loads((experiment / "validation/report.json").read_text())
    development = pd.read_parquet(experiment / m["partitions"]["train_validation"]["path"])
    assert validation["evaluation_role"] == "Validation"
    assert validation["first_time"] == int(development.time.iloc[m["train_validation_fold"]["val_start"] + 1])
    assert validation["last_time"] == int(development.time.iloc[-1]) < utc_timestamp("2024-01-01")
    assert set(validation["metrics"]) == {"strategy", "buy_hold", "momentum_20", "zero_position"}
    assert not (experiment / "final_evaluation.json").exists()
    hidden.rename(holdout)
    frozen = experiment / "training/frozen_strategy.json"
    original = frozen.read_bytes()
    tampered = json.loads(original)
    tampered["formula"] = [0] if tampered["formula"] != [0] else [1]
    frozen.write_text(json.dumps(tampered))
    refused = cli("evaluate", "--experiment", str(experiment), "--final-evaluate", expected=1)
    assert "Frozen strategy" in refused.stderr
    assert not (experiment / "final_evaluation.json").exists()
    frozen.write_bytes(original)
    cli("evaluate", "--experiment", str(experiment), expected=1)
    cli("evaluate", "--experiment", str(experiment), "--final-evaluate")
    report = json.loads((experiment / "final/report.json").read_text())
    assert report["first_time"] >= utc_timestamp("2024-01-01")
    assert set(report["metrics"]) == {"strategy", "buy_hold", "momentum_20", "zero_position"}
    assert report["metrics"]["zero_position"]["total_return"] == 0
    cli("evaluate", "--experiment", str(experiment), "--final-evaluate", expected=1)
    cli("train", "--experiment", str(experiment), "--from-scratch", expected=1)
    cli("validate", "--experiment", str(experiment), expected=1)
    assert not (tmp_path / "strategies").exists()
    assert not (tmp_path / "checkpoints").exists()
