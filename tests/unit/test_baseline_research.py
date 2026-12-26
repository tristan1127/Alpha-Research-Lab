"""Offline verification of the single-instrument B2-A protocol."""
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from studies import baseline_research as baseline
from backtest_viz.engine import BacktestEngine
from data_pipeline.data_manager import MT5DataManager
from data_pipeline.validation import DEFAULT_HOLDOUT_START, utc_timestamp
from model_core.backtest import MT5Backtest
from model_core.config import ModelConfig
from model_core.engine import AlphaEngine
from model_core.vm import StackVM
from model_core.vocab import FORMULA_VOCAB, artifact_versions, load_strategy_file, load_versioned_checkpoint
from research import sha256


def _bundle():
    frame, fold = baseline._development_frame(baseline.make_synthetic_ohlcv(416, 1000), gap=20)
    return {k: torch.from_numpy(frame[k].to_numpy(copy=True))[None, :] for k in frame}, fold


def _proposal(*names):
    return baseline.Proposal(tuple(FORMULA_VOCAB.token_names.index(name) for name in names))


class ScriptedSource:
    name = "synthetic_policy_adapter"

    def __init__(self, proposals):
        self.proposals = iter(proposals)
        self.feedback = []

    def propose(self):
        return next(self.proposals, None)

    def observe(self, feedback):
        self.feedback.append(feedback)


def _run(raw, fold, source, *, max_attempts=4, max_unique=3):
    return baseline._compare(raw, fold, source, rate=.0003, allow_short=False,
                             max_attempts=max_attempts, max_unique=max_unique)


def test_classical_prefix_and_fixed_signals():
    close = np.r_[np.arange(100., 120.), 80., 130., 90.]
    weights = baseline.classical_weights(close)
    np.testing.assert_array_equal(weights["cash"], np.zeros(len(close)))
    np.testing.assert_array_equal(weights["buy_and_hold"], np.ones(len(close)))
    np.testing.assert_array_equal(weights["momentum_20"][-3:], [0, 1, 0])
    np.testing.assert_array_equal(weights["mean_reversion_sma_20"][-3:], [1, 0, 1])
    changed = close.copy()
    changed[-1] = 1000.
    for name, vector in weights.items():
        np.testing.assert_array_equal(vector[:-1], baseline.classical_weights(changed)[name][:-1])
        np.testing.assert_array_equal(vector[:20], baseline.classical_weights(close[:20])[name])
    assert not weights["momentum_20"][:20].any()
    assert not weights["mean_reversion_sma_20"][:19].any()
    assert baseline.classical_weights(np.full(25, 90.))["mean_reversion_sma_20"].sum() == 0.


def test_close_signal_open_fills_log_targets_and_notional_costs():
    prices = torch.tensor([500., 100., 120., 90., 99.], dtype=torch.float64)
    close = torch.tensor([101., 120., 90., 95., 100.], dtype=torch.float64)
    raw = {"open": prices, "close": close, "high": torch.maximum(prices, close),
           "low": torch.minimum(prices, close), "volume": torch.ones_like(prices),
           "time": torch.arange(5) * 86400 + 1262304000}
    targets = MT5DataManager._compute_target_ret(prices[None, :])
    torch.testing.assert_close(targets[0], torch.tensor([math.log(1.2), math.log(.75), math.log(1.1), 0., 0.]))
    ledger = BacktestEngine([], .01)
    weights = np.array([1., 1., 0., 1., 1.])
    result = ledger._backtest_symbol("SYNTH", raw, close * 0, target_weights=weights,
                                     start_bar=1, end_bar=5, allow_short=False)
    units = (1 / 1.01) / 100
    exit_value = units * 90 * .99
    assert [(t.entry_price, t.exit_price) for t in result.trades] == [(100., 90.)]
    np.testing.assert_allclose(result.equity, [units * 100, units * 120, exit_value, exit_value])
    np.testing.assert_array_equal(result.position, [1., 1., 0., 0.])
    metrics = baseline._account_metrics(result)
    assert metrics["turnover"] == pytest.approx(units * 190)
    assert metrics["total_transaction_costs"] == pytest.approx(units * 190 * .01)
    assert metrics["n_trades"] == 1
    assert metrics["position_exposure"] == pytest.approx(2 / 3)
    assert metrics["total_return"] == pytest.approx(exit_value - 1)
    assert metrics["first_execution_time"] == raw["time"][1].item()
    assert metrics["last_execution_time"] == raw["time"][4].item()


@pytest.mark.parametrize("rate", [0., .0017])
def test_equivalent_symbolic_and_direct_targets_use_identical_ledger(rate):
    full, _ = _bundle()
    raw = {key: value[0, :30] for key, value in full.items()}
    factor = torch.linspace(-2, 2, 30)
    target = MT5Backtest(rate, allow_short=False).positions(factor)
    engine = BacktestEngine([], rate)
    from_factor = engine._backtest_symbol("SYNTH", raw, factor, start_bar=4, allow_short=False)
    from_target = engine._backtest_symbol("SYNTH", raw, factor, start_bar=4,
                                          allow_short=False, target_weights=target.numpy())
    for field in ("pnl", "equity", "cash", "units", "transaction_costs", "position"):
        np.testing.assert_array_equal(getattr(from_factor, field), getattr(from_target, field))
    assert baseline._account_metrics(from_factor) == baseline._account_metrics(from_target)
    metrics = baseline._account_metrics(from_target)
    assert metrics["total_transaction_costs"] == pytest.approx(metrics["turnover"] * rate)
    assert from_target.position[-1] == from_target.units[-1] == 0.


def test_seed_and_entropy_use_the_existing_legal_masks():
    sampler = baseline.formula_sampler(StackVM())
    first = baseline.RandomFormulaSource(42, sampler)
    again = baseline.RandomFormulaSource(42, sampler)
    other = baseline.RandomFormulaSource(7, sampler)
    proposals = [first.propose() for _ in range(6)]
    assert proposals == [again.propose() for _ in range(6)]
    assert proposals != [other.propose() for _ in range(6)]
    for proposal in proposals:
        baseline._check_formula(proposal.tokens, sampler)
        assert len(proposal.entropy) == ModelConfig.MAX_FORMULA_LEN
        for point in proposal.entropy:
            assert point.raw_entropy == point.max_entropy == math.log(point.legal_token_count)

    mask = torch.tensor([True, False, True])
    uniform = baseline.TokenEntropy.from_logits(torch.tensor([0., 1e6, 0.]), mask)
    skewed = baseline.TokenEntropy.from_logits(torch.tensor([0., 1e6, 4.]), mask)
    assert uniform.legal_token_count == skewed.legal_token_count == 2
    assert skewed.raw_entropy < uniform.raw_entropy
    assert uniform.raw_entropy == pytest.approx(math.log(2))
    assert uniform.max_entropy == skewed.max_entropy < ModelConfig.ENTROPY_FLOOR_THRESH == 1.0


def test_budget_accounts_for_invalid_duplicates_failures_and_validation():
    raw, fold = _bundle()
    valid = baseline.RandomFormulaSource(42, baseline.formula_sampler(StackVM())).propose()
    invalid = baseline.Proposal((-1,) * ModelConfig.MAX_FORMULA_LEN)
    degenerate = _proposal("RET", "RET", "SUB", *["DELAY4"] * 5)
    source = ScriptedSource([invalid, valid, valid, degenerate, valid])
    report = _run(raw, fold, source, max_attempts=5, max_unique=2)["symbolic"]
    assert report["attempted"] == 4
    assert report["syntactically_valid"] == 3
    assert report["unique_syntactically_valid"] == report["unique_train_evaluated"] == 2
    assert report["unique_train_successful"] == report["training_failures"] == 1
    assert report["validation_evaluated"] == report["failed_evaluations"] == 1
    assert report["validation_failures"] == 0
    rows = report["attempts"]
    assert [row["status"] for row in rows] == ["invalid_syntax", "ok", "duplicate", "const"]
    assert rows[2]["duplicate_of"] == 2
    assert rows[1]["training_reward"] == rows[2]["training_reward"]
    assert rows[2]["training_eval_seconds"] is None
    assert [feedback.attempt for feedback in source.feedback] == [1, 2, 3, 4]
    assert all(not hasattr(feedback, "validation") for feedback in source.feedback)


def test_attempt_limit_applies_even_when_no_formula_is_legal():
    raw, fold = _bundle()
    invalid = baseline.Proposal((-1,) * ModelConfig.MAX_FORMULA_LEN)
    source = ScriptedSource([invalid] * 5)
    report = _run(raw, fold, source, max_attempts=2, max_unique=2)["symbolic"]
    assert report["attempted"] == 2
    assert report["unique_train_evaluated"] == report["validation_evaluated"] == 0
    assert report["champion"] is None


def test_validation_failure_counts_without_changing_training_feedback(monkeypatch):
    raw, fold = _bundle()
    original = BacktestEngine._backtest_symbol

    def fail_formula(self, *args, **kwargs):
        if "target_weights" not in kwargs:
            raise ValueError("synthetic account fault")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(BacktestEngine, "_backtest_symbol", fail_formula)
    candidate = baseline.RandomFormulaSource(42, baseline.formula_sampler(StackVM())).propose()
    source = ScriptedSource([candidate])
    report = _run(raw, fold, source, max_attempts=1, max_unique=1)["symbolic"]
    assert report["champion"] is None
    assert report["validation_evaluated"] == report["validation_failures"] == report["failed_evaluations"] == 1
    assert report["training_failures"] == 0
    assert report["attempts"][0]["validation_error"] == "synthetic account fault"
    assert source.feedback[0].status == "ok"
    assert math.isfinite(source.feedback[0].reward)


def test_validation_values_and_calendar_cannot_change_training_or_proposals(monkeypatch):
    raw, fold = _bundle()
    changed = {key: series.clone() for key, series in raw.items()}
    cut = fold["val_start"]
    for series in ("open", "high", "low", "close"):
        changed[series][:, cut:] *= torch.linspace(.6, 1.4, changed[series].shape[1] - cut)
    changed["time"][:, cut:] += torch.arange(changed["time"].shape[1] - cut) * 86400

    first = baseline.RandomFormulaSource(42, baseline.formula_sampler(StackVM())).propose()
    second = baseline.RandomFormulaSource(7, baseline.formula_sampler(StackVM())).propose()

    class FeedbackPolicy(ScriptedSource):
        def propose(self):
            if not self.feedback:
                return first
            return second if self.feedback[-1].reward > -1e6 else first

    original = baseline._features
    seen_shapes = []

    def capture(data):
        seen_shapes.append(data["time"].shape[1])
        return original(data)

    monkeypatch.setattr(baseline, "_features", capture)
    a, b = FeedbackPolicy([]), FeedbackPolicy([])
    reports = [_run(data, fold, source, max_attempts=2, max_unique=2)
               for data, source in ((raw, a), (changed, b))]
    assert seen_shapes == [fold["train_end"] + 2, raw["time"].shape[1]] * 2
    assert a.feedback == b.feedback
    one, two = (report["symbolic"] for report in reports)
    assert [r["formula"] for r in one["attempts"]] == [r["formula"] for r in two["attempts"]]
    assert one["champion"]["validation"] != two["champion"]["validation"]
    assert reports[0]["training_proxy_periods_per_year"] == reports[1]["training_proxy_periods_per_year"]


def test_training_only_path_matches_existing_fixed_fold_reward_and_prefix():
    raw, fold = _bundle()
    vm = StackVM()
    scorer = MT5Backtest(.0003, periods_per_year=365, allow_short=False)
    full_features = baseline._features(raw)
    latest_mature = fold["train_end"] + 2
    prefix = {key: value[:, :latest_mature] for key, value in raw.items()}
    sliced = baseline._features(prefix)
    expected = full_features[:, :, :latest_mature]
    # Different tensor lengths can change float32 reduction rounding on x86.
    torch.testing.assert_close(sliced, expected, rtol=0, atol=4 * torch.finfo(sliced.dtype).eps)
    # With identical shapes, changing future data must leave every prefix bit intact.
    changed = {key: value.clone() for key, value in raw.items()}
    for value in changed.values():
        value[:, latest_mature:] = value[:, latest_mature:].flip(1)
    torch.testing.assert_close(baseline._features(changed)[:, :, :latest_mature], expected, rtol=0, atol=0)
    full_targets = MT5DataManager._compute_target_ret(raw["open"])
    train_targets = MT5DataManager._compute_target_ret(prefix["open"])
    bounds = {key: fold[key] for key in ("train_start", "train_end")}
    source = baseline.RandomFormulaSource(42, baseline.formula_sampler(vm))
    engine = object.__new__(AlphaEngine)
    engine.vm, engine.bt, engine.factor_pool = vm, scorer, []
    for i in range(4):
        tokens = list(source.propose().tokens)
        reference = engine._eval_formula_task(i, tokens, full_features, full_targets, [fold], True, [])
        actual = AlphaEngine.score_formula(i, tokens, sliced, train_targets, [bounds],
                                           vm=vm, bt=scorer, score_validation=False)
        assert actual["status"] == reference["status"] == "ok"
        assert actual["reward"] == reference["reward"]
        assert actual["val_score"] is None


def test_reject_group_wrong_maturity_and_sealed_bars_before_features(monkeypatch):
    raw, fold = _bundle()
    monkeypatch.setattr(baseline, "_features", lambda *_: pytest.fail("Features should be unreachable"))
    with pytest.raises(ValueError, match="exactly one instrument"):
        _run({k: v.repeat(2, 1) for k, v in raw.items()}, fold, ScriptedSource([]))
    with pytest.raises(ValueError, match="maturity"):
        _run(raw, {**fold, "train_end": fold["val_start"] - 1}, ScriptedSource([]))
    raw["time"][:, -1] = utc_timestamp(DEFAULT_HOLDOUT_START)
    with pytest.raises(ValueError, match="sealed cutoff"):
        _run(raw, fold, ScriptedSource([]))


def test_cli_artifacts_share_provenance_and_never_reach_excluded_paths(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("An excluded training, legacy scoring, data-loading or Holdout path was reached")

    import research

    for owner, name in ((AlphaEngine, "train"), (MT5Backtest, "evaluate"),
                        (MT5DataManager, "load"), (MT5DataManager, "_align_timelines"),
                        (pd, "read_parquet"), (research, "final_evaluate"),
                        (research, "prepare_split"), (research, "checked_partition")):
        monkeypatch.setattr(owner, name, forbidden)
    report = baseline.run_synthetic(tmp_path, "run", max_attempts=4, max_unique=4)
    directory = tmp_path / "run"
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    winner = load_strategy_file(directory / "strategy.json")
    receipt = json.loads((directory / "completed.json").read_text())
    assert manifest["data"]["sha256"] == sha256(directory / "synthetic_ohlcv.csv")
    assert all(payload["manifest_sha256"] == sha256(manifest_path) for payload in (report, winner, receipt))
    assert receipt["strategy_sha256"] == sha256(directory / "strategy.json")
    assert receipt["comparison_sha256"] == sha256(directory / "comparison.json")
    assert all({k: payload[k] for k in artifact_versions()} == artifact_versions()
               for payload in (manifest, winner, report, receipt))
    assert manifest["fold"]["train_label_last_open"] < manifest["fold"]["validation_signals"]["first"]
    assert manifest["fold"]["validation_signals"]["first"] < manifest["fold"]["validation_execution_opens"]["first"]
    assert len(manifest["git_commit"]) == 40
    assert set(manifest["dependencies"]) >= {"python", "numpy", "pandas", "torch"}
    assert report["symbolic"]["validation_evaluated"] == 4
    assert report["symbolic"]["attempted"] == 4
    assert report["symbolic"]["champion"]["formula"] == winner["formula"]
    assert report["symbolic"]["champion"]["validation"] == winner["validation"]
    actuals = [v["validation"] for v in report["classical"].values()]
    actuals.extend(row["validation"] for row in report["symbolic"]["attempts"])
    for metrics in actuals:
        assert metrics["first_execution_time"] == utc_timestamp(manifest["fold"]["validation_execution_opens"]["first"])
        assert metrics["last_execution_time"] == utc_timestamp(manifest["fold"]["validation_execution_opens"]["last"])
        assert 0 <= metrics["position_exposure"] <= 1
    cash = report["classical"]["cash"]["validation"]
    for metric in ("total_return", "cagr", "sharpe", "sortino", "max_drawdown", "turnover",
                   "total_transaction_costs", "n_trades", "position_exposure"):
        assert cash[metric] == 0
    best = max(report["symbolic"]["attempts"], key=lambda row: row["validation"]["total_return"])
    assert report["symbolic"]["champion"] == best
    with pytest.raises(FileExistsError):
        baseline.run_synthetic(tmp_path, "run", max_attempts=1, max_unique=1)
    assert sha256(manifest_path) == receipt["manifest_sha256"]
    with pytest.raises(ValueError, match="sealed partition"):
        baseline.run_synthetic(tmp_path / "final_holdout", "run")
    assert not (tmp_path / "final_holdout").exists()


def test_current_provenance_rejects_historical_strategy_and_checkpoint(tmp_path):
    old = {"vocab_version": FORMULA_VOCAB.version,
           "training_objective": "approximate_log_pnl_v4_train_only_search"}
    strategy = tmp_path / "legacy.json"
    strategy.write_text(json.dumps({**old, "formula": [0]}))
    checkpoint = tmp_path / "legacy.pt"
    torch.save({**old, "best_formula": [0]}, checkpoint)
    for load, path in ((load_strategy_file, strategy), (load_versioned_checkpoint, checkpoint)):
        with pytest.raises(ValueError, match="Historical provenance cannot be migrated"):
            load(path)


def test_seeded_runs_reproduce_proposals_rewards_and_account_metrics(tmp_path):
    a = baseline.run_synthetic(tmp_path, "a", max_attempts=3, max_unique=3)
    b = baseline.run_synthetic(tmp_path, "b", max_attempts=3, max_unique=3)

    def without_timing(value):
        if isinstance(value, dict):
            return {k: without_timing(v) for k, v in value.items() if not k.endswith("_seconds")}
        if isinstance(value, list):
            return [without_timing(item) for item in value]
        return value

    assert without_timing(a["symbolic"]) == without_timing(b["symbolic"])
    assert without_timing(a["classical"]) == without_timing(b["classical"])
    assert (tmp_path / "a/synthetic_ohlcv.csv").read_bytes() == (tmp_path / "b/synthetic_ohlcv.csv").read_bytes()
