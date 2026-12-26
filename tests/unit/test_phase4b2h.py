"""Selection economics, diversity, cache and causal walk-forward contracts."""
from math import log

import numpy as np
import pandas as pd
import pytest
import torch

from studies import alphagpt_pilot as pilot
from backtest_viz.engine import BacktestEngine
from studies import baseline_research as baseline
from studies import ensemble_research as ensemble
from model_core.vm import StackVM
from model_core.vocab import FORMULA_VOCAB
from studies import phase4b2h as study
from research import write_json


def test_vectorized_net_log_matches_cash_units_with_entry_exit_and_drift():
    frame = baseline.make_synthetic_ohlcv(19, 89)
    window = {"signal_start": 6, "signal_stop": 87, "causal_prefix_stop": 89}
    raw = {key: value[0] for key, value in pilot._prefix(frame, window).items()}
    equity = np.random.default_rng(15).random((16, 89))
    equity[0], equity[1], equity[2] = 0, 1, .25
    equity[3, ::2], equity[3, 1::2] = 0, 1
    for fee in (0., .00015, .0003, .0006):
        engine = BacktestEngine([], fee)
        vector = ensemble.net_log_many(equity[:, 6:87], raw["open"][7:].numpy(), fee)
        expected = [log(pilot._ledger_result(engine, raw, window, torch.zeros(89), weights=row).equity[-1])
                    for row in equity]
        assert vector == pytest.approx(expected, abs=1e-13, rel=1e-12)


def test_diversity_removes_commutative_duplicate_antipath_and_second_constant():
    vm = StackVM()
    add = vm.feat_offset + FORMULA_VOCAB.operator_names.index("ADD")
    tokens = [(0, 1, add), (1, 0, add), (2,), (3,), (4,), (5,), (6,)]
    paths = np.array([[0., 0., 1., 1.], [0, 1, 0, 1], [1, 1, 0, 0],
                      [.5, .5, .5, .5], [.2, .2, .2, .2], [0, 1, 1, 0], [0, 1, 1, 0]])
    # Semantic duplicate second, then an anticorrelated path, then an
    # uncorrelated independent path and a path already observed.
    picked, skips = ensemble.diversity([0, 1, 2, 3, 4, 6, 5], tokens, paths, vm)
    assert picked == [0, 3, 6]
    assert skips == {"duplicate": 2, "correlated": 2}
    assert ensemble.member_stats(paths[picked])["max_abs_corr"] <= .8
    assert ensemble.member_stats(paths[3:5])["effective_members"] == 1.


def test_causal_walk_first_windows_and_endpoints_never_touch_adjacent_year():
    timeline = pd.bdate_range("2006-03-08", "2023-12-29", tz="UTC")
    frame = baseline.make_synthetic_ohlcv(3, len(timeline))
    frame["time"] = timeline.as_unit("s").astype("int64")
    assert study.session(frame.time.iloc[0]).year == 2006
    for year in study.WALK_YEARS:
        roles = study.walk_windows(frame, year)
        train, valid, evaluate = roles.values()
        assert train["maturity_day"] < valid["first_signal"]
        assert valid["maturity_day"] < evaluate["first_signal"]
        assert valid["signal_start"] - train["signal_stop"] == 20
        assert evaluate["signal_start"] - valid["signal_stop"] == 20
        assert evaluate["maturity_day"].startswith(str(year))
    later = frame.copy()
    stop = study.walk_windows(frame, 2021)["training"]["causal_prefix_stop"]
    later.loc[stop:, "close"] *= 7
    assert study.walk_windows(frame, 2021)["training"] == study.walk_windows(later, 2021)["training"]


def test_before_evaluation_the_entire_earlier_cohort_is_required(tmp_path, monkeypatch):
    write_json(tmp_path / "manifest.json", {})
    monkeypatch.setattr(study, "market_prefix", lambda *_: pytest.fail("Market opened before runtime gate"))
    with pytest.raises(ValueError, match="earlier cohort"):
        study.job(tmp_path, tmp_path, tmp_path, tmp_path, "walk", "development", "SPY", 42, 2021, {})


def test_fixed_block_penalty_and_equal_average_at_the_weight_level(monkeypatch):
    n = 27
    frame = baseline.make_synthetic_ohlcv(18, n)
    window = {"signal_start": 1, "signal_stop": n - 2, "causal_prefix_stop": n}
    rng = np.random.default_rng(3)
    signals = rng.random((20, n))
    monkeypatch.setattr(ensemble, "strategy_weights", lambda _, __, t: signals[t[0]])
    monkeypatch.setattr(ensemble, "signature", lambda t, _: t)
    raw = pilot._prefix(frame, window)
    pool = [{"formula": (i,), "attempt": i + 1, "training_reward": .2,
             "scores": {"exposure": i / 20}} for i in range(20)]
    selection = ensemble.select(raw, window, {"A": pool})
    assert selection["blocks"] == [[1, 9], [9, 17], [17, 25]]
    variant = selection["variants"]["A.rob20"]
    assert len(variant["members"]) == 20 and variant["weight"] == .05
    assert variant["training_exposure"] == pytest.approx(.475)
    log = ensemble.net_log_many(signals.mean(axis=0)[None, 1:25], frame.open[2:].to_numpy()).item()
    assert variant["selection_net_log"] == pytest.approx(log)
    assert all(m["robust_score"] == pytest.approx(np.mean(v) - np.std(v))
               for m in variant["members"] for v in [m["block_excess_annual_log"]])
