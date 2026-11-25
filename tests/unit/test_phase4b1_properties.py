"""Score counterexamples, prefix causality, and an independent cash-ledger fixture."""
import numpy as np
import pytest
import torch

from backtest_viz.engine import BacktestEngine
from data_pipeline.data_manager import MT5DataManager
from data_pipeline.validation import training_fold
from model_core.backtest import MT5Backtest
from model_core.engine import AlphaEngine
from model_core.features import MT5FeatureEngineer
from model_core.ops import OPS_CONFIG
from model_core.vm import StackVM
from model_core.vocab import FORMULA_VOCAB


@pytest.mark.parametrize("reward", [2., 0., -2.])
def test_ic_gate_rewards_better_ic_for_either_reward_sign(reward):
    score = torch.tensor(reward)
    gate = AlphaEngine._apply_ic_gate
    assert gate(score, .02) >= gate(score, 0.) >= gate(score, -.02)


@pytest.mark.parametrize("reward", [2., 0., -2.])
def test_correlated_factor_cannot_score_higher_for_either_reward_sign(reward):
    engine = object.__new__(AlphaEngine)
    x = torch.tensor([[0., 1., 3., 2.]])
    engine.factor_pool = [(1., 0, x)]
    score = torch.tensor(reward)
    assert engine._apply_corr_penalty(score, x, (0, 4)) <= score


@pytest.mark.parametrize("reward", [2., 0., -2.])
def test_better_validation_sortino_improves_either_reward_sign(reward, monkeypatch):
    bt = MT5Backtest()
    monkeypatch.setattr(bt, "_multi_objective", lambda *args, **kwargs: torch.tensor(reward))
    factor = torch.ones(1, 10)

    def val_score(sortino):
        monkeypatch.setattr(bt, "_sortino", lambda _: torch.tensor(sortino))
        return bt.evaluate_fold(factor, factor * .01, 0, 3, 5, 8)[1]

    assert val_score(-1.) <= val_score(0.) <= val_score(1.)


def test_validation_labels_do_not_feed_the_default_fixed_fold_reward():
    engine = object.__new__(AlphaEngine)
    engine.vm = StackVM()
    engine.bt = MT5Backtest()
    engine.factor_pool = []
    rng = torch.Generator().manual_seed(14)
    feat = torch.randn(1, FORMULA_VOCAB.feature_count, 800, generator=rng)
    labels = torch.randn(1, 800, generator=rng) * .01
    fold = training_fold(800)
    mutated = labels.clone()
    mutated[:, fold["val_start"]:] += .05 * engine.vm.execute([0], feat)[:, fold["val_start"]:]
    a = engine._eval_formula_task(0, [0], feat, labels, [fold], True, [])
    b = engine._eval_formula_task(0, [0], feat, mutated, [fold], True, [])
    assert a["status"] == b["status"] == "ok"
    assert a["reward"] == b["reward"] and a["ic_full"] == b["ic_full"]
    assert a["val_score"] != b["val_score"]


def test_features_and_fixed_formula_match_a_long_prefix():
    rng = torch.Generator().manual_seed(72)
    close = 100 * torch.exp(torch.randn(2, 650, generator=rng).cumsum(1) * .002)
    raw = {"open": close, "close": close, "high": close * 1.01, "low": close * .99,
           "volume": torch.rand(2, 650, generator=rng) * 500}
    cut = 530
    prefix = MT5FeatureEngineer.compute_features({k: v[:, :cut] for k, v in raw.items()})
    full = MT5FeatureEngineer.compute_features(raw)
    torch.testing.assert_close(full[:, :, :cut], prefix)
    vm = StackVM()
    formula = [0, 1, FORMULA_VOCAB.operator_offset]
    torch.testing.assert_close(vm.execute(formula, full)[:, :cut], vm.execute(formula, prefix))


def test_short_ema_prefix_matches_the_same_full_history():
    x = torch.full((1, 800), 100., dtype=torch.float64)
    ema = MT5FeatureEngineer._ema_simple
    torch.testing.assert_close(ema(x[:, :100], 26), ema(x, 26)[:, :100], rtol=1e-8, atol=1e-8)


def test_jump_warmup_matches_a_five_bar_prefix():
    jump = next(op for name, op, _ in OPS_CONFIG if name == "JUMP")
    x = torch.zeros(1, 6)
    torch.testing.assert_close(jump(x[:, :5]), jump(x)[:, :5])


def test_delay4_preserves_a_three_bar_time_axis():
    delay = next(op for name, op, _ in OPS_CONFIG if name == "DELAY4")
    x = torch.arange(1., 9.).unsqueeze(0)
    assert delay(x[:, :3]).shape == x[:, :3].shape
    torch.testing.assert_close(delay(x[:, :3]), torch.zeros(1, 3))
    torch.testing.assert_close(delay(x), torch.tensor([[0., 0., 0., 0., 1., 2., 3., 4.]]))


def test_rebalance_and_reversal_reconcile_the_next_open_cash_ledger():
    opens = torch.tensor([500., 100., 120., 90., 99.], dtype=torch.float64)
    raw = {key: opens.clone() for key in ("open", "close", "high", "low")}
    raw["volume"] = torch.ones_like(opens)
    raw["time"] = 1672531200 + torch.arange(len(opens)) * 3600
    # Hand ledger at the four execution opens with 1% per traded dollar.
    # Entry buys 1/201 units at $100 from one dollar of starting capital.
    # The $120 rebalance sells down to 50%, then the $90 reversal targets -50%.
    equity = [.9950248756218907, 1.0940273506837672, .9484291833664004, .8957913636895652]
    fees = [.00497512437810945, .000500012500312508, .00884474848189613, .00521636050851520]
    backtest = BacktestEngine([], cost_rate=.01, periods_per_year=252)
    weights = [.5, .5, -.5, 1., -1.]
    result = backtest._backtest_symbol("EXAMPLE", raw, torch.zeros_like(opens), target_weights=weights)
    np.testing.assert_allclose(result.equity, equity, atol=1e-13, rtol=0)
    np.testing.assert_allclose(result.transaction_costs, fees, atol=1e-13, rtol=0)
    np.testing.assert_allclose(result.cash + result.units * result.open, equity)
    np.testing.assert_allclose(np.cumprod(1 + result.pnl), equity)
    assert result.units[-1] == 0 and result.cash[-1] == pytest.approx(equity[-1])
    assert sum(trade.pnl for trade in result.trades) == pytest.approx(equity[-1] - 1)
    assert [(t.entry_bar, t.exit_bar) for t in result.trades] == [(0, 2), (2, 3)]
    assert result.trades[0].entry_time == raw["time"][1]
    assert result.trades[-1].exit_time == raw["time"][-1]

    labels = MT5DataManager._compute_target_ret(opens.unsqueeze(0)).squeeze(0)
    expected = np.log([120 / 100, 90 / 120, 99 / 90, 1, 1])
    # The target generator publishes float32 labels after computing the log ratios.
    np.testing.assert_array_equal(labels.numpy(), expected.astype(np.float32))
