"""Deterministic correctness checks without a search or optimizer loop."""
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from config import Config
from data_pipeline.data_manager import MT5DataManager
from data_pipeline.validation import training_fold
from model_core.backtest import MT5Backtest, position_activity
from model_core.config import ModelConfig
from model_core.engine import AlphaEngine
from model_core.features import MT5FeatureEngineer
from model_core.island_engine import IslandAlphaEngine
from model_core.ops import OPS_CONFIG


@pytest.mark.parametrize("mode", ["ftmo", "standard", "forex"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [1, 2, 5])
def test_fold_score_matches_original_full_width_arithmetic(monkeypatch, mode, dtype, n):
    monkeypatch.setattr(ModelConfig, "REWARD_MODE", mode)
    rng = torch.Generator().manual_seed(37 + n)
    bt = MT5Backtest(cost_rate=.0003)
    factors = torch.randn(n, 441, dtype=dtype, generator=rng)
    labels = torch.randn(n, 441, dtype=dtype, generator=rng) * .01
    train, val = slice(7, 302), slice(352, 439)

    position = bt.positions(factors)
    previous = position.roll(1, dims=1)
    previous[:, [train.start, val.start]] = 0
    turnover = (position - previous).abs()
    pnl = position * labels - turnover * bt.cost_rate
    train_score = bt._multi_objective(factors[:, train], labels[:, train], pnl[:, train],
                                      position[:, train], eval_bars=295)
    train_score += bt._turnover_penalty(turnover[:, train])
    val_score = bt._multi_objective(factors[:, val], labels[:, val], pnl[:, val],
                                    position[:, val], eval_bars=87)
    sortino = bt._sortino(pnl[:, val]).item()
    multiplier = max(.1, .5 + .4 * sortino) if sortino <= 0 else min(1.2, 1 + .1 * sortino)
    val_score = val_score * (2 - multiplier if val_score < 0 else multiplier)

    actual = bt.evaluate_fold(factors, labels, train.start, train.stop, val.start, val.stop)
    torch.testing.assert_close(actual, (train_score, val_score), rtol=0, atol=0)


def candidate_engine():
    engine = object.__new__(AlphaEngine)
    engine.vm = SimpleNamespace(execute=lambda tokens, factors: factors)
    engine.bt = MT5Backtest()
    engine.model = SimpleNamespace(state_dict=lambda: {"weight": torch.tensor([4.])})
    engine._best_train_score = engine.best_score = -float("inf")
    engine._best_snapshot = engine.best_formula = None
    engine._elite_counter = engine._factor_pool_counter = 0
    engine._elite_pool, engine.factor_pool = [], []
    engine._save_strategy_live = lambda: None
    return engine


@pytest.mark.parametrize("failure", ["objective", "ic", "nonfinite"])
def test_validation_failure_preserves_training_reward_and_state(monkeypatch, failure):
    rng = torch.Generator().manual_seed(47)
    factors = torch.randn(1, 400, generator=rng)
    labels = torch.randn(1, 400, generator=rng) * .01
    fold = training_fold(400)
    train_end = fold["train_end"]
    val_size = fold["val_end"] - fold["val_start"]
    healthy, failed = candidate_engine(), candidate_engine()
    args = (0, [0], factors, labels, [fold], True, [])
    expected = healthy._eval_formula_task(*args)
    assert expected["status"] == "ok" and expected["val_score"] is not None

    def score(factors, labels, pnl, position, *, eval_bars):
        if eval_bars == val_size:
            if failure == "nonfinite":
                return torch.tensor(float("nan"))
            raise ArithmeticError("Validation objective failed")
        return healthy.bt._multi_objective(factors, labels, pnl, position, eval_bars)

    if failure == "ic":
        original_ic = AlphaEngine._compute_ic

        def ic(factors, labels):
            if factors.shape[1] == val_size:
                raise ArithmeticError("Validation IC failed")
            return original_ic(factors, labels)

        monkeypatch.setattr(AlphaEngine, "_compute_ic", staticmethod(ic))
    else:
        monkeypatch.setattr(failed.bt, "_multi_objective", score)

    actual = failed._eval_formula_task(*args)
    assert actual["status"] == "ok" and actual["val_score"] is None
    assert "Validation" in actual["validation_error"]
    for field in ("reward", "ic_full", "ic_stab", "ic_i"):
        assert actual[field] == expected[field]

    healthy._record_training_candidate(expected, 7, train_end)
    failed._record_training_candidate(actual, 7, train_end)
    assert failed._best_train_score == healthy._best_train_score
    assert failed._best_update_step == healthy._best_update_step == 7
    assert failed._elite_pool == healthy._elite_pool
    assert failed.factor_pool[0][:2] == healthy.factor_pool[0][:2]
    torch.testing.assert_close(failed.factor_pool[0][2], factors[:, :train_end])
    torch.testing.assert_close(failed._best_snapshot, healthy._best_snapshot)
    failed._consider_validation_champion(actual, 7)
    assert failed.best_formula is None


@pytest.mark.parametrize("exposure_error", [False, True])
def test_validation_champion_requires_available_exposure(monkeypatch, exposure_error):
    engine = candidate_engine()
    result = {"fml": [1], "val_score": 3., "reward": 2., "res": torch.ones(1, 5)}
    engine.best_formula, engine.best_score = [0], 2.
    saved = []
    monkeypatch.setattr(engine, "_save_strategy_live", lambda: saved.append(engine.best_formula))

    def unavailable(_):
        raise ArithmeticError("exposure unavailable")

    if exposure_error:
        monkeypatch.setattr(engine.bt, "positions", unavailable)
    engine._consider_validation_champion(result, 3)
    assert (engine.best_formula, engine.best_score) == (([0], 2.) if exposure_error else ([1], 3.))
    assert saved == ([] if exposure_error else [[1]])


def test_private_training_scorer_rejects_implicit_legacy_validation():
    engine = object.__new__(AlphaEngine)
    with pytest.raises(ValueError, match="explicit Train/Validation folds"):
        engine._eval_formula_task(0, [0], None, None, [], False, [])


@pytest.mark.parametrize("val_scores", [(1., 2.), (2., 1.)])
def test_island_validation_rank_only_changes_reporting(val_scores):
    population = object.__new__(IslandAlphaEngine)
    population.global_best_score = -float("inf")
    population.global_best_formula = None
    population.global_best_island = -1
    population.n_islands = 2
    population.migration_top_k = 1
    population.islands = [candidate_engine(), candidate_engine()]
    for i, (island, score) in enumerate(zip(population.islands, val_scores)):
        island.best_formula, island.best_score = [i], score
        island._best_train_score = 10. + i
        island._best_snapshot = {"weight": torch.tensor([10. + i])}
        island._update_elite_pool(10. + i, [i], 0)

    population._update_global_best()
    population._migrate_elites(1)
    population._sync_global_champion()

    assert population.global_best_formula == [val_scores.index(2.)]
    for i, island in enumerate(population.islands):
        assert island.best_formula == population.global_best_formula
        assert island._best_train_score == 10. + i
        assert island._best_snapshot["weight"].item() == 10. + i
        assert any(entry[0] == 11. and entry[2] == [1] for entry in island._elite_pool)


def test_target_turnover_charges_open_resize_close_and_reversal(monkeypatch):
    bt = MT5Backtest(cost_rate=.125)
    weights = torch.tensor([[0., .5, .75, 0., -.25, .5, -.5, 0., 0., 0., .25, 0.]],
                           dtype=torch.float64)
    observed = []

    def capture(factors, labels, pnl, positions, *, eval_bars):
        observed.append((positions.clone(), pnl.clone()))
        return torch.tensor(0., dtype=positions.dtype)

    monkeypatch.setattr(bt, "_multi_objective", capture)
    bt.evaluate_fold(weights.atanh(), torch.zeros_like(weights), 0, 8, 10, 12)
    actual_weights, pnl = observed[0]
    torch.testing.assert_close(actual_weights, weights[:, :8], rtol=0, atol=1e-15)
    fees = torch.tensor([[0., .0625, .03125, .09375, .03125, .09375, .125, .0625]],
                        dtype=weights.dtype)
    torch.testing.assert_close(-pnl, fees, rtol=0, atol=1e-15)
    assert (-pnl).sum().item() == pytest.approx(.5)
    entry, exit_, resize = position_activity(actual_weights[:, 1:], actual_weights[:, :-1])
    assert entry[0].nonzero().flatten().add(1).tolist() == [1, 4, 5, 6]
    assert exit_[0].nonzero().flatten().add(1).tolist() == [3, 5, 6, 7]
    assert resize[0].nonzero().flatten().add(1).tolist() == [2]
    assert (entry & exit_)[0].nonzero().flatten().add(1).tolist() == [5, 6]


def test_direction_episode_frequency_is_independent_of_position_magnitude():
    bt = MT5Backtest()
    direction = torch.tensor([[0.] * 4 + [1.] * 8 + [-1.] * 8 + [0.] * 4])
    assert bt._turnover_quality(direction * .5) == bt._turnover_quality(direction)


def test_multisymbol_activity_counts_same_magnitude_reversal(monkeypatch):
    bt = MT5Backtest()
    weights = torch.tensor([[.5, .5, -.5, -.5], [.5, .5, .5, .5]])
    counts = []

    def capture(sortinos, trades, eval_bars):
        counts.extend(trades)
        return 0.

    monkeypatch.setattr(bt, "_symbol_consistency", capture)
    bt._multi_objective(weights.atanh(), torch.zeros_like(weights), torch.zeros_like(weights), weights)
    assert counts == [1, 0]


def test_same_length_future_values_do_not_change_ema_or_jump_prefix():
    sequence = torch.arange(800, dtype=torch.float64).unsqueeze(0) / 20
    changed = sequence.clone()
    changed[:, 600:] = -199.
    jump = next(op for name, op, _ in OPS_CONFIG if name == "JUMP")
    ema = MT5FeatureEngineer._ema_simple
    torch.testing.assert_close(ema(sequence, 26)[:, :600], ema(changed, 26)[:, :600], rtol=0, atol=0)
    torch.testing.assert_close(jump(sequence)[:, :600], jump(changed)[:, :600], rtol=0, atol=0)
    torch.testing.assert_close(jump(sequence)[:, :5], torch.zeros_like(sequence[:, :5]), rtol=0, atol=0)


def test_short_delay_consumers_keep_their_causal_prefix():
    values = torch.arange(1., 9.).unsqueeze(0)
    for name, op, _ in OPS_CONFIG:
        if name in {"DELAY1", "DELAY4", "DECAY", "WMA", "MAX3"}:
            for length in range(1, 5):
                torch.testing.assert_close(op(values[:, :length]), op(values)[:, :length], rtol=0, atol=0)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="4B-1.5 D: future overlap can change the historical symbol grid")
def test_group_timeline_alignment_preserves_the_old_grid_after_appending_bars(monkeypatch):
    monkeypatch.setattr(Config, "MIN_BARS", 3)
    manager = object.__new__(MT5DataManager)

    def frame(times):
        return pd.DataFrame({"time": times, "open": 100., "high": 101., "low": 99.,
                             "close": 100., "volume": 1.})

    prefix = manager._align_timelines({"A": frame([1, 2, 3]), "B": frame([2, 3, 4])})
    full = manager._align_timelines({"A": frame([1, 2, 3, 5]), "B": frame([2, 3, 4, 5])})
    assert list(prefix["A"].index) == [t for t in full["A"].index if t < 5]


@pytest.mark.parametrize(("logit_values", "expect_increment"), [([3., 0.], True), ([.1, 0., -.1], False)])
def test_entropy_floor_gradient_relative_to_ordinary_bonus(monkeypatch, logit_values, expect_increment):
    logits = torch.tensor(logit_values, dtype=torch.float64, requires_grad=True)
    entropy = torch.distributions.Categorical(logits=logits).entropy()
    value = entropy.item()
    coefficient = ModelConfig.ENTROPY_COEFF_MAX / (1. + value) ** ModelConfig.ENTROPY_COEFF_POWER
    ordinary = -coefficient * entropy
    monkeypatch.setattr(ModelConfig, "ENTROPY_FLOOR", False)
    disabled = ordinary + AlphaEngine._entropy_floor_loss(entropy)
    base_gradient = torch.autograd.grad(disabled.sum(), logits, retain_graph=True)[0]

    monkeypatch.setattr(ModelConfig, "ENTROPY_FLOOR", True)
    enabled = ordinary + AlphaEngine._entropy_floor_loss(entropy)
    floor_gradient = torch.autograd.grad(enabled, logits)[0]
    assert enabled.item() - disabled.item() == pytest.approx(ModelConfig.ENTROPY_FLOOR_LAMBDA
                                                           * max(0., ModelConfig.ENTROPY_FLOOR_THRESH - value))
    assert base_gradient.abs().sum().item() > 0
    assert (not torch.equal(floor_gradient, base_gradient)) == expect_increment


def test_validation_history_summary_keeps_missing_steps_visible():
    from web.ai_analyze import _history_summary, _training_curve

    history = {"step": list(range(6)), "val_score": [None, 1., None, None, 3., 5.],
               "best_score": [-float("inf"), None, 2., 3., 5., 5.]}
    assert _training_curve(history)["series"]["val_score"] == history["val_score"]
    summary = _history_summary(history)
    assert summary["val_score_first"] is None
    assert summary["val_score_max"] == summary["val_score_last"] == 5.
    assert summary["val_score_phase_means"] == {"early": 1., "mid": None, "late": 4.}
    assert summary["best_score_max_at_index"] == 4
    assert summary["best_score_stagnation_points"] == 2
    assert summary["best_score_phase_means"] == {"early": None, "mid": 2.5, "late": 5.}
    assert "val_score_max" not in _history_summary({"step": [0], "val_score": [None]})
