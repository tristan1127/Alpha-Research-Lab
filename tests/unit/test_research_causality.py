import torch

from model_core.vm import StackVM
from model_core.features import MT5FeatureEngineer


def test_vm_normalization_does_not_branch_on_future_variance():
    prefix = torch.ones(1, 550)
    full = torch.cat([prefix, torch.arange(100).float().view(1, -1)], dim=1)
    torch.testing.assert_close(StackVM._normalize_output(prefix),
                               StackVM._normalize_output(full)[:, :550])


def test_vm_normalization_prefix_is_independent_of_total_length():
    x = torch.arange(600).float().sin().view(1, -1)
    torch.testing.assert_close(StackVM._normalize_output(x[:, :300]),
                               StackVM._normalize_output(x)[:, :300])


def test_features_ignore_future_prices_and_volume():
    torch.manual_seed(42)
    p = torch.exp(torch.randn(1, 750).cumsum(1) * .01) * 100
    raw = {"open": p, "close": p * 1.001, "high": p * 1.01,
           "low": p * .99, "volume": torch.rand_like(p) * 1000}
    before = MT5FeatureEngineer.compute_features(raw)
    changed = {key: value.clone() for key, value in raw.items()}
    for value in changed.values():
        value[:, 650:] *= 2
    after = MT5FeatureEngineer.compute_features(changed)
    torch.testing.assert_close(before[:, :, :650], after[:, :, :650])


def test_all_operators_are_prefix_causal():
    from model_core.ops import OPS_CONFIG
    torch.manual_seed(71)
    operands = [torch.randn(3, 160) for _ in range(3)]
    for name, operation, arity in OPS_CONFIG:
        full = operation(*operands[:arity])
        prefix = operation(*(x[:, :110] for x in operands[:arity]))
        torch.testing.assert_close(full[:, :110], prefix, msg=lambda message: f"{name}: {message}")


def test_validation_cannot_change_training_reward_or_ic():
    from model_core.engine import AlphaEngine
    from model_core.backtest import MT5Backtest
    from types import SimpleNamespace
    from data_pipeline.validation import training_fold
    torch.manual_seed(9)
    factor, targets = torch.randn(1, 800), torch.randn(1, 800) * .01
    engine = object.__new__(AlphaEngine)
    engine.vm = SimpleNamespace(execute=lambda formula, features: features)
    engine.bt = MT5Backtest()
    engine.factor_pool = []
    fold = training_fold(800)
    a = engine._eval_formula_task(0, [0], factor, targets, [fold], True, [])
    changed_factor, changed_targets = factor.clone(), targets.clone()
    changed_factor[:, fold["val_start"]:] *= -3
    changed_targets[:, fold["val_start"]:] += 2
    b = engine._eval_formula_task(0, [0], changed_factor, changed_targets, [fold], True, [])
    assert a["status"] == b["status"] == "ok"
    assert a["reward"] == b["reward"]
    assert a["ic_full"] == b["ic_full"]
    assert a["val_score"] != b["val_score"]


def test_validation_cannot_change_replay_pools_or_restart_weights(tmp_path, monkeypatch):
    import random
    from types import SimpleNamespace
    from model_core.engine import AlphaEngine
    from model_core.config import ModelConfig
    from model_core.vocab import FORMULA_VOCAB

    # Force two entropy restarts; only validation rankings differ between runs.
    for name, value in {"DEVICE": torch.device("cpu"), "PARALLEL_EVAL": False,
                        "TRAIN_STEPS": 3, "BATCH_SIZE": 4,
                        "ENTROPY_COLLAPSE_THRESH": 100., "ENTROPY_COLLAPSE_STEPS": 1,
                        "FULL_RESET_EVERY": 100}.items():
        monkeypatch.setattr(ModelConfig, name, value)
    manager = SimpleNamespace(
        feat_tensor=torch.zeros(1, FORMULA_VOCAB.operator_offset, 800),
        target_ret=torch.zeros(1, 800),
        raw_dict={"time": (torch.arange(800) * 86400 + 1577836800).view(1, -1)})
    engines = []
    for reverse in (False, True):
        if reverse:
            manager.raw_dict["time"][:, 640:] += 30 * 86400
        directory = tmp_path / str(reverse)
        directory.mkdir()
        monkeypatch.chdir(directory)
        random.seed(42)
        torch.manual_seed(42)
        engine = AlphaEngine(manager, use_lord_regularization=False)

        def evaluate(idx, formula, features, targets, folds, use_wf, pool):
            step = len(engine.training_history["step"])
            return {"idx": idx, "status": "ok", "fml": formula,
                    "res": torch.ones(1, 800), "reward": 2. - step + idx * .01,
                    "val_score": 10. + (1 - step if reverse else step),
                    "ic_full": .1, "ic_stab": .1}

        engine._eval_formula_task = evaluate
        engine.train(end_step=2, verbose_header=False)
        engines.append(engine)

    a, b = engines
    assert a.bt.periods_per_year == b.bt.periods_per_year
    assert a._restart_count == b._restart_count == 2
    assert a._elite_pool == b._elite_pool
    for left, right in zip(a.factor_pool, b.factor_pool):
        assert left[:2] == right[:2]
        torch.testing.assert_close(left[2], right[2], rtol=0, atol=0)
    for name, value in a.model.state_dict().items():
        torch.testing.assert_close(value, b.model.state_dict()[name], rtol=0, atol=0)
    for name, value in a._best_snapshot.items():
        torch.testing.assert_close(value, b._best_snapshot[name], rtol=0, atol=0)
    assert a._best_update_step == b._best_update_step
