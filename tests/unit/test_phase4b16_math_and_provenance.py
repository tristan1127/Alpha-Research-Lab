"""Approved mathematics and artifact compatibility on offline synthetic inputs."""
import json
import math
from types import SimpleNamespace

import pytest
import torch

from model_core.backtest import apply_multiplier
from model_core.config import ModelConfig
from model_core.engine import AlphaEngine, ConstrainedSampler
from model_core.ops import OPS_CONFIG
from model_core.vocab import FORMULA_VOCAB, artifact_versions, load_strategy_file, load_versioned_checkpoint


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_signed_gate_preserves_positive_arithmetic_and_both_orderings(dtype):
    score = torch.tensor([-4., -2., -1., 0., 1., 2., 4.], dtype=dtype)
    multipliers = (.1, .5, .75, .8, 1., 1.15, 1.2)
    gated = torch.stack([apply_multiplier(score, m) for m in multipliers])
    assert (gated.diff(dim=1) > 0).all()
    assert (gated.diff(dim=0)[:, score != 0] > 0).all()
    for row, m in zip(gated, multipliers):
        torch.testing.assert_close(row, score + (m - 1) * score.abs())
        assert torch.equal(row[score >= 0], score[score >= 0] * m)


@pytest.mark.parametrize("multiplier", [-1., 0., 2., 3., math.inf, math.nan])
def test_signed_gate_rejects_out_of_range_multipliers(multiplier):
    with pytest.raises(ValueError, match=r"must be in \(0, 2\)"):
        apply_multiplier(torch.tensor(2.), multiplier)


@pytest.mark.parametrize(("entropy", "gradient"), [(0., -5.), (.75, -5.), (1., 0.), (1.25, 0.)])
def test_entropy_hinge_value_and_derivative(entropy, gradient):
    mean = torch.tensor(entropy, dtype=torch.float64, requires_grad=True)
    loss = AlphaEngine._entropy_floor_loss(mean)
    assert loss.item() == 5. * max(0., 1. - entropy)
    assert torch.autograd.grad(loss, mean)[0].item() == gradient


@pytest.mark.parametrize("gap", [60., 1000.])
def test_entropy_floor_through_saturated_logits(gap):
    logits = torch.tensor([gap, 0.], dtype=torch.float64, requires_grad=True)
    mean = torch.distributions.Categorical(logits=logits).entropy()
    assert 0 <= mean.item() < 1e-20
    floor = AlphaEngine._entropy_floor_loss(mean)
    gradient, = torch.autograd.grad(floor, logits)
    assert torch.isfinite(gradient).all()
    if gap == 60.:
        # The losing logit should rise under gradient descent, even with tiny mass.
        assert gradient[1] < 0
    else:
        assert torch.equal(gradient, torch.zeros_like(logits))


def test_floor_can_exceed_maximum_entropy_of_a_reachable_legal_support():
    vocab = FORMULA_VOCAB
    tokens = vocab.token_names
    arity = {vocab.operator_offset + i: n for i, (_, _, n) in enumerate(OPS_CONFIG)}
    sampler = ConstrainedSampler(vocab.size, vocab.operator_offset, arity)
    device = torch.device("cpu")
    depth = 0
    prefix = ("RET", "RET", "RET", "ADD", "RET", "RET", "ADD")
    for idx, name in enumerate(prefix):
        token = tokens.index(name)
        assert sampler.valid_mask(depth, idx, ModelConfig.MAX_FORMULA_LEN, device)[token]
        depth += sampler.delta[token]
    mask = sampler.valid_mask(depth, len(prefix), ModelConfig.MAX_FORMULA_LEN, device)
    assert [tokens[i] for i in mask.nonzero().flatten().tolist()] == ["GATE", "IF_GT"]
    assert math.log(mask.sum().item()) < ModelConfig.ENTROPY_FLOOR_THRESH


@pytest.mark.parametrize("field", ["feature_semantics_version", "training_objective", "accounting_version"])
@pytest.mark.parametrize("missing", [False, True])
def test_strategy_and_checkpoint_refuse_unverifiable_numeric_versions(tmp_path, field, missing):
    versions = artifact_versions()
    if missing:
        del versions[field]
    else:
        versions[field] = {
            "feature_semantics_version": "historical_ema",
            "training_objective": "approximate_log_pnl_v4_train_only_search",
            "accounting_version": "cash_units_v1",
        }[field]

    strategy = tmp_path / "strategy.json"
    original = json.dumps({**versions, "formula": [0]})
    strategy.write_text(original)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({**versions, "best_formula": [0]}, checkpoint)
    with pytest.raises(ValueError, match=f"Incompatible {field}.*Use the original revision"):
        load_strategy_file(strategy)
    with pytest.raises(ValueError, match=f"Incompatible {field}.*Use the original revision"):
        load_versioned_checkpoint(checkpoint)
    assert strategy.read_text() == original


def test_current_checkpoint_and_strategy_writers_record_all_versions(tmp_path, monkeypatch):
    import model_core.engine as engine_module
    from tools.train_file import _save_strategy

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(engine_module, "_CHECKPOINT_DIR", tmp_path)
    engine = object.__new__(AlphaEngine)
    empty_state = SimpleNamespace(state_dict=lambda: {})
    vars(engine).update(
        target_symbol="SYNTH", holdout_start="2024-01-01", model=empty_state, opt=empty_state,
        best_score=1., best_formula=[0], _best_snapshot=None, _best_train_score=1.,
        _best_update_step=1, factor_pool=[], _factor_pool_counter=0,
        _elite_pool=[], _elite_counter=0, _restart_count=0, training_history={},
    )
    _save_strategy(engine, "SYNTH", "D1", "SYNTH_D1.parquet")
    strategy = load_strategy_file(tmp_path / "strategies/best_SYNTH.json")
    checkpoint = load_versioned_checkpoint(engine.save_checkpoint(1))
    for field, version in artifact_versions().items():
        assert strategy[field] == checkpoint[field] == version
    assert strategy["formula"] == checkpoint["best_formula"] == [0]


@pytest.mark.parametrize("old_part", [None, "completed", "run_config", "frozen_strategy"])
def test_study_receipts_and_strategy_agree_before_reading_market_data(tmp_path, monkeypatch, old_part):
    import research

    code = {"code_sha256": "synthetic-provenance"}
    monkeypatch.setattr(research, "code_version", lambda: code)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    run = tmp_path / "training"
    run.mkdir()
    versions = artifact_versions()
    historical = {**versions, "training_objective": "approximate_log_pnl_v4_train_only_search"}
    parts = {
        name: {"protocol": research.PROTOCOL, **(historical if name == old_part else versions)}
        for name in ("run_config", "completed", "frozen_strategy")
    }
    config_path = run / "run_config.json"
    strategy_path = run / "frozen_strategy.json"
    research.write_json(config_path, parts["run_config"])
    research.write_json(strategy_path, {**parts["frozen_strategy"], "formula": [0]})
    research.write_json(run / "completed.json", {
        **parts["completed"], **code, "strategy_sha256": research.sha256(strategy_path),
        "manifest_sha256": research.sha256(manifest), "run_config_sha256": research.sha256(config_path),
    })

    if old_part:
        with pytest.raises(ValueError, match="Incompatible training_objective"):
            research.checked_run(tmp_path)
    else:
        _, receipt, strategy = research.checked_run(tmp_path)
        assert strategy["formula"] == [0]
        for name, version in versions.items():
            assert receipt[name] == strategy[name] == version
