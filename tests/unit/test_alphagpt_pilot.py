"""Phase 4B-2B protocol tests using the registered fixture and seed."""
import hashlib
import math
import random
from dataclasses import fields

import numpy as np
import pandas as pd
import pytest
import torch

from studies import alphagpt_pilot as pilot
from studies import baseline_research as baseline
import research
from backtest_viz.engine import BacktestEngine
from data_pipeline.data_manager import MT5DataManager
from data_pipeline.validation import DEFAULT_HOLDOUT_START, utc_timestamp
from model_core.alphagpt import AlphaGPT, NewtonSchulzLowRankDecay
from model_core.backtest import MT5Backtest
from model_core.config import ModelConfig
from model_core.engine import AlphaEngine
from model_core.vm import StackVM
from model_core.vocab import FORMULA_VOCAB, artifact_versions
from research import read_json, sha256


@pytest.fixture
def fixture():
    return baseline.make_synthetic_ohlcv(pilot.FIXTURE_SEED, pilot.BARS)


@pytest.fixture
def gradient_trace(monkeypatch):
    """Exercise real forward/backward without spending the pilot's optimizer budget."""
    trace = []

    def record(opt, *args, **kwargs):
        gradients = [p.grad.detach() for group in opt.param_groups for p in group["params"] if p.grad is not None]
        assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
        assert any(torch.count_nonzero(grad) for grad in gradients)
        digest = hashlib.sha256()
        for grad in gradients:
            digest.update(grad.numpy().tobytes())
        trace.append(digest.hexdigest())

    monkeypatch.setattr(torch.optim.AdamW, "step", record)
    monkeypatch.setattr(NewtonSchulzLowRankDecay, "step", lambda self: None)
    return trace


def without_timing(value):
    if isinstance(value, dict):
        return {key: without_timing(item) for key, item in value.items()
                if key != "time" and not key.endswith("_time")}
    if isinstance(value, list):
        return [without_timing(item) for item in value]
    return value


def test_preflight_preserves_causal_warmup_and_matures_both_purges(fixture):
    report = pilot.preflight(fixture)
    assert report["total_bars"] == 1600
    assert report["feature_warmup_bars"] == 200
    assert report["vm_warmup_bars"] == 500
    assert report["combined_initial_unscored_bars"] == 698
    assert report["label_maturity_bars"] == 2
    assert list(report["purges"][0][key] for key in ("signal_start", "signal_stop")) == [1100, 1120]
    assert list(report["purges"][1][key] for key in ("signal_start", "signal_stop")) == [1340, 1360]
    intervals = [(r["signal_start"], r["signal_stop"], r["effective_signals"], r["causal_prefix_stop"])
                 for r in report["roles"].values()]
    assert intervals == [(698, 1100, 402, 1102), (1120, 1340, 220, 1342), (1360, 1598, 238, 1600)]
    train, selection, evaluation = report["roles"].values()
    assert train["last_label_and_liquidation_open_utc"] < selection["first_signal_utc"]
    assert selection["last_label_and_liquidation_open_utc"] < evaluation["first_signal_utc"]
    assert evaluation["last_label_and_liquidation_open_utc"] < report["sealed_cutoff_utc"]


def test_insufficient_fixture_is_rejected_before_initialization(fixture, tmp_path, monkeypatch):
    monkeypatch.setattr(baseline, "make_synthetic_ohlcv", lambda *_: fixture.iloc[:1000])
    monkeypatch.setattr(pilot, "AlphaGPTCandidateSource", lambda *_: pytest.fail("Model was initialized"))
    with pytest.raises(ValueError, match="Insufficient scored signals.*'training': 0"):
        pilot.run_synthetic(tmp_path, "short")
    assert not (tmp_path / "short").exists()


def test_preflight_rejects_group_and_sealed_inputs(fixture, tmp_path, monkeypatch):
    grouped = fixture.assign(symbol=["A"] + ["B"] * (len(fixture) - 1))
    with pytest.raises(ValueError, match="single instrument"):
        pilot.preflight(grouped)
    sealed = fixture.copy()
    sealed.loc[len(sealed) - 1, "time"] = utc_timestamp(DEFAULT_HOLDOUT_START)
    with pytest.raises(ValueError, match="sealed cutoff"):
        pilot.preflight(sealed)
    target = tmp_path / "final_holdout"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(baseline, "make_synthetic_ohlcv", lambda *_: pytest.fail("Fixture was generated"))
    with pytest.raises(ValueError, match="sealed partition"):
        pilot.run_synthetic(alias, "blocked")
    assert not list(target.iterdir())


def test_pilot_exports_frozen_artifacts_and_shares_training_scorer(fixture, gradient_trace, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("An excluded input, training, alignment or evaluation path was reached")

    for owner, name in ((AlphaEngine, "train"), (AlphaEngine, "_apply_corr_penalty"), (MT5Backtest, "evaluate"),
                        (MT5DataManager, "load"), (MT5DataManager, "_align_timelines"), (pd, "read_parquet"),
                        (research, "final_evaluate"), (research, "prepare_split"), (research, "checked_partition")):
        monkeypatch.setattr(owner, name, forbidden)

    windows = pilot.preflight(fixture)["roles"]
    directory = tmp_path / "pilot"
    stage_reads, scorer_calls, forward_shapes = [], [], []
    prefix, score, forward = pilot._prefix, AlphaEngine.score_formula, AlphaGPT.forward

    def check_prefix(frame, window):
        if window == windows["selection_validation"]:
            assert (directory / "training.json").is_file()
            assert (directory / "trained_state.pt").is_file()
            assert len(gradient_trace) == 2
        if window == windows["development_evaluation"]:
            assert read_json(directory / "selection.json")["selection_biased"] is True
        stage_reads.append(window)
        return prefix(frame, window)

    def check_score(attempt, formula, features, labels, folds, **kwargs):
        assert kwargs["score_validation"] is False and kwargs["corr_adjust"] is None
        assert kwargs["bt"].allow_short is False and kwargs["bt"].cost_rate == .0003
        assert folds == [{"train_start": 698, "train_end": 1100}]
        assert features.shape == (1, FORMULA_VOCAB.feature_count, 1102) and labels.shape == (1, 1102)
        scorer_calls.append((attempt, formula))
        return score(attempt, formula, features, labels, folds, **kwargs)

    def check_forward(model, inputs):
        assert model.training and inputs.device.type == "cpu"
        logits, *rest = forward(model, inputs)
        assert logits.shape == (len(inputs), FORMULA_VOCAB.size)
        forward_shapes.append(tuple(inputs.shape))
        return (logits, *rest)

    monkeypatch.setattr(pilot, "_prefix", check_prefix)
    monkeypatch.setattr(AlphaEngine, "score_formula", staticmethod(check_score))
    monkeypatch.setattr(AlphaGPT, "forward", check_forward)

    report = pilot.run_synthetic(tmp_path, "pilot")
    assert stage_reads == list(windows.values())
    assert len(gradient_trace) == 2
    assert forward_shapes == [(size, length) for _ in range(2) for size in (3, 1)
                              for length in range(1, ModelConfig.MAX_FORMULA_LEN + 1)]
    assert len(scorer_calls) == 14

    manifest = read_json(directory / "manifest.json")
    training = read_json(directory / "training.json")
    selection = read_json(directory / "selection.json")
    completed = read_json(directory / "completed.json")
    initial = torch.load(directory / "initial_state.pt", map_location="cpu", weights_only=True)
    trained = torch.load(directory / "trained_state.pt", map_location="cpu", weights_only=True)
    for payload in (manifest, training, selection, completed, report, initial, trained):
        assert {key: payload[key] for key in artifact_versions()} == artifact_versions()
        assert payload["protocol"] == pilot.PROTOCOL_VERSION
    for payload in (training, selection, completed, report, trained):
        assert payload["manifest_sha256"] == sha256(directory / "manifest.json")
    assert manifest["preflight"]["roles"] == windows
    assert set(manifest["methods"]) == set(report["methods"])
    assert manifest["seeds"] == {"fixture": 416, "alphagpt_init_torch_and_replay": 42, "random_search": 42}
    assert manifest["model"]["architecture"] == "AlphaGPT"
    assert manifest["model"]["optimizer"]["type"] == "AdamW"
    assert manifest["entropy"]["floor_threshold"] == 1.0
    assert manifest["grammar"]["ordered_tokens"] == list(FORMULA_VOCAB.token_names)
    assert manifest["runtime"]["device"] == "cpu" and manifest["runtime"]["deterministic_algorithms"]
    assert manifest["initial_state_sha256"] == sha256(directory / "initial_state.pt")
    assert training["trained_state_sha256"] == selection["trained_state_sha256"] == sha256(directory / "trained_state.pt")
    assert selection["training_sha256"] == sha256(directory / "training.json")
    assert report["selection_sha256"] == sha256(directory / "selection.json")
    assert completed["artifacts_sha256"] == {path.name: sha256(path) for path in directory.iterdir()
                                              if path.name != "completed.json"}
    assert initial["alphagpt"]["optimizer_state_dict"]["state"] == {}
    assert trained["alphagpt"]["optimizer_steps"] == 2
    assert not torch.equal(initial["alphagpt"]["torch_cpu_rng"], trained["alphagpt"]["torch_cpu_rng"])
    assert initial["alphagpt"]["python_replay_rng"] != trained["alphagpt"]["python_replay_rng"]
    assert initial["random_formula_search_rng"] != trained["random_formula_search_rng"]
    assert initial["alphagpt"]["model_state_dict"]["token_emb.weight"].shape[0] == FORMULA_VOCAB.size

    alpha = training["methods"]["alphagpt"]
    random_arm = training["methods"]["random_formula_search"]
    assert alpha["attempted"] == random_arm["attempted"] == 8
    assert alpha["training_scoring_calls"] == 6 and random_arm["training_scoring_calls"] == 8
    assert alpha["correlation_pool"] == random_arm["correlation_pool"] == pilot.CORRELATION_POOL_POLICY
    assert alpha["replay"] == {"elite_attempts": 1, "bootstrap_attempts": 1, "policy_likelihood_evaluations": 2,
                               "training_scoring_calls": 0, "cached_rewards_reused": 2}
    assert report["achieved_budget_equality"] == {"attempted": True, "unique_training_evaluations": False,
                                                  "training_scoring_calls": False}
    sampler = baseline.formula_sampler(StackVM())
    for row in alpha["attempts"]:
        baseline._check_formula(tuple(row["formula"]), sampler)
        assert len(row["entropy_by_token"]) == ModelConfig.MAX_FORMULA_LEN
        for point in row["entropy_by_token"]:
            assert point["max_entropy"] == math.log(point["legal_token_count"])
            assert 0 <= point["raw_entropy"] <= point["max_entropy"] + 1e-6
    assert set(report["methods"]) == {"cash", "buy_and_hold", "momentum_20", "mean_reversion_sma_20",
                                       "random_formula_search", "alphagpt"}
    schedule = windows["development_evaluation"]
    for result in report["methods"].values():
        assert result["status"] == "ok"
        metrics = result["metrics"]
        assert metrics["first_execution_time"] == utc_timestamp(schedule["first_execution_open_utc"])
        assert metrics["last_execution_time"] == utc_timestamp(schedule["last_label_and_liquidation_open_utc"])
        assert 0 <= metrics["position_exposure"] <= 1
    for method in selection["methods"].values():
        assert method["champion"] == max(method["candidates"], key=lambda row: (row["metrics"]["total_return"], -row["attempt"]))
    with pytest.raises(FileExistsError):
        pilot.run_synthetic(tmp_path, "pilot")
    assert len(gradient_trace) == 2


def test_validation_and_development_perturbations_respect_frozen_boundaries(fixture, gradient_trace, tmp_path, monkeypatch):
    def run(frame, name):
        gradient_trace.clear()
        monkeypatch.setattr(baseline, "make_synthetic_ohlcv", lambda *_: frame)
        report = pilot.run_synthetic(tmp_path, name)
        path = tmp_path / name
        training = without_timing(read_json(path / "training.json")["methods"])
        selection = without_timing(read_json(path / "selection.json")["methods"])
        state = torch.load(path / "trained_state.pt", map_location="cpu", weights_only=True)["alphagpt"]
        return training, selection, without_timing(report["methods"]), state["torch_cpu_rng"], tuple(gradient_trace)

    def perturb(first, stop):
        changed = fixture.copy()
        prices = ["open", "high", "low", "close"]
        changed.loc[first:stop - 1, prices] *= np.linspace(.8, 1.3, stop - first)[:, None]
        changed.loc[first:stop - 1, "time"] += 3600
        return changed

    original = run(fixture, "original")
    validation = run(perturb(1120, 1360), "validation_changed")
    development = run(perturb(1360, 1600), "development_changed")
    assert original[0] == validation[0] == development[0]
    assert original[4] == validation[4] == development[4] and len(original[4]) == 2
    assert torch.equal(original[3], validation[3]) and torch.equal(original[3], development[3])
    assert original[1] != validation[1]
    assert original[1] == development[1]
    assert original[2] != development[2]


@pytest.mark.parametrize(("attempt_cap", "score_cap", "expected_attempts", "expected_calls"),
                         [(3, 3, 0, 0), (8, 2, 0, 0), (7, 7, 4, 3), (8, 3, 4, 3), (8, 6, 8, 6), (12, 12, 8, 6)])
def test_full_batch_admission_counts_cached_replay_at_unique_cap(
    attempt_cap, score_cap, expected_attempts, expected_calls, gradient_trace,
):
    calls = []

    def score(attempt, formula):
        assert formula not in calls
        assert len(calls) < score_cap
        calls.append(formula)
        return {"status": "ok", "reward": float(attempt)}

    with pilot._deterministic_cpu():
        source = pilot.AlphaGPTCandidateSource(pilot.INITIAL_SEED)
        report = pilot._search(source, baseline.formula_sampler(StackVM()), score,
                               max_attempts=attempt_cap, max_unique=score_cap)
    assert len(calls) == report["training_scoring_calls"] == report["unique_training_evaluations"] == expected_calls
    assert report["attempted"] == expected_attempts
    assert report["replay"]["training_scoring_calls"] == 0
    assert report["replay"]["cached_rewards_reused"] == len(gradient_trace) == expected_attempts // 4
    assert source.at_batch_boundary
    if expected_attempts < 8:
        assert report["stop"] == "next_batch_exceeds_remaining_budget"
    if attempt_cap > 8:
        assert report["stop"] == "optimizer_step_cap"


def test_gradients_respond_to_training_rewards_and_rng_is_private(gradient_trace):
    public_torch_rng, public_python_rng = torch.get_rng_state(), random.getstate()
    assert [field.name for field in fields(baseline.TrainingFeedback)] == ["attempt", "status", "reward"]
    with pilot._deterministic_cpu():
        sampler = baseline.formula_sampler(StackVM())
        traces = []
        for changed in (False, True):
            source = pilot.AlphaGPTCandidateSource(pilot.INITIAL_SEED, steps=1)

            def score(attempt, _tokens):
                reward = -10.0 if changed and attempt == 1 else float(attempt)
                return {"status": "ok", "reward": reward}

            report = pilot._search(source, sampler, score, max_attempts=4, max_unique=3)
            traces.append([row["formula"] for row in report["attempts"]])
    assert traces[0] == traces[1]
    assert len(gradient_trace) == 2 and gradient_trace[0] != gradient_trace[1]
    assert torch.equal(torch.get_rng_state(), public_torch_rng) and random.getstate() == public_python_rng


def test_shared_meter_records_invalid_duplicate_and_failed_scores():
    sampler = baseline.formula_sampler(StackVM())
    random_source = baseline.RandomFormulaSource(pilot.INITIAL_SEED, sampler)
    one, two, three, spare = [random_source.propose() for _ in range(4)]
    proposals = iter([baseline.Proposal((-1,) * ModelConfig.MAX_FORMULA_LEN), one, one, two, three, spare])
    feedback = []

    class ScriptedSource:
        name = "scripted"

        def propose(self):
            return next(proposals)

        def observe(self, record):
            feedback.append(record)

    score_calls = []
    results = iter([{"status": "ok", "reward": 1.5}, {"status": "const", "reward": -2.0},
                    {"status": "ok", "reward": float("nan")}])

    def score(attempt, tokens):
        score_calls.append((attempt, tokens))
        return next(results)

    report = pilot._search(ScriptedSource(), sampler, score, max_attempts=6, max_unique=3)
    assert report["attempted"] == 5 and report["training_scoring_calls"] == len(score_calls) == 3
    assert report["training_failures"] == 2 and report["invalid_syntax"] == report["cached_rewards_reused"] == 1
    assert report["stop"] == "training_evaluation_cap"
    assert score_calls == [(2, one.tokens), (4, two.tokens), (5, three.tokens)]
    assert [row.status for row in feedback] == ["invalid_syntax", "ok", "duplicate", "const", "error"]
    assert [row.reward for row in feedback] == [None, 1.5, 1.5, -2.0, None]


@pytest.mark.parametrize("rate", [0.0, .0003])
def test_identical_weights_share_the_same_account_metrics(fixture, rate):
    window = pilot.preflight(fixture)["roles"]["development_evaluation"]
    series = {key: value[0] for key, value in pilot._prefix(fixture, window).items()}
    ledger = BacktestEngine([], rate)
    factor = torch.linspace(-1.0, 2.0, len(series["time"]))
    weights = MT5Backtest(cost_rate=rate, allow_short=False).positions(factor).numpy()
    assert pilot._account(ledger, series, window, factor) == pilot._account(ledger, series, window, factor, weights=weights)
