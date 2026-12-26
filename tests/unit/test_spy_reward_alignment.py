"""Offline contract and four-arm smoke tests for the reward-alignment protocol."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from studies import alphagpt_pilot as pilot
from studies import baseline_research as baseline
from studies import spy_reward_alignment as alignment
from backtest_viz.engine import BacktestEngine
from backtest_viz.metrics import cost_rate_from_percent
from model_core.vm import StackVM
from research import read_json, sha256, write_json


@pytest.fixture
def training():
    frame = baseline.make_synthetic_ohlcv(pilot.FIXTURE_SEED, pilot.BARS)
    window = pilot.preflight(frame)["roles"]["training"]
    return frame, window, pilot._prefix(frame, window)


def test_exact_ledger_cash_entry_exit_and_continuous_drift():
    opens = torch.tensor([100.0, 100.0, 110.0, 110.0], dtype=torch.float64)
    raw = {key: opens for key in ("open", "high", "low", "close", "volume")}
    raw["time"] = torch.arange(4) * 86_400
    c = cost_rate_from_percent(.02, .01)
    assert c == alignment.RATE
    ledger = BacktestEngine([], c)
    window = {"signal_start": 0, "signal_stop": 2, "causal_prefix_stop": 4}

    def account(weight):
        return pilot._ledger_result(ledger, raw, window, torch.zeros_like(opens), weights=np.full(4, weight))

    cash = account(0)
    assert alignment.ledger_log(cash) == 0.0 and not cash.transaction_costs.any()
    full = account(1)
    assert full.equity[0] == pytest.approx(1 / (1 + c))
    assert full.equity[-1] == pytest.approx(1.1 * (1 - c) / (1 + c))
    assert np.all(full.transaction_costs[[0, -1]] > 0)
    half = account(0.5)
    entry = 1 / (1 + c / 2)
    middle = (1.05 - .55 * c) * entry / (1 - c / 2)
    assert list(half.equity) == pytest.approx([entry, middle, middle * (1 - c / 2)])
    assert all(half.transaction_costs > 0) and half.units[-1] == 0
    assert half.cash == pytest.approx(half.equity - half.units * half.open)
    assert half.transaction_costs == pytest.approx(c * abs(np.diff(np.r_[0, half.units])) * half.open)
    assert alignment.ledger_log(half) == pytest.approx(np.log1p(half.pnl).sum())
    assert alignment.ledger_log(half) == pytest.approx(math.log1p(half.total_return))


def test_dual_score_reuses_vm_and_original_score(training, monkeypatch):
    _, window, raw = training
    vm = StackVM()
    sampler = baseline.formula_sampler(vm)
    formula = baseline.RandomFormulaSource(42, sampler).propose().tokens
    reference, _ = pilot._training_scorer(raw, window, vm, alignment.RATE)
    original = reference(1, formula)
    assert original["status"] == "ok"
    execute = vm.execute
    seen = []

    def counted(tokens, feat):
        seen.append(tokens)
        return execute(tokens, feat)

    monkeypatch.setattr(vm, "execute", counted)
    result = alignment.dual_scorer(raw, window, vm)(1, formula)
    assert len(seen) == 1
    assert result["original"] == original["reward"]
    account = pilot._ledger_result(BacktestEngine([], alignment.RATE), {k: v[0] for k, v in raw.items()},
                                   window, original["res"][0])
    assert result["exact"] == alignment.ledger_log(account)


def test_future_change_cannot_enter_dual_reward(training):
    frame, window, raw = training
    vm = StackVM()
    formula = baseline.RandomFormulaSource(42, baseline.formula_sampler(vm)).propose().tokens
    changed = frame.copy()
    changed.loc[window["causal_prefix_stop"]:, ["open", "high", "low", "close"]] *= 1000
    later = pilot._prefix(changed, window)
    left = alignment.dual_scorer(raw, window, vm)(1, formula)
    right = alignment.dual_scorer(later, window, vm)(1, formula)
    ignore_clock = {"proxy_time", "ledger_time"}
    assert {k: v for k, v in left.items() if k not in ignore_clock} == {
        k: v for k, v in right.items() if k not in ignore_clock}


def test_purge_and_label_maturity():
    windows = list(alignment.WINDOWS.values())
    for first, second in zip(windows, windows[1:]):
        assert second["signal_start"] - first["signal_stop"] == 20
        assert first["causal_prefix_stop"] < second["signal_start"]
    assert all(window["signal_stop"] + pilot.MATURITY == window["causal_prefix_stop"] for window in windows)
    assert alignment.END_DATES["development"] < alignment.gate.SEAL


def test_prefix_reads_no_future_lines_and_rejects_holdout(tmp_path, monkeypatch):
    path = tmp_path / "bars.csv"
    path.write_bytes(b"header\nregistered\nfuture\n")
    real_open = Path.open

    class Watch:
        def __enter__(self):
            self.f = real_open(path, "rb", buffering=0)
            return self.f

        def __exit__(self, *args):
            assert self.f.tell() == len(b"header\nregistered\n")
            self.f.close()

    with monkeypatch.context() as m:
        def watched(self, mode, *, buffering):
            assert self == path and mode == "rb" and buffering == 0
            return Watch()

        m.setattr(Path, "open", watched)
        assert alignment.prefix_lines(tmp_path, "bars.csv", 1) == b"header\nregistered\n"
    holdout = tmp_path / "final_holdout"
    holdout.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(holdout)
    with pytest.raises(ValueError, match="sealed"):
        alignment.gate.development_path(alias)


@pytest.mark.parametrize("stage", ("selection", "development"))
def test_later_market_open_requires_prior_frozen_receipt(tmp_path, monkeypatch, stage):
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"code": {}, "preregistration_sha256": sha256(alignment.REGISTRATION)})
    data = tmp_path / "training"
    data.mkdir()
    candidate = data / "candidate.json"
    candidate.write_text("frozen")
    freeze = tmp_path / "training_freeze.json"
    write_json(freeze, {"protocol": alignment.PROTOCOL, "stage": "training", "root_manifest_sha256": sha256(manifest),
                        "files": alignment.file_hashes(data)})
    write_json(tmp_path / "training_receipt.json", {"status": "completed", "freeze_sha256": sha256(freeze)})
    candidate.write_text("changed")
    monkeypatch.setattr(alignment, "load_window", lambda *_: pytest.fail("Market data opened before admission"))
    with pytest.raises(ValueError, match="artifact hash"):
        alignment.worker(tmp_path, tmp_path / "unused-market", stage, {})


def test_status_penalties_nonfinite_and_no_candidate_pollution(training, monkeypatch):
    _, _, raw = training
    sampler = baseline.formula_sampler(StackVM())
    legal = baseline.RandomFormulaSource(42, sampler).propose()
    illegal = baseline.Proposal((999,), ())
    monkeypatch.setattr(alignment, "PROBES", 2)
    calls = []

    def score(attempt, _):
        calls.append(attempt)
        return alignment.penalty("const")

    rows = alignment.score_probes([illegal, legal], sampler, score)
    assert calls == [2]
    assert [(row["status"], row["original"], row["exact"], row["ledger_log"]) for row in rows] == [
        ("invalid_syntax", -5.0, -5.0, None), ("const", -2.0, -2.0, None)]
    for terminal in (float("nan"), float("inf"), 0.0, -1.0):
        with pytest.raises(ValueError, match="positive finite"):
            alignment.ledger_log(SimpleNamespace(equity=[terminal]))
    monkeypatch.setattr(pilot, "_training_scorer",
                        lambda *_: (lambda *args: {"status": "ok", "reward": float("nan")}, 252))
    with pytest.raises(ValueError, match="Nonfinite proxy score"):
        alignment.dual_scorer(raw, {"signal_start": 0, "signal_stop": 2, "causal_prefix_stop": 4}, StackVM())(1, legal.tokens)


def test_first_call_prefix_and_earliest_tie():
    arms = [{"attempt": i, "training_score_called": called} for i, called in enumerate([True, False, True, True], 1)]
    assert [row["attempt"] for row in alignment.first_calls({"attempts": arms}, 2)] == [1, 3]
    candidates = [{"attempt": 4, "metrics": {"total_return": .1}}, {"attempt": 2, "metrics": {"total_return": .1}},
                  {"attempt": 1, "metrics": {"total_return": .08}}, {"attempt": 3, "selection_error": "none"}]
    assert alignment.pick(candidates)["attempt"] == 2


def test_four_arm_smoke_golden_replay_budget_and_rng(training, tmp_path):
    _, window, raw = training
    vm = StackVM()
    sampler = baseline.formula_sampler(vm)
    score = alignment.dual_scorer(raw, window, vm)
    previous, _ = pilot._training_scorer(raw, window, vm, alignment.RATE)
    with pilot._deterministic_cpu():
        state = torch.get_rng_state().clone()
        original = pilot.AlphaGPTCandidateSource(42, steps=8, batch_size=32, study=True)
        original.max_steps = 2
        golden = pilot._search(original, sampler, previous, max_attempts=64, max_unique=48)
        for arm in (*alignment.ARMS, "B_again"):
            path = tmp_path / arm
            path.mkdir()
            alignment.train_arm(path, 42, arm[0], score, sampler, steps=2)
        assert torch.equal(state, torch.get_rng_state())

    results = {arm: read_json(tmp_path / arm / "online.json") for arm in (*alignment.ARMS, "B_again")}
    for arm, info in results.items():
        rows = info["search"]["attempts"]
        assert info["search"]["training_scoring_calls"] == 48
        assert info["optimizer_steps"] == (2 if arm[0] in ("A", "B") else 0)
        assert info["search"]["replay"]["cached_rewards_reused"] == (0 if arm == "D" else 16)
        assert not info["search"]["replay"]["training_scoring_calls"]
        assert all(row["scores"][info["channel"]] == row["training_reward"] for row in rows)
        assert len(read_json(tmp_path / arm / "probe.json")["rows"]) == 96
    for actual, expected in zip(results["A"]["search"]["attempts"], golden["attempts"], strict=True):
        for k in ("formula", "training_reward", "status", "entropy_by_token"):
            assert actual[k] == expected[k]
    for actual, expected in zip(results["A"]["batches"], original.updates, strict=True):
        assert all(actual[k] == v for k, v in expected.items())

    def saved(arm, phase):
        return torch.load(tmp_path / arm / (phase + ".pt"), weights_only=True)["alphagpt"]

    assert results["C"]["sampling_batches"] == 2 and results["C"]["parameter_delta"]["changed_values"] == 0
    assert saved("C", "initial")["optimizer_state_dict"] == saved("C", "final")["optimizer_state_dict"]
    for model in (saved("B", "initial"), saved("C", "initial"), saved("C", "final")):
        assert all(torch.equal(w, model["model_state_dict"][name]) for name, w in saved("A", "initial")["model_state_dict"].items())
    b, again = saved("B", "final"), saved("B_again", "final")
    assert all(torch.equal(w, again["model_state_dict"][name]) for name, w in b["model_state_dict"].items())
    left, right = (json.loads((tmp_path / arm / "probe.json").read_bytes())["rows"] for arm in ("B", "B_again"))
    assert [{k: v for k, v in row.items() if not k.endswith("_time")} for row in left] == [
        {k: v for k, v in row.items() if not k.endswith("_time")} for row in right]
