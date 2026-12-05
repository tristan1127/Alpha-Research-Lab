"""Phase 5A-1: synthetic prices only; real performance acceptance is owner-visible CLI."""
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import signal
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from data_pipeline.sources.common import fingerprint
from data_pipeline.sources.datasets import build_dataset, load_panel, temporal_columns
from data_pipeline.sources.stooq import CAPABILITIES
from joint_research import features as f
from joint_research import runner as r
from joint_research.scoring import JointScorer, aggregate, score_positions
from model_core.config import ModelConfig
from model_core.vocab import FORMULA_VOCAB


def ids(*names):
    return [FORMULA_VOCAB.token_names.index(n) for n in names]


def raw_frame(symbol="AAA.US", seed=1, days=None):
    days = pd.bdate_range("2000-01-03", "2023-12-29") if days is None else days
    rng = np.random.default_rng(seed)
    op = 100 * np.exp(np.cumsum(rng.normal(.0001, .008, len(days))))
    cl = op * np.exp(rng.normal(0, .004, len(days)))
    return pd.DataFrame({"symbol": symbol, "time": days.as_unit("s").astype(np.int64),
                         "date": days.strftime("%Y-%m-%d"), "frequency": "D1",
                         "open": op, "high": np.maximum(op, cl) * 1.003,
                         "low": np.minimum(op, cl) * .997, "close": cl,
                         "volume": rng.integers(100_000, 900_000, len(days)), "valid": True, "review_required": False})


def panel_from_raw(frame):
    frame = temporal_columns(frame, "2006-12-30")
    frame = frame[frame.date <= "2017-12-31"]
    values = frame[[f"{k}_relative" for k in ("open", "high", "low", "close", "volume")]].to_numpy(np.float32)[None]
    return {"symbols": ["AAA.US"], "dates": frame.date.to_numpy(), "values": values,
            "features": [f"{k}_relative" for k in ("open", "high", "low", "close", "volume")],
            "valid_mask": np.isfinite(values), "calendar_mask": np.ones(values.shape[:2], bool),
            "membership_mask": frame.membership.to_numpy()[None],
            "signal_mask": (frame.label_valid & frame.role.eq("training")).to_numpy()[None],
            "labels": frame.label.to_numpy(np.float32)[None],
            "label_maturity_time": frame.label_maturity_time.fillna(-1).to_numpy(np.int64)[None]}


@pytest.fixture(scope="module")
def raw_panel():
    return panel_from_raw(raw_frame())


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("joint-dataset")
    symbols = ["AAA.US", "BBB.US", "CCC.US", "DDD.US"]
    frames = {s: raw_frame(s, i + 1) for i, s in enumerate(symbols)}
    frames["BBB.US"] = frames["BBB.US"].drop(index=[100, 1100, 2100]).reset_index(drop=True)
    source = SimpleNamespace(capabilities=CAPABILITIES, version="synthetic-v1", archives={},
                             read=lambda member, **kwargs: frames[member["symbol"]].copy())
    universe = {"provider": "stooq", "snapshot": source.version, "name": "us-equity", "selection_as_of": "2006-12-29",
                "membership_effective": "2006-12-30", "members": [{"symbol": s, "asset_class": "equity"} for s in symbols]}
    universe["universe_id"] = fingerprint(universe)
    path, _ = build_dataset(source, universe, root)
    return path


def tiny_config(**changes):
    return {"universe_size": 4, "single_asset": "AAA.US", "batch_size": 4, "updates": 2,
            "seeds": [42], "threads": 1, "shortlist": 2, "asset_batch_size": 2,
            "model": {"d_model": 16, "nhead": 4, "num_layers": 1, "dim_feedforward": 32, "num_loops": 1}, **changes}


@pytest.fixture(autouse=True)
def limited_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_bridge_axes_vocab_and_future_perturbation(raw_panel):
    a = f.bridge(raw_panel, stage="training")
    future = copy.deepcopy(raw_panel)
    future["values"][:, 3200:] *= 7
    b = f.bridge(future, stage="training")
    assert a.values.shape == (1, 8, len(raw_panel["dates"]))
    assert len(f.FEATURE_REVIEW) == 65 and len(f.OP_HISTORY) + len(f.BLOCKED_OPS) == 62
    torch.testing.assert_close(a.values[..., :3200], b.values[..., :3200], equal_nan=True, rtol=0, atol=0)
    assert torch.equal(a.score_mask[..., :3200], b.score_mask[..., :3200])
    assert not a.score_mask[..., :698].any()
    assert torch.isnan(a.values[..., :199]).all()
    wrong = {**raw_panel, "features": ["open", "high", "low", "close", "volume"]}
    with pytest.raises(ValueError, match="relative"):
        f.bridge(wrong, stage="training")


@pytest.mark.parametrize("price_scale,volume_scale", [(1e-7, 1e9), (1e7, 1e-7), (3.5, 21.)])
def test_scale_invariance_from_ohlcv_through_compositions(price_scale, volume_scale):
    raw = raw_frame()
    baseline = f.bridge(panel_from_raw(raw), stage="training")
    raw[["open", "high", "low", "close"]] *= price_scale
    raw["volume"] = raw.volume.astype(float) * volume_scale
    scaled = f.bridge(panel_from_raw(raw), stage="training")
    torch.testing.assert_close(baseline.values, scaled.values, equal_nan=True, atol=2e-5, rtol=2e-5)
    vm = f.MaskedStackVM()
    for formula in (ids("RET20"), ids("RET", "RVOL", "DIV", "HL_RANGE", "MUL", "TS_MEAN_20")):
        x, m = vm.execute(formula, baseline)
        y, n = vm.execute(formula, scaled)
        assert torch.equal(m, n)
        torch.testing.assert_close(x, y, equal_nan=True, atol=3e-4, rtol=3e-4)


@pytest.mark.parametrize("name", list(f.OP_HISTORY))
def test_every_allowed_operator_is_causal_and_mask_isolated(raw_panel, name):
    p = copy.deepcopy(raw_panel)
    p["valid_mask"][:, 2600] = False
    first = f.bridge(p, stage="training")
    p["values"][:, 2600] = 1e25  # Explicitly invalid payload must have no effect.
    p["values"][:, 3200:] = 2e10
    second = f.bridge(p, stage="training")
    vm = f.MaskedStackVM()
    op = ids(name)[0]
    formula = ids(*(["RET"] * vm.arity_map[op])) + [op]
    x, m = vm.execute(formula, first)
    y, n = vm.execute(formula, second)
    assert torch.equal(m[..., :3200], n[..., :3200])
    torch.testing.assert_close(x[..., :3200], y[..., :3200], equal_nan=True, rtol=0, atol=0)
    assert not m[:, 2600].any()
    assert not (first.score_mask & ~m).any()


def test_membership_exit_maturity_and_missing_calendar(raw_panel):
    p = copy.deepcopy(raw_panel)
    p["membership_mask"][:, 2800:] = False
    a = f.bridge(p, stage="training")
    assert not a.score_mask[:, 2798:].any()  # No target crossing exit.
    assert torch.isnan(a.values[..., 2800:]).all()
    p["calendar_mask"][:, 2400] = False
    b = f.bridge(p, stage="training")
    assert b.values.shape[-1] == a.values.shape[-1] - 1
    assert p["dates"][2400] not in b.dates[0]
    p["label_maturity_time"][:, 2500] = -1
    assert not f.bridge(p, stage="training").score_mask[0, 2499]


def test_future_labels_do_not_change_features(raw_panel):
    a = f.bridge(raw_panel, stage="training")
    p = copy.deepcopy(raw_panel)
    p["labels"] *= -10
    b = f.bridge(p, stage="training")
    torch.testing.assert_close(a.values, b.values, equal_nan=True, rtol=0, atol=0)


def test_reentry_does_not_use_inactive_prices_or_previous_close(raw_panel):
    p = copy.deepcopy(raw_panel)
    p["membership_mask"][:, 2800:2850] = False
    a = f.bridge(p, stage="training")
    p["values"][:, 2800:2851] = 1e10  # Includes first re-entry's ratio to inactive previous close.
    b = f.bridge(p, stage="training")
    torch.testing.assert_close(a.values, b.values, equal_nan=True, rtol=0, atol=0)
    assert torch.equal(a.score_mask, b.score_mask)


def test_bridge_enforces_purge_even_if_input_signal_mask_is_overbroad(raw_panel):
    p = copy.deepcopy(raw_panel)
    p["signal_mask"][:] = True
    p["labels"][:] = .001
    out = f.bridge(p, stage="training")
    assert not out.score_mask[:, -20:].any()


def test_assets_are_isolated_and_default_model_is_identical(dataset):
    p = f.load_panels(dataset, ["AAA.US", "BBB.US"], "training")[0]
    original, _ = f.MaskedStackVM().execute(ids("RET20", "TS_MEAN_20"), p)
    p.values[1] = 1e15
    p.valid[1] = False
    changed, _ = f.MaskedStackVM().execute(ids("RET20", "TS_MEAN_20"), p)
    torch.testing.assert_close(original[0], changed[0], equal_nan=True, rtol=0, atol=0)
    torch.manual_seed(42)
    legacy = r.AlphaGPT().state_dict()
    torch.manual_seed(42)
    configured = r.configured_model(r.MODEL).state_dict()
    assert_nested_equal(legacy, configured)


def test_batch_context_and_phase_boundaries(dataset):
    symbols = ["AAA.US", "BBB.US", "CCC.US"]
    one = f.load_panels(dataset, symbols, "training", asset_batch_size=1)
    many = f.load_panels(dataset, symbols, "training", asset_batch_size=3)
    for i, p in enumerate(one):
        n = p.values.shape[-1]
        torch.testing.assert_close(p.values[0], many[0].values[i, :, :n], equal_nan=True, rtol=0, atol=0)
        assert torch.equal(p.score_mask[0], many[0].score_mask[i, :n])
    s1, s2 = JointScorer(one), JointScorer(many)
    assert s1.score(ids("RET20"))["reward"] == s2.score(ids("RET20"))["reward"]
    for stage, begin, end in (("training", "2006-12-30", "2017-12-31"), ("selection", "2018-01-01", "2020-12-31"),
                               ("development", "2021-01-01", "2023-12-31")):
        p = f.load_panels(dataset, [symbols[0]], stage)[0]
        scored = p.dates[p.score_mask.numpy()]
        assert (scored >= begin).all() and (scored <= end).all()
        assert not p.score_mask[0, -20:].any() if stage != "development" else not p.score_mask[0, -2:].any()
    # Time partition restart uses full earlier context, not a fresh zero-padded window.
    train = f.load_panels(dataset, [symbols[0]], "training")[0]
    selection = f.load_panels(dataset, [symbols[0]], "selection")[0]
    torch.testing.assert_close(train.values, selection.values[..., :train.values.shape[-1]], equal_nan=True, rtol=0, atol=0)


def test_equal_asset_reward_penalty_cost_and_no_double_shift(raw_panel):
    assert aggregate([{"score": 1, "observations": 100}, {"score": 3, "observations": 10000}]) == 2
    assert aggregate([{"score": 1}, {"score": 3}], .5) == 1.5
    p = f.bridge(raw_panel, stage="training")
    p.score_mask[:] = False
    p.score_mask[:, 2000:2004] = True
    p.labels[:] = float("nan")
    p.labels[:, 2000:2004] = torch.log1p(torch.tensor([.01, .02, -.01, 0.]))
    position = torch.ones_like(p.labels)
    row = score_positions(position, torch.ones_like(p.score_mask), p, {"cost_bps": 10., "min_observations": 2})[0]
    assert row["mean_proxy_return"] == pytest.approx((.01 + .02 - .01 - .002) / 4, abs=1e-8)
    bad = torch.ones_like(p.score_mask)
    bad[:, 2001] = False
    assert score_positions(position, bad, p, {"cost_bps": 10., "min_observations": 2})[0]["score"] == -5
    assert torch.isnan(p.labels[:, 1999]).all()


def test_scorer_cache_budget_and_rejected_features(raw_panel):
    p = f.bridge(raw_panel, stage="training")
    scorer = JointScorer([p])
    scorer.score(ids("RET"))
    scorer.score(ids("RET"))
    assert scorer.counters["scorer_calls"] == 1 and scorer.counters["cache_hits"] == 1
    assert scorer.counters["formula_asset_time"] == p.cells
    for formula in (ids("ATR"), ids("RET", "CS_RANK"), ids("RET", "EMA_20"), ids("RET", "RET")):
        with pytest.raises(ValueError):
            f.MaskedStackVM().execute(formula, p)


def test_frozen_rosters_settings_and_temporal_rejection(dataset, tmp_path):
    p = r.freeze(dataset, tiny_config(), tmp_path / "freeze")
    assert not set(p["training_assets"]) & set(p["holdout_assets"])
    assert "AAA.US" in p["training_assets"]
    assert p["training_assets"] == p["selection_assets"]
    assert r.checked_protocol(tmp_path / "freeze/protocol.json") == p
    prior = ModelConfig.MAX_FORMULA_LEN
    with r.settings(p["config"]):
        assert ModelConfig.MAX_FORMULA_LEN == 8
    assert ModelConfig.MAX_FORMULA_LEN == prior
    altered = json.loads(Path(dataset).read_text())
    altered["universe"]["membership_effective"] = "2018-01-01"
    altered["dataset_id"] = fingerprint({k: v for k, v in altered.items() if k != "dataset_id"})
    path = Path(dataset).with_name("late.json")
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="backfill"):
        r.freeze(path, tiny_config(), tmp_path / "late")
    with pytest.raises(ValueError, match="Model expansion"):
        r.config_checked({"model": {"d_model": 192}})
    with pytest.raises(ValueError, match="private"):
        r.output_dir(r.ROOT / "research_runs/should-not-exist")


def assert_nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_nested_equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_nested_equal(x, y)
    else:
        assert a == b


def test_all_controls_resume_and_staged_asset_holdout(dataset, tmp_path, monkeypatch):
    p = r.freeze(dataset, tiny_config(), tmp_path / "whole")
    seen = []
    loader = r.panel_for
    def audit(protocol, stage, symbols):
        seen.append((stage, list(symbols)))
        return loader(protocol, stage, symbols)
    monkeypatch.setattr(r, "panel_for", audit)
    outputs = {}
    for arm in "ACDS":
        outputs[arm] = r.run_training(p, tmp_path / "whole", arm, 42)
    assert outputs["A"]["initial_weights"] == outputs["C"]["initial_weights"] == outputs["S"]["initial_weights"]
    assert outputs["A"]["final_weights"] != outputs["A"]["initial_weights"]
    assert outputs["C"]["initial_weights"] == outputs["C"]["final_weights"]
    assert {v["counters"]["formula_attempts"] for v in outputs.values()} == {8}
    assert {v["counters"]["fresh_generated"] for v in outputs.values()} == {6}
    assert outputs["D"]["counters"]["optimizer_updates"] == outputs["C"]["counters"]["optimizer_updates"] == 0
    assert outputs["S"]["counters"]["formula_asset_time"] < outputs["A"]["counters"]["formula_asset_time"]
    assert all(not set(roster) & set(p["holdout_assets"]) for _, roster in seen)
    assert seen[-1] == ("training", ["AAA.US"])
    r.run_training(p, tmp_path / "paused", "A", 42, stop_after=1)
    resumed = r.run_training(p, tmp_path / "paused", "A", 42, resume=True)
    assert resumed["counters"] == outputs["A"]["counters"]
    a = r.read_checkpoint(tmp_path / "whole/A-seed42/checkpoint.pt", p, "A", 42)
    b = r.read_checkpoint(tmp_path / "paused/A-seed42/checkpoint.pt", p, "A", 42)
    assert_nested_equal(a["policy"], b["policy"])
    assert a["cache"] == b["cache"]
    for x, y in zip(a["logs"], b["logs"]):
        for key in ("mean_reward", "mean_entropy", "loss", "best_reward", "counters"):
            assert x[key] == y[key]
    for arm in "ACDS":
        selection = r.run_selection(p, tmp_path / "whole", arm, 42)
        assert seen[-1] == ("selection", p["selection_assets"])
        evaluation = r.run_evaluation(p, tmp_path / "whole", arm, 42)
        assert evaluation["formula"] == selection["selected"]["formula"]
        assert seen[-1] == ("development", p["holdout_assets"])
        assert len(evaluation["asset_holdout"]["score"]["assets"]) == len(p["holdout_assets"])
        assert "equal_exposure" in evaluation["common"]["baselines"]
    assert (tmp_path / "whole/A-seed42/progress.png").exists()
    assert len(r.inspect_results(p, tmp_path / "whole")["runs"]) == 4


def test_budget_stop_and_resume_reject_wrong_protocol(dataset, tmp_path):
    p = r.freeze(dataset, tiny_config(budget={"formula_attempts": 4}), tmp_path / "budget")
    result = r.run_training(p, tmp_path / "budget", "A", 42)
    assert result["round"] == 1 and result["status"].startswith("budget_exhausted")
    assert result["counters"]["formula_attempts"] == 4
    bad = {**p, "protocol_id": "changed"}
    with pytest.raises(ValueError, match="mismatch"):
        r.read_checkpoint(tmp_path / "budget/A-seed42/checkpoint.pt", bad, "A", 42)


def test_sigint_finishes_one_atomic_batch_and_hard_kill_reservation(dataset, tmp_path, monkeypatch):
    p = r.freeze(dataset, tiny_config(), tmp_path / "signal")
    original = JointScorer.score
    invoked = False
    def interrupt_once(self, formula):
        nonlocal invoked
        if not invoked:
            invoked = True
            os.kill(os.getpid(), signal.SIGINT)
        return original(self, formula)
    monkeypatch.setattr(JointScorer, "score", interrupt_once)
    result = r.run_training(p, tmp_path / "signal", "A", 42)
    assert result["round"] == 1 and result["stop_requested"]
    folder = tmp_path / "signal/A-seed42"
    assert not (folder / "pending.json").exists()
    # A hard kill before the next commit is conservatively charged, not hidden.
    marker = {"id": "test-crash", "round": 2, "reservation": {"formula_attempts": 4, "scorer_calls": 4, "formula_asset_time": 1000}}
    (folder / "pending.json").write_text(json.dumps(marker))
    resumed = r.run_training(p, tmp_path / "signal", "A", 42, resume=True)
    assert resumed["status"].startswith("budget_exhausted")
    assert resumed["lost_work_upper_bound"] == marker["reservation"]
    assert resumed["accounted_reservations"] == ["test-crash"]
    before = (folder / "checkpoint.pt").read_bytes()
    r.run_training(p, tmp_path / "signal", "A", 42, resume=True)
    assert (folder / "checkpoint.pt").read_bytes() == before


def test_cli_freeze_dry_run_train_resume_select_evaluate_inspect(dataset, tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(tiny_config(arms=["A"], updates=2)))
    root = tmp_path / "cli"
    def cli(*args):
        result = subprocess.run([sys.executable, "-m", "joint_research", *map(str, args)],
                                cwd=r.ROOT, text=True, capture_output=True, timeout=120)
        assert result.returncode == 0, result.stderr[-2000:]
        return result.stdout
    cli("freeze", "--config", config, "--manifest", dataset, "--output", root)
    protocol = root / "protocol.json"
    assert '"dry_run": true' in cli("train", "--protocol", protocol, "--dry-run")
    assert not (root / "A-seed42/checkpoint.pt").exists()
    cli("train", "--protocol", protocol, "--stop-after", "1")
    cli("resume", "--protocol", protocol, "--checkpoint", root / "A-seed42/checkpoint.pt")
    cli("select", "--protocol", protocol)
    cli("evaluate", "--protocol", protocol)
    result = json.loads(cli("inspect", "--protocol", protocol))
    assert result["runs"][0]["development"]["asset_holdout"]


def test_fixed_benchmark_never_samples_or_updates(raw_panel, tmp_path, monkeypatch):
    panel = f.bridge(raw_panel, stage="training")
    symbols = [f"S{i:02}.US" for i in range(20)]
    many = replace(panel, symbols=tuple(symbols), dates=np.repeat(panel.dates, 20, axis=0),
                   values=panel.values.repeat(20, 1, 1), valid=panel.valid.repeat(20, 1, 1),
                   score_mask=panel.score_mask.repeat(20, 1), labels=panel.labels.repeat(20, 1), raw_returns=panel.raw_returns.repeat(20, 1))
    monkeypatch.setattr(r, "checked_manifest", lambda _: (None, {"dataset_id": "synthetic", "universe": {"members": [{"symbol": s} for s in symbols]}}))
    monkeypatch.setattr(r, "load_panels", lambda *args, **kwargs: [many])
    def prohibited(*args, **kwargs):
        raise AssertionError("Acceptance benchmark must not generate candidates or update weights")
    monkeypatch.setattr(torch.optim.AdamW, "step", prohibited)
    monkeypatch.setattr(torch.distributions.Categorical, "sample", prohibited)
    out = r.benchmark("synthetic", tmp_path / "benchmark", batch_size=32, threads=1)
    assert out["optimizer_updates"] == out["candidate_generations"] == 0
    assert out["counters"]["scorer_calls"] == 32
    assert all(row["calls"] == 8 for row in out["fixed_formula_timings"])
