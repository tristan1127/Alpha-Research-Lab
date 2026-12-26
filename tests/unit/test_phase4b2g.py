"""Boundaries, matching and causal four-arm smoke for the registered runner."""
import pandas as pd
import pytest
import torch

from studies import alphagpt_pilot as pilot
from studies import baseline_research as baseline
from studies import crsp_panel as panel
from studies import phase4b2g as study
from studies import spy_preflight as gate
from studies import spy_reward_alignment as alignment
from model_core.vm import StackVM
from research import read_json, sha256, write_json


def test_calendar_purge_maturity_and_seal():
    days = pd.bdate_range("2006-03-08", "2023-12-29").date.tolist()
    roles = list(panel.windows(days).values())
    for first, second in zip(roles, roles[1:]):
        assert second["signal_start"] - first["signal_stop"] == 20
        assert first["causal_prefix_stop"] < second["signal_start"]
    assert all(role["signal_stop"] + 2 == role["causal_prefix_stop"] for role in roles)
    assert roles[-1]["maturity_day"] == "2023-12-29"
    with pytest.raises(ValueError, match="seal"):
        panel.windows([*days, gate.SEAL])
    with pytest.raises(ValueError, match="training_below"):
        panel.windows(days[-2000:])


def test_stage_inputs_only_open_registered_shards(tmp_path, monkeypatch):
    frame = baseline.make_synthetic_ohlcv(1, 36)
    directory = tmp_path / "SYNTH"
    directory.mkdir()
    registered = {}
    start = 0
    for stage, stop in zip(study.STAGES, (12, 24, 36), strict=True):
        path = directory / f"{stage}.csv"
        frame.iloc[start:stop].to_csv(path, float_format="%.17g", index=False)
        registered[stage] = {"causal_prefix_stop": stop, "slice_sha256": sha256(path),
                             "prefix_sha256": gate.frame_digest(frame.iloc[:stop])}
        start = stop
    later = directory / "development.csv"
    later.unlink()  # The Training and Selection workers have no dependency on this shard.
    assert panel.load_slice(tmp_path, "SYNTH", "selection", registered).time.tolist() == frame.time[:24].tolist()
    with pytest.raises(FileNotFoundError):
        panel.load_slice(tmp_path, "SYNTH", "development", registered)
    (directory / "training.csv").write_text("tampered")
    with pytest.raises(ValueError, match="Unregistered slice"):
        panel.load_slice(tmp_path, "SYNTH", "training", registered)


def test_missing_cohort_freeze_blocks_market_read(tmp_path, monkeypatch):
    write_json(tmp_path / "manifest.json", {"seeds": [42], "symbols": ["X"]})
    monkeypatch.setattr(panel, "load_slice", lambda *_: pytest.fail("Opened market before the cohort froze"))
    with pytest.raises(ValueError, match="prior cohort freeze"):
        study.run_job(tmp_path, tmp_path, tmp_path, "development", "X", 42, {})


def test_cohort_verification_detects_a_changed_job(tmp_path):
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {})
    job = tmp_path / "training" / "X_42"
    job.mkdir(parents=True)
    candidate = job / "candidates.json"
    write_json(candidate, ["frozen"])
    mh = sha256(manifest)
    complete = job / "complete.json"
    write_json(complete, {"manifest_sha256": mh, "files": alignment.file_hashes(job)})
    write_json(tmp_path / "training_freeze.json", {"manifest_sha256": mh, "jobs": {"X_42": sha256(complete)}})
    assert study.verify_stage(tmp_path, "training", ["X_42"])
    candidate.write_text("changed")
    with pytest.raises(ValueError, match="integrity"):
        study.verify_stage(tmp_path, "training", ["X_42"])


def test_synthetic_four_arms_continuous_checkpoints_and_exact_matching(tmp_path, monkeypatch):
    frame = baseline.make_synthetic_ohlcv(pilot.FIXTURE_SEED, pilot.BARS)
    roles = pilot.preflight(frame)["roles"]
    window = roles["training"]
    raw = pilot._prefix(frame, window)
    vm = StackVM()
    sampler = baseline.formula_sampler(vm)
    scorer = alignment.dual_scorer(raw, window, vm)
    previous, _ = pilot._training_scorer(raw, window, vm, alignment.RATE)
    train = tmp_path / "training"
    train.mkdir()
    with pilot._deterministic_cpu():
        global_rng = torch.get_rng_state().clone()
        reference = study.build_policy(42, "A", 2)
        golden = pilot._search(reference, sampler, previous, max_attempts=64, max_unique=48)
        for arm in study.ARMS:
            path = train / arm
            path.mkdir()
            output = study.train_search(path, 42, arm, scorer, sampler, steps=2,
                                        checkpoints=(0, 1, 2) if arm == "A" else (),
                                        match=47 if arm in ("C", "D") else None)
            attempts = output["search"]
            assert attempts["training_scoring_calls"] >= 47
            assert attempts["replay"]["training_scoring_calls"] == 0
            assert output["updates"] == (2 if arm in ("A", "B") else 0)
            if arm == "C":
                assert output["parameter_delta"]["changed_values"] == 0
            first, prefix = study.slices(attempts, [1, 23, 47])[47]
            assert len(first) == 47 and first[-1] is prefix[-1]
            assert sum(r["training_score_called"] for r in prefix) == 47
            assert all(len(probe["rows"]) == 96 for probe in read_json(path / "probes.json").values())
        assert torch.equal(global_rng, torch.get_rng_state())
        saved = torch.load(train / "A" / "checkpoint_002.pt", weights_only=True)["alphagpt"]
        for state in ("model_state_dict", "torch_cpu_rng"):
            actual, expected = saved[state], reference.state()[state]
            if isinstance(actual, dict):
                assert all(torch.equal(value, expected[name]) for name, value in actual.items())
            else:
                assert torch.equal(actual, expected)
        assert saved["python_replay_rng"] == reference.state()["python_replay_rng"]
        rows = read_json(train / "A" / "online.json")["search"]["attempts"]
        assert [(r["formula"], r["training_reward"]) for r in rows] == [
            (r["formula"], r["training_reward"]) for r in golden["attempts"]]

        select, develop = tmp_path / "selection", tmp_path / "development"
        select.mkdir()
        develop.mkdir()
        formulas = {"42": {arm: study.slices(read_json(train / arm / "online.json")["search"], [1])[1][0][0]["formula"]
                           for arm in study.ARMS}}
        selection, evaluation = roles["selection_validation"], roles["development_evaluation"]
        study.selection_job(select, 42, "X", pilot._prefix(frame, selection), selection, train, formulas)
        study.evaluation_job(develop, 42, "X", pilot._prefix(frame, evaluation), evaluation, select, formulas)
        selection = read_json(select / "selection.json")
        assert selection["doses"]["32"]["A"]["bookkeeping"]["calls"] == 47
        output = read_json(develop / "evaluation.json")["accounts"]
        assert set(output) == {"classical", "32", "transfer"}
        for round_ in ("32", "transfer"):
            for arm in study.ARMS:
                record = output[round_][str(alignment.RATE)][f"match_{arm}"]
                expected = (selection["transfer_selection_exposure"][arm] if round_ == "transfer" else
                            selection["doses"]["32"][arm]["champion"]["metrics"]["position_exposure"])
                assert record["target_weights"] == [expected] * len(record["holding_returns"])
                net = record["metrics"]
                assert net["net_log_wealth"] == pytest.approx(
                    net["static_exposure_log"] + net["gross_timing_log"] + net["fee_effect_log"])
