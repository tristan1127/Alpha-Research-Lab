"""Offline isolation and reproducibility checks for the registered dose runner."""
from pathlib import Path

import pytest
import torch

from studies import alphagpt_pilot as pilot
from studies import baseline_research as baseline
from studies import spy_preflight as gate
from studies import spy_training_dose as dose
from model_core.vm import StackVM
from research import read_json, sha256


def test_training_reader_stops_at_registered_byte_boundary(tmp_path, monkeypatch):
    data = b"header\ntraining-row\n"
    name = "bars.csv"
    path = tmp_path / name
    path.write_bytes(data + b"future-row\n")
    original = Path.open

    class Boundary:
        def __enter__(self):
            self.stream = original(path, "rb", buffering=0)
            return self

        def read(self, n):
            assert 0 < n <= len(data)
            return self.stream.read(n)

        def __exit__(self, *args):
            assert self.stream.tell() <= len(data)
            self.stream.close()

    def checked_open(self, mode, *, buffering):
        assert self == path and mode == "rb" and buffering == 0
        return Boundary()

    monkeypatch.setattr(Path, "open", checked_open)
    assert dose.read_prefix(tmp_path.resolve(), name, len(data), gate.digest(data)) == data
    with pytest.raises(ValueError, match="Training prefix SHA-256 mismatch"):
        dose.read_prefix(tmp_path.resolve(), name, len(data), gate.digest(b"tampered"))
    with pytest.raises(ValueError, match="regular evidence file"):
        dose.read_prefix(tmp_path.resolve(), "absent.csv", len(data), gate.digest(data))


def test_synthetic_probe_is_reproducible_and_keeps_training_state_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(dose, "STEPS", (0, 2))
    fixture = baseline.make_synthetic_ohlcv(pilot.FIXTURE_SEED, pilot.BARS)
    role = pilot.preflight(fixture)["roles"]["training"]
    monkeypatch.setattr(dose, "TRAIN", role)
    vm = StackVM()
    sampler = baseline.formula_sampler(vm)
    score, _ = pilot._training_scorer(pilot._prefix(fixture, role), role, vm, dose.RATE)

    with pilot._deterministic_cpu():
        checkpoints = dose.train(tmp_path, 42, score, sampler)
        assert [c["step"] for c in checkpoints] == [0, 2]
        assert checkpoints[1]["attempts"] == 64
        assert checkpoints[1]["fresh_score_calls"] == 48
        assert checkpoints[1]["replay_hits"] == 16
        initial = dose.checked_state(tmp_path, checkpoints[0], 42)
        trained = dose.checked_state(tmp_path, checkpoints[1], 42)
        assert dose.parameter_delta(initial, trained)["changed_values"] > 0
        before = torch.get_rng_state().clone()
        proposals = dose.policy_proposals(trained, 42)
        assert proposals == dose.policy_proposals(trained, 42)
        assert torch.equal(before, torch.get_rng_state())

        calls = []

        def observed_score(number, formula):
            calls.append(formula)
            return score(number, formula)

        dose.probe(tmp_path, 42, checkpoints, observed_score, sampler)
        probes = read_json(tmp_path / "probes.json")
        assert len(calls) == 3 * dose.PROBE_CALLS
        assert [list(p.tokens) for p in proposals] == [r["formula"] for r in probes["2"]["rows"]]
        assert all(0 <= dose.entropy_ratio(r["entropy_by_token"]) <= 1.00001
                   for arm in probes.values() for r in arm["rows"])
        assert all(sha256(tmp_path / c["file"]) == c["sha256"] for c in checkpoints)
        assert all((tmp_path / c["file"]).stat().st_mode & 0o222 == 0 for c in checkpoints)
        assert torch.equal(before, torch.get_rng_state())
