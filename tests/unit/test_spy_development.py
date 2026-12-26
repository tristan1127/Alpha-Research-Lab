"""Offline gate and budget checks. The mock bundle contains generated prices and calendar."""
import json
import signal
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from studies import spy_development as spy
from studies import spy_preflight as gate
from research import read_json


@pytest.fixture(scope="module")
def bundle():
    dates = [d.date() for d in pd.bdate_range(gate.START, "2023-12-29")]
    bars, calendar, opens = [], [], []
    for index, day in enumerate(dates):
        price = 100 + index / 100
        bars.append({"t": int(gate._local(day, "00:00").timestamp()) * 1000,
                     "o": price, "h": price + 1, "l": price - 1, "c": price, "v": 1000})
        calendar.append(f"{day},16:00\n")
        opens.append(f"{day},{price},{gate._local(day, '09:30').isoformat()},"
                     f"{gate._local(day, '16:01').isoformat()}\n")
    return {
        "massive_bars.json": json.dumps([{"ticker": "SPY", "adjusted": False,
                                          "status": "OK", "request_id": "generated", "results": bars}]).encode(),
        "sessions.csv": ("session,close_et\n" + "".join(calendar)).encode(),
        "opening_prints.csv": ("session,price,open_utc,bar_available_utc\n" + "".join(opens)).encode(),
        "actions.csv": b"session,kind,value\n2004-01-02,cash_dividend,0.25\n",
    }


def stage(root, entries, *, service_ok=True):
    root.mkdir()
    for name, blob in entries.items():
        (root / name).write_bytes(blob)
    manifest = {
        "schema": gate.BUNDLE_SCHEMA, "symbol": "SPY", "exchange": "ARCX",
        "start": str(gate.START), "end_exclusive": str(gate.SEAL), "frequency": "D1",
        "provider": "Massive Stocks Custom Bars", "adjusted": False,
        "evidence": {**dict.fromkeys(gate.EVIDENCE, "generated test evidence"),
                     "delivered_utc": "2024-01-01T00:00:00+00:00", "licensed_for_study": service_ok,
                     "verified_as_published_before_next_open": True,
                     "verified_complete_preseal_session_coverage": True},
        "files": {name: gate.digest(blob) for name, blob in entries.items()},
    }
    blob = json.dumps(manifest).encode()
    (root / "bundle.json").write_bytes(blob)
    return gate.digest(blob)


def test_bundle_verifies_exact_partitions_and_dst(bundle, tmp_path):
    folder = tmp_path / "bundle"
    frame, result = gate.load_verified_bundle(folder, stage(folder, bundle))
    assert len(frame) == result["total_bars"] >= 4500
    assert result["canonical_sha256"] == gate.frame_digest(frame)
    roles = result["roles"]
    assert [roles[k]["first_signal_session"][:4] for k in roles] == ["2006", "2018", "2021"]
    assert roles["training"]["signal_start"] == 698
    assert [roles[k]["effective_signals"] >= m for k, m in zip(roles, (2000, 600, 600))] == [True] * 3
    assert all(end - start == 20 for start, end in result["purges"].values())
    assert roles["training"]["causal_prefix_stop"] == roles["training"]["signal_stop"] + 2
    assert result["verified_regular_open_matches"] == len(frame)
    assert result["return_basis"] == "price_only" and len(result["corporate_actions"]) == 1
    stamps = pd.to_datetime(frame["time"], unit="s", utc=True)
    assert set(stamps.dt.hour) == {13, 14}
    assert (stamps.dt.minute == 30).all()
    assert stamps.iloc[-1].isoformat() == "2023-12-29T14:30:00+00:00"


@pytest.mark.parametrize(("filename", "old", "new", "error"), [
    ("massive_bars.json", b'"adjusted": false', b'"adjusted": true', "adjusted=false"),
    ("opening_prints.csv", b"2004-01-01,100.0,", b"2004-01-01,99.0,", "price mismatch"),
    ("opening_prints.csv", b"2004-01-01T21:01:00", b"2004-01-02T15:01:00", "Bar availability"),
    ("actions.csv", b"cash_dividend", b"split", "Split requires"),
    ("sessions.csv", b"2023-12-29,", b"2024-01-01,", "outside the registered"),
])
def test_quality_gates_fail_closed(bundle, tmp_path, filename, old, new, error):
    entries = {**bundle, filename: bundle[filename].replace(old, new, 1)}
    assert entries[filename] != bundle[filename]
    folder = tmp_path / "bundle"
    with pytest.raises(ValueError, match=error):
        gate.load_verified_bundle(folder, stage(folder, entries))


def test_bundle_digest_licensing_and_holdout_guards(bundle, tmp_path):
    folder = tmp_path / "bundle"
    receipt = stage(folder, bundle, service_ok=False)
    with pytest.raises(ValueError, match="manifest SHA-256"):
        gate.load_verified_bundle(folder, "0" * 64)
    with pytest.raises(ValueError, match="custodian license"):
        gate.load_verified_bundle(folder, receipt)
    sealed = tmp_path / "final_holdout"
    sealed.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(sealed, target_is_directory=True)
    with pytest.raises(ValueError, match="sealed"):
        gate.load_verified_bundle(alias, receipt)


def test_missing_bundle_produces_blocked_receipt_before_initializing(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "verify_pilot", lambda _: {"executed_git_commit": gate.PILOT_EXECUTED})
    monkeypatch.setattr(spy.pilot, "AlphaGPTCandidateSource", lambda *_: pytest.fail("Model instantiated"))
    frame, receipt = spy.preflight(None, None, None, tmp_path)
    assert frame is None and receipt["status"] == "blocked"
    assert receipt["blockers"] == ["Missing verified licensed pre-2024 SPY bundle and custodian bundle SHA-256"]
    assert read_json(tmp_path / "preflight.json") == receipt


def test_common_prefix_uses_scoring_calls_including_failures_and_excludes_late_winner():
    random, alpha = spy.METHODS
    training = {
        random: {"attempted": 4, "attempts": [{"attempt": i, "training_score_called": True} for i in range(1, 5)]},
        alpha: {"attempted": 4, "attempts": [{"attempt": i, "training_score_called": i in (1, 3)} for i in range(1, 5)]},
    }
    def candidate(attempt, score):
        return {"attempt": attempt, "metrics": {"total_return": score}}
    selection = {random: {"candidates": [candidate(1, .2), candidate(2, .2), candidate(4, .9)]},
                 alpha: {"candidates": [candidate(3, -.2)]}}
    prefixes = spy.choose_prefixes(training, selection)
    assert prefixes["fixed_attempt"][random]["champion"]["attempt"] == 4
    assert prefixes["common_unique"][random]["champion"]["attempt"] == 1
    assert prefixes["common_unique"][alpha]["champion"]["attempt"] == 3
    assert all(row["training_scoring_calls"] == 2 for row in prefixes["common_unique"].values())
    assert prefixes["common_unique"][alpha]["eligible_selection_accounts"] == 1


def test_study_adapter_meters_all_256_attempts_with_at_most_192_calls(monkeypatch):
    # Keep the actual adapter and meter. Substitute deterministic samples and no parameter updates.
    vm = spy.StackVM()
    sampler = spy.baseline.formula_sampler(vm)
    draws = spy.baseline.RandomFormulaSource(42, sampler)
    alpha = spy.pilot.AlphaGPTCandidateSource(42, steps=8, batch_size=32, study=True)
    shapes, audit = [], []

    def sample(count, *, replay=None, legal_counts):
        shapes.append((count, replay is not None))
        formulas = [draws.propose().tokens for _ in range(count)] if replay is None else replay
        legal_counts.extend([[2] * count for _ in range(8)])
        return torch.tensor(formulas), [], [torch.zeros(count) for _ in range(8)]

    monkeypatch.setattr(alpha._engine, "_sample_formula_batch", sample)
    monkeypatch.setattr(alpha._engine, "_reinforce_step", lambda *_: {})
    result = spy.pilot._search(
        alpha, sampler, lambda attempt, _: {"status": "ok", "reward": float(attempt)},
        max_attempts=256, max_unique=256, audit=lambda event, row: audit.append((event, row)),
    )
    assert shapes == [(24, False), (8, True)] * 8
    assert result["attempted"] == 256 and result["training_scoring_calls"] == 192
    assert result["replay"]["training_scoring_calls"] == 0 and result["replay"]["cached_rewards_reused"] == 64
    assert len(alpha.updates) == 8
    assert sum(len(row["proposals"]) for event, row in audit if event == "batch_proposed") == 256


def test_paired_time_bootstrap_uses_shared_blocks():
    one = [.01, .03, -.02] * 40
    two = [.02, -.03, .01] * 40
    pairs = [(one, two), (two, one)]
    result = spy._bootstrap(pairs)
    assert result == spy._bootstrap(pairs)
    assert result["mean_paired_net_price_return_difference"] == 0
    assert result["time_block_bootstrap_95_interval"] == [0.0, 0.0]
    assert result["seed_standard_deviation"] > 0


def test_dev_cost_sensitivity_uses_same_frozen_signals():
    fixture = spy.baseline.make_synthetic_ohlcv(416, 1600)
    window = spy.pilot.preflight(fixture)["roles"]["development_evaluation"]
    vm = spy.StackVM()
    tokens = spy.baseline.RandomFormulaSource(42, spy.baseline.formula_sampler(vm)).propose().tokens
    frozen = {prefix: dict.fromkeys(spy.METHODS, tokens) for prefix in spy.PREFIXES}
    with spy.pilot._deterministic_cpu():
        scenarios, paths = spy._evaluate(spy.pilot._prefix(fixture, window), window, frozen, 365, vm)
    assert paths[spy.METHODS[0]] == paths[spy.METHODS[1]]
    assert all(scenario["common_unique"]["paired_net_price_return_difference"] == 0 for scenario in scenarios.values())
    hold_returns = [scenarios[str(rate)]["common_unique"]["methods"]["buy_and_hold"]["metrics"]["total_return"]
                    for rate in sorted(spy.RATES)]
    assert hold_returns[0] > hold_returns[1] > hold_returns[2]


@pytest.mark.parametrize(("operation", "expected"), [("time.sleep(3)", signal.SIGALRM),
                                                       ("while True: pass", signal.SIGXCPU)])
def test_kernel_pair_budget_terminates_even_without_checkpoints(operation, expected, tmp_path):
    # The lower CPU limit wins for a busy loop, and the elapsed wall limit wins for sleep.
    code = ("from studies import spy_development as s; import time\n"
            "s.STUDY_SECONDS = 10; s.PAIR_SECONDS = 2\n"
            "c = s.StudyClock()\n"
            "with c.pair(42):\n"
            "    if " + str(expected == signal.SIGXCPU) + ":\n"
            "        s.signal.setitimer(s.signal.ITIMER_REAL, 5)\n"
            "    " + operation + "\n")
    result = subprocess.run([sys.executable, "-c", code], timeout=10)
    assert result.returncode == -expected
    (tmp_path / "seed_42").mkdir()
    (tmp_path / "seed_42/result.json").write_text('{"partial": ')
    spy._complete(tmp_path, result.returncode)
    receipt = read_json(tmp_path / "study_receipt.json")
    assert receipt["status"] == "budget_stop"
    assert receipt["seeds"]["42"] == "incomplete" and receipt["seeds"]["43"] == "not_started"


def test_cohort_is_frozen_before_development_prefix(monkeypatch, tmp_path):
    roles = {name: {"causal_prefix_stop": n} for n, name in
             enumerate(("training", "selection_validation", "development_evaluation"), 1)}
    monkeypatch.setattr(spy, "SEEDS", (42, 43))
    def pass_gate(*_):
        (tmp_path / "preflight.json").write_text("{}")
        return object(), {"status": "passed", "data": {"roles": roles}}
    def prefix(frame, window):
        if window == roles["development_evaluation"]:
            frozen = read_json(tmp_path / "frozen_cohort.json")
            assert set(frozen["selections_sha256"]) == {"42", "43"}
        return window
    def train(seed, folder, *_):
        (folder / "selection.json").write_text("{}")
        return seed
    def evaluate(raw, window, frozen, *_):
        assert raw == window == roles["development_evaluation"]
        assert frozen in (42, 43)
        return {str(spy.RATES[0]): {p: {"paired_net_price_return_difference": 0} for p in spy.PREFIXES}}, {}
    monkeypatch.setattr(spy, "preflight", pass_gate)
    monkeypatch.setattr(spy.pilot, "_prefix", prefix)
    monkeypatch.setattr(spy.pilot, "_training_scorer", lambda *_: (object(), 252))
    monkeypatch.setattr(spy, "_train_pair", train)
    monkeypatch.setattr(spy, "_evaluate", evaluate)
    monkeypatch.setattr(spy, "_training_audit", lambda *_: {})
    args = SimpleNamespace(bundle=None, bundle_sha256=None, pilot_run=None,
                           source="massive", tier="a", study_window=gate.FULL_WINDOW)
    assert spy._run_worker(args, tmp_path) == 0
    assert set(read_json(tmp_path / "study_result.json")["per_seed"]) == {"42", "43"}
