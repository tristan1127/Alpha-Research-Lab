"""Forward artifact validation and delayed, local paper execution."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from studies import alphagpt_pilot as pilot
from studies import baseline_research as baseline
from studies import forward_research as forward
from model_core.vm import StackVM
from research import code_version, sha256, write_json


@pytest.fixture
def fixture():
    open_time = int(datetime(2027, 1, 4, 14, 30, tzinfo=timezone.utc).timestamp())
    frame = baseline.make_synthetic_ohlcv(42, 704)
    t = open_time + 86400 * np.arange(len(frame) + 1)
    tape = frame.assign(time=t[:-1], known_at=t[:-1] + 23401, ticker="QQQ", permno=86755, action_flag="none")
    calendar = pd.DataFrame({"time": t, "close_time": t + 23400})
    code = code_version()
    sampler = baseline.formula_sampler(StackVM())
    generator = baseline.RandomFormulaSource(42, sampler)
    info = {
        "schema": forward.SCHEMA, "symbol": "QQQ", "permno": 86755, "seed": 42, "dose": 32, "warmup_sessions": 698,
        "frozen_utc": "2026-11-25T06:00:00+00:00", "eligible_open_strictly_after": "2026-11-25T06:00:00+00:00",
        "selection_frozen_utc": "2026-11-25T05:00:00+00:00",
        "git_commit": code["git_commit"], "code_sha256": code["code_sha256"],
        "files_sha256": forward.program_hashes(), "versions": forward.artifact_versions(),
        "accounting": {"mode": "price_only", "starting_equity": 1., "single_side_cost": .0003,
                       "target_min": 0., "target_max": 1., "deadband": .05, "execution": "next_open"},
        "intake": {"allowed_actions": ["none", "ordinary_cash"]}, "strategies": {},
    }
    info["strategies"] = {
        name: {"kind": "ensemble", "arm": arm[0], "optimizer_updates": 32 if arm[0] == "A" else 0,
               "first_call_prefix": 768, "members": [{"tokens": list(generator.propose().tokens), "weight": .05}
                                                  for _ in range(20)]}
        for arm, name in forward.GROUPS.items()
    }
    info["strategies"].update({name: {"kind": "classical", "rule": name} for name in forward.ensemble.CLASSICAL})
    info["strategies"]["exposure_matched"] = {"kind": "constant", "weight": .27}
    return info, tape, calendar


def test_hash_signal_and_next_open_accounts_end_to_end(tmp_path, fixture):
    info, tape, cal = fixture
    path = tmp_path / "artifact.json"
    write_json(path, {"data": info, "sha256": forward.digest(forward.canonical(info))})
    artifact = forward.load(path, sha256(path))
    asof = tape.known_at.iloc[-1]
    with pilot._deterministic_cpu():
        warmup = forward.close_signal(artifact, tape.iloc[:698], cal, asof)
        signal = forward.close_signal(artifact, tape.iloc[:699], cal, asof)
        assert warmup == {"ready": False, "remaining_sessions": 1}
        assert signal["next_open"] == tape.time.iloc[699]
        assert set(signal["targets"]) == forward.METHODS
        assert signal["targets"]["exposure_matched"] == .27
        assert all(0 <= value <= 1 for value in signal["targets"].values())
        full = forward.simulate(artifact, tape, cal, asof)
        short = forward.simulate(artifact, tape.iloc[:-1], cal, asof)
        assert full["receipts"][:-1] == short["receipts"]
        assert full["receipts"][0]["open"] == signal["next_open"]
        assert full["receipts"][0]["signal_known_at"] < signal["next_open"]
        assert full["receipts"][0]["accounts"]["weight_25"]["fee"] > 0
        final = forward.simulate(artifact, tape, cal, asof, liquidate=True)
        assert all(row["shares"] == 0 for row in final["receipts"][-1]["accounts"].values())
    saved = sha256(path)
    path.write_text("tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        forward.load(path, saved)


def test_sealing_publication_and_failed_settlement_are_enforced(fixture):
    info, tape, cal = fixture
    bad = tape.iloc[:3].copy()
    bad.loc[0, "known_at"] = cal.close_time.iloc[0] - 1
    asof = tape.known_at.iloc[-1]
    with pytest.raises(ValueError, match="unavailable"):
        forward.close_signal(info, bad, cal, asof)
    with pytest.raises(ValueError, match="consecutive"):
        forward.close_signal(info, tape.iloc[[0, 2]], cal, asof)
    early = cal.copy()
    altered = tape.iloc[:3].copy()
    early["time"] -= 86400 * 90
    early["close_time"] -= 86400 * 90
    altered["time"] -= 86400 * 90
    altered["known_at"] -= 86400 * 90
    with pytest.raises(ValueError, match="Pre-freeze"):
        forward.close_signal(info, altered, early, asof)
    accounts = {"A": forward.NativeAccount(), "D": forward.NativeAccount()}
    pending = {"ready": True, "known_at": 10, "next_open": 20, "targets": {"A": 1, "D": 2}}
    with pytest.raises(ValueError, match="next open"):
        forward.open_accounts(accounts, 30, 100., pending, .0003)
    with pytest.raises(ValueError, match="target"):
        forward.open_accounts(accounts, 20, 100., pending, .0003)
    assert all(x.last_open is None and x.cash == 1. for x in accounts.values())
