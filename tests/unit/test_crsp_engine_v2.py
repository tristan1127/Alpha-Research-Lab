"""Causal corporate-action evidence and native accounting contract."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from studies import crsp_engine_v2 as crsp
from research import sha256, write_json


@pytest.fixture
def v2():
    t = 1641216600 + np.arange(5) * 86400
    price = np.array([100, 50, 48, 96, 96], dtype=float)
    sessions = pd.DataFrame({"time": t, "close_time": t + 23400})
    bars = pd.DataFrame({
        "permno": 99, "time": t, "known_at": sessions.close_time + 30,
        "ticker": ["OLD", "OLD", "NEW", "NEW", "NEW"],
        "cusip": ["AAA11111", "AAA11111", "BBB11111", "BBB11111", "BBB11111"],
        "open": price, "high": price, "low": price, "close": price,
        "volume": [100, 200, 200, 100, 100], "trade_flag": "TR",
        "action_flag": ["none", "split", "cash", "split", "none"],
    })
    identity = pd.DataFrame([
        {"permno": 99, "begin": t[0], "end_exclusive": t[2], "known_at": t[0],
         "ticker": "OLD", "cusip": "AAA11111"},
        {"permno": 99, "begin": t[2], "end_exclusive": t[-1] + 86400, "known_at": t[2] - 24,
         "ticker": "NEW", "cusip": "BBB11111"},
    ])
    actions = pd.DataFrame([
        (99, "forward", "split", t[1], t[0], 2., 0., ""),
        (99, "cash", "cash", t[2], t[1], 1., 2., str(t[4] - 3600)),
        (99, "reverse", "split", t[3], t[2], .5, 0., ""),
    ], columns=("permno", "event_id", "kind", "effective_time", "known_at", "ratio", "amount", "pay_time"))
    prints = pd.DataFrame({"permno": 99, "time": t, "trade_time": t + 10, "known_at": t + 15, "price": price})
    return bars, sessions, identity, actions, prints


def test_split_inputs_and_native_payable_entitlement(v2):
    native, feature, events = crsp.validate_frames(99, *v2)
    assert native.open.tolist() == [100, 50, 48, 96, 96]
    assert feature.open.tolist() == [100, 100, 96, 96, 96]
    assert feature.volume.tolist() == [100] * 5
    early = crsp.continuous_inputs(native.iloc[:3], [1., 2., 1.])
    pd.testing.assert_frame_equal(early, feature.iloc[:3])
    px = crsp.settle(native, [1, 1, 1, 1, 0], events, 0., "price_only")
    div = crsp.settle(native, [1, 1, 1, 1, 0], events, 0., "dividend_inclusive")
    assert px[1]["shares"] == pytest.approx(.02) and px[1]["notional"] == 0.
    assert [row["equity"] for row in px] == pytest.approx([1, 1, .96, .96, .96])
    assert [row["equity"] for row in div] == pytest.approx([1] * 5)
    assert div[2]["receivables"] == pytest.approx(.04) and div[2]["cash"] == 0.
    assert div[-1]["receivables"] == 0. and div[-1]["cash"] == pytest.approx(1.)
    # A purchase at the ex open did not acquire the previous holder's claim.
    late = crsp.settle(native, [0, 0, 1, 1, 0], events, 0., "dividend_inclusive")
    assert late[2]["receivables"] == 0.


@pytest.mark.parametrize(("case", "error"), [
    ("late_action", "timely"), ("late_bar", "unpublished"), ("changed_open", "first-trade"),
    ("missing_bar", "Missing"), ("identity_overlap", "overlapping"), ("unlisted_split", "reconciliation"),
    ("isolated_low", "extreme"),
])
def test_evidence_gate(v2, case, error):
    bars, dates, ids, action, prints = v2
    if case == "late_action":
        action.loc[0, "known_at"] = action.loc[0, "effective_time"] + 1
    elif case == "late_bar":
        bars.loc[0, "known_at"] = bars.loc[1, "time"] + 1
    elif case == "changed_open":
        prints.loc[1, "price"] *= 1.01
    elif case == "missing_bar":
        bars = bars.drop(1)
    elif case == "identity_overlap":
        ids.loc[1, "begin"] = ids.loc[0, "begin"]
    elif case == "unlisted_split":
        action = action.drop(0)
    else:
        bars.loc[0, "low"] *= .5
    with pytest.raises(ValueError, match=error):
        crsp.validate_frames(99, bars, dates, ids, action, prints)


def test_digest_bound_release_and_manifest(tmp_path, v2):
    files = {}
    for name, data in zip(crsp.FILES, v2, strict=True):
        path = tmp_path / name
        data.to_csv(path, index=False)
        files[name] = sha256(path)
    metadata = {
        "schema": crsp.SCHEMA, "permno": 99, "end_exclusive": "2024-01-01", "files": files,
        **dict.fromkeys(("licensed_for_local_research", "availability_attested",
                         "independent_actions", "independent_open_prints"), True),
        **dict.fromkeys(("dataset_id", "release_id", "job_id", "downloaded_utc",
                         "revision_policy", "calendar_version"), "synthetic"),
    }
    manifest = tmp_path / "bundle.json"
    write_json(manifest, metadata)
    info = crsp.load_bundle(tmp_path, sha256(manifest))
    assert len(info[0]) == 5
    (tmp_path / "actions.csv").write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        crsp.load_bundle(tmp_path, sha256(manifest))
