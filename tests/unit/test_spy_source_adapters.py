"""Test the offline adapters with synthetic prices and declared synthetic sessions."""
import json
from datetime import datetime, time

import pandas as pd
import pytest

from studies import spy_development as spy
from studies import spy_preflight as gate


def fixture(source, tier, window, *, parquet=False):
    start, _ = gate.WINDOWS[window]
    dates = [stamp.date() for i, stamp in enumerate(pd.bdate_range(start, "2023-12-29"))
             if i % 20 != 1 or stamp.date().isoformat() == "2023-12-29"]
    calendar = "".join(f"{day},16:00\n" for day in dates)
    data = pd.DataFrame({"session": [str(day) for day in dates], "open": 100., "high": 103.,
                         "low": 99., "close": 101., "volume": 1234})
    metadata = {
        "provider": gate.PROVIDERS[source] or "Fixture Archive", "dataset_id": "generated-fixture-v1",
        "source_version": "fake-release", "license_reference": "synthetic fixture terms",
        "licensed_for_study": True, "delivered_utc": "2024-01-01T00:00:00+00:00",
        "acquisition_method": "fixture_export", "calendar_source_version": "synthetic weekdays minus closures v1",
        "open_definition": "synthetic daily regular-session open", "revision_reference": "fake revision run",
        "adjustment_reference": "fixture field map", "price_adjustment": "unadjusted",
    }
    files = {"sessions.csv": ("session,close_et\n" + calendar).encode()}
    reconciliation = None
    if source == "massive":
        filename = "massive_bars.json"
        rows = [{"t": int(gate._local(day, "00:00").timestamp()) * 1000, "o": 100, "h": 103,
                 "l": 99, "c": 101, "v": 1234} for day in dates]
        files[filename] = json.dumps([{"ticker": "SPY", "status": "OK", "adjusted": False,
                                       "request_id": "synthetic-envelope", "results": rows}]).encode()
    else:
        if source == "crsp":
            metadata.update(permno=12345, security_identity_reference="fixture security master")
            data = data.rename(columns=dict(zip(("session", *gate.OHLCV),
                                                ("DlyCalDt", "DlyOpen", "DlyHigh", "DlyLow", "DlyClose", "DlyVol"),
                                                strict=True)))
            data["PERMNO"] = 12345
        if source == "yahoo":
            metadata.update(price_adjustment="split_adjusted", acquisition_method="licensed_provider_export",
                            revision_reference=None)
            data = data.rename(columns={"session": "Date", "open": "Open", "high": "High", "low": "Low",
                                        "close": "Close", "volume": "Volume"})
            data["Adj Close"] = 50.
        filename = "bars.parquet" if parquet else "bars.csv"
        files[filename] = data.to_parquet(index=False) if parquet else data.to_csv(index=False).encode()
    if tier == "a":
        metadata.update(custodian="fictional test custodian", availability_reference="test publication records",
                        corporate_action_source_version="test corporate actions",
                        verified_complete_preseal_session_coverage=True, verified_as_published_before_next_open=True,
                        verified_corporate_action_coverage=True, verified_regular_session_open_definition=True)
        reconciliation = {"independent_source_version": "synthetic reference release 2",
                          "reference_open_definition": "simulated opening trade header",
                          "comparison_rationale": "test differences in quote precision",
                          "tolerance_usd": "0.02"}
        opens = [f"{day},{'100.01' if i == 0 else '100.00'},{gate._local(day, '09:30').isoformat()},"
                 f"{gate._local(day, '16:01').isoformat()}\n" for i, day in enumerate(dates)]
        files["opening_prints.csv"] = ("session,price,open_utc,bar_available_utc\n" + "".join(opens)).encode()
        files["actions.csv"] = f"session,kind,value\n{dates[0]},cash_dividend,0.42\n".encode()
    manifest = {"schema": gate.SOURCE_BUNDLE_SCHEMA, **gate.study_identity(source, tier, window),
                "symbol": "SPY", "exchange": "ARCX", "currency": "USD", "frequency": "D1", "start": str(start),
                "end_exclusive": str(gate.SEAL), "source_metadata": metadata, "bars_file": filename}
    if reconciliation is not None:
        manifest["reconciliation"] = reconciliation
    return manifest, files


def load(path, doc, files, *, choice=None):
    path.mkdir()
    for name, contents in files.items():
        (path / name).write_bytes(contents)
    manifest = json.dumps({**doc, "files": {key: gate.digest(value) for key, value in files.items()}}).encode()
    (path / "bundle.json").write_bytes(manifest)
    source, tier, window = choice or (doc["source_adapter"], doc["evidence_tier"].lower(), doc["study_window"])
    return gate.load_bundle(path, gate.digest(manifest), source=source, tier=tier, study_window=window)


@pytest.mark.parametrize(("source", "tier", "window", "parquet"), [
    ("massive", "a", gate.FULL_WINDOW, False),
    ("massive", "b", gate.FULL_WINDOW, False),
    ("crsp", "a", gate.ARCA_WINDOW, False),
    ("crsp", "b", gate.ARCA_WINDOW, True),
    ("local", "a", gate.FULL_WINDOW, False),
    ("local", "b", gate.FULL_WINDOW, True),
    ("yahoo", "b", gate.FULL_WINDOW, False),
])
def test_source_metadata_and_independent_quality_status(tmp_path, source, tier, window, parquet):
    doc, files = fixture(source, tier, window, parquet=parquet)
    frame, report = load(tmp_path / "export", doc, files)
    assert report["evidence_profile"] == gate.TIERS[tier]
    assert report["source_metadata"] == doc["source_metadata"]
    assert report["raw_file_hashes"][doc["bars_file"]] == gate.digest(files[doc["bars_file"]])
    assert ("request_ids" in report) == (source == "massive")
    assert frame["close"].eq(101.).all()
    assert report["return_basis"] == "price_only"
    assert report["opening_reconciliation"] is None if tier == "b" else (
        report["opening_reconciliation"]["price_discrepancies"] == 1
        and report["opening_reconciliation"]["max_difference_usd"] == "0.01"
    )
    if window == gate.ARCA_WINDOW:
        assert report["first_session"] == "2006-03-08"
        assert 3940 <= report["total_bars"] < 4500
    windows = report["roles"]
    assert windows["training"]["signal_start"] == 698
    assert all(stop - start == 20 for start, stop in report["purges"].values())
    assert [w["effective_signals"] >= m for w, m in zip(windows.values(), [2000, 600, 600], strict=True)] == [True] * 3
    assert windows["development_evaluation"]["first_signal_session"].startswith("2021")
    assert windows["selection_validation"]["first_signal_session"].startswith("2018")
    assert pd.to_datetime(frame["time"], unit="s", utc=True).max().date() < gate.SEAL


def test_source_and_tier_mismatch_stops_before_opening_raw_files(tmp_path, monkeypatch):
    doc, files = fixture("yahoo", "b", gate.FULL_WINDOW)
    monkeypatch.setattr(gate, "_hashed_files", lambda *_: pytest.fail("Raw files opened"))
    for i, choice in enumerate((("local", "b", gate.FULL_WINDOW), ("yahoo", "a", gate.FULL_WINDOW),
                                 ("yahoo", "b", gate.ARCA_WINDOW))):
        with pytest.raises(ValueError, match="does not match"):
            load(tmp_path / f"mismatch_{i}", doc, files, choice=choice)


@pytest.mark.parametrize(("source", "field", "value", "error"), [
    ("local", "license_reference", "", "rights evidence"),
    ("local", "licensed_for_study", False, "license must permit"),
    ("local", "provider", "Yahoo Finance", "own source adapter"),
    ("crsp", "price_adjustment", "split_adjusted", "native unadjusted"),
    ("yahoo", "price_adjustment", "unadjusted", "split-only"),
    ("yahoo", "price_adjustment", "dividend_adjusted", "Price-only studies"),
    ("yahoo", "acquisition_method", "authorized_yfinance", "automation permission"),
])
def test_provenance_or_adjustment_cannot_be_inferred(tmp_path, source, field, value, error):
    doc, files = fixture(source, "b", gate.FULL_WINDOW)
    doc["source_metadata"][field] = value
    with pytest.raises(ValueError, match=error):
        load(tmp_path / "export", doc, files)


def test_tier_a_reconciliation_flags_material_open_discrepancies(tmp_path):
    doc, files = fixture("local", "a", gate.FULL_WINDOW)
    files["opening_prints.csv"] = files["opening_prints.csv"].replace(b",100.01,", b",100.03,", 1)
    with pytest.raises(ValueError, match="reconciliation exceeds tolerance on 1 sessions"):
        load(tmp_path / "export", doc, files)


@pytest.mark.parametrize(("filter_row", "expected"), [
    (lambda table: table.iloc[:-1].copy(), "cover the declared exchange calendar"),
    (lambda table: pd.concat([table.iloc[:1], table], ignore_index=True), "Duplicate source session"),
    (lambda table: table.assign(session=table["session"].replace("2023-12-29", "2024-01-02")), "pre-seal interval"),
    (lambda table: table.assign(open=table["open"].where(table.index != 0)), "Missing or invalid source opening"),
])
def test_no_session_repair_or_post_seal_truncation(tmp_path, filter_row, expected):
    import io

    doc, files = fixture("local", "b", gate.FULL_WINDOW)
    raw = pd.read_csv(io.BytesIO(files["bars.csv"]))
    files["bars.csv"] = filter_row(raw).to_csv(index=False).encode()
    with pytest.raises(ValueError, match=expected):
        load(tmp_path / "export", doc, files)


def test_later_prices_cannot_rewrite_training_or_selection_prefix(tmp_path):
    import io

    doc, files = fixture("yahoo", "b", gate.FULL_WINDOW)
    original, before = load(tmp_path / "before", doc, files)
    data = pd.read_csv(io.BytesIO(files["bars.csv"]))
    data.loc[data["Date"] >= "2021-01-01", ["Open", "High", "Low", "Close"]] *= 2
    files["bars.csv"] = data.to_csv(index=False).encode()
    changed, after = load(tmp_path / "after", doc, files)
    assert before["canonical_sha256"] != after["canonical_sha256"]
    assert before["raw_file_hashes"] != after["raw_file_hashes"]
    for role in ("training", "selection_validation"):
        assert before["prefix_sha256"][role] == after["prefix_sha256"][role]
        window = before["roles"][role]
        pd.testing.assert_frame_equal(original.iloc[:window["causal_prefix_stop"]],
                                      changed.iloc[:window["causal_prefix_stop"]])


def test_blocked_tier_b_is_labeled_before_model_initialization(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "verify_pilot", lambda _: {})
    monkeypatch.setattr(spy.pilot, "AlphaGPTCandidateSource", lambda *_: pytest.fail("Model initialized"))
    frame, receipt = spy.preflight(None, None, None, tmp_path, "yahoo", "b", gate.FULL_WINDOW)
    assert frame is None and receipt["status"] == "blocked"
    assert receipt["evidence_profile"] == gate.TIERS["b"]
    assert "Yahoo" not in receipt["blockers"][0] and "yahoo" in receipt["blockers"][0]


def test_versioned_crsp_tier_b_reports_documented_unknown_release(tmp_path):
    doc, files = fixture("crsp", "b", gate.ARCA_WINDOW)
    doc["schema"] = gate.CRSP_EXPLORATORY_BUNDLE_SCHEMA
    limitation = "The fixture annual release is unknown; immutable export bytes identify the snapshot."
    doc["source_metadata"].update(source_version=None, source_release_limitation=limitation)
    _, report = load(tmp_path / "export", doc, files)
    assert report["bundle_schema"] == gate.CRSP_EXPLORATORY_BUNDLE_SCHEMA
    assert report["source_metadata"]["source_version"] is None
    assert limitation in report["limitations"]


@pytest.mark.parametrize(("tier", "schema", "limitation", "error"), [
    ("b", gate.SOURCE_BUNDLE_SCHEMA, "unknown", "CRSP annual release"),
    ("b", gate.CRSP_EXPLORATORY_BUNDLE_SCHEMA, "", "documented unknown CRSP annual release"),
    ("a", gate.CRSP_EXPLORATORY_BUNDLE_SCHEMA, "unknown", "does not match"),
    ("a", gate.SOURCE_BUNDLE_SCHEMA, "unknown", "CRSP annual release"),
])
def test_unknown_crsp_release_does_not_silently_pass(tmp_path, tier, schema, limitation, error):
    doc, files = fixture("crsp", tier, gate.ARCA_WINDOW)
    doc["schema"] = schema
    doc["source_metadata"].update(source_version=None, source_release_limitation=limitation)
    with pytest.raises(ValueError, match=error):
        load(tmp_path / "export", doc, files)
