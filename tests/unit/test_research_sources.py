"""Synthetic-only contracts for Phase 4C; never opens a real holdout."""
from io import BytesIO
import json
from pathlib import Path
import stat
import subprocess
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np
import pandas as pd
import pytest

from data_pipeline.sources.common import (CRSPSource, bounds, digest, fingerprint,
                                          private_dir, save_json, source)
from data_pipeline.sources.datasets import (build_dataset, build_universe, checked_manifest,
                                            inspect_dataset, iter_long, load_panel, temporal_columns)
from data_pipeline.sources.stooq import (HEADER, FLAGS, StooqSource, _spy_prefix_line,
                                        classify, inventory, normalize)
from tests.unit.test_crsp_engine_v2 import v2  # Reuse the validated synthetic V2 evidence.


def member(symbol="TEST.US", folder="us/nyse stocks"):
    return f"data/daily/{folder}/{symbol.lower()}.txt"


def text_rows(symbol, days, *, volume=200_000, prices=None):
    return HEADER + b"\n" + b"".join(
        f"{symbol},D,{day:%Y%m%d},000000,{price},{price + 1},{price - 1},{price},{volume},0\n".encode()
        for day, price in zip(days, prices if prices is not None else [100.] * len(days), strict=True))


def archive(tmp_path, entries):
    path = tmp_path / "sample.zip"
    with ZipFile(path, "w") as z:
        for name, blob in entries.items():
            z.writestr(name, blob)
    return path


@pytest.fixture
def sample(tmp_path):
    days = pd.bdate_range("2000-01-03", "2023-12-29")
    data = {
        member("AAA.US"): text_rows("AAA.US", days),
        member("BBB.US", "us/nasdaq stocks"): text_rows("BBB.US", days.delete(800), volume=300_000),
        member("QQQ.US", "us/nasdaq etfs"): text_rows("QQQ.US", days),
        member("CPIMUS.M", "macro/us"): text_rows("CPIMUS.M", pd.date_range("2000-01-31", "2023-12-31", freq="ME"), volume=0),
    }
    path = archive(tmp_path, data)
    with StooqSource(path) as src:
        inv = inventory(src, tmp_path / "inventory")
        yield src, inv


def test_zip_parsing_normalization_filters_and_encoding(sample):
    src, inv = sample
    selected = src.select(symbols=["aaa.us"], asset_classes=["equity"], exchanges=["nyse"])
    assert len(selected) == 1
    frame = src.read(selected[0], start="2017-12-28", end="2017-12-29")
    assert frame.date.tolist() == ["2017-12-28", "2017-12-29"]
    assert frame["open"].dtype == "float64" and frame.valid.all()
    assert frame.raw_symbol.eq("AAA.US").all() and frame.known_at.isna().all()
    assert frame.source_version.eq(src.version).all()
    assert len(list(src.iter_batches(symbols=["AAA.US"], start="2017-12-28", end="2017-12-29", batch_rows=1))) == 2
    assert inv["classes"]["macro"]["frequency_counts"] == {"monthly_observed": 1}
    assert not inv["errors"]


@pytest.mark.parametrize("name", ["../escape.txt", "/absolute.txt", "data/../../escape.txt", "C:/escape.txt", "data\\escape.txt"])
def test_zip_paths_are_rejected(tmp_path, name):
    with pytest.raises(ValueError, match="Unsafe"):
        StooqSource(archive(tmp_path, {name: b"data"}))


def test_zip_symlink_and_duplicates_are_rejected(tmp_path):
    path = tmp_path / "symlink.zip"
    info = ZipInfo("data/link.txt")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(path, "w") as z:
        z.writestr(info, "../../target")
    with pytest.raises(ValueError, match="Unsafe"):
        StooqSource(path)
    with ZipFile(path, "w") as z:
        z.writestr("same.txt", "a")
        with pytest.warns(UserWarning):
            z.writestr("same.txt", "b")
    with pytest.raises(ValueError, match="Unsafe"):
        StooqSource(path)


def test_zip_bomb_and_wrong_hash_rejected(tmp_path):
    from zipfile import ZIP_DEFLATED
    path = tmp_path / "bomb.zip"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("zeros.txt", b"0" * 2_000_000)
    with pytest.raises(ValueError, match="Unsafe"):
        StooqSource(path)
    with pytest.raises(ValueError, match="SHA-256"):
        StooqSource(path, expected={path.name: "0" * 64})


def test_spy_seal_does_not_read_price_payload(tmp_path):
    sealed = b"SPY.US,D,20240102,DO_NOT_READ_THIS_SEALED_PAYLOAD\n"
    stream = BytesIO(sealed)
    assert _spy_prefix_line(stream, b"20231231") == b""
    assert stream.tell() == len(b"SPY.US,D,20240102,")
    path = archive(tmp_path, {member("SPY.US", "us/nyse etfs"):
                             text_rows("SPY.US", pd.to_datetime(["2023-12-29"])) + sealed})
    with StooqSource(path) as src:
        assert len(src.read(src.members[0])) == 1
        with pytest.raises(ValueError, match="sealed"):
            src.read(src.members[0], end="2024-01-01")


@pytest.mark.parametrize("start,end", [("2023-01-01", "2024-01-01"), ("2021-01-01", "2020-01-01")])
def test_all_provider_date_ranges_fail_closed(start, end):
    with pytest.raises(ValueError):
        bounds(start, end)


def test_schema_and_ticker_fail_closed(tmp_path):
    path = archive(tmp_path, {member(): b"<html>not data</html>"})
    with StooqSource(path) as src, pytest.raises(ValueError, match="header"):
        src.read(src.members[0])
    path = archive(tmp_path, {member(): text_rows("WRONG.US", pd.to_datetime(["2020-01-02"]))})
    with StooqSource(path) as src, pytest.raises(ValueError, match="Ticker"):
        src.read(src.members[0])


def test_quality_flags_duplicate_conflict_sort_missing_and_ohlc(tmp_path):
    lines = [
        "TEST.US,D,20200102,000000,10,12,9,11,100,0",
        "TEST.US,D,20200102,000000,10,12,9,12,100,0",
        "TEST.US,D,20200104,000000,10,5,9,11,-1,0",
        "TEST.US,D,20200103,000000,,12,9,11,,0",
    ]
    path = archive(tmp_path, {member(): HEADER + b"\n" + "\n".join(lines).encode()})
    with StooqSource(path) as src:
        frame = src.read(src.members[0])
        assert not frame.valid.any()
        assert frame.quality_flags.iloc[0] & FLAGS["conflicting_duplicate"]
        assert frame.quality_flags.iloc[2] & FLAGS["inconsistent_ohlc"]
        assert frame.quality_flags.iloc[3] & FLAGS["out_of_order"]
        assert frame.quality_flags.iloc[3] & FLAGS["missing_price"]
        forged = {**src.members[0], "asset_class": "macro"}
        with pytest.raises(ValueError, match="classification"):
            src.read(forged)


@pytest.mark.parametrize("path,asset,product", [
    (member("AAPL.US"), "equity", "not_etf"),
    (member("SPY.US", "us/nyse etfs"), "etf", "ordinary_curated"),
    (member("SQQQ.US", "us/nasdaq etfs"), "etf", "leveraged_inverse"),
    (member("ODD.US", "us/nyse etfs"), "etf", "unknown"),
    (member("EURUSD", "world/currencies/major"), "fx", "not_etf"),
    (member("10YUSY.B", "world/bonds"), "bond_yield", "not_etf"),
    (member("^SPX", "world/indices"), "index", "not_etf"),
    (member("^SPXC", "world/indices cfds"), "index_cfd", "not_etf"),
    (member("^_DE", "world/stooq stocks indices"), "index", "not_etf"),
])
def test_asset_and_product_classification(path, asset, product):
    result = classify(path)
    assert (result["asset_class"], result["product_type"]) == (asset, product)


def test_universe_uses_only_pre_asof_metrics_and_fixed_membership(sample, tmp_path):
    src, inv = sample
    _, first = build_universe(inv, tmp_path / "u", size=2)
    assert [m["symbol"] for m in first["members"]] == ["BBB.US", "AAA.US"]
    assert first["membership_effective"] == "2006-12-30"
    altered = json.loads(json.dumps(inv))
    altered["records"][0]["valid_days"] = 0
    altered["records"][0]["periods"]["2021_2023"]["valid_bars"] = 0
    altered["inventory_id"] = fingerprint({k: v for k, v in altered.items() if k != "inventory_id"})
    _, second = build_universe(altered, tmp_path / "u2", size=2)
    assert first["members"] == second["members"]
    with pytest.raises(ValueError, match="Changed"):
        build_universe({**inv, "snapshot": "changed"}, tmp_path / "bad")


def test_temporal_protocol_matches_crsp_windows_and_label_maturity(sample):
    from studies.crsp_panel import windows
    src, _ = sample
    frame = src.read(src.select(symbols=["AAA.US"])[0], start="2000-01-01")
    result = temporal_columns(frame, "2007-01-01")
    expected = windows(pd.to_datetime(frame.date).dt.date)
    for stage, window in expected.items():
        indices = np.flatnonzero(result.role == stage)
        assert indices[0] == window["signal_start"]
        assert indices[-1] + 1 == window["signal_stop"]
        assert result.label_maturity_time.iloc[indices[-1]] == result.time.iloc[indices[-1] + 2]
    assert not result.loc[result.date < "2007-01-01", "label_valid"].any()
    assert not result.label_valid.iloc[-2:].any()
    assert set(result.loc[result.role == "training", "date"].str[:4]) <= {str(y) for y in range(2000, 2018)}


def test_parquet_manifest_dedup_panel_and_tamper(sample, tmp_path):
    src, inv = sample
    upath, _ = build_universe(inv, tmp_path / "u", size=2)
    path, manifest = build_dataset(src, upath, tmp_path / "datasets")
    assert inspect_dataset(path, verify=True)["assets"] == 2
    again, repeated = build_dataset(src, upath, tmp_path / "datasets")
    assert path == again and manifest == repeated
    panel = load_panel(path, symbols=["AAA.US", "BBB.US"], start="2000-01-01", end="2023-12-31")
    assert panel["values"].shape[0::2] == (2, 5)
    assert panel["dates"][-1] <= "2017-12-31"
    assert (~panel["calendar_mask"]).any()
    assert np.isnan(panel["values"][~panel["calendar_mask"]]).all()
    assert not panel["membership_mask"][:, panel["dates"] < "2006-12-30"].any()
    assert not panel["signal_mask"][:, panel["dates"] < "2006-12-30"].any()
    clipped = load_panel(path, symbols=["AAA.US"], start="2008-01-01", end="2008-12-31")
    assert not clipped["signal_mask"][0, -2:].any()
    assert np.isnan(clipped["labels"][0, -2:]).all()
    with pytest.raises(MemoryError):
        load_panel(path, symbols=["AAA.US"], start="2000-01-01", end="2023-12-31", max_bytes=10)
    with pytest.raises(ValueError, match="native"):
        list(iter_long(path, layer="execution_price"))
    part = path.parent / manifest["partitions"][0]["path"]
    part.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        inspect_dataset(path, verify=True)


def test_macro_build_rejected_and_adjustment_capabilities(sample, tmp_path):
    src, inv = sample
    with pytest.raises(ValueError, match="Macro"):
        build_universe(inv, tmp_path / "u", name="macro", size="all")
    _, univ = build_universe(inv, tmp_path / "u", size=1)
    univ["name"] = "macro"
    univ["universe_id"] = fingerprint({k: v for k, v in univ.items() if k != "universe_id"})
    with pytest.raises(ValueError, match="Macro"):
        build_dataset(src, univ, tmp_path / "datasets")
    assert not src.capabilities["native_execution_prices"]
    assert not src.capabilities["corporate_actions"]
    assert not src.capabilities["causal_absolute_price_features"]
    with pytest.raises(ValueError, match="unavailable"):
        src.read(src.members[0], layer="feature_input")
    with pytest.raises(ValueError, match="not implemented"):
        source("yahoo")


def test_manifest_path_and_seal_gates(sample, tmp_path):
    src, inv = sample
    upath, _ = build_universe(inv, tmp_path / "u", size=1)
    path, manifest = build_dataset(src, upath, tmp_path / "datasets")
    for field, value, match in [("path", "../escape.parquet", "escapes"), ("end", "2024-01-01", "sealed")]:
        changed = json.loads(json.dumps(manifest))
        changed["partitions"][0][field] = value
        changed["dataset_id"] = fingerprint({k: v for k, v in changed.items() if k != "dataset_id"})
        target = tmp_path / f"changed-{field}.json"
        target.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match=match):
            checked_manifest(target)
    with pytest.raises(ValueError, match="private output"):
        private_dir(Path(__file__).resolve().parents[2] / "data")


def test_crsp_facade_preserves_native_causal_actions_and_builder(tmp_path, v2):
    from studies import crsp_engine_v2 as crsp
    files = {}
    for name, frame in zip(crsp.FILES, v2, strict=True):
        frame.to_csv(tmp_path / name, index=False)
        files[name] = digest(tmp_path / name)
    metadata = {"schema": crsp.SCHEMA, "permno": 99, "end_exclusive": "2024-01-01", "files": files,
                **dict.fromkeys(("licensed_for_local_research", "availability_attested", "independent_actions", "independent_open_prints"), True),
                **dict.fromkeys(("dataset_id", "release_id", "job_id", "downloaded_utc", "revision_policy", "calendar_version"), "synthetic")}
    save_json(tmp_path / "bundle.json", metadata)
    data = CRSPSource(tmp_path, digest(tmp_path / "bundle.json"))
    assert data.read(layer="execution_price").open.tolist() == [100, 50, 48, 96, 96]
    assert data.read(layer="feature_input").open.tolist() == [100, 100, 96, 96, 96]
    assert data.corporate_actions() and data.capabilities["formal_accounting"]
    assert len(list(data.iter_batches(symbols=["PERMNO.99"], batch_rows=2))) == 3
    assert not data.capabilities["point_in_time_universe"]
    path, manifest = build_dataset(data, None, tmp_path / "datasets")
    assert inspect_dataset(path, verify=True)["assets"] == 1
    assert manifest["layers"]["corporate_actions"]
    assert set(p["layer"] for p in manifest["partitions"]) == {"standardized", "feature_input", "execution_price"}


def test_cli_reproducibility_and_strict_config(sample, tmp_path):
    _, inv = sample
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"input": str(tmp_path / "inventory/inventory.json"), "output": str(tmp_path / "cli"), "size": "2"}))
    command = [sys.executable, "-m", "data_pipeline.sources", "build-universe", "--config", str(config)]
    first = json.loads(subprocess.check_output(command))
    second = json.loads(subprocess.check_output(command))
    assert first["result"] == second["result"]
    assert json.loads(Path(first["result"]["universe"]).read_text())["selected_count"] == 2
    config.write_text('{"unknown_key":true}')
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode == 2 and "Unknown config" in failed.stderr


@pytest.mark.parametrize("period,clock,frequency", [("60", "093000", "H1"), ("5", "093500", "M5")])
def test_intraday_extension_preserves_unverified_clock(tmp_path, period, clock, frequency):
    row = f"TEST.US,{period},20200102,{clock},10,12,9,11,100,0\n".encode()
    path = archive(tmp_path, {member(): HEADER + b"\n" + row})
    with StooqSource(path) as src:
        result = src.read(src.members[0])
        assert result.frequency.iloc[0] == frequency
        assert result.clock.iloc[0] == clock
        assert result.known_at.isna().all()
        with pytest.raises(ValueError, match="intraday"):
            build_dataset(src, None, tmp_path / "dataset", frequency=frequency)


def test_missing_masks_and_causal_relative_prefix(tmp_path):
    days = pd.bdate_range("2000-01-03", "2023-12-29")
    path = archive(tmp_path, {member(): text_rows("TEST.US", days)})
    with StooqSource(path) as src:
        raw = src.read(src.members[0])
        cutoff = 2500
        raw.loc[cutoff, "volume"] = np.nan
        raw.loc[cutoff, "valid"] = False
        full = temporal_columns(raw, "2006-12-30")
        prefix = temporal_columns(raw.iloc[:cutoff + 1], "2006-12-30")
        for field in [f"{f}_relative" for f in ("open", "high", "low", "close", "volume")]:
            pd.testing.assert_series_equal(full[field].iloc[:cutoff + 1], prefix[field])
        assert not full.loc[cutoff, "volume_valid"]
        assert not full.loc[cutoff - 1:cutoff, "label_valid"].any()
        assert np.isnan(full.loc[cutoff, "volume_relative"])


def test_nonspy_future_rows_and_bad_encoding(tmp_path):
    path = archive(tmp_path, {member(): text_rows("TEST.US", pd.to_datetime(["2023-12-29"]))
                             + b"TEST.US,D,20240102,000000,not,numeric,no,parsing,please,0\n"})
    with StooqSource(path) as src:
        assert len(src.read(src.members[0])) == 1
    path = archive(tmp_path, {member(): HEADER + b"\nTEST.US,D,20230102,000000,\xff,12,9,10,100,0\n"})
    with StooqSource(path) as src, pytest.raises(UnicodeError):
        src.read(src.members[0])


def test_empty_archive_member_is_inventoried_without_fabricating_bars(tmp_path):
    path = archive(tmp_path, {member("EMPTY.US"): b""})
    with StooqSource(path) as src:
        report = inventory(src, tmp_path / "inventory")
        assert not report["errors"] and report["parsed_files"] == 1
        assert report["records"][0]["bytes"] == 0
        assert report["records"][0]["valid_bars"] == 0
        assert report["classes"]["equity"]["with_valid_history"] == 0


def test_crosscheck_never_compares_different_return_intervals(tmp_path, monkeypatch):
    from studies import crsp_panel
    from data_pipeline.sources.crosscheck import crosscheck
    days = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    native = pd.DataFrame({"day": days.date, "Ticker": "SPY", "PERMNO": "1",
                           "DlyPrevDt": ["31/12/2019", "02/01/2020", "03/01/2020", "06/01/2020"],
                           **{k: [100, 101, 102, 103] for k in ("DlyOpen", "DlyHigh", "DlyLow", "DlyClose")},
                           "DlyVol": 100, "DlyRet": [0, .01, 102/101-1, 103/102-1],
                           "DlyRetx": [0, .01, 102/101-1, 103/102-1], "DlyFacPrc": 1, "DlyOrdDivAmt": 0})
    monkeypatch.setattr(crsp_panel, "archive_rows", lambda _: native.copy())
    path = archive(tmp_path, {member("SPY.US", "us/nyse etfs"): text_rows("SPY.US", days.delete(1), prices=[100, 102, 103])})
    with StooqSource(path) as src:
        result = crosscheck(src, "synthetic", tmp_path / "comparison", start="2020-01-01")
    item = result["securities"]["SPY"]
    assert item["crsp_only_dates"] == 1
    assert item["returns"]["DlyRet"]["n"] == 1
    assert item["returns"]["DlyRet"]["median_abs_error"] == 0
    assert item["returns"]["DlyRet"]["correlation"] is None


def test_later_candidate_universe_reuses_only_training_period_metrics(sample, tmp_path):
    _, inv = sample
    _, univ = build_universe(inv, tmp_path / "etf", name="etf", size="all", as_of="2017-12-31")
    assert univ["selection_as_of"] == "2017-12-31"
    assert univ["membership_effective"] == "2018-01-01"
    assert univ["selection_statistics_start"] == "2000-01-01"
    assert univ["members"][0]["selection"]["last"] <= "2017-12-31"
    with pytest.raises(ValueError, match="Selection or Development"):
        build_universe(inv, tmp_path / "bad", as_of="2020-12-31")
