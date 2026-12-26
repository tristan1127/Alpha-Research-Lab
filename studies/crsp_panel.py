"""Prepare disjoint, pre-seal CRSP session slices for historical research."""
from collections import Counter
from datetime import date
from io import BytesIO
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from studies import spy_preflight as gate
from studies import spy_reward_alignment as alignment
from studies import spy_training_dose as dose
from research import read_json, sha256, write_json

ARCHIVE_SHA = "2738ccf1c1c684c37af0d245bb26c98b6c56be3599fcef8c973e240a72e37694"
MEMBER = "oibucrx0azqzhjez.csv"
MEMBER_SHA = "67831dcc0ee4061ae788dcb94baec3fdbf94a2f3592fcc8751156f4501988df8"
FROZEN_2F = "419b25227767b24c46fcdd969cbe21a95f8306a1d91b70ff586e1dde01818f1d"
WARMUP, PURGE, MATURITY = 698, 20, 2
MIN_SIGNALS = (900, 600, 600)
COLUMNS = dict(zip(("DlyOpen", "DlyHigh", "DlyLow", "DlyClose", "DlyVol"), gate.OHLCV, strict=True))
PRIORITY = {
    "IWM": "small_cap_etf", "EFA": "developed_ex_us_etf", "IEF": "treasury_etf",
    "QQQ": "nasdaq_100_etf", "DIA": "blue_chip_etf", "TLT": "treasury_etf", "GLD": "gold_etf",
    "JPM": "financial_stock", "GS": "financial_stock", "MS": "financial_stock", "VIRT": "financial_stock",
    "MSFT": "software_stock", "AMD": "semiconductor_stock", "INTC": "semiconductor_stock",
    "ASML": "semiconductor_stock", "TSM": "semiconductor_stock", "NVDA": "semiconductor_stock",
    "AVGO": "semiconductor_stock", "AAPL": "hardware_stock", "AMZN": "retail_cloud_stock",
    "GOOG": "internet_stock", "GOOGL": "internet_stock", "META": "internet_stock", "TSLA": "auto_stock",
}
SHORT_STARTS = {"QQQ": date(2011, 3, 23)}
CUSIP_TRANSITIONS = {
    "DIA": ("25278710", "78467X10", date(2010, 3, 1)),
    "QQQ": ("73935A10", "46090E10", date(2018, 6, 4)),
}
ETF_INCEPTIONS = {"IWM": "2000-05-22", "QQQ": "1999-03-10", "DIA": "1998-01-14"}


def windows(days, *, warmup=WARMUP, minimum=MIN_SIGNALS):
    days = list(days)
    if days != sorted(set(days)) or not days or days[-1] >= gate.SEAL:
        raise ValueError("Invalid or sealed session calendar")
    selection = int(np.searchsorted(days, gate.SELECTION))
    development = int(np.searchsorted(days, gate.DEVELOPMENT))
    roles = {}
    for role, start, end, floor in zip(
        alignment.STAGES, (warmup, selection, development),
        (selection - PURGE, development - PURGE, len(days) - MATURITY), minimum, strict=True,
    ):
        if end - start < floor:
            raise ValueError(f"{role}_below_{floor}_signals")
        roles[role] = {"signal_start": start, "signal_stop": end, "causal_prefix_stop": end + MATURITY,
                       "signals": end - start, "first_signal": str(days[start]), "last_signal": str(days[end - 1]),
                       "first_execution_open_day": str(days[start + 1]), "maturity_day": str(days[end + 1])}
    return roles


def archive_rows(path):
    path = gate.development_path(path)
    if sha256(path) != ARCHIVE_SHA:
        raise ValueError("The archive must match the previously certified pre-2024 export")
    with ZipFile(path) as zipped:
        if zipped.namelist() != [MEMBER]:
            raise ValueError("Unexpected CRSP ZIP members")
        blob = zipped.read(MEMBER)
    if gate.digest(blob) != MEMBER_SHA:
        raise ValueError("CRSP member digest mismatch")
    rows = pd.read_csv(BytesIO(blob), dtype=str, keep_default_na=False)
    days = pd.to_datetime(rows["DlyCalDt"], format="%d/%m/%Y")
    if not (days.dt.strftime("%Y%m%d") == rows.YYYYMMDD).all() or days.max().date() >= gate.SEAL:
        raise ValueError("CRSP redundant date check failed or export crosses seal")
    return rows.assign(day=days.dt.date)


def audit_security(rows, scheduled):
    symbol = rows.Ticker.iloc[-1]
    first = SHORT_STARTS.get(symbol, dose.SOURCE_FIRST)
    expected = {day for day in scheduled if day >= first}
    days = sorted(expected)
    sample = rows.loc[rows.day >= first]
    n_source = len(sample)
    sample = sample.drop_duplicates()
    exact_dupes = n_source - len(sample)
    duplicate_dates = int(sample.day.duplicated().sum())
    actual = set(sample.day)
    prices = sample[list(COLUMNS)].apply(pd.to_numeric, errors="coerce").astype(float).rename(columns=COLUMNS)
    open_, high, low, close, volume = (prices[key] for key in gate.OHLCV)
    prev = pd.to_numeric(sample.DlyPrevPrc, errors="coerce").astype(float)
    daily_price = pd.to_numeric(sample.DlyPrc, errors="coerce").astype(float)
    retx = pd.to_numeric(sample.DlyRetx, errors="coerce").astype(float)
    factors = pd.to_numeric(sample.DlyFacPrc, errors="coerce").astype(float)
    nonordinary = pd.to_numeric(sample.DlyNonOrdDivAmt, errors="coerce").fillna(0)
    transition = CUSIP_TRANSITIONS.get(symbol)
    if transition:
        old, new, change = transition
        cusip_mismatch = sample.CUSIP != np.where(sample.day < change, old, new)
    else:
        cusip_mismatch = (sample.CUSIP != rows.HdrCUSIP.iloc[-1]) | (sample.CUSIP == "")
    # Only compare adjacent in-window closes. The first row's preceding session is outside the prefix.
    dates = sample.day.to_numpy()
    previous_date_off = np.zeros(len(sample), dtype=bool)
    previous_close_off = np.zeros(len(sample), dtype=bool)
    if len(sample) > 1 and not duplicate_dates:
        previous_date_off[1:] = sample.DlyPrevDt.iloc[1:].to_numpy() != [
            day.strftime("%d/%m/%Y") for day in dates[:-1]
        ]
        previous_close_off[1:] = ~np.isclose(prev.iloc[1:], close.iloc[:-1], rtol=1e-7, atol=1e-6)
    anchor_lo = pd.concat([open_, close, prev], axis=1).min(axis=1)
    anchor_hi = pd.concat([open_, close, prev], axis=1).max(axis=1)
    checks = {
        "missing_sessions": len(expected - actual), "off_calendar": len(actual - expected),
        "conflicting_duplicate_dates": duplicate_dates,
        "identity_mismatch": int((cusip_mismatch | (sample.Ticker != symbol)).sum()),
        "bad_ohlcv": int((~np.isfinite(prices).all(axis=1) | (prices <= 0).any(axis=1)
                          | (high < np.maximum(open_, close)) | (low > np.minimum(open_, close))).sum()),
        "bad_trade_close": int(((sample.DlyPrcFlg != "TR") | (sample.DlyDelFlg != "N")
                                | ~np.isclose(daily_price, close, rtol=1e-7, atol=1e-6)).sum()),
        "non_native_action": int(((factors != 1) | ~sample.DlyDistRetFlg.isin(["NO", "C1"])
                                  | (nonordinary != 0)).sum()),
        "prior_close_or_session": int((previous_date_off | previous_close_off).sum()),
        "retx_mismatch": int((~np.isclose(retx, close / prev - 1, rtol=0, atol=5.01e-7)).sum()),
        "unresolved_extreme": int(((low < .60 * anchor_lo) | (high > anchor_hi / .60)
                                   | ((open_ / prev - 1).abs() > .50) | ((close / prev - 1).abs() > .50)).sum()),
    }
    rejection = [key for key, count in checks.items() if count]
    try:
        roles = windows(days)
    except ValueError as exc:
        rejection.append(str(exc))
        roles = None
    runs = rows.groupby(["Ticker", "CUSIP"], sort=False).day.agg(["min", "max", "size"])
    record = {
        "symbol": symbol, "permno": int(rows.PERMNO.iloc[0]), "risk_class": PRIORITY.get(symbol),
        "permco_values": sorted(int(value) for value in rows.PERMCO.unique() if value),
        "exposure": "exposed_development" if symbol == "SPY" else "unknown",
        "fund_inception": ETF_INCEPTIONS.get(symbol), "first_observed": str(rows.day.min()), "last_observed": str(rows.day.max()),
        "identity_runs": [{"ticker": t, "cusip8": c, "first": str(r["min"]), "last": str(r["max"]), "rows": int(r["size"])}
                          for (t, c), r in runs.iterrows()],
        "observed_first_after_start": str(sample.day.min()) if not sample.empty else None,
        "rows_after_start": len(sample), "start_rule": str(first), "exact_duplicate_rows_dropped": exact_dupes,
        "quality": checks, "ranges_ge_10pct": int((high / low >= 1.1).sum()),
        "ordinary_dividend_days": int((pd.to_numeric(sample.DlyOrdDivAmt, errors="coerce") > 0).sum()),
        "rejection": rejection, "windows": roles,
    }
    if rejection:
        return record, None
    bars = dict(zip(sample.day, prices.to_dict("records"), strict=True))
    return record, gate._canonical_frame(bars, days, [scheduled[day][0] for day in days])


def inventory(archive, bundle, folder):
    root, manifest = gate._locked_manifest(bundle, dose.BUNDLE)
    metadata = gate._source_metadata(manifest, "crsp", "b")
    if metadata["raw_archive_sha256"] != ARCHIVE_SHA:
        raise ValueError("Archive differs from the rights-attested source")
    calendar_path = root / "sessions.csv"
    cal = calendar_path.read_bytes()
    if gate.digest(cal) != manifest["files"]["sessions.csv"]:
        raise ValueError("Unverified source calendar")
    scheduled = gate._calendar(cal, dose.SOURCE_FIRST)
    if len(scheduled) != 4485 or max(scheduled) != alignment.END_DATES["development"]:
        raise ValueError("Wrong pre-seal calendar")
    rows = archive_rows(archive).sort_values("day", kind="stable")
    records, eligible = [], {}
    for _, entries in rows.groupby("PERMNO", sort=True):
        record, frame = audit_security(entries, scheduled)
        records.append(record)
        symbol = record["symbol"]
        if symbol == "SPY":
            record["rejection"].append("spy_scaling_only")
        elif symbol == "VOO":
            record["rejection"].append("s_and_p_500_duplicate_exposure_or_ticker_reuse")
        if frame is not None and symbol in PRIORITY:
            if symbol in eligible:
                raise ValueError(f"Ambiguous eligible PERMNOs for {symbol}")
            eligible[symbol] = (record, frame)

    ordered = [symbol for symbol in PRIORITY if symbol in eligible]
    unique_classes = {}
    for symbol in ordered:
        unique_classes.setdefault(PRIORITY[symbol], symbol)
    primary = list(unique_classes.values())
    panel = (primary + [symbol for symbol in ordered if symbol not in primary])[:6]
    assets = {}
    for symbol in panel:
        record, frame = eligible[symbol]
        assets[symbol] = {"permno": record["permno"], "risk_class": record["risk_class"], "windows": {}}
        start = 0
        asset_dir = folder / symbol
        asset_dir.mkdir(mode=0o700)
        for stage, role in record["windows"].items():
            stop = role["causal_prefix_stop"]
            path = asset_dir / f"{stage}.csv"
            frame.iloc[start:stop].to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
            assets[symbol]["windows"][stage] = {**role, "slice_sha256": sha256(path),
                                                "prefix_sha256": gate.frame_digest(frame.iloc[:stop])}
            start = stop
    seen = rows.groupby("Ticker").PERMNO.unique()
    result = {"archive_sha256": ARCHIVE_SHA, "source_csv_sha256": MEMBER_SHA,
              "licensed_scope": "owner_authorized_private_noncommercial_local_crsp_research",
              "annual_release": metadata["source_release_status"], "verified_open_prints": False,
              "calendar_sha256": gate.digest(cal), "export_rows": len(rows), "first_day": str(rows.day.min()),
              "last_day": str(rows.day.max()), "missing_priorities": [t for t in PRIORITY if t not in seen],
              "ticker_reuse": {t: sorted(map(int, p)) for t, p in seen.items() if len(p) > 1},
              "exposure_statuses": {"verified_unexposed": [], "prospective": [],
                                    "exposed_development": ["SPY"], "unknown_panel": panel},
              "selection_basis": "identity_quality_coverage_and_risk_class_before_strategy_scoring",
              "eligible_in_priority_order": ordered, "panel": panel, "assets": assets, "securities": records}
    write_json(folder / "inventory.json", result)
    return result


def load_slice(folder, symbol, stage, registered):
    stages = alignment.STAGES[:alignment.STAGES.index(stage) + 1]
    frames = []
    for level in stages:
        path = folder / symbol / f"{level}.csv"
        data = path.read_bytes()
        if gate.digest(data) != registered[level]["slice_sha256"]:
            raise ValueError(f"Unregistered slice for {symbol} {level}")
        frames.append(pd.read_csv(BytesIO(data), float_precision="round_trip"))
    frame = pd.concat(frames, ignore_index=True)
    role = registered[stage]
    if len(frame) != role["causal_prefix_stop"] or gate.frame_digest(frame) != role["prefix_sha256"]:
        raise ValueError(f"Unregistered prefix for {symbol} {stage}")
    return frame


def prior_champions(folder):
    if sha256(folder / "selection_freeze.json") != FROZEN_2F:
        raise ValueError("The SPY transfer source differs from the pinned 2F Selection freeze")
    alignment.verify_stage(folder, "selection")
    return {str(seed): {arm: row["champion"]["formula"] for arm, row in
                        read_json(folder / "selection" / f"seed_{seed}.json")["arms"].items()}
            for seed in alignment.SEEDS}




if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("verified_spy_bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    prepared = inventory(args.archive, args.verified_spy_bundle, args.output)
    print("Pre-seal rows:", prepared["export_rows"], "Panel:", ", ".join(prepared["panel"]))
