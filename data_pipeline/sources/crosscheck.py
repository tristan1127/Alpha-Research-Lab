"""Local pre-seal comparisons; statistical agreement never certifies PIT data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import bounds, private_dir, save_json


def _distribution(values):
    values = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna()
    return dict(zip(("p05", "median", "p95"), values.quantile([.05, .5, .95]).tolist())) if len(values) else None


def crosscheck(source, archive, output, *, start="2006-03-08", end="2023-12-31"):
    from studies.crsp_panel import archive_rows, ARCHIVE_SHA
    bounds(start, end)
    # This existing loader accepts only the already-certified pre-2024 export.
    crsp = archive_rows(archive)
    crsp["date"] = crsp.day.astype(str)
    crsp = crsp[crsp.date.between(start, end)]
    outcomes = {}
    for symbol in ("SPY", "QQQ", "AAPL", "NVDA", "MSFT", "GOOGL", "JPM"):
        members = source.select(symbols=[symbol + ".US"])
        rows = crsp[crsp.Ticker == symbol].drop_duplicates()
        if len(members) != 1 or rows.PERMNO.nunique() != 1 or rows.date.duplicated().any():
            outcomes[symbol] = {"status": "missing_or_ambiguous_identity", "crsp_permnos": sorted(rows.PERMNO.unique())}
            continue
        stooq = source.read(members[0], start=start, end=end)
        if stooq.date.duplicated().any():
            raise ValueError("Duplicate Stooq sessions in crosscheck")
        stooq["stooq_return"] = stooq.close.pct_change(fill_method=None)
        stooq["previous_date"] = stooq.date.shift()
        fields = ["DlyOpen", "DlyHigh", "DlyLow", "DlyClose", "DlyVol", "DlyRet", "DlyRetx", "DlyFacPrc", "DlyOrdDivAmt"]
        for column in fields:
            if column in rows:
                rows[column] = pd.to_numeric(rows[column], errors="coerce")
        both = stooq.merge(rows, on="date", how="inner").sort_values("date")
        if both.empty:
            outcomes[symbol] = {"status": "no_common_dates"}
            continue
        previous_crsp = pd.to_datetime(both.DlyPrevDt, format="%d/%m/%Y").dt.strftime("%Y-%m-%d")
        adjacent = both.previous_date.eq(previous_crsp)
        change = both.stooq_return.where(adjacent)
        ratio = both.close / both.DlyClose
        volume_ratio = both.volume / both.DlyVol.replace(0, np.nan)
        split = both.DlyFacPrc.notna() & both.DlyFacPrc.ne(1)
        dividend = both.DlyOrdDivAmt.gt(0)
        comparison = {}
        for field in ("DlyRetx", "DlyRet"):
            if field in both:
                valid = change.notna() & both[field].notna()
                error = (change[valid] - both.loc[valid, field]).abs()
                correlation = change[valid].corr(both.loc[valid, field]) if valid.sum() > 1 else np.nan
                comparison[field] = {"n": int(valid.sum()), "correlation": float(correlation) if np.isfinite(correlation) else None,
                                     "median_abs_error": float(error.median()) if len(error) else None,
                                     "p99_abs_error": float(error.quantile(.99)) if len(error) else None,
                                     "dividend_day_abs_error": _distribution((change - both[field]).abs()[dividend])}
        outcomes[symbol] = {
            "status": "compared", "permno": int(rows.PERMNO.iloc[0]), "matched_dates": len(both),
            "stooq_only_dates": len(set(stooq.date) - set(rows.date)), "crsp_only_dates": len(set(rows.date) - set(stooq.date)),
            "nonadjacent_returns_excluded": int((~adjacent).sum()),
            "crsp_only_date_examples": sorted(set(rows.date) - set(stooq.date))[:20],
            "first": both.date.min(), "last": both.date.max(),
            "close_ratio_stooq_over_crsp": _distribution(ratio),
            "volume_ratio_stooq_over_crsp": _distribution(volume_ratio), "returns": comparison,
            "ratios_by_year": {str(year): _distribution(group.close / group.DlyClose)
                               for year, group in both.groupby(both.date.str[:4])},
            "ohlc_ratio_medians": {key: float((both[key] / both[other]).median())
                                   for key, other in zip(("open", "high", "low", "close"), fields[:4], strict=True)},
            "dividend_days": int(dividend.sum()), "nonunit_factor_days": int(split.sum()),
            "split_continuity": [{"date": both.loc[i, "date"], "crsp_factor": float(both.loc[i, "DlyFacPrc"]),
                                  "stooq_close_change": float(change.loc[i]) if pd.notna(change.loc[i]) else None,
                                  "crsp_split_adjusted_retx": float(both.loc[i, "DlyRetx"])} for i in both.index[split]],
        }
    result = {"schema": "stooq_crsp_crosscheck_v1", "stooq_snapshot": source.version,
              "crsp_archive_sha256": ARCHIVE_SHA, "start": start, "end": end, "securities": outcomes,
              "conclusion": "empirical adjustment evidence only; not proof of native prices, adjustment algorithm, PIT availability or corporate-action completeness",
              "official_reference": "https://stooq.com/db/h/",
              "official_methodology_check": "2026-11-29: official pages returned JavaScript browser verification; no authoritative adjustment specification obtained"}
    save_json(private_dir(output) / "crosscheck.json", result)
    return result
