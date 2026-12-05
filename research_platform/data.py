"""Explicit date/asset panels; no data discovery, downloading or implicit filling."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Panel:
    open: pd.DataFrame
    close: pd.DataFrame
    eligible: pd.DataFrame
    provenance: str = "synthetic"

    def __post_init__(self):
        validate_panel(self)


def validate_panel(panel):
    if not isinstance(panel.provenance, str) or not panel.provenance.strip():
        raise ValueError("Explicit input provenance required")
    if not all(isinstance(frame, pd.DataFrame) for frame in (panel.open, panel.close, panel.eligible)):
        raise ValueError("Panel fields must be DataFrames")
    dates, symbols = panel.open.index, panel.open.columns
    if (not isinstance(dates, pd.DatetimeIndex) or dates.hasnans or not len(dates)
            or not dates.is_unique or not dates.is_monotonic_increasing):
        raise ValueError("Dates must be nonempty, unique and strictly increasing")
    if (not len(symbols) or not symbols.is_unique
            or any(not isinstance(s, str) or not s.strip() for s in symbols)):
        raise ValueError("Unique nonempty symbol strings required")
    for frame in (panel.open, panel.close, panel.eligible):
        if not frame.index.equals(dates) or not frame.columns.equals(symbols):
            raise ValueError("Panel axes must match exactly")
    for frame in (panel.open, panel.close):
        if any(not pd.api.types.is_numeric_dtype(t) or pd.api.types.is_bool_dtype(t)
               or pd.api.types.is_complex_dtype(t) for t in frame.dtypes):
            raise ValueError("Prices must be numeric")
        values = frame.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any() or (values[np.isfinite(values)] <= 0).any():
            raise ValueError("Prices must be positive finite values or explicit NaN")
    if panel.eligible.isna().any().any() or not all(pd.api.types.is_bool_dtype(t) for t in panel.eligible.dtypes):
        raise ValueError("Eligibility must be boolean with no missing values")


def load_csv(path, *, provenance):
    """Read caller-authorized long CSV: date,symbol,open,close,eligible (0/1).

    Absent symbol/date rows are explicitly ineligible with missing prices.
    This is not a point-in-time universe builder or corporate-action adapter.
    """
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("Explicit input provenance required before reading")
    frame = pd.read_csv(Path(path), dtype={"symbol": str}, float_precision="round_trip")
    required = {"date", "symbol", "open", "close", "eligible"}
    if set(frame.columns) != required or frame.empty:
        raise ValueError("CSV requires exactly date,symbol,open,close,eligible")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame[["date", "symbol"]].isna().any().any() or frame.duplicated(["date", "symbol"]).any():
        raise ValueError("Missing or duplicate date/symbol identity")
    if frame.eligible.isna().any() or not frame.eligible.isin([0, 1]).all():
        raise ValueError("CSV eligibility must explicitly be 0 or 1")
    axes = {name: frame.pivot(index="date", columns="symbol", values=name).sort_index()
            for name in ("open", "close", "eligible")}
    return Panel(axes["open"], axes["close"], axes["eligible"].fillna(0).astype(bool), provenance)


def save_csv(panel, path):
    validate_panel(panel)
    dates = np.repeat(panel.open.index.map(lambda value: value.isoformat()), len(panel.open.columns))
    pd.DataFrame({"date": dates, "symbol": np.tile(panel.open.columns, len(panel.open)),
                  "open": panel.open.to_numpy().ravel(), "close": panel.close.to_numpy().ravel(),
                  "eligible": panel.eligible.to_numpy().ravel().astype(int)}).to_csv(path, index=False, float_format="%.17g")


def make_synthetic_panel(seed=42, periods=260, assets=8):
    """Seeded, fully observed fictional assets; performance has no market meaning."""
    if (isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0
            or isinstance(periods, bool) or not isinstance(periods, int) or periods < 60
            or isinstance(assets, bool) or not isinstance(assets, int) or assets < 3):
        raise ValueError("Nonnegative integer seed, at least 60 periods and 3 assets required")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=periods)
    symbols = [f"SYNTH{i:02d}" for i in range(assets)]
    shocks = rng.normal(0.0002, 0.008, (periods, assets))
    close = 100 * np.exp(np.cumsum(shocks, axis=0))
    opens = np.vstack([np.full(assets, 100.), close[:-1]]) * np.exp(rng.normal(0, 0.002, close.shape))
    return Panel(pd.DataFrame(opens, dates, symbols), pd.DataFrame(close, dates, symbols),
                 pd.DataFrame(True, dates, symbols), f"synthetic:seed={seed}")
