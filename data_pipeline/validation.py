"""Strict local OHLCV validation. Never guess timestamp units or discard rows."""
import numpy as np
import pandas as pd
import torch

DEFAULT_HOLDOUT_START = "2024-01-01"


def utc_timestamp(date: str) -> int:
    value = pd.Timestamp(date)
    return int((value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")).timestamp())


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    volume = "tick_volume" if "tick_volume" in df else "volume"
    columns = ["time", "open", "high", "low", "close", volume]
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"OHLCV missing columns: {sorted(missing)}")
    if "symbol" in df and df.symbol.nunique(dropna=False) != 1:
        raise ValueError("One instrument per file is required")
    out = df[columns].rename(columns={volume: "volume"}).copy()
    if not len(out) or not all(pd.api.types.is_numeric_dtype(t) for t in out.dtypes):
        raise ValueError("OHLCV must be nonempty numeric columns")
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("OHLCV contains non-finite values")
    t = out.time.to_numpy()
    if ((t != np.floor(t)).any() or (t < 315532800).any() or (t >= 4102444800).any()):
        raise ValueError("time must be Unix seconds (1980–2099); timestamp repair must be explicit")
    if (np.diff(t) <= 0).any():
        raise ValueError("Timestamps must be strictly sorted, with no duplicates")
    prices = out[["open", "high", "low", "close"]]
    if (prices <= 0).any().any() or (out.volume < 0).any():
        raise ValueError("Prices must be positive and volume nonnegative")
    if ((out.high < out[["open", "close", "low"]].max(axis=1)).any()
            or (out.low > out[["open", "close", "high"]].min(axis=1)).any()):
        raise ValueError("Inconsistent OHLC high/low bounds")
    out["time"] = out.time.astype("int64")
    return out.reset_index(drop=True)


def training_fold(bars: int, gap: int = 20) -> dict:
    """Fixed validation tail: never recycled into gradient/replay training.

    target[t] uses open[t+1:t+3], so purge >=2 and exclude the last two
    unavailable labels. Each scoring segment starts from cash.
    """
    start = int(bars * .8)
    if gap < 2 or start - gap < 50 or bars - 2 - start < 50:
        raise ValueError("Insufficient Train/Validation data for the requested purge gap")
    return {"train_start": 0, "train_end": start - gap,
            "val_start": start, "val_end": bars - 2, "gap": gap}


def assert_training_only(manager, cutoff=DEFAULT_HOLDOUT_START):
    """Fail before feature extraction, reward calculation or any gradient update."""
    role = getattr(manager, "role", None)
    if role in ("validation", "final_holdout"):
        raise ValueError(f"{role.replace('_', ' ').title()} cannot be passed to Training")
    raw = manager.raw_dict
    times = raw.get("time")
    if times is None or times.numel() == 0:
        raise ValueError("Training isolation requires Unix-second timestamps")
    if (times.ndim != 2 or not torch.isfinite(times).all()
            or (times != times.long()).any()
            or (times < 315532800).any() or (times >= utc_timestamp(cutoff)).any()):
        raise ValueError("Training contains Final Holdout or invalid timestamps; split data first")
    if (times[:, 1:] <= times[:, :-1]).any():
        raise ValueError("Training timestamps must be strictly increasing")
