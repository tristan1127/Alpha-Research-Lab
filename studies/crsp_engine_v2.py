"""Verified, causal splits and cash distributions for research accounts."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from studies import crsp_panel as old
from data_pipeline.validation import validate_ohlcv
from research import read_json, sha256, write_json
from studies.spy_preflight import OHLCV, SEAL, development_path, digest

SCHEMA = "crsp_engine_v2"
FILES = ("bars.csv", "sessions.csv", "identity.csv", "actions.csv", "open_prints.csv")
MODES = ("price_only", "dividend_inclusive")
AUDIT_TICKERS = {"AAPL", "NVDA", "AMZN", "GOOG", "GOOGL", "ASML", "TSM", "AMD", "IWM"}


@dataclass(frozen=True)
class Distribution:
    event_id: str
    kind: str
    effective_time: int
    known_at: int
    ratio: float = 1.
    amount: float = 0.
    pay_time: int | None = None

    def verify(self):
        if not self.event_id or self.known_at > self.effective_time:
            raise ValueError("Distribution lacks timely publication evidence")
        if self.kind == "split":
            if not math.isfinite(self.ratio) or self.ratio <= 0 or self.ratio == 1 or self.amount != 0 or self.pay_time is not None:
                raise ValueError("Invalid split or reverse split")
        elif self.kind == "cash":
            if (self.ratio != 1 or not math.isfinite(self.amount) or self.amount <= 0
                    or self.pay_time is None or self.pay_time < self.effective_time):
                raise ValueError("Invalid normalized cash distribution")
        else:
            raise ValueError("Unsupported noncash or ambiguous distribution")


@dataclass
class NativeAccount:
    """Long/Cash, exact post-fee target fractions of investable equity."""
    mode: str = "price_only"
    cash: float = 1.
    shares: float = 0.
    last_open: int | None = None
    claims: list[tuple[int, float]] = field(default_factory=list)

    def open(self, stamp, price, target, rate, distributions=()):
        if (self.mode not in MODES or not math.isfinite(price) or price <= 0
                or not 0 <= target <= 1 or not 0 <= rate < 1
                or (self.last_open is not None and stamp <= self.last_open)):
            raise ValueError("Invalid mode, market open, fee, target or ordering")
        events = tuple(distributions)
        if len(events) != len({event.event_id for event in events}):
            raise ValueError("Duplicate distribution at an open")
        for event in events:
            event.verify()
            if event.effective_time != stamp:
                raise ValueError("Distribution effective date differs from account open")
        # Cash amounts are expressed per share after all same-session splits.
        shares = self.shares * math.prod(event.ratio for event in events)
        claims = self.claims.copy()
        if self.mode == "dividend_inclusive":
            claims.extend((event.pay_time, shares * event.amount) for event in events if event.kind == "cash")
        cash = self.cash + sum(amount for due, amount in claims if due <= stamp)
        claims = [(due, amount) for due, amount in claims if due > stamp]
        before_notional = shares * price
        marked = cash + before_notional
        difference = target * marked - before_notional
        side = int(difference > 0) - int(difference < 0)
        post = (marked + rate * side * before_notional) / (1 + rate * side * target)
        notional = post * target
        receivable = sum(amount for _, amount in claims)
        if not math.isfinite(post + receivable) or post <= 0:
            raise ValueError("Nonpositive or nonfinite post-trade equity")
        self.cash, self.shares, self.claims, self.last_open = post - notional, notional / price, claims, stamp
        traded = abs(notional - before_notional)
        return {"time": stamp, "native_price": float(price), "target": float(target), "equity": post + receivable,
                "cash": self.cash, "shares": self.shares, "receivables": receivable,
                "notional": traded, "fee": rate * traded}


def continuous_inputs(validated_bars, splits):
    """Forward-only normalization from native units to the first session's units."""
    initial = validated_bars[["time", *OHLCV]].copy()
    factors = np.cumprod(np.asarray(splits, dtype=np.float64))
    if factors.shape != (len(initial),) or not np.isfinite(factors).all() or (factors <= 0).any():
        raise ValueError("Invalid cumulative split scale")
    initial[list(OHLCV[:-1])] = initial[list(OHLCV[:-1])].astype(float).mul(factors, axis=0)
    initial["volume"] = initial["volume"].astype(float) / factors
    return validate_ohlcv(initial)


def utc_day(stamp):
    return datetime.fromtimestamp(int(stamp), timezone.utc).date()


def integer_column(frame, name):
    column = pd.to_numeric(frame[name], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(column).all() or (column != np.floor(column)).any() or (abs(column) >= 2**53).any():
        raise ValueError(f"Invalid integer clock or key {name}")
    return column.astype(np.int64)


def normalized_identity(bars, identities):
    starts, ends = (integer_column(identities, key) for key in ("begin", "end_exclusive"))
    known = integer_column(identities, "known_at")
    if len(starts) == 0 or (starts >= ends).any() or (starts[1:] < ends[:-1]).any():
        raise ValueError("Unsorted or overlapping PERMNO identity history")
    for row in bars.itertuples(index=False):
        candidates = np.flatnonzero((starts <= row.time) & (row.time < ends) & (known <= row.known_at))
        if len(candidates) != 1:
            raise ValueError("Missing published PERMNO identity at a bar")
        item = identities.iloc[candidates[0]]
        if (not row.ticker or not row.cusip or row.ticker != item.ticker or row.cusip != item.cusip):
            raise ValueError("Ticker/CUSIP disagrees with effective PERMNO history")


def validate_frames(permno, bars, sessions, identities, action_rows, prints, *, end_exclusive=SEAL):
    """Validate an independently sourced, normalized offline bundle in memory."""
    sources = (bars, identities, action_rows, prints)
    if type(permno) is not int or permno <= 0 or any(
            (integer_column(source, "permno") != permno).any() for source in sources):
        raise ValueError("Unexpected permanent security identifier")
    bars = bars.assign(time=integer_column(bars, "time"), known_at=integer_column(bars, "known_at"))
    schedule = integer_column(sessions, "time")
    close = integer_column(sessions, "close_time")
    if (len(schedule) < 2 or not np.array_equal(bars.time.to_numpy(), schedule)
            or (np.diff(schedule) <= 0).any() or (close <= schedule).any()
            or (close[:-1] >= schedule[1:]).any() or (bars.known_at.to_numpy() < close).any()
            or (bars.known_at.to_numpy()[:-1] >= schedule[1:]).any() or utc_day(schedule[-1]) >= end_exclusive):
        raise ValueError("Missing, crossed, sealed or unpublished sessions")
    normalized_identity(bars, identities)
    native = validate_ohlcv(bars[["time", *OHLCV]].assign(
        **{name: pd.to_numeric(bars[name], errors="raise").astype(float) for name in OHLCV}
    ))
    if (native.volume <= 0).any() or not (bars.trade_flag == "TR").all():
        raise ValueError("Non-trading prices or volume")
    printed = integer_column(prints, "trade_time")
    if (not np.array_equal(integer_column(prints, "time"), schedule) or (printed < schedule).any()
            or (printed >= close).any() or (integer_column(prints, "known_at") < printed).any()
            or (integer_column(prints, "known_at") > bars.known_at.to_numpy()).any()
            or not np.allclose(native.open, pd.to_numeric(prints.price), atol=1e-8, rtol=1e-9)):
        raise ValueError("Native open disagrees with independent first-trade evidence")
    events, seen = defaultdict(list), set()
    membership = set(schedule)
    action_rows = action_rows.assign(effective_time=integer_column(action_rows, "effective_time"),
                                    known_at=integer_column(action_rows, "known_at"))
    for row in action_rows.itertuples(index=False):
        pay_time = str(row.pay_time)
        if pay_time and not pay_time.isdecimal():
            raise ValueError("Invalid payment clock")
        event = Distribution(str(row.event_id), str(row.kind), row.effective_time, row.known_at,
                             float(row.ratio), float(row.amount), int(pay_time) if pay_time else None)
        event.verify()
        if event.event_id in seen or event.effective_time not in membership:
            raise ValueError("Repeated distribution or missing effective exchange session")
        seen.add(event.event_id)
        events[event.effective_time].append(event)
    flags = {frozenset(): "none", frozenset({"split"}): "split",
             frozenset({"cash"}): "cash", frozenset({"split", "cash"}): "split_cash"}
    kinds = [flags[frozenset(event.kind for event in events[stamp])] for stamp in schedule]
    if not np.array_equal(kinds, bars.action_flag):
        raise ValueError("Incomplete or unsupported corporate-action reconciliation")
    splits = [math.prod(event.ratio for event in events[stamp]) for stamp in schedule]
    causal = continuous_inputs(native, splits)
    prev = causal.close.shift(1).fillna(causal.open)
    low_anchor = np.minimum(np.minimum(causal.open, causal.close), prev)
    high_anchor = np.maximum(np.maximum(causal.open, causal.close), prev)
    if ((causal.low < .60 * low_anchor) | (causal.high > high_anchor / .60)
            | ((causal.open / prev - 1).abs() > .50) | ((causal.close / prev - 1).abs() > .50)).any():
        raise ValueError("Unresolved extreme after split reconciliation")
    return native, causal, {stamp: tuple(items) for stamp, items in events.items() if items}


def load_bundle(path, expected_sha256):
    root = development_path(path)
    manifest_path = development_path(root / "bundle.json")
    if manifest_path.parent != root or manifest_path.name != "bundle.json":
        raise ValueError("Manifest path escapes the verified bundle")
    blob = manifest_path.read_bytes()
    if digest(blob) != expected_sha256:
        raise ValueError("V2 manifest differs from trusted digest")
    metadata = json.loads(blob)
    requirements = ("licensed_for_local_research", "availability_attested", "independent_actions", "independent_open_prints")
    provenance = ("dataset_id", "release_id", "job_id", "downloaded_utc", "revision_policy", "calendar_version")
    cutoff = date.fromisoformat(metadata["end_exclusive"])
    if (metadata.get("schema") != SCHEMA or cutoff > SEAL or set(metadata["files"]) != set(FILES)
            or any(metadata.get(key) is not True for key in requirements)
            or any(not isinstance(metadata.get(key), str) or not metadata[key].strip() for key in provenance)):
        raise ValueError("Missing access, data edition or independently verified evidence")
    frames = []
    for name in FILES:
        file = development_path(root / name)
        if file.parent != root or file.name != name:
            raise ValueError("Evidence escapes the verified bundle")
        chunk = file.read_bytes()
        if digest(chunk) != metadata["files"][name]:
            raise ValueError(f"V2 evidence changed {name}")
        frames.append(pd.read_csv(BytesIO(chunk), dtype=str, keep_default_na=False))
    return validate_frames(metadata["permno"], *frames, end_exclusive=cutoff)


def settle(native, targets, events, rate, mode):
    if len(native) != len(targets) or len(native) < 2 or targets[-1] != 0:
        raise ValueError("Aligned open targets must include terminal liquidation")
    # Convert scalars before comparing so Python-side signed trade arithmetic is stable.
    account = NativeAccount(mode)
    return [account.open(int(row.time), float(row.open), float(target), rate, events.get(row.time, ()))
            for row, target in zip(native.itertuples(index=False), targets, strict=True)]


def audit(archive, old_inventory):
    rows = old.archive_rows(archive)
    before = read_json(old_inventory)
    outcomes = {}
    selected = rows[rows.Ticker.isin(AUDIT_TICKERS)].PERMNO.unique()
    for permno in sorted(map(int, selected)):
        entries = rows[rows.PERMNO == str(permno)]
        window = entries[entries.day >= date(2006, 3, 8)].drop_duplicates()
        prior = next(item for item in before["securities"] if item["permno"] == permno)
        outcomes[str(permno)] = {
            "tickers": sorted(entries.Ticker.unique()),
            "identity_intervals": prior["identity_runs"],
            "prior_quality": prior["quality"], "prior_rejection": prior["rejection"],
            "nonunit_daily_price_factor": int((pd.to_numeric(window.DlyFacPrc) != 1).sum()),
            "distribution_flags": {str(k): int(v) for k, v in window.DlyDistRetFlg.value_counts().items()},
            "eligible": False, "missing": ["dated_independent_open_print_and_extreme_review", "availability_revision_ledger",
                                         "detailed_distribution_and_security_history", "exact_crsp_release_id"],
        }
    return {"protocol": SCHEMA, "archive_sha256": old.ARCHIVE_SHA, "through": str(rows.day.max()), "audited": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.archive, args.inventory))


if __name__ == "__main__":
    main()
