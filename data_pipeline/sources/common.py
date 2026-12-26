"""Small shared contracts. A provider's name is never evidence of capability."""
from __future__ import annotations

from datetime import date
import hashlib
import json
import os
from pathlib import Path

SEAL = "2024-01-01"
OHLCV = ["open", "high", "low", "close", "volume"]
ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def fingerprint(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def code_hash():
    return fingerprint({p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))})


def bounds(start="1600-01-01", end="2023-12-31"):
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if first > last or last >= date.fromisoformat(SEAL):
        raise ValueError("Invalid range or sealed date: all research must end before 2024-01-01")
    return first.isoformat(), last.isoformat()


def private_dir(path):
    path = Path(path).expanduser().resolve()
    if path.is_relative_to(ROOT) or "raw" in path.parts:
        raise ValueError("Use a private output outside the source repository and raw directories")
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def save_json(path, value):
    """Immutable publication; an identical repeat is harmless."""
    save_bytes(path, encoded(value))


def save_bytes(path, blob):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != blob:
            raise FileExistsError(f"Refusing to replace {path}")
        return
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(blob)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text())


class CRSPSource:
    """Thin facade over the existing V2 validation and native/causal separation."""
    def __init__(self, bundle, expected_sha256):
        from studies.crsp_engine_v2 import load_bundle
        self.native, self.causal, self.events = load_bundle(bundle, expected_sha256)
        self.metadata = read_json(Path(bundle) / "bundle.json")
        self.version = expected_sha256
        self.members = [{"symbol": f"PERMNO.{self.metadata['permno']}",
                         "asset_class": "verified_crsp_security", "exchange": "verified_bundle"}]
        self.capabilities = {
            "native_execution_prices": True, "causal_absolute_price_features": True,
            "corporate_actions": True, "historical_identity": True,
            "historical_delistings": False, "point_in_time_universe": False,
            "formal_accounting": True, "exploratory_only": False,
            "scope": "validated V2 bundle only; no claim about other CRSP exports",
        }

    def select(self, *, symbols=None, asset_classes=None, exchanges=None):
        return [m for m in self.members if (not symbols or m["symbol"] in symbols)
                and (not asset_classes or m["asset_class"] in asset_classes)
                and (not exchanges or m["exchange"] in exchanges)]

    def read(self, member=None, *, start="1600-01-01", end="2023-12-31", layer="standardized"):
        import pandas as pd
        start, end = bounds(start, end)
        if member is not None and member not in self.members:
            raise ValueError("Member differs from verified CRSP identity")
        if layer not in {"standardized", "feature_input", "execution_price"}:
            raise ValueError("Use corporate_actions() or point_in_time_metadata() for evidence")
        frame = (self.causal if layer == "feature_input" else self.native).copy()
        days = pd.to_datetime(frame.time, unit="s", utc=True).dt.strftime("%Y-%m-%d")
        return frame.loc[days.between(start, end)].reset_index(drop=True)

    def iter_batches(self, *, batch_rows=50_000, start="1600-01-01", end="2023-12-31", **filters):
        if batch_rows < 1:
            raise ValueError("batch_rows must be positive")
        for member in self.select(**filters):
            frame = self.read(member, start=start, end=end)
            for offset in range(0, len(frame), batch_rows):
                yield frame.iloc[offset:offset + batch_rows]

    def corporate_actions(self):
        return self.events

    def point_in_time_metadata(self):
        return self.metadata


def source(provider, **kwargs):
    if provider == "stooq":
        from .stooq import StooqSource
        return StooqSource(**kwargs)
    if provider == "crsp":
        return CRSPSource(**kwargs)
    raise ValueError(f"Provider {provider!r} is not implemented; no silent fallback")
