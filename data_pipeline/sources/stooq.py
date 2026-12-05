"""Read Stooq ZIP prefixes without extraction, network calls or executable inputs.

All counts concern the permitted chronological prefix. SPY's date is read
before its OHLCV payload; at the seal even that payload is left unread.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
import hashlib
from io import BytesIO
from pathlib import Path, PurePosixPath
import stat
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .common import OHLCV, bounds, digest, fingerprint, private_dir, save_json

HEADER = b"<TICKER>,<PER>,<DATE>,<TIME>,<OPEN>,<HIGH>,<LOW>,<CLOSE>,<VOL>,<OPENINT>"
FIELDS = ["raw_symbol", "period", "date", "clock", *OHLCV, "open_interest"]
FREQUENCIES = {"D": "D1", "60": "H1", "5": "M5"}
EXPECTED = {
    "d_us_txt.zip": "952598c24efd991a5374a389cefb7b0113182fb05f234babb7d40ff5f03d9546",
    "d_world_txt.zip": "0e55344f847f9784e5442017f32b8b1b4acbe168c1aeca16880a3a935370fa11",
    "d_macro_txt.zip": "ad7f156cb92022c050d84b44d61ff94c699680b7ec2cbd201771c078424b0165",
}
CAPABILITIES = {
    "native_execution_prices": False, "causal_absolute_price_features": False,
    "corporate_actions": False, "historical_identity": False,
    "historical_delistings": False, "point_in_time_universe": False,
    "formal_accounting": False, "exploratory_only": True,
    "price_adjustment": "unverified_snapshot_adjustment; never CRSP native prices",
    "publication_times": False, "macro_vintages": False,
}
FLAGS = {
    "missing_price": 1, "nonpositive_price": 2, "missing_volume": 4,
    "negative_volume": 8, "inconsistent_ohlc": 16, "duplicate_time": 32,
    "conflicting_duplicate": 64, "out_of_order": 128, "large_move_review": 256,
    "zero_volume": 512, "weekend": 1024, "large_volume_change_review": 2048,
}
PERIODS = {"2000_2017": ("2000-01-01", "2017-12-31"),
           "2018_2020": ("2018-01-01", "2020-12-31"),
           "2021_2023": ("2021-01-01", "2023-12-31")}

# Curated risk buckets, not historical constituents or a complete fund database.
ETF_GROUPS = {
    "us_large": "SPY VOO IVV", "us_total": "VTI ITOT SCHB", "us_small": "IWM IJR",
    "us_growth": "QQQ QQQM", "us_blue_chip": "DIA",
    "sector_materials": "XLB", "sector_energy": "XLE", "sector_financials": "XLF",
    "sector_industrials": "XLI", "sector_technology": "XLK", "sector_staples": "XLP",
    "sector_real_estate": "XLRE", "sector_utilities": "XLU", "sector_health": "XLV",
    "sector_discretionary": "XLY", "sector_communications": "XLC",
    "international_developed": "EFA VEA", "international_emerging": "EEM VWO",
    "international_all": "VXUS IXUS", "treasury_short": "SHY BIL",
    "treasury_medium": "IEF", "treasury_long": "TLT", "treasury_inflation": "TIP",
    "credit_investment_grade": "LQD", "credit_high_yield": "HYG JNK",
    "bond_aggregate": "AGG BND", "gold": "GLD IAU", "silver": "SLV",
    "commodity_basket": "DBC", "oil_futures": "USO", "real_estate": "VNQ IYR",
}
SPECIAL = {**dict.fromkeys("TQQQ UPRO SPXL SSO QLD UWM TNA FAS SOXL".split(), "leveraged"),
           **dict.fromkeys("SH PSQ RWM DOG".split(), "inverse"),
           **dict.fromkeys("SQQQ SPXU SPXS SDS QID TZA FAZ SOXS".split(), "leveraged_inverse")}


def classify(member):
    path = PurePosixPath(member.lower())
    parts = path.parts
    symbol = path.stem.upper()
    folder = "/".join(parts[:-1])
    exchange = next((x for x in ("nasdaq", "nysemkt", "nyse") if f"/{x} " in folder), "unknown")
    if "/macro/" in folder:
        asset = "macro"
    elif exchange != "unknown" and " stocks" in folder:
        asset = "equity"
    elif exchange != "unknown" and " etfs" in folder:
        asset = "etf"
    elif "/cryptocurrencies" in folder:
        asset = "crypto"
    elif "/currencies/" in folder:
        asset = "fx"
    elif "/bonds" in folder:
        # Do not call a yield a bond price. Unidentified series remain separate.
        asset = "bond_yield" if symbol.endswith("Y.B") else "bond_related_unknown"
    elif "/money market" in folder:
        asset = "money_market_rate"
    elif "/indices cfds" in folder:
        asset = "index_cfd"
    elif "/indices" in folder or "/stooq stocks indices" in folder:
        asset = "index"
    else:
        asset = "other"
    ticker = symbol.removesuffix(".US")
    group = next((key for key, names in ETF_GROUPS.items() if ticker in names.split()), "unknown")
    product = SPECIAL.get(ticker, "ordinary_curated" if group != "unknown" else "unknown")
    return {"symbol": symbol, "asset_class": asset, "exchange": exchange,
            "risk_group": group if asset == "etf" else asset,
            "product_type": product if asset == "etf" else "not_etf",
            "classification_basis": "snapshot_directory_and_limited_curated_etf_map; not PIT"}


def safe_members(archive):
    seen = set()
    infos = archive.infolist()
    if len(infos) > 100_000 or sum(i.file_size for i in infos) > 20 * 1024**3:
        raise ValueError("ZIP exceeds offline resource limits")
    for info in infos:
        p = PurePosixPath(info.filename)
        if (p.is_absolute() or ".." in p.parts or "\\" in info.filename or ":" in info.filename
                or not p.parts or "\x00" in info.orig_filename
                or stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 1
                or info.filename in seen or info.file_size > 64 * 1024**2
                or info.file_size > max(1, info.compress_size) * 1000):
            raise ValueError(f"Unsafe, repeated or oversized ZIP member: {info.filename!r}")
        seen.add(info.filename)
        yield info


def _spy_prefix_line(stream, stop):
    """Read only ticker, period, date until permission to read values is known."""
    prefix = bytearray()
    for _ in range(160):
        ch = stream.read(1)
        if not ch:
            return b"" if not prefix else bytes(prefix)
        prefix.extend(ch)
        if ch == b"\n":
            return bytes(prefix)
        if ch == b"," and prefix.count(b",") == 3:
            stamp = bytes(prefix).split(b",")[2]
            if len(stamp) != 8 or not stamp.isdigit():
                raise ValueError("Invalid date prefix")
            if stamp > stop:
                return b""
            return bytes(prefix) + stream.readline(4096)
    raise ValueError("Oversized date prefix")


def normalize(frame, member, version):
    frame = frame.copy()
    if frame.empty:
        # Retain a usable typed schema even for post-seal-only listings.
        frame = pd.DataFrame({key: pd.Series(dtype="str") for key in FIELDS})
    if len(frame) and (frame.raw_symbol.str.upper() != member["symbol"]).any():
        raise ValueError("Ticker in row disagrees with ZIP member")
    periods = set(frame.period)
    if not periods <= FREQUENCIES.keys() or len(periods) > 1:
        raise ValueError(f"Unsupported or mixed PER: {sorted(periods)}")
    frame["frequency"] = frame.period.map(FREQUENCIES)
    dates = pd.to_datetime(frame.date, format="%Y%m%d", errors="raise")
    clocks = pd.to_datetime(frame.clock, format="%H%M%S", errors="raise")
    if (frame.period.eq("D") & frame.clock.ne("000000")).any():
        raise ValueError("Daily clock is not midnight date label")
    frame["date"] = dates.dt.strftime("%Y-%m-%d")
    frame["time"] = (dates.astype("datetime64[s]").astype("int64")
                     + clocks.dt.hour * 3600 + clocks.dt.minute * 60 + clocks.dt.second)
    for key in [*OHLCV, "open_interest"]:
        frame[key] = pd.to_numeric(frame[key], errors="coerce").astype(float)
        frame.loc[~np.isfinite(frame[key]), key] = np.nan
    flags = np.zeros(len(frame), dtype=np.uint16)

    def flag(name, condition):
        flags[np.asarray(condition, dtype=bool)] |= FLAGS[name]

    prices = frame[OHLCV[:4]]
    flag("missing_price", prices.isna().any(axis=1))
    positive = member["asset_class"] not in {"macro", "bond_yield", "money_market_rate", "bond_related_unknown"}
    flag("nonpositive_price", (prices <= 0).any(axis=1) if positive else np.zeros(len(frame), bool))
    flag("missing_volume", frame.volume.isna())
    flag("negative_volume", frame.volume < 0)
    flag("zero_volume", frame.volume == 0)
    flag("inconsistent_ohlc", (frame.high < prices.max(axis=1)) | (frame.low > prices.min(axis=1)))
    duplicates = frame.time.duplicated(keep=False)
    flag("duplicate_time", duplicates)
    conflicts = frame.loc[duplicates].groupby("time")[OHLCV].nunique(dropna=False).max(axis=1)
    flag("conflicting_duplicate", frame.time.isin(conflicts[conflicts > 1].index))
    flag("out_of_order", frame.time.diff() < 0)
    flag("weekend", dates.dt.day_of_week >= 5)
    flag("large_move_review", (frame.close / frame.close.shift() - 1).abs() > .5)
    ratio = frame.volume / frame.volume.shift().replace(0, np.nan)
    flag("large_volume_change_review", (ratio > 100) | (ratio < .01))
    critical = 1 | 2 | 8 | 16 | 32 | 64 | 128
    if member["asset_class"] in {"equity", "etf"}:
        critical |= 4 | 512 | 1024
    frame["quality_flags"] = flags
    frame["valid"] = (flags & critical) == 0
    frame["review_required"] = (flags & (256 | 2048)) != 0
    frame["symbol"] = member["symbol"]
    frame["asset_class"] = member["asset_class"]
    frame["exchange"] = member["exchange"]
    frame["provider"] = "stooq"
    frame["source_member"] = member["member"]
    frame["source_archive"] = member["archive"]
    frame["source_version"] = version
    # Midnight is a date label, never a verified exchange open/publication clock.
    frame["known_at"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    return frame


class StooqSource:
    capabilities = CAPABILITIES

    def __init__(self, snapshot, expected=None):
        self.root = Path(snapshot).expanduser().resolve()
        paths = [self.root] if self.root.is_file() else sorted(self.root.glob("*.zip"))
        if not paths:
            raise ValueError("Snapshot contains no ZIP archives")
        self.archives, self.members, self.handles = {}, [], {}
        try:
            for path in paths:
                sha = digest(path)
                if expected is not None and expected.get(path.name) != sha:
                    raise ValueError(f"Archive SHA-256 mismatch: {path.name}")
                z = ZipFile(path)
                self.handles[path.name] = z
                infos = list(safe_members(z))
                files = [i for i in infos if not i.is_dir()]
                self.archives[path.name] = {
                    "path": str(path), "sha256": sha, "zip_entries": len(infos),
                    "files": len(files), "compressed_bytes": path.stat().st_size,
                    "uncompressed_bytes": sum(i.file_size for i in files),
                    "non_txt_files": [i.filename for i in files if not i.filename.lower().endswith(".txt")],
                }
                for info in files:
                    if info.filename.lower().endswith(".txt"):
                        self.members.append({**classify(info.filename), "archive": path.name,
                                             "member": info.filename, "bytes": info.file_size,
                                             "crc32": info.CRC})
        except BaseException:
            self.close()
            raise
        self.members.sort(key=lambda m: (m["archive"], m["member"]))
        self._index = {(m["archive"], m["member"]): m for m in self.members}
        self.version = fingerprint({key: value["sha256"] for key, value in self.archives.items()})

    def close(self):
        for handle in self.handles.values():
            handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def select(self, *, symbols=None, asset_classes=None, exchanges=None):
        wanted = {s.upper() for s in symbols} if symbols else None
        return [m for m in self.members if (wanted is None or m["symbol"] in wanted)
                and (not asset_classes or m["asset_class"] in asset_classes)
                and (not exchanges or m["exchange"] in exchanges)]

    def read(self, member, *, start="1600-01-01", end="2023-12-31", layer="standardized"):
        start, end = bounds(start, end)
        canonical = self._index.get((member["archive"], member["member"]))
        if canonical is None or any(member[k] != canonical[k] for k in ("symbol", "asset_class", "exchange")):
            raise ValueError("Member identity/classification differs from source archive")
        if layer != "standardized":
            raise ValueError("Stooq supplies standardized exploratory observations only; execution, "
                             "PIT metadata, corporate actions and causal absolute features unavailable")
        stop, first = end.replace("-", "").encode(), start.replace("-", "").encode()
        selected, checksum = bytearray(), hashlib.sha256()
        sealed_spy = member["symbol"] in {"SPY", "SPY.US"}
        with self.handles[member["archive"]].open(member["member"]) as stream:
            header = stream.readline(4096).rstrip(b"\r\n").removeprefix(b"\xef\xbb\xbf")
            if header != HEADER and canonical["bytes"] != 0:
                raise ValueError("Unsupported Stooq TXT header")
            checksum.update(header + b"\n" if header else b"")
            while True:
                line = _spy_prefix_line(stream, stop) if sealed_spy else stream.readline(4096)
                if not line:
                    break
                prefix = line.split(b",", 4)
                if len(line) >= 4096 or len(prefix) != 5:
                    raise ValueError("Malformed or oversized TXT record")
                stamp = prefix[2]
                if len(stamp) != 8 or not stamp.isdigit():
                    raise ValueError("Invalid date prefix")
                if prefix[0].decode("ascii").upper() != member["symbol"]:
                    raise ValueError("Ticker in row disagrees with ZIP member")
                if stamp > stop:
                    break
                if stamp < first:
                    continue
                line.decode("ascii")  # Fail on unrecognized encoding; no lossy repairs.
                if line.count(b",") != 9:
                    raise ValueError("Expected exactly ten TXT fields")
                selected.extend(line)
                checksum.update(line)
        raw = pd.read_csv(BytesIO(selected), names=FIELDS, dtype=str, keep_default_na=False) if selected else pd.DataFrame(columns=FIELDS)
        frame = normalize(raw, member, self.version)
        frame.attrs.update({"permitted_prefix_sha256": checksum.hexdigest(), "encoding": "ASCII (UTF-8 compatible)",
                            "time_semantics": "provider date/clock label; timezone and publication unverified"})
        return frame

    def iter_batches(self, *, batch_rows=50_000, start="1600-01-01", end="2023-12-31", **filters):
        if batch_rows < 1:
            raise ValueError("batch_rows must be positive")
        # ponytail: bound memory to one capped member; stream Arrow batches if member sizes grow.
        for member in self.select(**filters):
            frame = self.read(member, start=start, end=end)
            for offset in range(0, len(frame), batch_rows):
                yield frame.iloc[offset:offset + batch_rows]


def metrics(frame, as_of=None):
    if as_of:
        frame = frame[frame.date <= as_of]
    valid = frame[frame.valid].drop_duplicates("time").sort_values("time")
    dates = valid.date.drop_duplicates()
    first, last = (dates.iloc[0], dates.iloc[-1]) if len(dates) else (None, None)
    span = (date.fromisoformat(last) - date.fromisoformat(first)).days / 365.2425 if first else 0.
    volume = valid.volume.dropna()
    weekdays = np.busday_count(first, (date.fromisoformat(last) + pd.Timedelta(days=1)).isoformat()) if first else 0
    return {"rows": len(frame), "valid_bars": len(valid), "valid_days": len(dates),
            "first": first, "last": last, "span_years": round(span, 4),
            "invalid_fraction": 1 - len(valid) / len(frame) if len(frame) else 1.,
            "weekday_coverage_proxy": min(1., len(dates) / weekdays) if weekdays else 0.,
            "median_volume_proxy": float(volume.median()) if len(volume) else None,
            "quality": {key: int(((frame.quality_flags & bit) != 0).sum()) for key, bit in FLAGS.items()}}


def frequency(frame, asset):
    if frame.empty:
        return "no_permitted_observations"
    if asset != "macro":
        return frame.frequency.iloc[0]
    dates = pd.to_datetime(frame.date.drop_duplicates().sort_values())
    delta = dates.diff().dt.days.dropna()
    median = float(delta.median()) if len(delta) else 0
    return ("annual_observed" if median >= 300 else "quarterly_observed" if median >= 70
            else "monthly_observed" if median >= 20 else "weekly_observed" if median >= 5
            else "daily_or_irregular_observed" if median else "undetermined")


def inventory(source, output, *, as_of="2006-12-29", start="1600-01-01", end="2023-12-31", progress=None):
    bounds(start, end)
    if not start <= as_of <= min(end, "2017-12-31"):
        raise ValueError("Universe selection as-of must be in Training and in inventory range")
    records, errors = [], []
    for index, member in enumerate(source.members):
        try:
            frame = source.read(member, start=start, end=end)
            record = {**member, **metrics(frame), "selection": metrics(frame, as_of),
                      "frequency": frequency(frame, member["asset_class"]),
                      "provider_periods": sorted(frame.period.unique()),
                      "encoding": frame.attrs["encoding"],
                      "prefix_sha256": frame.attrs["permitted_prefix_sha256"],
                      "periods": {key: metrics(frame[frame.date.between(lo, hi)])
                                  for key, (lo, hi) in PERIODS.items()}}
            days = pd.to_datetime(frame.date.drop_duplicates().sort_values())
            record["max_observed_gap_days"] = int(days.diff().dt.days.max()) if len(days) > 1 else 0
            record["identity_review"] = "unresolved_ticker_reuse_renaming_delistings; snapshot_symbol_not_security_id"
            records.append(record)
        except (ValueError, UnicodeError, OSError) as exc:
            errors.append({"archive": member["archive"], "member": member["member"], "error": str(exc)})
        if progress and (index + 1) % 500 == 0:
            progress(index + 1, len(source.members))
    classes = {}
    for asset in sorted({m["asset_class"] for m in source.members}):
        items = [r for r in records if r["asset_class"] == asset]
        classes[asset] = {
            "files": sum(m["asset_class"] == asset for m in source.members),
            "unique_symbols": len({m["symbol"] for m in source.members if m["asset_class"] == asset}),
            "with_valid_history": sum(r["valid_days"] > 0 for r in items),
            "valid_bars": sum(r["valid_bars"] for r in items),
            "span_at_least_years": {str(y): sum(r["span_years"] >= y for r in items) for y in (3, 5, 10, 15, 20)},
            "valid_days_at_least_252_per_year": {str(y): sum(r["valid_days"] >= y * 252 for r in items) for y in (3, 5, 10, 15, 20)},
            "valid_days_quantiles": dict(zip(("min", "p25", "median", "p75", "max"),
                                              np.quantile([r["valid_days"] for r in items], [0, .25, .5, .75, 1]).tolist())) if items else {},
            "frequency_counts": dict(Counter(r["frequency"] for r in items)),
            "quality": {key: sum(r["quality"][key] for r in items) for key in FLAGS},
        }
    duplicates, same_symbol = defaultdict(list), defaultdict(list)
    for record in records:
        if record["rows"]:
            duplicates[record["prefix_sha256"]].append(record["member"])
        same_symbol[record["symbol"]].append(record["member"])
    report = {
        "schema": "stooq_inventory_v1", "provider": "stooq", "snapshot": source.version,
        "archives": source.archives, "fields": HEADER.decode().split(","),
        "scope": {"start": start, "end": end, "selection_as_of": as_of,
                  "scan": "chronological prefix; stops at first later date; excluded tail not validated",
                  "spy_gate": "date prefix before OHLCV; no sealed payload parsed, counted or hashed"},
        "capabilities": CAPABILITIES, "license": "owner-reported personal noncommercial only; no redistribution",
        "symbol_count_is_not_security_count": True,
        "calendar": "observed per instrument only; weekend/gaps flagged; no exchange holiday/suspension proof",
        "classes": classes, "parsed_files": len(records), "errors": errors,
        "directories": dict(Counter(str(PurePosixPath(m["member"]).parent) for m in source.members)),
        "periods": {key: {"symbols": len({r["symbol"] for r in records if r["periods"][key]["valid_bars"]}),
                          "valid_bars": sum(r["periods"][key]["valid_bars"] for r in records),
                          "by_class": {asset: sum(r["periods"][key]["valid_bars"] for r in records if r["asset_class"] == asset)
                                       for asset in classes}} for key in PERIODS},
        "duplicate_permitted_files": [members for members in duplicates.values() if len(members) > 1],
        "duplicate_symbols": {key: members for key, members in same_symbol.items() if len(members) > 1},
        "records": records,
        "limitations": ["adjustment methodology and corporate-action completeness unverified",
                        "no historical security IDs, publication vintages or point-in-time universe",
                        "directory stock/ETF labels are provider categories, not verified legal security types",
                        "252-day thresholds are counts, not calendar completeness; inappropriate for macro/crypto",
                        "macro dates are observation labels, never historical release dates",
                        "historical Training/Selection/Development are previously exposed research intervals"],
    }
    report["inventory_id"] = fingerprint(report)
    folder = private_dir(output)
    save_json(folder / "inventory.json", report)
    lines = ["# Stooq inventory (private, pre-2024)", "", f"Snapshot: `{source.version}`", "",
             "| Class | Files | Valid histories | Valid bars |", "|---|---:|---:|---:|"]
    lines += [f"| {key} | {r['files']} | {r['with_valid_history']} | {r['valid_bars']} |" for key, r in classes.items()]
    lines += ["", *[f"- {key}: {value['symbols']} symbols, {value['valid_bars']} valid bars" for key, value in report["periods"].items()],
              "", *[f"- {x}" for x in report["limitations"]], "", f"Parse errors: {len(errors)}.",
              "Per-member quality, valid trading-day counts, history length and selection-only metrics: inventory.json."]
    path = folder / "inventory.md"
    body = "\n".join(lines) + "\n"
    if not path.exists():
        path.write_text(body)
    return report
