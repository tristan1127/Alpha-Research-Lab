"""Deterministic universes, deduplicated Parquet partitions and bounded panels."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq

from .common import (OHLCV, bounds, code_hash, digest, fingerprint, private_dir,
                     read_json, save_bytes, save_json)
from .stooq import CAPABILITIES

UNIVERSES = {
    "us-equity": {"classes": ["equity"], "sizes": [20, 50, 100, 250, 500, 1000, "all"]},
    "etf": {"classes": ["etf"], "policy": "curated ordinary products; one per risk bucket"},
    "cross-asset": {"classes": ["fx", "crypto", "index", "index_cfd", "bond_yield", "bond_related_unknown", "money_market_rate"],
                    "policy": "separate observed calendars and return semantics; never one account"},
    "macro": {"classes": ["macro"], "policy": "inventory only; no PIT release/vintage evidence"},
}


def verify_id(value, key):
    if value.get(key) != fingerprint({k: v for k, v in value.items() if k != key}):
        raise ValueError(f"Changed {key}")


def build_universe(inventory, output, *, name="us-equity", size=20, seed=42,
                   min_years=3., min_days=756, min_volume=100_000., max_missing=.01,
                   min_coverage=.85, asset_classes=None, exchanges=None, as_of=None):
    inv = read_json(inventory) if isinstance(inventory, (str, Path)) else inventory
    verify_id(inv, "inventory_id")
    if inv["errors"]:
        raise ValueError("Resolve inventory parser errors before universe construction")
    if name not in UNIVERSES or (size != "all" and int(size) < 1):
        raise ValueError("Unknown universe or nonpositive size")
    if (min_years < 0 or min_days < 1 or min_volume < 0 or not 0 <= max_missing <= 1
            or not 0 <= min_coverage <= 1):
        raise ValueError("Invalid universe thresholds")
    as_of = as_of or inv["scope"]["selection_as_of"]
    bounds(inv["scope"]["start"], as_of)
    if as_of > min("2017-12-31", inv["scope"]["end"]):
        raise ValueError("Universe selection cannot use Selection or Development observations")
    cached_selection = as_of == inv["scope"]["selection_as_of"]
    if not cached_selection and (as_of != "2017-12-31" or inv["scope"]["start"] > "2000-01-01"):
        raise ValueError("Rebuild inventory for this as-of; cached alternatives cover 2000–2017 only")
    if name == "macro":
        raise ValueError("Macro is inventory-only; no historical release/vintage evidence")
    allowed = set(UNIVERSES[name]["classes"])
    if asset_classes:
        allowed &= set(asset_classes)
        if not allowed:
            raise ValueError("Asset class is incompatible with universe")
    candidates, rejected = [], Counter()
    for record in inv["records"]:
        if record["asset_class"] not in allowed or (exchanges and record["exchange"] not in exchanges):
            continue
        stats = record["selection"] if cached_selection else record["periods"]["2000_2017"]
        reason = None
        if record["symbol"] in inv["duplicate_symbols"]:
            reason = "ambiguous_snapshot_symbol"
        elif stats["span_years"] < min_years or stats["valid_days"] < min_days:
            reason = "history_before_asof"
        elif not stats["last"] or (date.fromisoformat(as_of) - date.fromisoformat(stats["last"])).days > 10:
            reason = "inactive_at_asof"
        elif stats["invalid_fraction"] > max_missing or stats["weekday_coverage_proxy"] < min_coverage:
            reason = "quality_before_asof"
        elif record["asset_class"] in {"equity", "etf"} and (stats["median_volume_proxy"] or 0) < min_volume:
            reason = "volume_before_asof"
        elif name == "etf" and record["product_type"] != "ordinary_curated":
            reason = "special_or_unclassified_product"
        if reason:
            rejected[reason] += 1
        else:
            candidates.append({**record, "selection": stats})
    candidates.sort(key=lambda r: (-(r["selection"]["median_volume_proxy"] or 0),
                                   fingerprint([seed, r["symbol"]])))
    if name == "etf":
        seen, unique = set(), []
        for record in candidates:
            if record["risk_group"] not in seen:
                unique.append(record)
                seen.add(record["risk_group"])
        rejected["duplicate_exposure"] = len(candidates) - len(unique)
        candidates = unique
    chosen = candidates if size == "all" else candidates[:int(size)]
    result = {
        "schema": "research_universe_v1", "provider": "stooq", "name": name,
        "snapshot": inv["snapshot"], "inventory_id": inv["inventory_id"],
        "selection_as_of": as_of, "membership_effective": (date.fromisoformat(as_of) + timedelta(days=1)).isoformat(),
        "selection_statistics_start": inv["scope"]["start"] if cached_selection else "2000-01-01",
        "requested_size": size, "eligible_count": len(candidates), "selected_count": len(chosen),
        "shortfall": max(0, int(size) - len(chosen)) if size != "all" else 0,
        "rules": {"min_years": min_years, "min_days": min_days, "min_median_volume_proxy": min_volume,
                  "max_invalid_fraction": max_missing, "min_weekday_coverage_proxy": min_coverage,
                  "max_inactivity_days": 10, "asset_classes": sorted(allowed),
                  "exchanges": sorted(exchanges or []), "rank": "descending pre-asof median volume; seeded hash tie-break", "seed": seed},
        "rejections": dict(rejected), "survivorship_bias": True, "point_in_time": False,
        "limitations": ["snapshot directory/identity and retroactive adjustments are not PIT",
                        "share volume is an adjusted liquidity proxy, not native dollar turnover",
                        "fixed membership begins after selection as-of; earlier bars are context only",
                        "absence of later bars does not prove delisting"],
        "members": [{k: r[k] for k in ("symbol", "archive", "member", "asset_class", "exchange", "risk_group", "product_type", "selection")}
                    for r in chosen],
    }
    result["universe_id"] = fingerprint(result)
    root = private_dir(output)
    path = root / f"universe-{name}-{size}-{result['universe_id'][:16]}.json"
    save_json(path, result)
    return path, result


def temporal_columns(frame, effective):
    # Reuse the established CRSP protocol constants, not today's calendar.
    from studies.crsp_panel import WARMUP, PURGE, MATURITY
    frame = frame.sort_values("time", kind="stable").reset_index(drop=True).copy()
    if frame.time.duplicated().any():
        raise ValueError("Dataset has repeated sessions; quarantine or resolve upstream")
    index = np.arange(len(frame))
    cut1, cut2 = np.searchsorted(frame.date, ["2018-01-01", "2021-01-01"])
    role = np.full(len(frame), "context", dtype=object)
    for name, begin, stop in (("training", WARMUP, cut1 - PURGE),
                              ("selection", max(WARMUP, cut1), cut2 - PURGE),
                              ("development", max(WARMUP, cut2), len(frame) - MATURITY)):
        role[(index >= begin) & (index < stop)] = name
    frame["role"] = role
    frame["membership"] = frame.date >= effective
    frame["calendar_observed"] = True
    frame["label_maturity_time"] = frame.time.shift(-MATURITY).astype("Int64")
    usable = frame.valid & ~frame.review_required
    mature = usable.shift(-1, fill_value=False) & usable.shift(-2, fill_value=False)
    # Long suspensions are not adjacent exchange sessions; no fabricated daily target.
    gap = (pd.to_datetime(frame.date).shift(-2) - pd.to_datetime(frame.date).shift(-1)).dt.days
    frame["label_valid"] = (usable & mature & gap.le(7) & frame.membership & frame.role.ne("context")
                            & frame.open.shift(-1).gt(0) & frame.open.shift(-2).gt(0))
    with np.errstate(divide="ignore", invalid="ignore"):
        frame["label"] = np.log(frame.open.shift(-2) / frame.open.shift(-1)).where(frame.label_valid)
    for column in OHLCV:
        frame[f"{column}_valid"] = usable & np.isfinite(frame[column])
        previous = frame.volume.shift() if column == "volume" else frame.close.shift()
        frame[f"{column}_relative"] = (frame[column] / previous - 1).where(
            frame[f"{column}_valid"] & usable.shift(fill_value=False) & previous.gt(0))
    return frame


def _partitions(root, frame, symbol, layer, missing):
    if missing not in {"mask", "drop", "error"}:
        raise ValueError("Missing policy must be mask, drop or error; no implicit forward-fill")
    if missing == "error" and not (frame.valid & ~frame.review_required).all():
        raise ValueError(f"Invalid or unreviewed bars in {symbol}")
    for column in OHLCV:
        frame[column] = frame[column].where(frame[f"{column}_valid"])
    if missing == "drop":
        frame = frame[frame.valid & ~frame.review_required]
    parts = []
    for year, group in frame.groupby(frame.date.str[:4], sort=True):
        buffer = BytesIO()
        group.to_parquet(buffer, index=False, engine="pyarrow", compression="zstd")
        blob = buffer.getvalue()
        import hashlib
        sha = hashlib.sha256(blob).hexdigest()
        relative = f"objects/{sha}.parquet"
        save_bytes(root / relative, blob)
        parts.append({"path": relative, "sha256": sha, "bytes": len(blob), "rows": len(group),
                      "symbol": symbol, "layer": layer, "year": str(year),
                      "start": group.date.min(), "end": group.date.max()})
    return parts


def build_dataset(source, universe, output, *, start="2000-01-01", end="2023-12-31",
                  frequency="D1", missing="mask", output_format="parquet", progress=None):
    bounds(start, end)
    if frequency != "D1" or output_format != "parquet":
        raise ValueError("Build supports daily Parquet; intraday exchange clocks require a separate protocol")
    if missing not in {"mask", "drop", "error"}:
        raise ValueError("Unsupported missing policy")
    root = private_dir(output)
    (root / "objects").mkdir(exist_ok=True, mode=0o700)
    stooq = source.capabilities["exploratory_only"]
    if stooq:
        univ = read_json(universe) if isinstance(universe, (str, Path)) else universe
        verify_id(univ, "universe_id")
        if univ["snapshot"] != source.version or univ["provider"] != "stooq":
            raise ValueError("Universe differs from provider snapshot")
        if univ["name"] == "macro" or any(m["asset_class"] == "macro" for m in univ["members"]):
            raise ValueError("Macro observations lack PIT release/vintage information; inventory only")
        if not univ["members"]:
            raise ValueError("Universe has no eligible members")
        members = univ["members"]
        effective = univ["membership_effective"]
    else:
        if universe is not None:
            raise ValueError("A verified CRSP bundle retains its own identity; do not apply a Stooq universe")
        members = [{"symbol": f"PERMNO.{source.metadata['permno']}", "asset_class": "verified_crsp_security"}]
        univ, effective = None, start
    partitions, asset_info = [], {}
    for number, member in enumerate(members):
        symbol = member["symbol"]
        if stooq:
            # Include permitted earlier context; filters must not manufacture warmup.
            raw = source.read(member, start=start, end=end)
            if not raw.empty and set(raw.frequency) != {frequency}:
                raise ValueError("Requested frequency differs from the provider series")
            if raw.time.duplicated().any():
                raise ValueError(f"Resolve duplicate sessions before building {symbol}")
            layers = {"standardized": raw}
        else:
            layers = {key: source.read(start=start, end=end, layer=key)
                      for key in ("standardized", "feature_input", "execution_price")}
            for frame in layers.values():
                frame["date"] = pd.to_datetime(frame.time, unit="s", utc=True).dt.strftime("%Y-%m-%d")
                frame["symbol"], frame["provider"], frame["source_version"] = symbol, "crsp", source.version
                frame["valid"], frame["review_required"], frame["quality_flags"] = True, False, 0
        n_rows = 0
        for layer, raw in layers.items():
            if raw.empty:
                continue
            frame = temporal_columns(raw, effective)
            n_rows = len(frame)
            # Yields/rates and unidentified bond instruments have no price-return target.
            if member["asset_class"] in {"bond_yield", "money_market_rate", "bond_related_unknown"}:
                frame["label"], frame["label_valid"] = np.nan, False
                for column in OHLCV:
                    frame[f"{column}_relative"] = np.nan
            partitions.extend(_partitions(root, frame, symbol, layer, missing))
        asset_info[symbol] = {"rows_before_missing_policy": n_rows, "asset_class": member["asset_class"],
                              "calendar": "observed_only" if stooq else "verified_bundle_sessions",
                              "return_definition": "disabled_rate_or_unknown_instrument" if member["asset_class"] in
                              {"bond_yield", "money_market_rate", "bond_related_unknown"} else
                              "log(next_next_open/next_open); exploratory adjusted observation" if stooq else
                              "native price-only ratio; actions require V2 accounting"}
        if progress and (number + 1) % 20 == 0:
            progress(number + 1, len(members))
    if not partitions:
        raise ValueError("No observations in requested dataset range")
    manifest = {
        "schema": "research_dataset_v1", "provider": "stooq" if stooq else "crsp",
        "snapshot": source.version, "capabilities": dict(source.capabilities),
        "configuration": {"start": start, "end": end, "frequency": frequency, "missing": missing,
                          "format": output_format, "membership_effective": effective},
        "universe": univ, "assets": asset_info, "partitions": partitions,
        "raw_provider_data": source.archives if stooq else source.metadata,
        "layers": {"standardized": "Parquet partitions", "feature_input": "explicit exploratory relative OHLC/previous-close and volume ratio" if stooq else "V2 causal split-normalized partitions",
                   "execution_price": None if stooq else "V2 native partitions",
                   "corporate_actions": None if stooq else {str(t): [asdict(e) for e in events] for t, events in source.events.items()},
                   "point_in_time_metadata": None if stooq else source.metadata},
        "temporal_protocol": {"warmup_observations": 698, "purge_observations": 20, "label_maturity_observations": 2,
                              "training_end": "2017-12-31", "selection_end": "2020-12-31", "development_end": "2023-12-31",
                              "historical_periods_previously_exposed": True, "sealed_since": "2024-01-01",
                              "label_maturity_is_observation_date_not_verified_publication": stooq},
        "code_sha256": code_hash(), "libraries": {"pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__},
    }
    manifest["dataset_id"] = fingerprint(manifest)
    path = root / f"dataset-{manifest['dataset_id']}.json"
    save_json(path, manifest)
    return path, manifest


def checked_manifest(path):
    path = Path(path).expanduser().resolve()
    manifest = read_json(path)
    verify_id(manifest, "dataset_id")
    if manifest["schema"] != "research_dataset_v1":
        raise ValueError("Unsupported dataset schema")
    if manifest["provider"] not in {"stooq", "crsp"}:
        raise ValueError("Unknown dataset provider")
    if manifest["provider"] == "stooq" and manifest["capabilities"] != CAPABILITIES:
        raise ValueError("Stooq capabilities cannot be upgraded by a dataset manifest")
    bounds(manifest["configuration"]["start"], manifest["configuration"]["end"])
    for part in manifest["partitions"]:
        bounds(part["start"], part["end"])
        relative = PurePosixPath(part["path"])
        file = (path.parent / part["path"]).resolve()
        if (relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 2 or not file.is_relative_to(path.parent)
                or relative.parts[0] != "objects" or file.suffix != ".parquet"):
            raise ValueError("Partition path escapes the private dataset store")
    return path, manifest


def inspect_dataset(path, *, verify=False):
    path, manifest = checked_manifest(path)
    if verify:
        for part in {p["path"]: p for p in manifest["partitions"]}.values():
            file = path.parent / part["path"]
            if file.stat().st_size != part["bytes"] or digest(file) != part["sha256"]:
                raise ValueError(f"Partition hash mismatch: {part['path']}")
            parquet = pq.ParquetFile(file)
            if parquet.metadata.num_rows != part["rows"]:
                raise ValueError("Partition row count differs from manifest")
            dates = parquet.read(columns=["date"]).column("date").to_pylist()
            if min(dates) != part["start"] or max(dates) != part["end"]:
                raise ValueError("Partition date bounds differ from manifest")
    unique = {p["path"]: p["bytes"] for p in manifest["partitions"]}
    return {"manifest": str(path), "dataset_id": manifest["dataset_id"], "provider": manifest["provider"],
            "assets": len(manifest["assets"]), "rows": sum(p["rows"] for p in manifest["partitions"] if p["layer"] == "standardized"),
            "partitions": len(manifest["partitions"]), "logical_bytes": sum(unique.values()),
            "configuration": manifest["configuration"], "verified": verify,
            "capabilities": manifest["capabilities"]}


def iter_long(path, *, symbols=None, start="1600-01-01", end="2023-12-31", layer="standardized", stage=None, columns=None):
    start, end = bounds(start, end)
    path, manifest = checked_manifest(path)
    if stage not in {None, "training", "selection", "development"}:
        raise ValueError("Unknown research stage")
    if stage:
        end = min(end, {"training": "2017-12-31", "selection": "2020-12-31", "development": "2023-12-31"}[stage])
    if layer == "execution_price" and not manifest["capabilities"]["native_execution_prices"]:
        raise ValueError("Source has no native execution prices")
    if layer not in {"standardized", "feature_input", "execution_price"}:
        raise ValueError("Unknown data layer")
    if layer == "feature_input" and manifest["provider"] == "stooq":
        raise ValueError("Use load_panel for explicit scale-invariant exploratory inputs")
    for part in manifest["partitions"]:
        if (part["layer"] != layer or (symbols and part["symbol"] not in symbols)
                or part["end"] < start or part["start"] > end):
            continue
        file = path.parent / part["path"]
        if digest(file) != part["sha256"]:
            raise ValueError("Partition hash mismatch")
        frame = pd.read_parquet(file, columns=columns)
        frame = frame[frame.date.between(start, end)].copy()
        maturity_cutoff = int(pd.Timestamp(end, tz="UTC").timestamp()) + 86400
        frame["label_valid"] &= frame.label_maturity_time.lt(maturity_cutoff).fillna(False)
        frame["label"] = frame.label.where(frame.label_valid)
        if stage:
            frame["signal_mask"] = frame.role.eq(stage) & frame.label_valid & frame.membership
        if len(frame):
            yield frame


def load_panel(path, *, symbols, start, end, stage="training", max_bytes=512 * 1024**2):
    """Explicit bounded Asset×Time×Feature view, no filling or shared account."""
    path, manifest = checked_manifest(path)
    bounds(start, end)
    if not symbols or len(set(symbols)) != len(symbols) or not set(symbols) <= manifest["assets"].keys():
        raise ValueError("Choose unique symbols from the dataset")
    if stage not in {"training", "selection", "development"}:
        raise ValueError("Panel requires an explicit historical stage")
    end = min(end, {"training": "2017-12-31", "selection": "2020-12-31", "development": "2023-12-31"}[stage])
    days = max(0, (date.fromisoformat(end) - date.fromisoformat(start)).days + 1)
    estimate = len(symbols) * days * 256
    if estimate > max_bytes:
        raise MemoryError(f"Panel budget exceeded ({estimate} estimated bytes); request fewer assets/dates")
    exploratory = manifest["provider"] == "stooq"
    layer = "standardized" if exploratory else "feature_input"
    features = [f"{k}_relative" for k in OHLCV] if exploratory else OHLCV
    columns = ["date", "symbol", "calendar_observed", "role", "membership", "label", "label_valid", "label_maturity_time", *features]
    pieces = list(iter_long(path, symbols=symbols, start=start, end=end, stage=stage, layer=layer, columns=columns))
    if not pieces:
        raise ValueError("No panel observations in requested interval")
    frame = pd.concat(pieces, ignore_index=True)
    calendar = np.array(sorted(frame.date.unique()))
    values = np.full((len(symbols), len(calendar), len(features)), np.nan, dtype=np.float32)
    observed = np.zeros(values.shape[:2], bool)
    membership, signal = observed.copy(), observed.copy()
    labels = np.full(values.shape[:2], np.nan, dtype=np.float32)
    maturity = np.full(values.shape[:2], -1, dtype=np.int64)
    for i, symbol in enumerate(symbols):
        asset = frame[frame.symbol == symbol].set_index("date").reindex(calendar)
        values[i] = asset[features].to_numpy(dtype=np.float32)
        observed[i] = asset.calendar_observed.fillna(False).to_numpy(dtype=bool)
        # Preserve the stored membership, including any explicit exits. An absent
        # observation cannot acquire membership through calendar reindexing.
        membership[i] = asset.membership.fillna(False).to_numpy(dtype=bool)
        signal[i] = asset.signal_mask.fillna(False).to_numpy(dtype=bool)
        labels[i] = asset.label.to_numpy(dtype=np.float32)
        maturity[i] = asset.label_maturity_time.fillna(-1).to_numpy(dtype=np.int64)
    return {"symbols": symbols, "dates": calendar, "features": features, "values": values,
            "valid_mask": np.isfinite(values), "calendar_mask": observed, "membership_mask": membership,
            "signal_mask": signal, "labels": labels, "label_maturity_time": maturity,
            "semantics": "exploratory relative observations; no native account" if exploratory else "verified V2 causal features",
            "estimated_array_budget_bytes": estimate}
