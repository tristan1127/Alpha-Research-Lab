"""Read-only gate for a custodian-supplied SPY development bundle."""
import csv
import hashlib
import io
import json
import math
import subprocess
from bisect import bisect_left
from datetime import date, datetime, time, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from studies import alphagpt_pilot as pilot
from data_pipeline.validation import validate_ohlcv
from model_core.features import MT5FeatureEngineer
from model_core.vm import StackVM
from model_core.vocab import artifact_versions
from research import code_version, sha256

PROTOCOL = "spy_development_v2"
BUNDLE_SCHEMA = "spy_development_bundle_v1"
SOURCE_BUNDLE_SCHEMA = "spy_source_bundle_v2"
CRSP_EXPLORATORY_BUNDLE_SCHEMA = "spy_crsp_exploratory_bundle_v3"
START, SELECTION, DEVELOPMENT, SEAL = map(date.fromisoformat, (
    "2004-01-01", "2018-01-01", "2021-01-01", "2024-01-01",
))
FULL_WINDOW = "spy_2004_2023_v1"
ARCA_WINDOW = "spy_arca_20060308_2023_v1"
WINDOWS = {FULL_WINDOW: (date(2004, 1, 2), 4_500), ARCA_WINDOW: (date(2006, 3, 8), 3_940)}
TIERS = {"a": "verified_research_data_v1", "b": "exploratory_historical_development_v1"}
PROVIDERS = {"massive": "Massive Stocks Custom Bars", "crsp": "CRSP", "yahoo": "Yahoo Finance", "local": None}
OHLCV = ("open", "high", "low", "close", "volume")
FILES = ("massive_bars.json", "sessions.csv", "opening_prints.csv", "actions.csv")
EVIDENCE = ("custodian", "license_reference", "delivered_utc", "calendar_source_version",
            "opening_print_source_version", "corporate_action_source_version", "revision_and_availability_reference")
PILOT_EXECUTED = "67bf884f39f1b679f076198b7545cae1e17e2941"
PILOT_DELIVERY = "978d9eb633740280f86f8282c73b81ef14b56d34"
EASTERN = ZoneInfo("America/New_York")
UTC = timezone.utc
ROOT = Path(__file__).resolve().parents[1]


def development_path(path) -> Path:
    path = Path(path).absolute()
    resolved = path.resolve()
    for candidate in (path, resolved):
        if any(piece.casefold().replace("-", "_") in {"holdout", "final_holdout"} for piece in candidate.parts):
            raise ValueError("Path points into the sealed holdout")
    return resolved


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _git(*args) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def verify_pilot(path) -> dict:
    path = development_path(path)
    receipt = json.loads((path / "completed.json").read_bytes())
    expected = {"synthetic_ohlcv.csv", "initial_state.pt", "trained_state.pt", "manifest.json",
                "training.json", "selection.json", "comparison.json"}
    artifacts = receipt["artifacts_sha256"]
    if set(artifacts) != expected or any(sha256(development_path(path / name)) != artifacts[name] for name in expected):
        raise ValueError("Historical pilot receipt checksum mismatch")
    manifest = json.loads((path / "manifest.json").read_bytes())
    revision = manifest["git_commit"]
    if revision != PILOT_EXECUTED or receipt["manifest_sha256"] != artifacts["manifest.json"]:
        raise ValueError("Historical pilot executed revision or manifest binding mismatch")
    for key, name in (("runner_sha256", "alphagpt_pilot.py"), ("b2a_helper_sha256", "baseline_research.py")):
        if manifest[key] != digest(_git("show", f"{revision}:{name}")):
            raise ValueError(f"Historical pilot source checksum mismatch: {name}")
    core = {"research.py", "run_backtest.py", "config.py", "strategy_manager/signal.py"}
    tree = _git("ls-tree", "-r", "--name-only", revision, "--", "model_core", "data_pipeline", "backtest_viz")
    core.update(p for p in tree.decode().splitlines() if p.count("/") == 1 and p.endswith(".py"))
    full = hashlib.sha256()
    for name in sorted(core):
        full.update(name.encode())
        full.update(_git("show", f"{revision}:{name}"))
    if full.hexdigest() != manifest["code_sha256"]:
        raise ValueError("Historical pilot executed code hash mismatch")
    return {"executed_git_commit": revision, "delivery_git_commit": PILOT_DELIVERY,
            "code_sha256": full.hexdigest(), "runner_sha256": manifest["runner_sha256"],
            "manifest_sha256": artifacts["manifest.json"]}


def _session(value: str, start=START) -> date:
    day = date.fromisoformat(value)
    if not start <= day < SEAL:
        raise ValueError("Session is outside the registered pre-seal interval")
    return day


def _local(day, clock) -> datetime:
    return datetime.combine(day, time.fromisoformat(clock), EASTERN).astimezone(UTC)


def _utc(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() != UTC.utcoffset(None):
        raise ValueError("Opening and availability times must use explicit UTC")
    return stamp


def _csv(blob):
    return csv.DictReader(io.StringIO(blob.decode("utf-8"), newline=""))


def windows(days, opening_times, *, minimum_bars=4_500) -> dict:
    if len(days) < minimum_bars or len(days) != len(opening_times) or sorted(set(days)) != list(days):
        raise ValueError(f"Require at least {minimum_bars:,} ordered, unique exchange sessions")
    select_start = bisect_left(days, SELECTION)
    dev_start = bisect_left(days, DEVELOPMENT)
    warmup = MT5FeatureEngineer._NORM_WINDOW + StackVM.NORMALIZATION_WINDOW - 2
    intervals = {
        "training": (warmup, select_start - 20, 2_000),
        "selection_validation": (select_start, dev_start - 20, 600),
        "development_evaluation": (dev_start, len(days) - pilot.MATURITY, 600),
    }
    result = {}
    for role, (start, stop, minimum) in intervals.items():
        if stop - start < minimum:
            raise ValueError(f"Insufficient {role} signals after warm-up/purge: {max(0, stop - start)} < {minimum}")
        result[role] = {
            "signal_start": start, "signal_stop": stop, "effective_signals": stop - start,
            "causal_prefix_stop": stop + pilot.MATURITY,
            "first_signal_session": str(days[start]), "last_signal_session": str(days[stop - 1]),
            "first_execution_open_utc": opening_times[start + 1].isoformat(),
            "last_label_and_liquidation_open_utc": opening_times[stop + 1].isoformat(),
        }
    return result


def _locked_manifest(root, expected_digest):
    root = development_path(root)
    manifest_path = development_path(root / "bundle.json")
    if manifest_path.parent != root or not manifest_path.is_file():
        raise ValueError("Custodian manifest must be in the bundle")
    blob = manifest_path.read_bytes()
    if digest(blob) != expected_digest:
        raise ValueError("Custodian bundle manifest SHA-256 mismatch")
    manifest = json.loads(blob)
    if not isinstance(manifest, dict):
        raise ValueError("Expected a custodian manifest object")
    return root, manifest


def _hashed_files(root, manifest, names):
    hashes = manifest.get("files")
    if not isinstance(hashes, dict) or set(hashes) != set(names):
        raise ValueError("Custodian manifest must identify exactly the registered evidence files")
    paths = {key: development_path(root / key) for key in names}
    if any(path.parent != root or path.name != key or not path.is_file() for key, path in paths.items()):
        raise ValueError("Evidence files must be regular bundle paths")
    files = {key: path.read_bytes() for key, path in paths.items()}
    for key, content in files.items():
        if digest(content) != hashes[key]:
            raise ValueError(f"Custodian evidence hash mismatch: {key}")
    return files


def _massive_files(root, manifest):
    if (manifest.get("schema"), manifest.get("symbol"), manifest.get("exchange"), manifest.get("provider"),
        manifest.get("frequency"), manifest.get("start"), manifest.get("end_exclusive")) != (
        BUNDLE_SCHEMA, "SPY", "ARCX", "Massive Stocks Custom Bars", "D1", str(START), str(SEAL),
    ) or manifest.get("adjusted") is not False:
        raise ValueError("Bundle must attest to the approved development-only SPY export")
    evidence = manifest.get("evidence", {})
    if (not isinstance(evidence, dict) or any(not isinstance(evidence.get(k), str) or not evidence[k].strip() for k in EVIDENCE)
            or evidence.get("licensed_for_study") is not True
            or evidence.get("verified_complete_preseal_session_coverage") is not True
            or evidence.get("verified_as_published_before_next_open") is not True):
        raise ValueError("Missing custodian license, calendar, opening, action or point-in-time evidence")
    _utc(evidence["delivered_utc"])
    return _hashed_files(root, manifest, FILES)


def _massive_v1(root, manifest, expected_digest) -> tuple[pd.DataFrame, dict]:
    files = _massive_files(root, manifest)
    scheduled = {}
    for row in _csv(files["sessions.csv"]):
        day = _session(row["session"])
        if day in scheduled or day.weekday() >= 5 or row["close_et"] not in ("13:00", "16:00"):
            raise ValueError(f"Duplicate or unsupported exchange session: {day}")
        scheduled[day] = (_local(day, "09:30"), _local(day, row["close_et"]))
    days = sorted(scheduled)
    if not days or days[0] > date(2004, 1, 7) or days[-1] < date(2023, 12, 25):
        raise ValueError("Calendar must cover the complete 2004–2023 period")
    opens, availability = {}, {}
    for row in _csv(files["opening_prints.csv"]):
        day = _session(row["session"])
        if day in opens or day not in scheduled:
            raise ValueError(f"Duplicate or unscheduled opening print: {day}")
        stamp = _utc(row["open_utc"])
        price = Decimal(row["price"])
        lower, upper = scheduled[day]
        if not lower <= stamp < upper or not price.is_finite() or price <= 0:
            raise ValueError(f"Invalid regular-session opening print: {day}")
        opens[day] = stamp, price
        availability[day] = _utc(row["bar_available_utc"])
    if opens.keys() != scheduled.keys():
        raise ValueError("Missing independent regular-session opening prints")
    for index, day in enumerate(days):
        next_open = opens[days[index + 1]][0] if index + 1 < len(days) else datetime.combine(SEAL, time(), UTC)
        if not scheduled[day][1] <= availability[day] < next_open:
            raise ValueError(f"Bar availability must follow the core close and precede the next execution open: {day}")
    roles = windows(days, [opens[day][0] for day in days])

    bars, request_ids = _massive_bars(files["massive_bars.json"], START)
    if bars.keys() != scheduled.keys():
        raise ValueError("Missing SPY daily bars for verified exchange sessions")
    for day, bar in bars.items():
        if Decimal(bar["open"]) != opens[day][1]:
            raise ValueError(f"Unresolved aggregate/regular-session opening price mismatch: {day}")
    actions = []
    for row in _csv(files["actions.csv"]):
        day = _session(row["session"])
        if row["kind"] == "split":
            raise ValueError(f"Split requires a separately approved ledger treatment: {day}")
        amount = float(row["value"])
        if row["kind"] != "cash_dividend" or day not in scheduled or not math.isfinite(amount) or amount <= 0:
            raise ValueError(f"Invalid corporate action: {day}")
        actions.append({"session": str(day), "kind": "cash_dividend", "value": row["value"]})
    if not actions or len({action["session"] for action in actions}) != len(actions):
        raise ValueError("SPY corporate-action evidence requires cash distributions, consolidated per session")

    frame = _canonical_frame(bars, days, [opens[day][0] for day in days])
    report = {
        **study_identity("massive", "a", FULL_WINDOW),
        "source_metadata": {key: manifest[key] for key in ("provider", "symbol", "exchange", "adjusted", "frequency")},
        "bundle_manifest_sha256": expected_digest, "raw_file_hashes": manifest["files"],
        "evidence": manifest["evidence"], "request_ids": request_ids,
        "corporate_actions": actions, "verified_regular_open_matches": len(bars),
        "total_bars": len(frame), "first_session": str(days[0]), "last_session": str(days[-1]),
        "sealed_cutoff_utc": str(SEAL) + "T00:00:00Z", "roles": roles,
        "purges": {role: [roles[role]["signal_stop"], roles[next_role]["signal_start"]]
                   for role, next_role in (("training", "selection_validation"),
                                           ("selection_validation", "development_evaluation"))},
        "label_maturity_bars": pilot.MATURITY,
        "feature_warmup_window": MT5FeatureEngineer._NORM_WINDOW, "vm_warmup_window": StackVM.NORMALIZATION_WINDOW,
        "return_basis": "price_only", "canonical_sha256": frame_digest(frame),
        "prefix_sha256": {role: frame_digest(frame.iloc[:window["causal_prefix_stop"]]) for role, window in roles.items()},
    }
    return frame, report


def frame_digest(frame) -> str:
    return digest(frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode())


def provenance() -> dict:
    return {"protocol": PROTOCOL, **artifact_versions(), **code_version(),
            "preflight_sha256": sha256(Path(__file__)), "pilot_helper_sha256": sha256(Path(pilot.__file__)),
            "baseline_helper_sha256": sha256(ROOT / "studies/baseline_research.py")}


def study_identity(source, tier, study_window) -> dict:
    if source not in PROVIDERS or tier not in TIERS or study_window not in WINDOWS:
        raise ValueError("Unknown source, evidence tier or study window")
    return {"source_adapter": source, "evidence_tier": tier.upper(),
            "evidence_profile": TIERS[tier], "study_window": study_window}


def _massive_bars(blob, start):
    bars, request_ids = {}, set()
    pages = json.loads(blob, parse_float=Decimal)
    if not isinstance(pages, list) or not pages or any(not isinstance(page, dict) for page in pages):
        raise ValueError("Expected a list of original Massive response envelopes")
    for page in pages:
        request_id = page.get("request_id")
        if (not isinstance(request_id, str) or not request_id or request_id in request_ids
                or page.get("ticker") != "SPY" or page.get("adjusted") is not False or page.get("status") != "OK"):
            raise ValueError("Raw export requires unique successful SPY request IDs and adjusted=false")
        request_ids.add(request_id)
        for bar in page["results"]:
            if type(bar["t"]) is not int:
                raise ValueError("Expected integer vendor timestamp in milliseconds")
            stamp = datetime.fromtimestamp(bar["t"] / 1000, EASTERN)
            day = _session(str(stamp.date()), start)
            if stamp.time() != time() or day in bars:
                raise ValueError(f"Duplicate or non-midnight Eastern aggregate: {day}")
            bars[day] = dict(zip(OHLCV, (bar[key] for key in "ohlcv"), strict=True))
    return bars, sorted(request_ids)


def _canonical_frame(bars, days, times):
    return validate_ohlcv(pd.DataFrame([
        {"time": int(stamp.timestamp()), **{field: float(bars[day][field]) for field in OHLCV}}
        for day, stamp in zip(days, times, strict=True)
    ]))


def _require_text(mapping, keys, label):
    if not isinstance(mapping, dict) or any(not isinstance(mapping.get(key), str) or not mapping[key].strip()
                                           for key in keys):
        raise ValueError(f"Missing {label}: {', '.join(keys)}")


def _source_metadata(manifest, source, tier):
    metadata = manifest.get("source_metadata")
    _require_text(metadata, ("provider", "dataset_id", "delivered_utc", "license_reference", "acquisition_method",
                             "calendar_source_version", "open_definition", "adjustment_reference"),
                  "authentic provider, acquisition and rights evidence")
    _utc(metadata["delivered_utc"])
    if metadata.get("licensed_for_study") is not True:
        raise ValueError("Source license must permit this study and local processing")
    if source == "local":
        if any(word in metadata["provider"].casefold() for word in ("massive", "crsp", "wrds", "yahoo", "yfinance")):
            raise ValueError("Named providers require their own source adapter")
    elif metadata["provider"] != PROVIDERS[source]:
        raise ValueError("Source adapter does not match the provider")
    adjustment = metadata.get("price_adjustment")
    if adjustment not in ("unadjusted", "split_adjusted"):
        raise ValueError("Price-only studies require documented unadjusted or split-only OHLCV")
    if (tier == "a" or source in ("massive", "crsp")) and adjustment != "unadjusted":
        raise ValueError("This source/profile requires native unadjusted trade prices")
    if source == "crsp":
        _require_text(metadata, ("security_identity_reference",), "CRSP security identity")
        if (tier == "b" and manifest.get("schema") == CRSP_EXPLORATORY_BUNDLE_SCHEMA
                and "source_version" in metadata and metadata["source_version"] is None):
            _require_text(metadata, ("source_release_limitation",), "documented unknown CRSP annual release")
        else:
            _require_text(metadata, ("source_version",), "CRSP annual release")
        if type(metadata.get("permno")) is not int or metadata["permno"] <= 0:
            raise ValueError("CRSP requires the verified SPY PERMNO")
    if source == "yahoo":
        if tier != "b" or adjustment != "split_adjusted":
            raise ValueError("Yahoo is Tier B with its split-only quote columns; Adj Close is excluded")
        method = metadata["acquisition_method"]
        if method == "authorized_yfinance":
            _require_text(metadata, ("automation_permission_reference", "source_version"), "Yahoo automation permission and tool version")
            if any(metadata.get(key) is not False for key in ("auto_adjust", "back_adjust", "repair")):
                raise ValueError("Authorized yfinance export must explicitly disable auto_adjust, back_adjust and repair")
        elif method != "licensed_provider_export":
            raise ValueError("Yahoo requires a licensed provider export or documented prior automation permission")
    if tier == "a":
        _require_text(metadata, ("custodian", "source_version", "revision_reference", "availability_reference",
                                 "corporate_action_source_version"), "Tier A independent custody and lineage")
        if any(metadata.get(key) is not True for key in ("verified_complete_preseal_session_coverage",
                 "verified_as_published_before_next_open", "verified_corporate_action_coverage",
                 "verified_regular_session_open_definition")):
            raise ValueError("Tier A requires verified calendar, opening definition, publication and corporate actions")
    return metadata


def _table_bars(blob, filename, source, metadata, start):
    if filename.endswith(".csv"):
        header = [field.strip().lower() for field in next(_csv(blob).reader, [])]
        if len(header) != len(set(header)):
            raise ValueError("Duplicate source column names")
        frame = pd.read_csv(io.BytesIO(blob), dtype=str)
    else:
        frame = pd.read_parquet(io.BytesIO(blob))
    frame.columns = frame.columns.str.strip().str.lower()
    if not frame.columns.is_unique:
        raise ValueError("Duplicate source column names")
    for identifier in ("symbol", "ticker"):
        if identifier in frame and not frame[identifier].eq("SPY").fillna(False).all():
            raise ValueError("Source rows contain a ticker other than SPY")
    columns = OHLCV
    session = "date" if source == "yahoo" or (source == "local" and "session" not in frame) else "session"
    if source == "crsp":
        if "permno" not in frame or not pd.to_numeric(frame["permno"], errors="coerce").eq(metadata["permno"]).all():
            raise ValueError("Source rows do not match the verified SPY PERMNO")
        session = "dlycaldt"
        columns = ("dlyopen", "dlyhigh", "dlylow", "dlyclose", "dlyvol")
    required = [session, *columns]
    if not set(required).issubset(frame.columns):
        raise ValueError(f"Source requires the native fields {', '.join(required)}")
    bars = {}
    for day, *prices in frame[required].itertuples(index=False, name=None):
        if isinstance(day, datetime):
            if day.time() != time() or day.tzinfo is not None:
                raise ValueError("Expected an exchange session date")
            day = day.date()
        day = _session(str(day), start)
        if day in bars:
            raise ValueError(f"Duplicate source session: {day}")
        values = {field: Decimal(str(value)) if not pd.isna(value) else Decimal("NaN")
                  for field, value in zip(OHLCV, prices, strict=True)}
        if not values["open"].is_finite() or values["open"] <= 0:
            raise ValueError(f"Missing or invalid source opening price: {day}")
        bars[day] = values
    return bars


def _calendar(blob, start):
    scheduled = {}
    for row in _csv(blob):
        day = _session(row["session"], start)
        close = time.fromisoformat(row["close_et"])
        if day in scheduled or day.weekday() >= 5 or close.tzinfo is not None or not time(9, 30) < close <= time(16):
            raise ValueError(f"Duplicate or invalid calendar session: {day}")
        scheduled[day] = (_local(day, "09:30"), _local(day, row["close_et"]))
    return scheduled


def _actions(blob, start, days, adjustment):
    items = []
    known = set()
    for row in _csv(blob):
        day = _session(row["session"], start)
        kind = row["kind"]
        value = Decimal(row["value"])
        if (kind not in ("cash_dividend", "split") or day not in days or (day, kind) in known
                or not value.is_finite() or value <= 0):
            raise ValueError(f"Invalid or duplicate corporate action: {day}")
        if kind == "split" and adjustment == "unadjusted":
            raise ValueError(f"Unadjusted split requires a separately approved ledger treatment: {day}")
        known.add((day, kind))
        items.append({"session": str(day), "kind": kind, "value": row["value"]})
    return items


def _reconcile(blob, evidence, bars, scheduled, start, days):
    _require_text(evidence, ("independent_source_version", "reference_open_definition", "comparison_rationale",
                             "tolerance_usd"), "independent opening-price reconciliation")
    tolerance = Decimal(evidence["tolerance_usd"])
    if not tolerance.is_finite() or tolerance < 0:
        raise ValueError("Opening reconciliation requires a finite nonnegative USD tolerance")
    references = {}
    differences = {}
    for row in _csv(blob):
        day = _session(row["session"], start)
        if day not in scheduled or day in references:
            raise ValueError(f"Duplicate or unscheduled independent opening reference: {day}")
        price = Decimal(row["price"])
        stamp = _utc(row["open_utc"])
        lower, upper = scheduled[day]
        if not lower <= stamp < upper or not price.is_finite() or price <= 0:
            raise ValueError(f"Invalid independent regular-session opening reference: {day}")
        references[day] = stamp, _utc(row["bar_available_utc"])
        differences[day] = abs(Decimal(bars[day]["open"]) - price)
    if references.keys() != scheduled.keys():
        raise ValueError("Missing independent opening references for calendar sessions")
    for i, day in enumerate(days):
        next_open = scheduled[days[i + 1]][0] if i + 1 < len(days) else datetime.combine(SEAL, time(), UTC)
        if not scheduled[day][1] <= references[day][1] < next_open:
            raise ValueError(f"Historical bar availability misses the next scheduled open: {day}")
    discrepant = [(day, delta) for day, delta in sorted(differences.items()) if delta]
    breaches = [(day, delta) for day, delta in discrepant if delta > tolerance]
    if breaches:
        day, delta = breaches[0]
        raise ValueError(f"Opening-price reconciliation exceeds tolerance on {len(breaches)} sessions; "
                         f"first {day}: USD {delta} > {tolerance}")
    return {**evidence, "sessions_compared": len(references), "price_discrepancies": len(discrepant),
            "max_difference_usd": str(max(differences.values())),
            "discrepancy_examples": [{"session": str(day), "difference_usd": str(delta)}
                                     for day, delta in discrepant[:10]]}


def load_bundle(root, expected_digest, *, source="massive", tier="a", study_window=FULL_WINDOW):
    """Read only a hash-pinned pre-seal bundle for the explicitly selected source and profile."""
    identity = study_identity(source, tier, study_window)
    start, minimum_bars = WINDOWS[study_window]
    root, manifest = _locked_manifest(root, expected_digest)
    if manifest.get("schema") == BUNDLE_SCHEMA:
        if (source, tier, study_window) != ("massive", "a", FULL_WINDOW):
            raise ValueError("Legacy custodian bundle requires Massive Tier A and the full window")
        return _massive_v1(root, manifest, expected_digest)
    schema = manifest.get("schema")
    expected_schema = (CRSP_EXPLORATORY_BUNDLE_SCHEMA
                       if source == "crsp" and tier == "b" and schema == CRSP_EXPLORATORY_BUNDLE_SCHEMA
                       else SOURCE_BUNDLE_SCHEMA)
    expected = {"schema": expected_schema, **identity, "symbol": "SPY", "exchange": "ARCX", "currency": "USD",
                "frequency": "D1", "start": str(start), "end_exclusive": str(SEAL)}
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("Bundle source, evidence tier, instrument or pre-seal window does not match the selected study")
    metadata = _source_metadata(manifest, source, tier)
    bars_file = manifest.get("bars_file")
    valid_files = ("massive_bars.json",) if source == "massive" else ("bars.csv", "bars.parquet")
    if bars_file not in valid_files:
        raise ValueError("Unexpected raw file type for the selected source adapter")
    required = [bars_file, "sessions.csv"]
    if tier == "a":
        required.extend(("actions.csv", "opening_prints.csv"))
    elif isinstance(manifest.get("files"), dict) and "actions.csv" in manifest["files"]:
        required.append("actions.csv")
    files = _hashed_files(root, manifest, required)
    scheduled = _calendar(files["sessions.csv"], start)
    days = sorted(scheduled)
    if not days or days[0] != start or days[-1] != date(2023, 12, 29):
        raise ValueError("Calendar does not span the registered first and last sessions")
    opening_times = [scheduled[day][0] for day in days]
    roles = windows(days, opening_times, minimum_bars=minimum_bars)
    source_details = {}
    if source == "massive":
        bars, source_details["request_ids"] = _massive_bars(files[bars_file], start)
    else:
        bars = _table_bars(files[bars_file], bars_file, source, metadata, start)
    if bars.keys() != scheduled.keys():
        raise ValueError("Source bars must cover the declared exchange calendar exactly; missing opens cannot be filled")
    adjustment = metadata["price_adjustment"]
    actions = _actions(files["actions.csv"], start, scheduled, adjustment) if "actions.csv" in files else None
    frame = _canonical_frame(bars, days, opening_times)
    if tier == "a":
        if not actions or not any(item["kind"] == "cash_dividend" for item in actions):
            raise ValueError("Tier A requires independently verified SPY distribution records")
        reconciliation = _reconcile(files["opening_prints.csv"], manifest.get("reconciliation"),
                                    bars, scheduled, start, days)
        limitations = ["Source opening price is a reconciled proxy; UTC labels use scheduled core openings.",
                       "Price-only accounting excludes cash distributions and interest."]
    else:
        reconciliation = None
        limitations = ["Exploratory historical inputs with source-specific provenance and adjustment conventions.",
                       "Independent opening reconciliation and point-in-time vintage proof are absent from this profile.",
                       "Next-open fills are a simulation at the source Open with scheduled core-opening timestamps.",
                       "Price-only accounting excludes cash dividends and interest. Source revisions may affect historical values."]
        if adjustment == "split_adjusted":
            limitations.append("Split adjustments may be retrospective; output uses split-normalized prices.")
        if actions is None:
            limitations.append("Corporate-action records were not supplied.")
        if schema == CRSP_EXPLORATORY_BUNDLE_SCHEMA and metadata.get("source_version") is None:
            limitations.append(metadata["source_release_limitation"])
    return frame, {
        **identity, **source_details, "bundle_schema": schema, "source_metadata": metadata,
        "bundle_manifest_sha256": expected_digest, "raw_file_hashes": manifest["files"],
        "corporate_actions": actions, "opening_reconciliation": reconciliation, "limitations": limitations,
        "total_bars": len(frame), "minimum_total_bars": minimum_bars, "first_session": str(days[0]),
        "last_session": str(days[-1]), "sealed_cutoff_utc": str(SEAL) + "T00:00:00Z", "roles": roles,
        "purges": {role: [roles[role]["signal_stop"], roles[next_role]["signal_start"]]
                   for role, next_role in (("training", "selection_validation"),
                                           ("selection_validation", "development_evaluation"))},
        "label_maturity_bars": pilot.MATURITY, "feature_warmup_window": MT5FeatureEngineer._NORM_WINDOW,
        "vm_warmup_window": StackVM.NORMALIZATION_WINDOW, "return_basis": "price_only",
        "canonical_sha256": frame_digest(frame),
        "prefix_sha256": {role: frame_digest(frame.iloc[:window["causal_prefix_stop"]]) for role, window in roles.items()},
    }


def load_verified_bundle(root, expected_digest):
    return load_bundle(root, expected_digest)
