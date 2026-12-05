"""Owner-operated offline data CLI. No downloading, training or orders."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

from .common import read_json, source
from .datasets import UNIVERSES, build_dataset, build_universe, inspect_dataset, verify_id
from .stooq import EXPECTED, inventory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "validate", "list-universes", "build-universe", "build-dataset", "inspect-dataset", "crosscheck"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--provider", choices=("stooq", "crsp", "yahoo"))
    parser.add_argument("--snapshot")
    parser.add_argument("--output")
    parser.add_argument("--input")
    parser.add_argument("--universe", choices=tuple(UNIVERSES))
    parser.add_argument("--universe-file")
    parser.add_argument("--size")
    parser.add_argument("--asset-class", action="append", dest="asset_classes")
    parser.add_argument("--exchange", action="append", dest="exchanges")
    parser.add_argument("--as-of")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--frequency", choices=("D1", "H1", "M5"))
    parser.add_argument("--missing", choices=("mask", "drop", "error"))
    parser.add_argument("--format", choices=("parquet",), dest="output_format")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--min-years", type=float)
    parser.add_argument("--min-days", type=int)
    parser.add_argument("--min-volume", type=float)
    parser.add_argument("--max-missing", type=float)
    parser.add_argument("--min-coverage", type=float)
    parser.add_argument("--verify-official", action="store_true", default=None)
    parser.add_argument("--verify", action="store_true", default=None)
    parser.add_argument("--crsp-archive")
    parser.add_argument("--bundle")
    parser.add_argument("--bundle-sha256")
    parsed = vars(parser.parse_args(argv))
    command, config = parsed.pop("command"), parsed.pop("config")
    options = read_json(config) if config else {}
    unknown = set(options) - set(parsed)
    if unknown:
        parser.error(f"Unknown config keys: {sorted(unknown)}")
    options.update({key: value for key, value in parsed.items() if value is not None})
    defaults = {"provider": "stooq", "universe": "us-equity", "size": "20", "seed": 42,
                "as_of": "2006-12-29", "start": "1600-01-01" if command == "inventory" else "2000-01-01",
                "end": "2023-12-31", "frequency": "D1", "missing": "mask", "output_format": "parquet",
                "min_years": 3., "min_days": 756, "min_volume": 100_000., "max_missing": .01, "min_coverage": .85}
    args = {**defaults, **options}
    os.umask(0o077)
    started = time.monotonic()

    def need(*keys):
        for key in keys:
            if not args.get(key):
                parser.error(f"--{key.replace('_', '-')} is required for {command}")

    def progress(done, total):
        print(f"{command}: {done}/{total}", file=sys.stderr, flush=True)

    try:
        if command == "list-universes":
            result = UNIVERSES
        elif command in {"inspect-dataset", "validate"}:
            need("input")
            info = read_json(Path(args["input"]).expanduser())
            if info.get("schema") == "research_dataset_v1":
                result = inspect_dataset(Path(args["input"]).expanduser(), verify=command == "validate" or args.get("verify", False))
            elif command == "validate" and info.get("schema") == "stooq_inventory_v1":
                verify_id(info, "inventory_id")
                if info["errors"]:
                    raise ValueError(f"Inventory has {len(info['errors'])} parse errors")
                result = {"inventory_id": info["inventory_id"], "parsed_files": info["parsed_files"], "classes": info["classes"]}
                if args.get("snapshot"):
                    with source("stooq", snapshot=args["snapshot"], expected=EXPECTED if args.get("verify_official") else None) as data:
                        if data.version != info["snapshot"]:
                            raise ValueError("Inventory snapshot differs from source archives")
                        result["source_hashes_verified"] = True
            else:
                raise ValueError("Expected a dataset or inventory manifest")
        elif command == "build-universe":
            need("input", "output")
            if args["provider"] != "stooq":
                raise ValueError("CRSP V2 bundles retain verified identity; a broader PIT universe needs separate evidence")
            path, info = build_universe(Path(args["input"]).expanduser(), args["output"], name=args["universe"],
                                       **{key: args[key] for key in ("size", "seed", "min_years", "min_days", "min_volume", "max_missing", "min_coverage")},
                                       asset_classes=args.get("asset_classes"), exchanges=args.get("exchanges"), as_of=args["as_of"])
            result = {"universe": str(path), "selected": info["selected_count"], "eligible": info["eligible_count"], "shortfall": info["shortfall"]}
        else:
            need("output")
            if args["provider"] == "crsp":
                need("bundle", "bundle_sha256")
                data = source("crsp", bundle=Path(args["bundle"]).expanduser(), expected_sha256=args["bundle_sha256"])
            else:
                need("snapshot")
                data = source(args["provider"], snapshot=args["snapshot"], expected=EXPECTED if args.get("verify_official") else None)
            try:
                if command == "inventory":
                    if args["provider"] != "stooq":
                        raise ValueError("Use the existing CRSP inventory command; V2 is unchanged")
                    info = inventory(data, args["output"], as_of=args["as_of"], start=args["start"], end=args["end"], progress=progress)
                    result = {"inventory": str(Path(args["output"]).expanduser() / "inventory.json"), "parsed_files": info["parsed_files"],
                              "errors": len(info["errors"]), "classes": info["classes"], "periods": info["periods"]}
                elif command == "crosscheck":
                    need("crsp_archive")
                    if args["provider"] != "stooq":
                        raise ValueError("Crosscheck requires Stooq and the certified CRSP archive")
                    from .crosscheck import crosscheck
                    info = crosscheck(data, Path(args["crsp_archive"]).expanduser(), args["output"], start=args["start"], end=args["end"])
                    result = {"crosscheck": str(Path(args["output"]).expanduser() / "crosscheck.json"),
                              "securities": {key: value["status"] for key, value in info["securities"].items()}}
                else:
                    if args["provider"] == "stooq":
                        need("universe_file")
                    path, _ = build_dataset(data, Path(args["universe_file"]).expanduser() if args.get("universe_file") else None,
                                            args["output"], **{key: args[key] for key in ("start", "end", "frequency", "missing", "output_format")}, progress=progress)
                    result = inspect_dataset(path)
            finally:
                if hasattr(data, "close"):
                    data.close()
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"result": result, "elapsed_seconds": round(time.monotonic() - started, 3),
                      "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024}, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
