"""Convert a manually downloaded Stooq daily CSV, without network access."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from data_pipeline.parquet_manager import parse_parquet_filename
from data_pipeline.validation import validate_ohlcv


def convert(source, output, symbol):
    source, output = Path(source), Path(output)
    if parse_parquet_filename(output) != (symbol, "D1"):
        raise ValueError("Output must be {SYMBOL}_D1.parquet for the specified symbol")
    sidecar = output.with_suffix(".manifest.json")
    if output.exists() or sidecar.exists():
        raise FileExistsError("Output or source manifest already exists; choose a new path")
    content = source.read_bytes()
    if content.lstrip().startswith(b"<") or b"<html" in content[:4096].lower():
        raise ValueError("HTML/verification page is not Stooq CSV")
    df = pd.read_csv(source)
    columns = ["Date", "Open", "High", "Low", "Close", "Volume"]
    if list(df.columns) != columns:
        raise ValueError("Expected one-symbol Stooq CSV: Date,Open,High,Low,Close,Volume")
    dates = pd.to_datetime(df.Date, format="%Y-%m-%d", errors="raise", utc=True)
    data = df.drop(columns="Date").rename(columns=str.lower)
    # timestamp() is independent of pandas datetime storage units (ns/us).
    data["time"] = [int(date.timestamp()) for date in dates]
    sorted_input = bool(data.time.is_monotonic_increasing)
    data = validate_ohlcv(data.sort_values("time"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        data.to_parquet(stream, index=False)
    manifest = {"source": "user-supplied Stooq CSV (not independently authenticated)",
                "symbol": symbol, "timeframe": "D1", "source_file": str(source.resolve()),
                "source_sha256": hashlib.sha256(content).hexdigest(),
                "parquet_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "bars": len(data), "first_time": int(data.time.iloc[0]), "last_time": int(data.time.iloc[-1]),
                "input_sorted": sorted_input, "output_sorted": True,
                "time_convention": "UTC date label; not the exchange's actual session open time",
                "adjustment": "unknown", "warning": "Dividends/splits unverified; not verified total return"}
    with sidecar.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--symbol", required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.input, args.output, args.symbol), indent=2))
