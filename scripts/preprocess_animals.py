#!/usr/bin/env python3
"""Process a complete GBIF extract and save monthly NUTS 2024 features to CSV.

Run from the repository root with its environment:
    .venv/bin/python scripts/preprocess_animals.py
    .venv/bin/python scripts/preprocess_animals.py --source modestus
    .venv/bin/python scripts/preprocess_animals.py --source birds
    .venv/bin/python scripts/preprocess_animals.py --source pipiens
"""

import argparse
import json
import sys
from math import isfinite
from pathlib import Path

import polars as pl

# Allow running the script without installing this src-layout project.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from zoonotic_risk_prediction.geo.nuts3 import get_nuts3_id_within_distance
from zoonotic_risk_prediction.paths import (
    DATA_DIR,
    GBIF_BIRD_OBSERVATIONS_PATH,
    GBIF_CULEX_MODESTUS_OBSERVATIONS_PATH,
    GBIF_CULEX_PIPIENS_OBSERVATIONS_PATH,
    NUTS3_PATH,
)
from zoonotic_risk_prediction.preprocessing.animal import (
    preprocess_occurrences,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", choices=("pipiens", "modestus", "birds"), default="pipiens"
    )
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument(
        "--max-distance-km",
        type=float,
        default=15,
        help="Assign unmatched points to the nearest region within this distance (default: 15 km).",
    )
    parser.add_argument("--output", type=Path, help="Destination CSV path.")
    args = parser.parse_args()
    if not 1 <= args.start_year <= args.end_year <= 9999:
        parser.error("years must satisfy 1 <= start-year <= end-year <= 9999")
    if not isfinite(args.max_distance_km) or args.max_distance_km < 0:
        parser.error("max-distance-km must be finite and nonnegative")

    sources = {
        "pipiens": GBIF_CULEX_PIPIENS_OBSERVATIONS_PATH,
        "modestus": GBIF_CULEX_MODESTUS_OBSERVATIONS_PATH,
        "birds": GBIF_BIRD_OBSERVATIONS_PATH,
    }
    source = sources[args.source]
    output = args.output or DATA_DIR / "processed" / f"{args.source}_monthly.csv"
    if output.exists():
        parser.error(f"Output already exists: {output}. Choose another --output path.")
    if not source.is_file():
        parser.error(f"Missing source: {source}")
    if not NUTS3_PATH.is_file():
        parser.error(f"Missing NUTS 2024 boundaries: {NUTS3_PATH}")

    print(f"Input: {source}", flush=True)
    print(f"NUTS 2024 boundaries: {NUTS3_PATH}", flush=True)
    print(f"Output years: {args.start_year}–{args.end_year}", flush=True)
    print(f"Nearest-region fallback: {args.max_distance_km:g} km", flush=True)
    if args.source == "birds":
        print(
            "The full bird extract is large; this reader loads it into memory.",
            flush=True,
        )

    with NUTS3_PATH.open(encoding="utf-8") as reference:
        features = json.load(reference)["features"]
    region_ids = [feature["properties"]["NUTS_ID"] for feature in features]

    def lookup(longitude: float, latitude: float) -> str | None:
        nuts_id, _distance_km = get_nuts3_id_within_distance(
            longitude, latitude, max_distance_km=args.max_distance_km
        )
        return nuts_id

    print("Processing the complete file…", flush=True)
    result = preprocess_occurrences(
        sources=[source],
        valid_nuts3_ids=set(region_ids),
        end_year=args.end_year,
        years=args.end_year - args.start_year + 1,
        nuts3_lookup=lookup,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects existing files, including the raw input.
    with output.open("x", encoding="utf-8", newline="") as destination:
        result.write_csv(destination)
    print(f"Saved {result.height:,} rows to {output.resolve()}", flush=True)
    print(result.sort("observation_record_count", descending=True).head(10))
    print(
        "Retained GBIF reports in the selected years:",
        result.select(pl.col("observation_record_count").cast(pl.UInt64).sum()).item(),
        flush=True,
    )


if __name__ == "__main__":
    main()
