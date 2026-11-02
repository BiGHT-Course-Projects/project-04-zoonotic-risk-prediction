#!/usr/bin/env python3
"""Local example: save lagged, species-specific NUTS 2021 features to CSV.

Run from the repository root with its environment:
    .venv/bin/python sandbox/preprocess_animals.py --source pipiens
    .venv/bin/python sandbox/preprocess_animals.py --source modestus
    .venv/bin/python sandbox/preprocess_animals.py --source birds
"""

import argparse
import sys
from pathlib import Path

import polars as pl

# Allow running the script without installing this src-layout project.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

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
    parser.add_argument("--output", type=Path, help="Destination CSV path.")
    args = parser.parse_args()
    if not 1 <= args.start_year <= args.end_year <= 9999:
        parser.error("years must satisfy 1 <= start-year <= end-year <= 9999")

    sources = {
        "pipiens": GBIF_CULEX_PIPIENS_OBSERVATIONS_PATH,
        "modestus": GBIF_CULEX_MODESTUS_OBSERVATIONS_PATH,
        "birds": GBIF_BIRD_OBSERVATIONS_PATH,
    }
    source = sources[args.source]
    output = (
        args.output
        or DATA_DIR / "processed" / f"{args.source}_monthly_lag1_nuts2021.csv"
    )
    if output.exists():
        parser.error(f"Output already exists: {output}. Choose another --output path.")
    if not source.is_file():
        parser.error(f"Missing source: {source}")
    if not NUTS3_PATH.is_file():
        parser.error(f"Missing NUTS 2021 boundaries: {NUTS3_PATH}")

    print(f"Input: {source}", flush=True)
    print(f"NUTS 2021 boundaries (1:1M): {NUTS3_PATH}", flush=True)
    print(f"Output years: {args.start_year}–{args.end_year}", flush=True)
    print(
        "Each target month uses the previous month's reports; fallback: 15 km.",
        flush=True,
    )

    print("Processing the complete file…", flush=True)
    result = preprocess_occurrences(
        source=source,
        end_year=args.end_year,
        years=args.end_year - args.start_year + 1,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects existing files, including the raw input.
    with output.open("x", encoding="utf-8", newline="") as destination:
        result.write_csv(destination)
    print(f"Saved {result.height:,} rows to {output.resolve()}", flush=True)
    count_columns = [
        c for c in result.columns if c.endswith("_observation_record_count_lag1")
    ]
    print(
        result.sort(count_columns, descending=True).head(10)
        if count_columns
        else result.head(10)
    )
    if count_columns:
        print("Retained reports contributing to the target months:", flush=True)
        print(result.select(pl.col(c).sum() for c in count_columns))


if __name__ == "__main__":
    main()
