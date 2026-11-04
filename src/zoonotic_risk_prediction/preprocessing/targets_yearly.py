"""Load annual ECDC human WNV cases and aggregate by region and year.

Returns nuts_id | year | human_cases. Missing or nonnumeric counts become zero.
GAUL codes use the notebook's manual mapping. Only valid 2021 NUTS3 IDs remain.
"""

import json
from functools import lru_cache
from pathlib import Path

import polars as pl

from zoonotic_risk_prediction.constants import GAUL_TO_NUTS3_2021
from zoonotic_risk_prediction.paths import NUTS3_PATH

TARGET_START_YEAR = 2022
TARGET_END_YEAR = 2025


@lru_cache(maxsize=1)
def _load_nuts3_ids() -> tuple[str, ...]:
    """Load and cache the unique 2021 NUTS3 identifiers."""
    with NUTS3_PATH.open(encoding="utf-8") as source:
        features = json.load(source)["features"]

    return tuple(
        sorted(
            {
                feature["properties"]["NUTS_ID"]
                for feature in features
                if feature["properties"]["LEVL_CODE"] == 3
            }
        )
    )


def _read_targets_data(source: Path) -> pl.DataFrame:
    """Read and concatenate all data-YYYY.csv files in the source directory."""
    frames = []
    for path in sorted(source.glob("data-[0-9][0-9][0-9][0-9].csv")):
        frames.append(
            pl.read_csv(path, infer_schema=False).select(
                pl.col("NUTS and GAUL level code").str.strip_chars().alias("nuts_id"),
                pl.lit(int(path.stem.removeprefix("data-"))).alias("year"),
                pl.col("Number of human WNV cases")
                .str.strip_chars()
                .cast(pl.Int64, strict=False)
                .fill_null(0)
                .alias("target"),
            )
        )
    if not frames:
        raise FileNotFoundError(f"No data-YYYY.csv files found in {source}")
    return pl.concat(frames)


def _map_gaul_to_nuts3(data: pl.DataFrame) -> pl.DataFrame:
    """Replace GAUL identifiers with their mapped NUTS3 codes."""
    return data.with_columns(pl.col("nuts_id").replace(GAUL_TO_NUTS3_2021))


def _aggregate_by_nuts3_and_year(data: pl.DataFrame) -> pl.DataFrame:
    """Sum case counts within each region and year."""
    return (
        data.group_by("nuts_id", "year")
        .agg(pl.col("target").sum())
        .sort("nuts_id", "year")
    )


def _keep_only_valid_nuts3(data: pl.DataFrame) -> pl.DataFrame:
    """Keep only identifiers present in the 2021 NUTS3 reference."""
    return data.filter(pl.col("nuts_id").is_in(_load_nuts3_ids()))


def _fill_missing_nuts3(data: pl.DataFrame) -> pl.DataFrame:
    """Add missing 2021 NUTS3 regions for each year with a zero target."""
    regions = pl.DataFrame({"nuts_id": _load_nuts3_ids()})

    return (
        regions.join(data.select("year").unique(), how="cross")
        .join(data, on=["nuts_id", "year"], how="left", validate="1:1")
        .with_columns(pl.col("target").fill_null(0))
        .sort("nuts_id", "year")
    )


def preprocess_targets(source: Path, end_year: int, years: int) -> pl.DataFrame:
    """Return annual NUTS3 targets for an inclusive period within 2022–2025."""
    if years < 1:
        raise ValueError("years must be at least 1")
    start_year = end_year - years + 1
    if start_year < TARGET_START_YEAR or end_year > TARGET_END_YEAR:
        raise ValueError(
            f"Requested target years {start_year}–{end_year} are outside the "
            f"available range {TARGET_START_YEAR}–{TARGET_END_YEAR}"
        )

    data = _read_targets_data(source)
    data = data.filter(pl.col("year").is_between(start_year, end_year))
    data = _map_gaul_to_nuts3(data)
    data = _aggregate_by_nuts3_and_year(data)
    data = _keep_only_valid_nuts3(data)
    data = _fill_missing_nuts3(data)
    return data
