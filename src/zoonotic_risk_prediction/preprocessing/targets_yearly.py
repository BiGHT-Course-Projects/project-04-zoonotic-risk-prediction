"""Load annual ECDC human WNV cases and aggregate by region and year.

Returns nuts_id | year | human_cases. Missing or nonnumeric counts become zero.
GAUL codes use the notebook's manual mapping. Switzerland and the UK are
excluded because this ECDC source does not monitor them at NUTS3 level.
"""

from pathlib import Path

import polars as pl

from zoonotic_risk_prediction.constants import GAUL_TO_NUTS3_2021
from zoonotic_risk_prediction.geo.nuts3 import _load_nuts3_ids

TARGET_START_YEAR = 2022
TARGET_END_YEAR = 2025
# These countries have NUTS3 identifiers but are outside this ECDC target
# source's monitoring coverage. Zero-filling them would create false negatives.
EXCLUDED_TARGET_NUTS_PREFIXES = ("CH", "UK")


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
    """Add zero targets only for NUTS3 regions monitored by this ECDC source."""
    regions = pl.DataFrame({"nuts_id": _load_nuts3_ids()}).filter(
        ~pl.col("nuts_id").str.slice(0, 2).is_in(EXCLUDED_TARGET_NUTS_PREFIXES)
    )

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
    requested_years = set(range(start_year, end_year + 1))
    available_years = set(data.get_column("year").unique())
    if missing_years := sorted(requested_years.difference(available_years)):
        raise FileNotFoundError(f"Missing target data files for years: {missing_years}")
    data = data.filter(pl.col("year").is_between(start_year, end_year))
    data = _map_gaul_to_nuts3(data)
    data = _aggregate_by_nuts3_and_year(data)
    data = _keep_only_valid_nuts3(data)
    data = _fill_missing_nuts3(data)
    return data
