"""Preprocess monthly human case counts by reporting country."""

from pathlib import Path

import polars as pl

from zoonotic_risk_prediction.constants import EXCLUDED_COUNTRIES
from zoonotic_risk_prediction.geo.nuts3 import _load_nuts3_ids


def preprocess_targets(source: Path, end_year: int, years: int) -> pl.DataFrame:
    """Return country-month targets, replacing each suppressed count with 2.5.

    Countries come from the NUTS 2021 reference, excluding CH and UK. All
    reporting rows for a country-month are summed; absent rows become zero.
    The requested period includes every month of each year through end_year.
    """
    if years < 1:
        raise ValueError("years must be at least 1")
    start_year = end_year - years + 1
    if not 1 <= start_year <= end_year <= 9999:
        raise ValueError("requested years must be between 1 and 9999")

    countries = sorted(
        {code[:2] for code in _load_nuts3_ids()} - set(EXCLUDED_COUNTRIES)
    )
    # Normalize reporting-country codes before restricting rows to the reference.
    # Read counts as strings to distinguish the suppressed "<5" from integers.
    data = (
        pl.read_csv(source, infer_schema=False)
        .select(
            pl.col("ReportingCountry")
            .str.strip_chars()
            .str.to_uppercase()
            .replace({"GR": "EL", "GB": "UK"})
            .alias("country_id"),
            pl.col("ReportYear")
            .str.strip_chars()
            .cast(pl.Int64, strict=False)
            .alias("year"),
            pl.col("ReportMonth")
            .str.strip_chars()
            .cast(pl.Int64, strict=False)
            .alias("month"),
            pl.col("NumberOfCases").str.strip_chars().alias("cases"),
        )
        .filter(pl.col("country_id").is_in(countries))
        .with_columns(
            pl.when(pl.col("cases") == "<5")
            .then(2.5)
            .otherwise(pl.col("cases").cast(pl.Int64, strict=False).cast(pl.Float64))
            .alias("target")
        )
    )
    # Non-strict casts above turn malformed source values into nulls for validation.
    valid = pl.all_horizontal(
        pl.col("year").is_between(1, 9999),
        pl.col("month").is_between(1, 12),
        pl.col("target") >= 0,
    ).fill_null(False)
    if data.filter(~valid).height:
        raise ValueError("Target rows must have valid years, months, and case counts")

    # Sum every report for the same country-month, regardless of notification place.
    totals = (
        data.filter(pl.col("year").is_between(start_year, end_year))
        .group_by("country_id", "year", "month")
        .agg(pl.col("target").sum())
    )
    # Cross-join all reference countries and requested months so absent reports
    # can be filled with zero, including in partially represented years.
    panel = (
        pl.DataFrame({"country_id": countries}, schema={"country_id": pl.String})
        .join(pl.DataFrame({"year": range(start_year, end_year + 1)}), how="cross")
        .join(pl.DataFrame({"month": range(1, 13)}), how="cross")
    )
    return (
        panel.join(
            totals, on=["country_id", "year", "month"], how="left", validate="1:1"
        )
        .with_columns(pl.col("target").fill_null(0.0))
        .sort("country_id", "year", "month")
    )
