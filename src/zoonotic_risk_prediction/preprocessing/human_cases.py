"""Prepare monthly country targets and human case history features."""

from pathlib import Path

import numpy as np
import polars as pl

from zoonotic_risk_prediction.constants import EXCLUDED_COUNTRIES
from zoonotic_risk_prediction.geo.nuts3 import _load_nuts3_ids

COUNTRY_KEYS = ("country_id", "year", "month")


def _read_targets(
    source: Path, target_seed: int
) -> tuple[pl.DataFrame, list[str], int, int]:
    """Read and validate case records once, retaining the source-year bounds."""
    countries = sorted(
        {code[:2] for code in _load_nuts3_ids()} - set(EXCLUDED_COUNTRIES)
    )
    data = pl.read_csv(source, infer_schema=False).select(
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
    first_year, last_year = data.select(
        pl.col("year").min(), pl.col("year").max().alias("last")
    ).row(0)
    # Only reporting countries in the reference contribute to the target panel.
    data = data.filter(pl.col("country_id").is_in(countries))
    # Draw independently for each source row before country-month aggregation.
    draws = pl.Series(
        np.random.default_rng(target_seed).integers(2, 4, size=data.height)
    )
    data = data.with_columns(
        pl.when(pl.col("cases") == "<5")
        .then(draws)
        .otherwise(pl.col("cases").cast(pl.Int64, strict=False))
        .alias("target")
    )
    valid = pl.all_horizontal(
        pl.col("year").is_between(1, 9999),
        pl.col("month").is_between(1, 12),
        pl.col("target") >= 0,
    ).fill_null(False)
    if data.filter(~valid).height:
        raise ValueError("Target rows must have valid years, months, and case counts")
    if first_year is None or last_year is None:
        raise ValueError("target source must contain valid reporting years")
    return data, countries, first_year, last_year


def _target_panel(
    data: pl.DataFrame, countries: list[str], end_year: int, years: int
) -> pl.DataFrame:
    """Sum reporting rows and fill absent country-months with zero."""
    start_year = end_year - years + 1
    totals = (
        data.filter(pl.col("year").is_between(start_year, end_year))
        .group_by(*COUNTRY_KEYS)
        .agg(pl.col("target").sum())
    )
    panel = (
        pl.DataFrame({"country_id": countries}, schema={"country_id": pl.String})
        .join(pl.DataFrame({"year": range(start_year, end_year + 1)}), how="cross")
        .join(pl.DataFrame({"month": range(1, 13)}), how="cross")
    )
    return (
        panel.join(totals, on=COUNTRY_KEYS, how="left", validate="1:1")
        .with_columns(pl.col("target").fill_null(0))
        .sort(*COUNTRY_KEYS)
    )


def preprocess_targets(
    source: Path, end_year: int, years: int, target_seed: int = 0
) -> pl.DataFrame:
    """Aggregate monthly targets, replacing each `<5` with a seeded draw of 2 or 3."""
    if years < 1:
        raise ValueError("years must be at least 1")
    if not 1 <= end_year - years + 1 <= end_year <= 9999:
        raise ValueError("requested years must be between 1 and 9999")
    data, countries, _, _ = _read_targets(source, target_seed)
    return _target_panel(data, countries, end_year, years)


def _shift_months(frame: pl.DataFrame, months: int) -> pl.DataFrame:
    """Shift year/month keys without relying on row order or a complete panel."""
    return (
        frame.with_columns(
            (pl.col("year") * 12 + pl.col("month") - 1 + months).alias("_month")
        )
        .with_columns(
            (pl.col("_month") // 12).alias("year"),
            (pl.col("_month") % 12 + 1).alias("month"),
        )
        .drop("_month")
    )


def target_history_features(targets: pl.DataFrame, horizon_months: int) -> pl.DataFrame:
    """Align observed country cases to target months for the requested horizon."""
    if horizon_months < 1:
        raise ValueError("horizon_months must be at least 1")
    current = _shift_months(
        targets.select(*COUNTRY_KEYS, pl.col("target").alias("current_country_cases")),
        horizon_months,
    )
    if horizon_months > 12:
        return current.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("same_month_last_year_cases")
        )
    last_year = _shift_months(
        targets.select(
            *COUNTRY_KEYS, pl.col("target").alias("same_month_last_year_cases")
        ),
        12,
    )
    return current.join(
        last_year, on=COUNTRY_KEYS, how="full", coalesce=True, validate="1:1"
    )


def preprocess_human_cases(
    target_source: Path,
    end_year: int,
    years: int,
    horizon_months: int,
    target_seed: int = 0,
) -> pl.DataFrame:
    """Return targets and human case features for the requested target years.

    History before the source's first reporting year is missing; absent months
    within the source period use the target preprocessor's zero-fill rule.
    """
    if years < 1 or horizon_months < 1:
        raise ValueError("years and horizon_months must be at least 1")
    start_year = end_year - years + 1
    if start_year < 1:
        raise ValueError("requested years must be between 1 and 9999")
    data, countries, first_year, last_year = _read_targets(target_source, target_seed)
    if start_year < first_year or end_year > last_year:
        raise ValueError("requested target years are outside the source data years")

    history_months = max(horizon_months, 12)
    history_start = max(first_year, (start_year * 12 - history_months) // 12)
    targets = _target_panel(data, countries, end_year, end_year - history_start + 1)
    return (
        targets.filter(pl.col("year").is_between(start_year, end_year))
        .join(
            target_history_features(targets, horizon_months),
            on=COUNTRY_KEYS,
            how="left",
            validate="1:1",
        )
        .sort(*COUNTRY_KEYS)
    )
