"""Prepare monthly NUTS-3 targets and human case history features."""

import logging
from pathlib import Path

import numpy as np
import polars as pl

from zoonotic_risk_prediction.constants import EXCLUDED_COUNTRIES
from zoonotic_risk_prediction.geo.nuts3 import _load_nuts3_ids, resolve_nuts3_2021
from zoonotic_risk_prediction.preprocessing.temporal import shift_months

START_YEAR = 2010
KEYS = ("nuts_id", "year", "month")

logger = logging.getLogger(__name__)


def _validate_request(
    first_year: int,
    end_year: int,
    horizon_months: int,
    feature_lags: list[int],
) -> None:
    if first_year < START_YEAR or first_year > end_year:
        raise ValueError("Requested years must start in 2010 or later")
    if horizon_months < 1:
        raise ValueError("horizon_months must be at least 1")
    if any(lag < 0 for lag in feature_lags):
        raise ValueError("feature_lags must contain non-negative months")


def _read_targets(source: Path) -> pl.DataFrame:
    """Read source rows and validate their reporting dates."""
    data = pl.read_csv(source, infer_schema=False).select(
        pl.col("ReportingCountry")
        .str.strip_chars()
        .str.to_uppercase()
        .replace({"GR": "EL", "GB": "UK"})
        .alias("country_id"),
        pl.col("PlaceOfInfection")
        .str.strip_chars()
        .str.to_uppercase()
        .alias("location"),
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
    if data.is_empty():
        raise ValueError("Target source is empty")

    valid_date = (
        pl.col("year").is_between(START_YEAR, 9999) & pl.col("month").is_between(1, 12)
    ).fill_null(False)
    if not data.select(valid_date.all()).item():
        raise ValueError(
            "Target rows must have valid reporting dates from 2010 onwards"
        )

    return data


def _last_source_month(data: pl.DataFrame, end_year: int) -> tuple[int, int]:
    """Get the source cutoff before any rows are excluded."""
    last_year, last_month = data.select("year", "month").sort("year", "month").row(-1)
    if end_year > last_year:
        raise ValueError("Requested years are outside the source data period")

    return last_year, last_month


def _prepare_case_counts(data: pl.DataFrame, target_seed: int) -> pl.DataFrame:
    """Replace each suppressed count with a seeded draw of 2 or 3."""
    rng = np.random.default_rng(target_seed)
    draws = pl.Series("draw", rng.integers(2, 4, data.height))
    cases = pl.col("cases")
    data = data.with_columns(
        pl.when(cases == "<5")
        .then(draws)
        .otherwise(cases.cast(pl.Int64, strict=False))
        .alias("human_count")
    )

    counts = data["human_count"]
    if counts.null_count() or (counts < 0).any():
        raise ValueError("Case counts must be non-negative integers or <5")

    return data


def _map_locations_to_nuts3(data: pl.DataFrame) -> pl.DataFrame:
    """Keep rows that resolve to a single eligible NUTS-3 region."""
    codes = data["location"].drop_nulls().unique().to_list()
    mapping = {code: resolve_nuts3_2021(code) for code in codes}
    mapped = data.with_columns(
        pl.col("location")
        .replace_strict(mapping, default=None, return_dtype=pl.String)
        .alias("nuts_id")
    )

    excluded_country = (
        pl.col("country_id").is_in(EXCLUDED_COUNTRIES)
        | pl.col("nuts_id").str.slice(0, 2).is_in(EXCLUDED_COUNTRIES)
    ).fill_null(False)
    eligible = mapped.filter(~excluded_country)
    logger.info(
        "Excluded %s rows from excluded countries", mapped.height - eligible.height
    )

    unresolved = eligible.filter(pl.col("nuts_id").is_null())
    if unresolved.height:
        logger.warning(
            "Excluded %s rows with unresolved, ambiguous or split locations: %s. "
            "Zero-filled totals may underestimate cases.",
            unresolved.height,
            unresolved["location"].unique().sort(nulls_last=True).to_list(),
        )

    return eligible.filter(pl.col("nuts_id").is_not_null())


def _aggregate_by_nuts3_and_month(data: pl.DataFrame) -> pl.DataFrame:
    """Sum case counts by region and month."""
    return data.group_by(*KEYS).agg(pl.col("human_count").sum())


def _fill_missing_nuts3_months(
    data: pl.DataFrame,
    start_year: int,
    end_year: int,
    *,
    last_report: tuple[int, int],
) -> pl.DataFrame:
    """Fill absent region-months with zero through the last source month."""
    regions = [code for code in _load_nuts3_ids() if code[:2] not in EXCLUDED_COUNTRIES]
    last_year, last_month = last_report
    within_source_period = (pl.col("year") < last_year) | (
        (pl.col("year") == last_year) & (pl.col("month") <= last_month)
    )

    return (
        pl.DataFrame({"nuts_id": regions}, schema={"nuts_id": pl.String})
        .join(pl.DataFrame({"year": range(start_year, end_year + 1)}), how="cross")
        .join(pl.DataFrame({"month": range(1, 13)}), how="cross")
        .join(data, on=KEYS, how="left", validate="1:1")
        .with_columns(
            pl.when(within_source_period)
            .then(pl.col("human_count").fill_null(0))
            .otherwise(None)
            .alias("human_count")
        )
    )


def _add_target_and_feature_lags(
    data: pl.DataFrame,
    horizon_months: int,
    feature_lags: list[int] | None = None,
) -> pl.DataFrame:
    """Keep target-month keys and align current and target-relative counts."""
    result = data.rename({"human_count": "target"})
    current = shift_months(
        data.select(*KEYS, pl.col("human_count").alias("current_human_count")),
        horizon_months,
    )
    result = result.join(current, on=KEYS, how="left", validate="1:1")
    lags: list[int] = list(set(feature_lags or []) - {0})
    lags.sort()

    for lag in lags:
        name = f"human_count_lag_{lag}"
        if lag < horizon_months:
            result = result.with_columns(pl.lit(None, dtype=pl.Int64).alias(name))
        else:
            history = shift_months(
                data.select(*KEYS, pl.col("human_count").alias(name)), lag
            )
            result = result.join(history, on=KEYS, how="left", validate="1:1")

    return result


def preprocess_targets(
    source: Path,
    end_year: int,
    years: int,
    horizon_months: int,
    target_seed: int = 0,
    *,
    feature_lags: list[int] | None = None,
) -> pl.DataFrame:
    """Return monthly NUTS-3 targets and human case-history features.

    Rows are keyed by target month; the forecast origin is ``horizon_months``
    earlier. ``current_human_count`` is at the origin; additional lags (default
    [12]) are measured from the target. Lags after the origin are null.
    The seed controls 2/3 draws for ``<5``.
    Missing region-months are zero from 2010 through the latest source month;
    dates outside this period are null. Unmappable locations are excluded.
    """
    first_year = end_year - years + 1
    lags = [12] if feature_lags is None else feature_lags
    _validate_request(first_year, end_year, horizon_months, lags)

    data_raw = _read_targets(source)
    last_report = _last_source_month(data_raw, end_year)

    data = _prepare_case_counts(data_raw, target_seed)
    data = _map_locations_to_nuts3(data)
    data = _aggregate_by_nuts3_and_month(data)
    data = _fill_missing_nuts3_months(
        data, START_YEAR, end_year, last_report=last_report
    )
    data = _add_target_and_feature_lags(data, horizon_months, lags)

    return data.filter(pl.col("year") >= first_year).sort(*KEYS)
