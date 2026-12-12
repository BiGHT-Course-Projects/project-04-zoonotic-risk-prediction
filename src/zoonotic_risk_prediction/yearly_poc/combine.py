"""Retrospective yearly POC feature aggregation."""

import logging
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import polars as pl

from zoonotic_risk_prediction.preprocessing.combine import (
    REGIONAL_MONTHLY_KEYS,
    Preprocessor,
    _is_missing,
    _remove_rows_without_features,
    _validate_frame,
    ensure_output_absent,
    select_features,
    write_parquet,
)

YEARLY_KEY_COLUMNS = ("nuts_id", "year")


def yearly_poc_output_path(
    output_dir: Path,
    end_year: int,
    years: int,
    selected_features: Sequence[str],
    available_features: Collection[str],
) -> Path:
    """Return the output name for the yearly open-source-target POC."""
    if years < 1:
        raise ValueError("years must be at least 1")
    period = f"{end_year - years + 1}-{end_year}"
    contents = (
        "all"
        if set(selected_features) == set(available_features)
        else "-".join(selected_features)
    )
    return output_dir / f"features_yearly_poc_{period}_{contents}.parquet"


def _annual_mean(monthly: pl.DataFrame, name: str) -> pl.DataFrame:
    """Average available monthly values for each NUTS3-year feature row."""
    _validate_frame(monthly, name, key_columns=REGIONAL_MONTHLY_KEYS)
    columns = [
        column for column in monthly.columns if column not in REGIONAL_MONTHLY_KEYS
    ]
    if not columns:
        raise ValueError(f"{name} has no feature columns")
    means = []
    for column in columns:
        values = pl.col(column)
        if monthly.schema[column] in (pl.Float32, pl.Float64):
            values = values.fill_nan(None)
        means.append(values.mean().alias(column))
    return monthly.group_by(*YEARLY_KEY_COLUMNS).agg(means).sort(*YEARLY_KEY_COLUMNS)


def combine_yearly_poc_features(
    target_source: Path,
    sources: Mapping[str, Path],
    end_year: int,
    years: int,
    *,
    target_preprocessor: Preprocessor,
    preprocessors: Mapping[str, Preprocessor],
    features: Collection[str] | None = None,
    exclude: Collection[str] = (),
    logger: logging.Logger | None = None,
) -> pl.DataFrame:
    """Combine annual POC targets with means of target-year-labelled features.

    Some features, including environment and animal, use the preceding month.
    This remains retrospective and is not a leakage-safe annual forecast.
    """
    if years < 1:
        raise ValueError("years must be at least 1")
    logger = logger or logging.getLogger(__name__)
    selected = select_features(preprocessors, features, exclude)

    logger.info(
        "Preprocessing yearly POC targets for %s-%s", end_year - years + 1, end_year
    )
    combined = target_preprocessor(target_source, end_year, years)
    _validate_frame(combined, "targets", key_columns=YEARLY_KEY_COLUMNS, target=True)
    logger.info("Targets: %s rows", combined.height)

    feature_columns: list[str] = []
    for name in selected:
        if name not in sources:
            raise ValueError(f"Missing source for selected preprocessor: {name}")
        logger.info("Preprocessing %s for yearly POC", name)
        annual = _annual_mean(preprocessors[name](sources[name], end_year, years), name)
        columns = [
            column for column in annual.columns if column not in YEARLY_KEY_COLUMNS
        ]
        if overlap := set(columns).intersection(combined.columns):
            raise ValueError(f"{name} duplicates existing columns: {sorted(overlap)}")
        combined = combined.join(
            annual, on=YEARLY_KEY_COLUMNS, how="left", validate="1:1"
        )
        feature_columns.extend(columns)
        feature_missing = pl.all_horizontal(
            *[_is_missing(column, combined.schema[column]) for column in columns]
        )
        covered = combined.select((~feature_missing).sum()).item()
        logger.info(
            "%s yearly POC coverage: %s/%s target rows",
            name,
            covered,
            combined.height,
        )

    combined = _remove_rows_without_features(
        combined, feature_columns, YEARLY_KEY_COLUMNS, logger
    )
    return combined.sort(*YEARLY_KEY_COLUMNS)


def combine_yearly_poc_to_parquet(
    target_source: Path,
    sources: Mapping[str, Path],
    output_dir: Path,
    end_year: int,
    years: int,
    *,
    target_preprocessor: Preprocessor,
    preprocessors: Mapping[str, Preprocessor],
    features: Collection[str] | None = None,
    exclude: Collection[str] = (),
    logger: logging.Logger | None = None,
) -> Path:
    """Preflight, combine the yearly POC, and write its Parquet output."""
    selected = select_features(preprocessors, features, exclude)
    path = yearly_poc_output_path(output_dir, end_year, years, selected, preprocessors)
    ensure_output_absent(path)
    combined = combine_yearly_poc_features(
        target_source,
        sources,
        end_year,
        years,
        target_preprocessor=target_preprocessor,
        preprocessors=preprocessors,
        features=selected,
        logger=logger,
    )
    write_parquet(combined, path)
    (logger or logging.getLogger(__name__)).info(
        "Wrote yearly POC with %s rows and %s columns to %s",
        combined.height,
        combined.width,
        path,
    )
    return path
