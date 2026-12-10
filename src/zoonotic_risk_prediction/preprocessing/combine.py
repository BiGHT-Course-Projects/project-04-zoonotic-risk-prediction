"""Combine target and feature preprocessing outputs into one Polars table."""

import logging
import os
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

import polars as pl

from zoonotic_risk_prediction.preprocessing.temporal import shift_months

REGIONAL_MONTHLY_KEYS = ("nuts_id", "year", "month")
YEARLY_KEY_COLUMNS = ("nuts_id", "year")
Preprocessor = Callable[[Path, int, int], pl.DataFrame]


def select_features(
    preprocessors: Mapping[str, Preprocessor],
    features: Collection[str] | None = None,
    exclude: Collection[str] = (),
) -> list[str]:
    """Return selected names in registry order.

    When ``features`` is ``None``, every registered preprocessor is selected
    before applying ``exclude``. Otherwise, only requested names are selected.
    """
    requested = list(preprocessors) if features is None else list(features)
    if duplicates := sorted({name for name in requested if requested.count(name) > 1}):
        raise ValueError(f"Duplicate preprocessors: {duplicates}")
    unknown = set(requested).union(exclude).difference(preprocessors)
    if unknown:
        raise ValueError(f"Unknown preprocessors: {sorted(unknown)}")
    selected = [
        name for name in preprocessors if name in requested and name not in exclude
    ]
    if not selected:
        raise ValueError("At least one preprocessor must be selected")
    return selected


def output_path(
    output_dir: Path,
    end_year: int,
    years: int,
    selected_features: Sequence[str],
    available_features: Collection[str],
    horizon_months: int = 1,
    target_seed: int = 0,
) -> Path:
    """Return a deterministic output name for the selected target period."""
    if years < 1:
        raise ValueError("years must be at least 1")
    period = f"{end_year - years + 1}-{end_year}"
    contents = (
        "all"
        if set(selected_features) == set(available_features)
        else "-".join(selected_features)
    )
    return (
        output_dir
        / f"features_nuts3_{period}_h{horizon_months}_seed{target_seed}_{contents}.parquet"
    )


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


def ensure_output_absent(path: Path) -> None:
    """Fail before preprocessing if a derived output is already present."""
    if path.exists():
        raise FileExistsError(
            f"Output already exists: {path}. If inputs or preprocessing changed, "
            "remove the previous file before rerunning."
        )


def _validate_frame(
    frame: pl.DataFrame,
    name: str,
    *,
    key_columns: Sequence[str],
    target: bool = False,
) -> None:
    required: set[str] = set(key_columns)
    if target:
        required.add("target")
    if missing := required.difference(frame.columns):
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
    key_label = ", ".join(key_columns)
    if frame.select(pl.any_horizontal(pl.col(key_columns).is_null()).any()).item():
        raise ValueError(f"{name} has null keys: {key_label}")
    if frame.select(pl.struct(key_columns).is_duplicated().any()).item():
        raise ValueError(f"{name} has duplicate rows for keys: {key_label}")


def _is_missing(column: str, dtype: pl.DataType) -> pl.Expr:
    """Return null-or-NaN missingness for a feature column."""
    if dtype in (pl.Float32, pl.Float64):
        return pl.col(column).is_null() | pl.col(column).is_nan()
    return pl.col(column).is_null()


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


def _remove_rows_without_features(
    combined: pl.DataFrame,
    feature_columns: Collection[str],
    key_columns: Sequence[str],
    logger: logging.Logger,
) -> pl.DataFrame:
    """Remove target rows whose selected features are all missing."""
    no_features = pl.all_horizontal(
        *[_is_missing(column, combined.schema[column]) for column in feature_columns]
    )
    uncovered = combined.filter(no_features)
    nonzero_rows = uncovered.filter(
        pl.col("target").is_not_null() & (pl.col("target") != 0)
    )
    if nonzero_rows.height:
        logger.warning(
            "Removing %s non-zero target rows with no selected feature values; examples: %s",
            nonzero_rows.height,
            nonzero_rows.select(*key_columns, "target").head(5).to_dicts(),
        )
    zero_or_null_rows = uncovered.height - nonzero_rows.height
    if zero_or_null_rows:
        logger.info(
            "Removing %s zero-or-null-target rows with no selected feature values",
            zero_or_null_rows,
        )
    return combined.filter(~no_features)


def combine_features(
    target_source: Path,
    sources: Mapping[str, Path],
    end_year: int,
    years: int,
    *,
    target_preprocessor: Callable[[Path, int, int, int, int], pl.DataFrame],
    preprocessors: Mapping[str, Preprocessor],
    features: Collection[str] | None = None,
    exclude: Collection[str] = (),
    logger: logging.Logger | None = None,
    horizon_months: int = 1,
    target_seed: int = 0,
) -> pl.DataFrame:
    """Run selected preprocessors and left-join their values onto target rows.

    Target rows with no value from any selected feature are removed. A non-zero
    target in such a row is logged before removal; null targets count as zero.
    """
    if years < 1 or horizon_months < 1:
        raise ValueError("years and horizon_months must be at least 1")
    logger = logger or logging.getLogger(__name__)
    selected = select_features(preprocessors, features, exclude)

    logger.info("Preprocessing targets for %s-%s", end_year - years + 1, end_year)
    combined = target_preprocessor(
        target_source, end_year, years, horizon_months, target_seed
    )
    _validate_frame(combined, "targets", key_columns=REGIONAL_MONTHLY_KEYS, target=True)
    logger.info("Targets: %s rows", combined.height)

    feature_columns = [
        column
        for column in combined.columns
        if column not in (*REGIONAL_MONTHLY_KEYS, "target")
    ]
    # Environment and animal rows already include a one-month observation lag.
    # Shift all baseline feature rows further for longer horizons.
    shift = horizon_months - 1
    # Load only the extra whole years needed for this horizon (in months).
    feature_start = (12 * (end_year - years + 1) - shift) // 12
    feature_end = (12 * end_year + 11 - shift) // 12
    if feature_start < 1:
        raise ValueError("horizon places feature dates before year 1")
    for name in selected:
        if name not in sources:
            raise ValueError(f"Missing source for selected preprocessor: {name}")
        logger.info("Preprocessing %s", name)
        frame = preprocessors[name](
            sources[name], feature_end, feature_end - feature_start + 1
        )
        _validate_frame(frame, name, key_columns=REGIONAL_MONTHLY_KEYS)
        frame = shift_months(frame, shift)
        columns = [
            column for column in frame.columns if column not in REGIONAL_MONTHLY_KEYS
        ]
        if not columns:
            raise ValueError(f"{name} has no feature columns")
        if overlap := set(columns).intersection(combined.columns):
            raise ValueError(f"{name} duplicates existing columns: {sorted(overlap)}")
        combined = combined.join(
            frame, on=REGIONAL_MONTHLY_KEYS, how="left", validate="1:1"
        )
        feature_columns.extend(columns)
        feature_missing = pl.all_horizontal(
            *[_is_missing(column, combined.schema[column]) for column in columns]
        )
        covered = combined.select((~feature_missing).sum()).item()
        logger.info(
            "%s: %s rows, %s feature columns, coverage %s/%s target rows",
            name,
            frame.height,
            len(columns),
            covered,
            combined.height,
        )

    combined = _remove_rows_without_features(
        combined, feature_columns, REGIONAL_MONTHLY_KEYS, logger
    )
    origin = pl.col("year") * 12 + pl.col("month") - 1 - horizon_months
    return combined.with_columns(
        (origin // 12).alias("origin_year"), (origin % 12 + 1).alias("origin_month")
    ).sort(*REGIONAL_MONTHLY_KEYS)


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


def write_parquet(frame: pl.DataFrame, path: Path) -> None:
    """Write a Parquet output without overwriting an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ensure_output_absent(path)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".parquet", delete=False
    ) as file:
        temporary_path = Path(file.name)
    try:
        frame.write_parquet(temporary_path)
        os.link(temporary_path, path)
    except FileExistsError as error:
        raise FileExistsError(
            f"Output already exists: {path}. If inputs or preprocessing changed, "
            "remove the previous file before rerunning."
        ) from error
    finally:
        temporary_path.unlink(missing_ok=True)


def combine_to_parquet(
    target_source: Path,
    sources: Mapping[str, Path],
    output_dir: Path,
    end_year: int,
    years: int,
    *,
    target_preprocessor: Callable[[Path, int, int, int, int], pl.DataFrame],
    preprocessors: Mapping[str, Preprocessor],
    features: Collection[str] | None = None,
    exclude: Collection[str] = (),
    logger: logging.Logger | None = None,
    horizon_months: int = 1,
    target_seed: int = 0,
) -> Path:
    """Preflight, combine selected features, and write their Parquet output."""
    selected = select_features(preprocessors, features, exclude)
    path = output_path(
        output_dir,
        end_year,
        years,
        selected,
        preprocessors,
        horizon_months,
        target_seed,
    )
    ensure_output_absent(path)
    combined = combine_features(
        target_source,
        sources,
        end_year,
        years,
        target_preprocessor=target_preprocessor,
        preprocessors=preprocessors,
        features=selected,
        logger=logger,
        horizon_months=horizon_months,
        target_seed=target_seed,
    )
    write_parquet(combined, path)
    (logger or logging.getLogger(__name__)).info(
        "Wrote %s rows and %s columns to %s", combined.height, combined.width, path
    )
    return path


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
