"""Combine target and feature preprocessing outputs into one Polars table."""

import logging
import os
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

import polars as pl

KEY_COLUMNS = ("nuts_id", "year", "month")
Preprocessor = Callable[[object, int, int], pl.DataFrame]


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
    return output_dir / f"features_{period}_{contents}.parquet"


def ensure_output_absent(path: Path) -> None:
    """Fail before preprocessing if a derived output is already present."""
    if path.exists():
        raise FileExistsError(
            f"Output already exists: {path}. If inputs or preprocessing changed, "
            "remove the previous file before rerunning."
        )


def _validate_frame(frame: pl.DataFrame, name: str, *, target: bool = False) -> None:
    required: set[str] = set(KEY_COLUMNS)
    if target:
        required.add("target")
    if missing := required.difference(frame.columns):
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
    if frame.select(pl.any_horizontal(pl.col(KEY_COLUMNS).is_null()).any()).item():
        raise ValueError(f"{name} has null NUTS3-month keys")
    if frame.select(pl.struct(KEY_COLUMNS).is_duplicated().any()).item():
        raise ValueError(f"{name} has duplicate NUTS3-month rows")


def _is_missing(column: str, dtype: pl.DataType) -> pl.Expr:
    """Return null-or-NaN missingness for a feature column."""
    if dtype in (pl.Float32, pl.Float64):
        return pl.col(column).is_null() | pl.col(column).is_nan()
    return pl.col(column).is_null()


def combine_features(
    target_source: object,
    sources: Mapping[str, object],
    end_year: int,
    years: int,
    *,
    target_preprocessor: Preprocessor,
    preprocessors: Mapping[str, Preprocessor],
    features: Collection[str] | None = None,
    exclude: Collection[str] = (),
    logger: logging.Logger | None = None,
) -> pl.DataFrame:
    """Run selected preprocessors and left-join their values onto target rows.

    Target rows with no value from any selected feature are removed. A non-zero
    target in such a row is logged before removal; null targets count as zero.
    """
    if years < 1:
        raise ValueError("years must be at least 1")
    logger = logger or logging.getLogger(__name__)
    selected = select_features(preprocessors, features, exclude)

    logger.info("Preprocessing targets for %s-%s", end_year - years + 1, end_year)
    combined = target_preprocessor(target_source, end_year, years)
    _validate_frame(combined, "targets", target=True)
    logger.info("Targets: %s rows", combined.height)

    feature_columns: list[str] = []
    for name in selected:
        if name not in sources:
            raise ValueError(f"Missing source for selected preprocessor: {name}")
        logger.info("Preprocessing %s", name)
        frame = preprocessors[name](sources[name], end_year, years)
        _validate_frame(frame, name)
        columns = [column for column in frame.columns if column not in KEY_COLUMNS]
        if not columns:
            raise ValueError(f"{name} has no feature columns")
        if overlap := set(columns).intersection(combined.columns):
            raise ValueError(f"{name} duplicates existing columns: {sorted(overlap)}")
        combined = combined.join(frame, on=KEY_COLUMNS, how="left", validate="1:1")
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

    no_features = pl.all_horizontal(
        *[_is_missing(column, combined.schema[column]) for column in feature_columns]
    )
    zero_or_null_target = no_features & (
        (pl.col("target") == 0) | pl.col("target").is_null()
    )
    nonzero_target = (
        no_features & pl.col("target").is_not_null() & (pl.col("target") != 0)
    )
    nonzero_rows = combined.filter(nonzero_target)
    if nonzero_rows.height:
        logger.warning(
            "Removing %s non-zero target rows with no selected feature values; examples: %s",
            nonzero_rows.height,
            nonzero_rows.select(*KEY_COLUMNS, "target").head(5).to_dicts(),
        )
    zero_or_null_rows = combined.filter(zero_or_null_target).height
    if zero_or_null_rows:
        logger.info(
            "Removing %s zero-or-null-target rows with no selected feature values",
            zero_or_null_rows,
        )
    combined = combined.filter(~no_features)
    return combined.sort(*KEY_COLUMNS)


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
    target_source: object,
    sources: Mapping[str, object],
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
    """Preflight, combine selected features, and write their Parquet output."""
    selected = select_features(preprocessors, features, exclude)
    path = output_path(output_dir, end_year, years, selected, preprocessors)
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
    )
    write_parquet(combined, path)
    (logger or logging.getLogger(__name__)).info(
        "Wrote %s rows and %s columns to %s", combined.height, combined.width, path
    )
    return path
