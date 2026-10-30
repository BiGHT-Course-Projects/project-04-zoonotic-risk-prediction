"""Monthly, species-level features from GBIF animal occurrence records.

GBIF records represent reports of observations, rather than a standardised
animal survey.  The features emitted here therefore describe reporting:
whether a species was reported and how many occurrence records were reported.
Individual-count processing is commented out for later evaluation.
"""

from collections.abc import Callable, Collection, Sequence
from pathlib import Path

import polars as pl

Nuts3Lookup = Callable[[float, float], str | None]

_REQUIRED_COLUMNS = {
    "species",
    "year",
    "month",
    "decimalLatitude",
    "decimalLongitude",
    # "individualCount",  # Disabled until the missing-count policy is decided.
}


def _read_source(source: Path | str, max_rows: int | None = None) -> pl.DataFrame:
    """Read one compact GBIF extract, accepting its TSV or CSV format."""
    source = Path(source)
    # GBIF extracts are occasionally named ``.csv`` despite using tab
    # separators, so use the header rather than the file extension.
    with source.open(encoding="utf-8") as source_file:
        header = source_file.readline()
    separator = "\t" if "\t" in header else ","
    data = pl.read_csv(source, separator=separator, infer_schema=False, n_rows=max_rows)
    missing = _REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"GBIF source {source} is missing columns: {sorted(missing)}")
    return data.select(sorted(_REQUIRED_COLUMNS))


def _normalise_records(
    source: Path | str,
    valid_nuts3_ids: Collection[str],
    nuts3_lookup: Nuts3Lookup,
    max_rows: int | None,
) -> pl.DataFrame:
    """Keep dated, georeferenced records and allocate them to valid NUTS3 IDs."""
    data = _read_source(source, max_rows=max_rows).with_columns(
        pl.col("species").str.strip_chars(),
        # GBIF frequently serialises these integer fields as strings such as
        # ``2024.0`` and ``7.0``.
        pl.col("year").cast(pl.Float64, strict=False).cast(pl.Int64),
        pl.col("month").cast(pl.Float64, strict=False).cast(pl.Int8),
        pl.col("decimalLatitude").cast(pl.Float64, strict=False),
        pl.col("decimalLongitude").cast(pl.Float64, strict=False),
        # pl.col("individualCount").cast(pl.Float64, strict=False),
    )
    data = data.filter(
        pl.col("species").is_not_null() & (pl.col("species") != ""),
        pl.col("year").is_not_null(),
        pl.col("month").is_between(1, 12),
        pl.col("decimalLatitude").is_between(-90, 90),
        pl.col("decimalLongitude").is_between(-180, 180),
    )
    # Run native spatial/projection calls on the calling Python thread rather
    # than inside Polars worker callbacks, which caused native library crashes.
    # Repeated observations at one location share the same lookup result.
    coordinate_columns = ["decimalLongitude", "decimalLatitude"]
    locations = data.select(coordinate_columns).unique()
    locations = locations.with_columns(
        pl.Series(
            "nuts_id",
            [nuts3_lookup(lon, lat) for lon, lat in locations.iter_rows()],
            dtype=pl.String,
        )
    )
    data = data.join(locations, on=coordinate_columns, how="left")
    # data = data.with_columns(
    #     pl.when(pl.col("individualCount") >= 0)
    #     .then(pl.col("individualCount"))
    #     .otherwise(None)
    #     .alias("individualCount"),
    # )
    return data.filter(pl.col("nuts_id").is_in(valid_nuts3_ids))


def preprocess_occurrences(
    sources: Sequence[Path | str],
    valid_nuts3_ids: Collection[str],
    end_year: int,
    years: int,
    nuts3_lookup: Nuts3Lookup,
    max_rows_per_source: int | None = None,
) -> pl.DataFrame:
    """Return monthly GBIF reporting features, retaining a row per species.

    Args:
        sources: Compact GBIF CSV or TSV files. Every file must provide the
            standard occurrence fields used by the project.
        valid_nuts3_ids: Official NUTS3 IDs to retain after point allocation.
        end_year: Final target year, inclusive.
        years: Number of target years to produce.
        nuts3_lookup: Maps ``(longitude, latitude)`` to a NUTS3 ID or ``None``.
        max_rows_per_source: Optional cap for each source, useful for a quick
            notebook smoke test. Omit it for the complete datasets.

    Returns:
        A complete ``nuts_id | year | month | species`` panel with:
        ``observed_present`` (0/1) and ``observation_record_count``.
        Individual-count features are currently disabled.
        A zero means no retained GBIF record,
        not confirmed biological absence.
    """
    if years < 1:
        raise ValueError("years must be at least 1")
    if not sources:
        raise ValueError("at least one GBIF source is required")
    if max_rows_per_source is not None and max_rows_per_source < 1:
        raise ValueError("max_rows_per_source must be at least 1 when provided")

    records = pl.concat(
        [
            _normalise_records(
                source, valid_nuts3_ids, nuts3_lookup, max_rows_per_source
            )
            for source in sources
        ],
        how="vertical",
    )
    species = records.select("species").unique().sort("species")
    if species.is_empty():
        return pl.DataFrame(
            schema={
                "nuts_id": pl.String,
                "year": pl.Int64,
                "month": pl.Int8,
                "species": pl.String,
                "observed_present": pl.Int8,
                "observation_record_count": pl.UInt32,
                # "reported_individual_count": pl.Float64,
            }
        )

    aggregates = records.group_by("nuts_id", "year", "month", "species").agg(
        pl.lit(1).cast(pl.Int8).alias("observed_present"),
        pl.len().alias("observation_record_count"),
        # Revisit missing-count handling before enabling this feature again.
        # pl.col("individualCount").sum().cast(pl.Float64).alias("reported_individual_count"),
    )
    target_years = pl.DataFrame({"year": range(end_year - years + 1, end_year + 1)})
    panel = (
        pl.DataFrame({"nuts_id": sorted(valid_nuts3_ids)})
        .join(target_years, how="cross")
        .join(
            pl.DataFrame({"month": range(1, 13)}, schema={"month": pl.Int8}),
            how="cross",
        )
        .join(species, how="cross")
    )
    return (
        panel.join(aggregates, on=["nuts_id", "year", "month", "species"], how="left")
        .with_columns(
            pl.col("observed_present").fill_null(0).cast(pl.Int8),
            pl.col("observation_record_count").fill_null(0).cast(pl.UInt32),
            # pl.col("reported_individual_count").fill_null(0.0),
        )
        .sort("species", "nuts_id", "year", "month")
    )
