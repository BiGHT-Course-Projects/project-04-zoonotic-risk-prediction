"""Monthly GBIF reporting features using NUTS 2021 and a one-month lag.

Each public call returns one row per nuts_id, target year, and target month.
Species stay separate in named feature columns. A report observed in December
2023 contributes to January 2024, never to December 2023. Zero means no retained
report, not confirmed biological absence. Individual counts remain disabled.
"""

import re
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import polars as pl
from tqdm import tqdm

from zoonotic_risk_prediction.constants import EXCLUDED_COUNTRIES
from zoonotic_risk_prediction.geo.nuts3 import _load_nuts3_ids
from zoonotic_risk_prediction.paths import GBIF_ANIMAL_FILENAMES

_REQUIRED_COLUMNS = {
    "species",
    "year",
    "month",
    "decimalLatitude",
    "decimalLongitude",
    # "individualCount",  # Re-enable after deciding how to handle missing counts.
}
# These datasets describe regional establishment, not point observations.
_REGIONAL_STATUS_DATASETS = {
    "43411a7a-1503-4391-9791-e33801752053",
    "b2390da7-9704-4215-b038-3727df6e7fee",
}
_KEYS = ["nuts_id", "year", "month"]
_BATCH_SIZE = 250_000


def _scan_source(source: Path) -> pl.LazyFrame:
    """Select required columns, accepting named CSVs with tab separators."""
    with source.open(encoding="utf-8-sig") as source_file:
        separator = "\t" if "\t" in source_file.readline() else ","
    data = pl.scan_csv(source, separator=separator, infer_schema=False)
    columns = data.collect_schema().names()
    if missing := _REQUIRED_COLUMNS.difference(columns):
        raise ValueError(f"GBIF source {source} is missing columns: {sorted(missing)}")
    selected = sorted(_REQUIRED_COLUMNS)
    if "datasetKey" in columns:
        selected.append("datasetKey")
    return data.select(selected)


def _source_row_count(source: Path) -> int:
    """Count CSV records, including quoted multiline fields, without loading them."""
    return int(_scan_source(source).select(pl.len()).collect(engine="streaming").item())


def _source_batches(source: Path) -> Iterator[pl.DataFrame]:
    """Read 250,000 rows at a time without spatial callbacks in Polars workers."""
    yield from _scan_source(source).collect_batches(chunk_size=_BATCH_SIZE)


def _animal_sources(source: Path) -> list[Path]:
    """Return the required GBIF extracts from the configured dataset directory."""
    if not source.is_dir():
        raise ValueError(f"GBIF source must be a directory: {source}")
    paths = [source / filename for filename in GBIF_ANIMAL_FILENAMES]
    if missing := [path for path in paths if not path.is_file()]:
        raise FileNotFoundError(f"Missing required GBIF source files: {missing}")
    return paths


def _lookup_nuts3_id(longitude: float, latitude: float) -> str | None:
    # Import lazily so the preprocessing module can also be tested without
    # loading the real boundary file. Keep the shared spatial helper unchanged.
    from zoonotic_risk_prediction.geo.nuts3 import get_nuts3_id_within_distance

    return get_nuts3_id_within_distance(longitude, latitude, max_distance_km=15)[0]


def _normalise_records(
    data: pl.DataFrame, start_year: int, end_year: int
) -> pl.DataFrame:
    """Validate dates/coordinates, remove status records, and shift observation months."""
    if "datasetKey" in data.columns:
        data = data.filter(
            ~pl.col("datasetKey").is_in(_REGIONAL_STATUS_DATASETS).fill_null(False)
        )
    data = data.with_columns(
        pl.col("species").str.strip_chars(),
        pl.col("year").cast(pl.Float64, strict=False),
        pl.col("month").cast(pl.Float64, strict=False),
        pl.col("decimalLatitude").cast(pl.Float64, strict=False),
        pl.col("decimalLongitude").cast(pl.Float64, strict=False),
        # pl.col("individualCount").cast(pl.Float64, strict=False),
    ).filter(
        pl.col("species").is_not_null() & (pl.col("species") != ""),
        pl.col("year").is_finite()
        & pl.col("year").is_between(1, 9999)
        & (pl.col("year") == pl.col("year").floor()),
        pl.col("month").is_finite()
        & pl.col("month").is_between(1, 12)
        & (pl.col("month") == pl.col("month").floor()),
        pl.col("decimalLatitude").is_finite()
        & pl.col("decimalLatitude").is_between(-90, 90),
        pl.col("decimalLongitude").is_finite()
        & pl.col("decimalLongitude").is_between(-180, 180),
    )
    data = data.with_columns(
        pl.col("year").cast(pl.Int64),
        pl.col("month").cast(pl.Int8),
    ).with_columns(
        # Zero-based target-month index: adding the original 1-based month
        # automatically shifts observations forward by one month.
        (pl.col("year") * 12 + pl.col("month")).alias("_target_month")
    )
    return data.filter(
        pl.col("_target_month").is_between(start_year * 12, end_year * 12 + 11)
    ).with_columns(
        (pl.col("_target_month") // 12).alias("year"),
        (pl.col("_target_month") % 12 + 1).cast(pl.Int8).alias("month"),
    )


def preprocess_animal(
    source: Path,
    end_year: int,
    years: int,
) -> pl.DataFrame:
    """Return a complete NUTS 2021 target-month table with separate species columns.

    Args:
        end_year: Final target year, inclusive.
        years: Number of target years to return.
        source: Directory containing the required GBIF CSV/TSV extracts.

    Features are named <species>_observed_present_lag1 and
    <species>_observation_record_count_lag1, with lowercase species names
    separated by underscores. Target month M uses observations from M-1 only.
    January includes the previous December, even before the requested year range.
    Spatial assignment uses the shared 15 km fallback on the calling Python
    thread. Source files are read in batches; raw files are never overwritten.
    Terminal progress shows total/remaining batches, location assignment, and
    feature building. A preliminary row count provides accurate batch totals.
    """
    if years < 1:
        raise ValueError("years must be at least 1")
    start_year = end_year - years + 1
    if not 1 <= start_year <= end_year <= 9999:
        raise ValueError("requested years must be between 1 and 9999")
    sources = _animal_sources(source)
    tqdm.write("Loading NUTS 2021 boundaries…")
    valid_ids = _load_nuts3_ids()
    species_names: set[str] = set()
    aggregates: list[pl.DataFrame] = []

    # Limit cache memory while reusing locations across batches and source files.
    lookup = lru_cache(maxsize=50_000)(_lookup_nuts3_id)
    for file_index, path in enumerate(sources, start=1):
        tqdm.write(f"Counting rows in {path.name}…")
        total_rows = _source_row_count(path)
        total_batches = (total_rows + _BATCH_SIZE - 1) // _BATCH_SIZE
        batch_label = "batch" if total_batches == 1 else "batches"
        tqdm.write(
            f"{path.name}: {total_rows:,} rows, {total_batches:,} {batch_label} "
            f"(up to {_BATCH_SIZE:,} rows each)."
        )
        with tqdm(
            total=total_rows,
            desc=f"[{file_index}/{len(sources)}] {path.name}",
            unit="rows",
            unit_scale=True,
            dynamic_ncols=True,
            disable=None,
        ) as rows_progress:
            retained = 0
            for batch_index, batch in enumerate(_source_batches(path), start=1):
                remaining_batches = total_batches - batch_index
                tqdm.write(
                    f"{path.name}: batch {batch_index:,}/{total_batches:,} "
                    f"— {remaining_batches:,} remaining after this batch."
                )
                species_names.update(
                    batch.get_column("species").str.strip_chars().drop_nulls().to_list()
                )
                records = _normalise_records(batch, start_year, end_year)
                if records.is_empty():
                    rows_progress.update(batch.height)
                    rows_progress.set_postfix(
                        batch=f"{batch_index}/{total_batches}",
                        remaining=remaining_batches,
                        retained=retained,
                    )
                    continue
                rows_progress.set_postfix(
                    batch=f"{batch_index}/{total_batches}",
                    remaining=remaining_batches,
                    stage="assigning NUTS3",
                    retained=retained,
                )
                coordinates = ["decimalLongitude", "decimalLatitude"]
                locations = records.select(coordinates).unique()
                locations = locations.with_columns(
                    pl.Series(
                        "nuts_id",
                        [
                            lookup(lon, lat)
                            for lon, lat in tqdm(
                                locations.iter_rows(),
                                total=locations.height,
                                desc="  NUTS3 locations in this batch",
                                unit="locations",
                                dynamic_ncols=True,
                                leave=False,
                                disable=None,
                            )
                        ],
                        dtype=pl.String,
                    )
                )
                records = records.join(locations, on=coordinates, how="left").filter(
                    pl.col("nuts_id").is_in(valid_ids)
                )
                # records = records.with_columns(
                #     pl.when(pl.col("individualCount") >= 0)
                #     .then(pl.col("individualCount"))
                #     .otherwise(None)
                #     .alias("individualCount"),
                # )
                aggregates.append(
                    records.group_by(*_KEYS, "species").agg(
                        pl.len().cast(pl.UInt64).alias("_record_count"),
                        # Revisit missing counts before enabling individual totals.
                        # pl.col("individualCount").sum().alias("_individual_count"),
                    )
                )
                retained += records.height
                rows_progress.update(batch.height)
                rows_progress.set_postfix(
                    batch=f"{batch_index}/{total_batches}",
                    remaining=remaining_batches,
                    stage="reading",
                    retained=retained,
                )

    tqdm.write(f"Building monthly features for {start_year}–{end_year}…")
    panel = (
        pl.DataFrame({"nuts_id": valid_ids}, schema={"nuts_id": pl.String})
        .join(
            pl.DataFrame(
                {"year": range(start_year, end_year + 1)}, schema={"year": pl.Int64}
            ),
            how="cross",
        )
        .join(
            pl.DataFrame({"month": range(1, 13)}, schema={"month": pl.Int8}),
            how="cross",
        )
    )
    totals = (
        pl.concat(aggregates)
        .group_by(*_KEYS, "species")
        .agg(pl.col("_record_count").sum())
        if aggregates
        else pl.DataFrame(
            schema={
                "nuts_id": pl.String,
                "year": pl.Int64,
                "month": pl.Int8,
                "species": pl.String,
                "_record_count": pl.UInt64,
            }
        )
    )
    prefixes: set[str] = set()
    for species in tqdm(
        sorted(species_names.difference({""})),
        desc="Building species columns",
        unit="species",
        dynamic_ncols=True,
        disable=None,
    ):
        prefix = re.sub(r"[^a-z0-9]+", "_", species.lower()).strip("_")
        if not prefix or prefix in prefixes:
            raise ValueError(f"Ambiguous species feature name: {species!r}")
        prefixes.add(prefix)
        present = f"{prefix}_observed_present_lag1"
        count = f"{prefix}_observation_record_count_lag1"
        species_totals = totals.filter(pl.col("species") == species).select(
            *_KEYS, pl.col("_record_count").alias(count)
        )
        panel = (
            panel.join(species_totals, on=_KEYS, how="left")
            .with_columns(pl.col(count).fill_null(0).cast(pl.UInt64))
            .with_columns(
                (pl.col(count) > 0).cast(pl.Int8).alias(present),
                # pl.col("_individual_count").alias(f"{prefix}_reported_individual_count_lag1"),
            )
        )
        panel = panel.select(
            *[c for c in panel.columns if c not in (present, count)], present, count
        )
    result = panel.sort(_KEYS)
    tqdm.write(f"Animal preprocessing finished: {result.height:,} region-month rows.")
    return result


def preprocess_animal_country(source: Path, end_year: int, years: int) -> pl.DataFrame:
    """Sum counts and average regional presence by country and target month.

    Presence is the fraction of NUTS3 regions with a retained observation.
    Both features retain the existing one-month lag.
    """
    regional = preprocess_animal(source, end_year, years)
    features = [column for column in regional.columns if column not in _KEYS]
    return (
        regional.with_columns(pl.col("nuts_id").str.slice(0, 2).alias("country_id"))
        .filter(~pl.col("country_id").is_in(EXCLUDED_COUNTRIES))
        .group_by("country_id", "year", "month")
        .agg(
            pl.col(column).mean()
            if column.endswith("_observed_present_lag1")
            else pl.col(column).sum()
            for column in features
        )
        .sort("country_id", "year", "month")
    )
