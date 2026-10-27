"""Leakage-safe monthly demographic features at NUTS3 level.

Every public function returns:
nuts_id | year | month | <feature column(s)>
It does not write files, choose paths, join sources, or cache results.
"""

from collections.abc import Collection
from pathlib import Path
from typing import cast

import polars as pl
from numbers_parser import Document

# Maps Eurostat's age labels to the final output-column names.
AGE_FEATURES = {
    "Y_LT15": "population_less_15y",
    "Y15-64": "population_15_64y",
    "Y_GE65": "population_over_65y",
}


def _read_eurostat(source: Path) -> tuple[pl.DataFrame, list[int]]:
    """Read a Eurostat TSV while preserving raw missing markers and flags."""
    # Values such as ": b" and "123.4 @N" must be interpreted before numeric conversion.
    raw = pl.read_csv(source, separator="\t", infer_schema=False)
    metadata_column = raw.columns[0]
    # Eurostat packs dimension names and values into one comma-separated column.
    dimensions = metadata_column.removesuffix("\\TIME_PERIOD").split(",")
    metadata = raw.select(
        pl.col(metadata_column).str.split(",").list.get(index).alias(dimension)
        for index, dimension in enumerate(dimensions)
    )
    values = raw.select(
        pl.col(column).alias(column.strip()) for column in raw.columns[1:]
    )
    years = [int(column) for column in values.columns if column.isdigit()]
    return pl.concat([metadata, values], how="horizontal"), years


def _annual_feature(
    data: pl.DataFrame,
    years: Collection[int],
    value_column: str,
    valid_nuts3_ids: Collection[str],
) -> pl.DataFrame:
    """
    Turns one filtered Eurostat slice into a tidy annual table.
        1. Retains only IDs in the caller-provided official NUTS3 reference.
        2. Removes XXX, ZZZ, extra-regio, aggregate, and other non-reference codes through reference membership, rather than a fragile code blacklist.
        3. Fails if more than one row remains for a NUTS3 ID, because that would make a feature ambiguous.
        4. Parses every annual cell, converting markers to nulls and stripping flags.
        5. Converts wide annual data:
            nuts_id | 2019 | 2020 | 2021
        into long data:
            nuts_id | source_year | feature_value
    """
    rows = data.filter(pl.col("geo").is_in(valid_nuts3_ids))
    duplicates = (
        rows.group_by("geo").len().filter(pl.col("len") > 1).get_column("geo").to_list()
    )
    if duplicates:
        raise ValueError(f"Duplicate NUTS3 rows for {value_column}: {duplicates[:5]}")

    year_columns = [str(year) for year in years]
    numeric_values = rows.select(
        pl.col("geo").alias("nuts_id"),
        *[
            pl.when(
                pl.col(column).str.strip_chars().eq("")
                | pl.col(column).str.strip_chars().str.starts_with(":")
            )
            .then(pl.lit(None, dtype=pl.Float64))
            .otherwise(
                pl.col(column)
                .str.strip_chars()
                .str.extract(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))", 1)
                .cast(pl.Float64, strict=False)
            )
            .alias(column)
            for column in year_columns
        ],
    )
    return numeric_values.unpivot(
        on=year_columns,
        index="nuts_id",
        variable_name="source_year",
        value_name=value_column,
    ).with_columns(pl.col("source_year").cast(pl.Int64))


def _five_year_average(
    annual: pl.DataFrame,
    value_column: str,
    end_year: int,
    years: int,
) -> pl.DataFrame:
    """Calculate available-value means from Y-5 through Y-1 for each target year using only existing values. If all empty drops it."""
    if years < 1:
        raise ValueError("years must be at least 1")

    start_year = end_year - years + 1
    if annual.is_empty():
        return pl.DataFrame(
            schema={"nuts_id": pl.String, "year": pl.Int64, value_column: pl.Float64}
        )

    values_by_year: list[pl.DataFrame] = []
    for target_year in range(start_year, end_year + 1):
        # Missing years reduce coverage but never cause the current/future year to leak in.
        values_by_year.append(
            annual.filter(
                pl.col("source_year").is_between(target_year - 5, target_year - 1)
            )
            .group_by("nuts_id")
            .agg(pl.col(value_column).mean())
            .drop_nulls(value_column)
            .with_columns(pl.lit(target_year).alias("year"))
            .select("nuts_id", "year", value_column)
        )

    return pl.concat(values_by_year, how="vertical")


def _annual_to_monthly(annual: pl.DataFrame) -> pl.DataFrame:
    """Repeat existing NUTS3-year rows for months one through twelve."""
    return annual.join(pl.DataFrame({"month": range(1, 13)}), how="cross").sort(
        "nuts_id", "year", "month"
    )


def _select_rows(data: pl.DataFrame, **filters: str) -> pl.DataFrame:
    """Small filtering helper."""
    for column, value in filters.items():
        data = data.filter(pl.col(column) == value)
    return data


def preprocess_density(
    source: Path,
    valid_nuts3_ids: Collection[str],
    end_year: int,
    years: int,
) -> pl.DataFrame:
    """Return log1p five-year mean population density for each target month."""
    data, source_years = _read_eurostat(source)
    rows = _select_rows(data, freq="A", unit="PER_KM2")
    annual = _annual_feature(rows, source_years, "population_density", valid_nuts3_ids)

    annual = _five_year_average(annual, "population_density", end_year, years)
    annual = annual.with_columns(pl.col("population_density").log1p())
    return _annual_to_monthly(annual)


def preprocess_gdp(
    source: Path,
    valid_nuts3_ids: Collection[str],
    end_year: int,
    years: int,
) -> pl.DataFrame:
    """Return five-year mean GDP per capita for each target month."""
    data, source_years = _read_eurostat(source)
    rows = _select_rows(data, freq="A", unit="EUR_HAB")
    annual = _annual_feature(rows, source_years, "gdp_per_capita", valid_nuts3_ids)
    return _annual_to_monthly(
        _five_year_average(annual, "gdp_per_capita", end_year, years)
    )


def preprocess_population(
    source: Path,
    valid_nuts3_ids: Collection[str],
    end_year: int,
    years: int,
) -> pl.DataFrame:
    """Return log1p five-year mean population age bins for each target month."""
    data, source_years = _read_eurostat(source)
    # sex=T means total population, not male or female only.
    base_rows = _select_rows(data, freq="A", unit="NR", sex="T")
    frames: list[pl.DataFrame] = []

    for age, feature_name in AGE_FEATURES.items():
        annual = _annual_feature(
            base_rows.filter(pl.col("age") == age),
            source_years,
            feature_name,
            valid_nuts3_ids,
        )
        # Project policy: observed zero population is treated as unavailable data.
        annual = annual.with_columns(
            pl.when(pl.col(feature_name) == 0)
            .then(pl.lit(None, dtype=pl.Float64))
            .otherwise(pl.col(feature_name))
            .alias(feature_name)
        )
        annual = _five_year_average(annual, feature_name, end_year, years)
        annual = annual.with_columns(pl.col(feature_name).log1p())
        frames.append(annual)

    population = frames[0]
    for frame in frames[1:]:
        population = population.join(
            frame, on=["nuts_id", "year"], how="full", coalesce=True
        )
    return _annual_to_monthly(population)


def _read_urban_rural(source: Path) -> pl.DataFrame:
    document = Document(source)
    sheet = next(sheet for sheet in document.sheets if sheet.name == "Urban-rural")
    rows = cast(list[list[object]], sheet.tables[0].rows(values_only=True))
    header_positions = {
        str(value).strip(): position
        for position, value in enumerate(rows[0])
        if value is not None
    }
    required = ("NUTS_ID", "URBAN-RURAL CATEGORY")
    if missing := set(required).difference(header_positions):
        raise ValueError(f"Urban-rural file is missing columns: {sorted(missing)}")
    return pl.DataFrame(
        {
            column: [row[header_positions[column]] for row in rows[1:]]
            for column in required
        }
    )


def preprocess_urban_rural(
    source: Path,
    valid_nuts3_ids: Collection[str],
    end_year: int,
    years: int,
) -> pl.DataFrame:
    """Repeat the static NUTS3 urban-rural classification for each target month."""
    data = _read_urban_rural(source)
    required = {"NUTS_ID", "URBAN-RURAL CATEGORY"}
    if missing := required.difference(data.columns):
        raise ValueError(f"Urban-rural file is missing columns: {sorted(missing)}")

    categories = data.filter(pl.col("NUTS_ID").is_in(valid_nuts3_ids)).select(
        "NUTS_ID", "URBAN-RURAL CATEGORY"
    )
    # Do not guess a NUTS 2021-to-2024 conversion; unmapped regions remain missing.
    categories = categories.rename(
        {
            "NUTS_ID": "nuts_id",
            "URBAN-RURAL CATEGORY": "urban_rural_classification",
        }
    )
    if categories.get_column("nuts_id").is_duplicated().any():
        raise ValueError("Urban-rural file contains duplicate NUTS3 classifications")

    categories = categories.with_columns(
        pl.col("urban_rural_classification").cast(pl.Float64, strict=False)
    )
    if years < 1:
        raise ValueError("years must be at least 1")
    categories = categories.drop_nulls("urban_rural_classification")
    target_years = pl.DataFrame({"year": range(end_year - years + 1, end_year + 1)})
    return _annual_to_monthly(categories.join(target_years, how="cross"))
