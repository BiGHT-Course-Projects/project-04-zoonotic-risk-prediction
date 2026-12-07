"""Leakage-safe monthly demographic features at NUTS3 level.

Public functions return sparse Polars frames with ``nuts_id``, ``year``,
``month`` and feature columns. Dynamic features filter each source year to its
applicable NUTS edition, convert historical values to 2021, and retain 2024
codes unchanged. Annual values are averaged over Y-5 through Y-1 before being
expanded to months. Returned frames are not joined to target rows.
"""

import json
import logging
from collections.abc import Collection
from pathlib import Path
from typing import cast

import country_converter as coco
import polars as pl
from numbers_parser import Document

from zoonotic_risk_prediction.constants import EXCLUDED_COUNTRIES
from zoonotic_risk_prediction.geo.nuts3 import _load_nuts3_ids, _region_country_areas

AGE_FEATURES = {
    "Y_LT15": "population_less_15y",
    "Y15-64": "population_15_64y",
    "Y_GE65": "population_over_65y",
}

_WORLD_BANK_FEATURES = {
    "population_density.json": ("EN.POP.DNST", "population_density_national", True),
    "gdp_per_capita.json": ("NY.GDP.PCAP.CD", "gdp_per_capita_national_usd", False),
    "population_0_14.json": ("SP.POP.0014.TO", "population_less_15y", True),
    "population_15_64.json": ("SP.POP.1564.TO", "population_15_64y", True),
    "population_65_plus.json": ("SP.POP.65UP.TO", "population_over_65y", True),
}


def _nuts_edition_for_year(year: int) -> int:
    """Return the assumed NUTS edition for an observation year.

    Eurostat's version name is not always its first applicable year; for
    example, NUTS 2016 was applicable for data transmission from 2018. Published
    historical values can also use later codes, which this assumption filters out.
    """
    if 2008 <= year <= 2011:
        return 2006
    if 2012 <= year <= 2014:
        return 2010
    if 2015 <= year <= 2017:
        return 2013
    if 2018 <= year <= 2020:
        return 2016
    if 2021 <= year <= 2023:
        return 2021
    if 2024 <= year <= 2026:
        return 2024
    raise ValueError(f"No NUTS edition configured for observation year {year}")


def _read_eurostat(source: Path) -> tuple[pl.DataFrame, list[int]]:
    """Read a Eurostat TSV while preserving raw missing markers and flags."""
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


def _parse_eurostat_value(column: str) -> pl.Expr:
    """Parse numeric prefixes with flags; missing markers become null."""
    return (
        pl.col(column)
        .str.strip_chars()
        .str.extract(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))", 1)
        .cast(pl.Float64, strict=False)
    )


def _annual_feature(
    data: pl.DataFrame,
    year: int,
    value_column: str,
    valid_nuts3_ids: Collection[str],
) -> pl.DataFrame:
    """Filter one year's Eurostat cells to its edition and parse the values."""
    rows = data.filter(pl.col("geo").is_in(valid_nuts3_ids))
    duplicates = (
        rows.group_by("geo").len().filter(pl.col("len") > 1).get_column("geo").to_list()
    )
    if duplicates:
        raise ValueError(f"Duplicate NUTS3 rows for {value_column}: {duplicates[:5]}")

    return rows.select(
        pl.col("geo").alias("nuts_id"),
        pl.lit(year, dtype=pl.Int64).alias("source_year"),
        _parse_eurostat_value(str(year)).alias(value_column),
    )


def _convert_annual(
    annual: pl.DataFrame,
    source_version: int,
    value_column: str,
    *,
    is_rate: bool,
    weight: str,
    valid_2021_ids: Collection[str],
) -> pl.DataFrame:
    """Convert one annual slice to 2021; pass 2021/2024 values through.

    Historical IDs without a matrix entry are kept unchanged if present in the
    2021 reference; otherwise they are dropped. For a target with a direct
    unchanged value, that value takes precedence over converted contributions.
    """
    if source_version not in (2006, 2010, 2013, 2016, 2021, 2024):
        raise ValueError(f"Unsupported NUTS edition: {source_version}")
    rows = annual.select("nuts_id", value_column).drop_nulls(value_column)
    if rows.is_empty() or source_version in (2021, 2024):
        return rows

    from zoonotic_risk_prediction.geo.nuts3 import (
        convert_and_aggregate_to_2021,
        load_matrix,
    )

    matrix = load_matrix(source_version)
    matrix_codes = set(matrix[f"code_v{source_version}"].dropna())
    mapped = rows.filter(pl.col("nuts_id").is_in(matrix_codes))
    direct = rows.filter(
        ~pl.col("nuts_id").is_in(matrix_codes) & pl.col("nuts_id").is_in(valid_2021_ids)
    )
    if mapped.is_empty():
        return direct

    converted = convert_and_aggregate_to_2021(
        mapped.select(
            pl.col("nuts_id").alias("nuts3_id"),
            pl.col(value_column).alias("values"),
        ),
        source_version=source_version,
        is_rate=is_rate,
        weight=weight,
    ).rename({"target_code": "nuts_id", "values": value_column})
    # Prefer direct values for matching targets to avoid adding them twice;
    # retain the converted source's contributions to other targets.
    converted = converted.join(direct.select("nuts_id"), on="nuts_id", how="anti")
    if converted.filter(~pl.col(value_column).is_finite()).height:
        raise ValueError(f"Invalid conversion weights for {value_column}")
    return pl.concat([direct, converted], how="vertical")


def _prepare_dynamic_annual(
    data: pl.DataFrame,
    source_years: Collection[int],
    value_column: str,
    end_year: int,
    years: int,
    *,
    is_rate: bool,
    weight: str,
    zero_is_missing: bool = False,
) -> pl.DataFrame:
    """Filter each required source year to its edition and convert annually.

    Population zeros are dropped before conversion when ``zero_is_missing``.
    Years outside the supported edition schedule raise if they contain values.
    """
    if years < 1:
        raise ValueError("years must be at least 1")
    required_years = sorted(
        year for year in source_years if end_year - years - 4 <= year < end_year
    )
    empty = pl.DataFrame(
        schema={"nuts_id": pl.String, "source_year": pl.Int64, value_column: pl.Float64}
    )
    if not required_years:
        return empty

    converted: list[pl.DataFrame] = []
    for year in required_years:
        try:
            edition = _nuts_edition_for_year(year)
        except ValueError:
            values = data.select(_parse_eurostat_value(str(year)).alias("value"))
            values = values.drop_nulls("value")
            if zero_is_missing:
                values = values.filter(pl.col("value") != 0)
            if not values.is_empty():
                raise
            continue
        source_ids = _load_nuts3_ids(edition)
        annual = _annual_feature(data, year, value_column, source_ids)
        annual = annual.drop_nulls(value_column)
        if zero_is_missing:
            annual = annual.filter(pl.col(value_column) != 0)
        if annual.is_empty():
            continue
        valid_2021_ids = _load_nuts3_ids(2021) if edition < 2021 else set()
        result = _convert_annual(
            annual,
            edition,
            value_column,
            is_rate=is_rate,
            weight=weight,
            valid_2021_ids=valid_2021_ids,
        )
        converted.append(
            result.with_columns(pl.lit(year, dtype=pl.Int64).alias("source_year"))
        )
    if not converted:
        return empty
    return pl.concat(converted).select("nuts_id", "source_year", value_column)


def _five_year_average(
    annual: pl.DataFrame, value_column: str, end_year: int, years: int
) -> pl.DataFrame:
    """Average available values from Y-5 through Y-1; omit all-missing rows."""
    if years < 1:
        raise ValueError("years must be at least 1")
    start_year = end_year - years + 1
    if annual.is_empty():
        return pl.DataFrame(
            schema={"nuts_id": pl.String, "year": pl.Int64, value_column: pl.Float64}
        )
    values_by_year: list[pl.DataFrame] = []
    for target_year in range(start_year, end_year + 1):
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


def _annual_to_monthly(annual: pl.DataFrame, key: str = "nuts_id") -> pl.DataFrame:
    """Repeat existing geographic-year rows for months one through twelve."""
    return annual.join(pl.DataFrame({"month": range(1, 13)}), how="cross").sort(
        key, "year", "month"
    )


def _select_rows(data: pl.DataFrame, **filters: str) -> pl.DataFrame:
    """Filter Eurostat dimensions."""
    for column, value in filters.items():
        data = data.filter(pl.col(column) == value)
    return data


def preprocess_density(source: Path, end_year: int, years: int) -> pl.DataFrame:
    """Return log1p of the five-year density mean; conversion uses area weights."""
    data, source_years = _read_eurostat(source)
    annual = _prepare_dynamic_annual(
        _select_rows(data, freq="A", unit="PER_KM2"),
        source_years,
        "population_density",
        end_year,
        years,
        is_rate=True,
        weight="areaKm",
    )
    annual = _five_year_average(annual, "population_density", end_year, years)
    return _annual_to_monthly(annual.with_columns(pl.col("population_density").log1p()))


def preprocess_gdp(source: Path, end_year: int, years: int) -> pl.DataFrame:
    """Return the five-year GDP per capita mean; conversion uses population weights."""
    data, source_years = _read_eurostat(source)
    annual = _prepare_dynamic_annual(
        _select_rows(data, freq="A", unit="EUR_HAB"),
        source_years,
        "gdp_per_capita",
        end_year,
        years,
        is_rate=True,
        weight="pop18",
    )
    return _annual_to_monthly(
        _five_year_average(annual, "gdp_per_capita", end_year, years)
    )


def preprocess_population(source: Path, end_year: int, years: int) -> pl.DataFrame:
    """Return log1p five-year means of population age-bin counts per month."""
    data, source_years = _read_eurostat(source)
    base_rows = _select_rows(data, freq="A", unit="NR", sex="T")
    frames: list[pl.DataFrame] = []
    for age, feature_name in AGE_FEATURES.items():
        annual = _prepare_dynamic_annual(
            base_rows.filter(pl.col("age") == age),
            source_years,
            feature_name,
            end_year,
            years,
            is_rate=False,
            weight="pop18",
            zero_is_missing=True,
        )
        annual = _five_year_average(annual, feature_name, end_year, years)
        frames.append(annual.with_columns(pl.col(feature_name).log1p()))

    population = frames[0]
    for frame in frames[1:]:
        population = population.join(
            frame, on=["nuts_id", "year"], how="full", coalesce=True
        )
    return _annual_to_monthly(population)


def _read_urban_rural(source: Path) -> pl.DataFrame:
    """Read ID and category columns from the NUTS 2021 Numbers sheet."""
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


def preprocess_urban_rural(source: Path, end_year: int, years: int) -> pl.DataFrame:
    """Repeat the static NUTS3 urban-rural classification for each target month."""
    data = _read_urban_rural(source)
    categories = data.select("NUTS_ID", "URBAN-RURAL CATEGORY").rename(
        {"NUTS_ID": "nuts_id", "URBAN-RURAL CATEGORY": "urban_rural_classification"}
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


def _read_world_bank(source: Path, end_year: int, years: int) -> pl.DataFrame:
    """Read national indicators for target year Y from the Y-1 observation."""
    countries = coco.CountryConverter().data
    country_iso3 = set(countries.loc[countries["Continent_7"] == "Europe", "ISO3"])
    country_iso3.add("TUR")
    rows = []
    for filename, (indicator, feature, _) in _WORLD_BANK_FEATURES.items():
        # The API response contains pagination metadata followed by observations.
        # Reject truncated downloads or files saved under the wrong indicator name.
        metadata, observations = json.loads((source / filename).read_text())
        if metadata["pages"] != 1 or len(observations) != metadata["total"]:
            raise ValueError(f"Incomplete World Bank data: {filename}")
        if any(row["indicator"]["id"] != indicator for row in observations):
            raise ValueError(f"Unexpected World Bank indicator in {filename}")
        # Keep European countries (plus Turkey), excluding World Bank aggregates.
        # Convert World Bank country codes to NUTS codes and label each value with
        # the following year, so target year Y uses the observation from Y-1.
        rows.extend(
            {
                "country_id": {"GR": "EL", "GB": "UK"}.get(
                    row["country"]["id"], row["country"]["id"]
                ),
                "year": int(row["date"]) + 1,
                "feature": feature,
                "value": row["value"],
            }
            for row in observations
            if row["countryiso3code"] in country_iso3
        )
    data = pl.DataFrame(rows).filter(~pl.col("country_id").is_in(EXCLUDED_COUNTRIES))
    panel = (
        data.select("country_id")
        .unique()
        .join(
            pl.DataFrame({"year": range(end_year - years + 1, end_year + 1)}),
            how="cross",
        )
    )
    values = data.filter(
        pl.col("year").is_between(end_year - years + 1, end_year)
    ).pivot(on="feature", index=["country_id", "year"], values="value")
    # Keep every feature column even when the requested period has no source rows.
    for _, feature, _ in _WORLD_BANK_FEATURES.values():
        if feature not in values.columns:
            values = values.with_columns(pl.lit(None, dtype=pl.Float64).alias(feature))

    return panel.join(
        values, on=["country_id", "year"], how="left", validate="1:1"
    ).with_columns(
        pl.col(feature).log1p()
        for _, feature, log_transform in _WORLD_BANK_FEATURES.values()
        if log_transform
    )


def _country_regional_extremes(regional: pl.DataFrame, feature: str) -> pl.DataFrame:
    """Take regional extremes without changing existing regional preprocessing."""
    return (
        regional.with_columns(pl.col("nuts_id").str.slice(0, 2).alias("country_id"))
        .filter(~pl.col("country_id").is_in(EXCLUDED_COUNTRIES))
        .group_by("country_id", "year", "month")
        .agg(
            pl.col(feature).min().alias(f"{feature}_region_min"),
            pl.col(feature).max().alias(f"{feature}_region_max"),
        )
    )


def _country_urban_rural(regional: pl.DataFrame, areas: pl.DataFrame) -> pl.DataFrame:
    """Average urban (1), intermediate (0.5), rural (0) by region area."""
    return (
        regional.join(areas, on="nuts_id", how="inner", validate="m:1")
        .filter(~pl.col("country_id").is_in(EXCLUDED_COUNTRIES))
        .with_columns(
            pl.col("urban_rural_classification")
            .replace_strict({1.0: 1.0, 2.0: 0.5, 3.0: 0.0})
            .alias("score")
        )
        .group_by("country_id", "year", "month")
        .agg(
            (
                (pl.col("score") * pl.col("area_km2")).sum() / pl.col("area_km2").sum()
            ).alias("urban_rural_index")
        )
    )


def preprocess_demographics_country(
    world_bank_source: Path,
    density_source: Path,
    gdp_source: Path,
    urban_rural_source: Path,
    end_year: int,
    years: int,
) -> pl.DataFrame:
    """Combine national Y-1 data and existing regional summaries by country-month."""
    if years < 1:
        raise ValueError("years must be at least 1")
    national = _annual_to_monthly(
        _read_world_bank(world_bank_source, end_year, years), "country_id"
    )
    keys = ["country_id", "year", "month"]
    urban = _country_urban_rural(
        preprocess_urban_rural(urban_rural_source, end_year, years),
        _region_country_areas(),
    )
    result = national.join(urban, on=keys, how="full", coalesce=True, validate="1:1")
    # Existing regional functions require NUTS source editions from 2008 onward.
    regional_start = max(end_year - years + 1, 2013)
    if regional_start > end_year - years + 1:
        logging.getLogger(__name__).warning(
            "Regional density and GDP features before 2013 are unavailable"
        )
    for preprocessor, source, feature in (
        (preprocess_density, density_source, "population_density"),
        (preprocess_gdp, gdp_source, "gdp_per_capita"),
    ):
        if regional_start <= end_year:
            regional = _country_regional_extremes(
                preprocessor(source, end_year, end_year - regional_start + 1), feature
            )
            result = result.join(
                regional, on=keys, how="full", coalesce=True, validate="1:1"
            )
        else:
            result = result.with_columns(
                pl.lit(None, dtype=pl.Float64).alias(f"{feature}_region_{stat}")
                for stat in ("min", "max")
            )
    return result.select(*keys, pl.exclude(keys)).sort(keys)
