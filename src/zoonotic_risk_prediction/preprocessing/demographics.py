"""Leakage-safe monthly demographic features at NUTS3 level.

Every public function returns:
nuts_id | year | month | <feature column(s)>
It does not write files, choose paths, join sources, or cache results.
"""

import re
from collections.abc import Collection
from pathlib import Path

import numpy as np
import pandas as pd
from numbers_parser import Document

# Maps Eurostat's age labels to the final output-column names.
AGE_FEATURES = {
    "Y_LT15": "population_less_15y",
    "Y15-64": "population_15_64y",
    "Y_GE65": "population_over_65y",
}


def _parse_value(value: object) -> float:
    """Parse Eurostat missing markers (':') and numeric footnote suffixes."""
    text = str(value).strip()
    if not text or text.startswith(":"):
        return np.nan

    match = re.match(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)", text)
    return float(match.group()) if match else np.nan


def _read_eurostat(source: Path) -> tuple[pd.DataFrame, list[int]]:
    """Read a Eurostat TSV while preserving raw missing markers and flags."""
    # Values such as ": b" and "123.4 @N" must be interpreted before numeric conversion.
    raw = pd.read_csv(source, sep="\t", dtype=str, keep_default_na=False)
    metadata_column = str(raw.columns[0])
    # Eurostat packs dimension names and values into one comma-separated column.
    dimensions = metadata_column.removesuffix("\\TIME_PERIOD").split(",")
    metadata = raw[metadata_column].str.split(",", expand=True)
    metadata.columns = dimensions

    values = raw.iloc[:, 1:].copy()
    values.columns = [str(column).strip() for column in values.columns]
    years = [int(column) for column in values.columns if column.isdigit()]
    return pd.concat([metadata, values], axis=1), years


def _annual_feature(
    data: pd.DataFrame,
    years: Collection[int],
    value_column: str,
    valid_nuts3_ids: Collection[str],
) -> pd.DataFrame:
    """
    Turns one filtered Eurostat slice into a tidy annual table.
        1. Retains only IDs in the caller-provided official NUTS3 reference.
        2. Removes XXX, ZZZ, extra-regio, aggregate, and other non-reference codes through reference membership, rather than a fragile code blacklist.
        3. Fails if more than one row remains for a NUTS3 ID, because that would make a feature ambiguous.
        4. Applies _parse_value to every annual cell.
        5. Converts wide annual data:
            nuts_id | 2019 | 2020 | 2021
        into long data:
            nuts_id | source_year | feature_value
    """
    rows = data.loc[data["geo"].isin(list(valid_nuts3_ids))].copy()
    if rows["geo"].duplicated().any():
        duplicates = rows.loc[rows["geo"].duplicated(), "geo"].unique().tolist()
        raise ValueError(f"Duplicate NUTS3 rows for {value_column}: {duplicates[:5]}")

    values = rows[[str(year) for year in years]].copy()
    values = values.apply(lambda column: column.map(_parse_value))
    values.insert(0, "nuts_id", rows["geo"].to_numpy())
    return values.melt(
        id_vars="nuts_id",
        var_name="source_year",
        value_name=value_column,
    ).assign(source_year=lambda frame: frame["source_year"].astype(int))


def _five_year_average(
    annual: pd.DataFrame,
    value_column: str,
    end_year: int,
    years: int,
) -> pd.DataFrame:
    """Calculate available-value means from Y-5 through Y-1 for each target year using only existing values. If all empty drops it."""
    if years < 1:
        raise ValueError("years must be at least 1")

    start_year = end_year - years + 1
    source_years = range(start_year - 5, end_year)
    if annual.empty:
        return pd.DataFrame(columns=["nuts_id", "year", value_column])

    wide = annual.pivot(index="nuts_id", columns="source_year", values=value_column)
    wide = wide.reindex(columns=source_years)

    values_by_year: list[pd.DataFrame] = []
    for target_year in range(start_year, end_year + 1):
        window = wide.reindex(columns=range(target_year - 5, target_year))
        # Missing years reduce coverage but never cause the current/future year to leak in.
        values = pd.Series(window.mean(axis=1, skipna=True), index=wide.index)
        values_by_year.append(
            pd.DataFrame(
                {
                    "nuts_id": values.index,
                    "year": target_year,
                    value_column: values.to_numpy(),
                }
            ).dropna(subset=[value_column])
        )

    return pd.concat(values_by_year, ignore_index=True)


def _annual_to_monthly(annual: pd.DataFrame) -> pd.DataFrame:
    """Repeat existing NUTS3-year rows for months one through twelve."""
    return annual.merge(pd.DataFrame({"month": range(1, 13)}), how="cross")


def _select_rows(data: pd.DataFrame, **filters: str) -> pd.DataFrame:
    """Small filtering helper."""
    mask = pd.Series(True, index=data.index)
    for column, value in filters.items():
        mask &= data[column].eq(value)
    return data.loc[mask]


def preprocess_density(
    source: Path,
    valid_nuts3_ids: Collection[str],
    end_year: int,
    years: int,
) -> pd.DataFrame:
    """Return log1p five-year mean population density for each target month."""
    data, source_years = _read_eurostat(source)
    rows = _select_rows(data, freq="A", unit="PER_KM2")
    annual = _annual_feature(rows, source_years, "population_density", valid_nuts3_ids)
    annual = _five_year_average(annual, "population_density", end_year, years)
    annual["population_density"] = np.log1p(annual["population_density"])
    return _annual_to_monthly(annual)


def preprocess_gdp(
    source: Path,
    valid_nuts3_ids: Collection[str],
    end_year: int,
    years: int,
) -> pd.DataFrame:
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
) -> pd.DataFrame:
    """Return log1p five-year mean population age bins for each target month."""
    data, source_years = _read_eurostat(source)
    # sex=T means total population, not male or female only.
    base_rows = _select_rows(data, freq="A", unit="NR", sex="T")
    frames: list[pd.DataFrame] = []

    for age, feature_name in AGE_FEATURES.items():
        annual = _annual_feature(
            base_rows.loc[base_rows["age"].eq(age)],
            source_years,
            feature_name,
            valid_nuts3_ids,
        )
        # Project policy: observed zero population is treated as unavailable data.
        annual[feature_name] = annual[feature_name].mask(annual[feature_name].eq(0))
        annual = _five_year_average(annual, feature_name, end_year, years)
        annual[feature_name] = np.log1p(annual[feature_name])
        frames.append(annual)

    population = frames[0]
    for frame in frames[1:]:
        population = population.merge(frame, on=["nuts_id", "year"], how="outer")
    return _annual_to_monthly(population)


def _read_urban_rural(source: Path) -> pd.DataFrame:
    document = Document(source)
    sheet = next(sheet for sheet in document.sheets if sheet.name == "Urban-rural")
    rows = sheet.tables[0].rows(values_only=True)
    data = pd.DataFrame(rows[1:], columns=rows[0])
    data.columns = data.columns.str.strip()
    return data


def preprocess_urban_rural(
    source: Path,
    valid_nuts3_ids: Collection[str],
    end_year: int,
    years: int,
) -> pd.DataFrame:
    """Repeat the static NUTS3 urban-rural classification for each target month."""
    data = _read_urban_rural(source)
    required = {"NUTS_ID", "URBAN-RURAL CATEGORY"}
    if missing := required.difference(data.columns):
        raise ValueError(f"Urban-rural file is missing columns: {sorted(missing)}")

    categories = data.loc[
        data["NUTS_ID"].isin(list(valid_nuts3_ids)),
        ["NUTS_ID", "URBAN-RURAL CATEGORY"],
    ]
    # Do not guess a NUTS 2021-to-2024 conversion; unmapped regions remain missing.
    categories = categories.rename(
        columns={
            "NUTS_ID": "nuts_id",
            "URBAN-RURAL CATEGORY": "urban_rural_classification",
        }
    )
    if categories["nuts_id"].duplicated().any():
        raise ValueError("Urban-rural file contains duplicate NUTS3 classifications")

    categories["urban_rural_classification"] = pd.to_numeric(
        categories["urban_rural_classification"], errors="coerce"
    )
    if years < 1:
        raise ValueError("years must be at least 1")
    categories = categories.dropna(subset=["urban_rural_classification"])
    target_years = pd.DataFrame({"year": range(end_year - years + 1, end_year + 1)})
    return _annual_to_monthly(categories.merge(target_years, how="cross"))
