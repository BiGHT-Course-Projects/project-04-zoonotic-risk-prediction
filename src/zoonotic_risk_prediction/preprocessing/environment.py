"""Load monthly ERA5 NetCDF data and average grid points by NUTS3.

Returns nuts_id | year | month | <ERA5 variables>, preserving source units.
Rows missing any selected measurement are removed before aggregation.
"""

import logging
from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr
from pyproj import Geod
from shapely import orient_polygons
from shapely.geometry import box

from zoonotic_risk_prediction.constants import EUROPE_BOUNDS
from zoonotic_risk_prediction.geo.nuts3 import (
    _load_nuts3_regions,
    get_nuts3_id_from_coordinates,
)

VARIABLES = ["t2m", "d2m", "tp", "swvl1", "swvl2", "si10", "e", "ro", "tcc", "sp"]
EXCLUDED_COUNTRIES = ("CH", "UK")
_LOGGER = logging.getLogger(__name__)


def _read_environment(source: Path) -> pl.DataFrame:
    """Read the merged monthly NetCDF file and reconstruct a Polars data frame."""
    with xr.open_dataset(source, mask_and_scale=True) as dataset:
        years = dataset.valid_time.dt.year.values
        months = dataset.valid_time.dt.month.values
        latitude = dataset.latitude.values
        longitude = dataset.longitude.values
        points_per_month = len(latitude) * len(longitude)
        if len(set(zip(years, months))) != len(years):
            raise ValueError("Expected one timestamp per month")
        columns = {
            "year": np.repeat(years, points_per_month),
            "month": np.repeat(months, points_per_month),
            "latitude": np.tile(np.repeat(latitude, len(longitude)), len(years)),
            "longitude": np.tile(longitude, len(years) * len(latitude)),
        }
        for name in VARIABLES:
            columns[name] = (
                dataset[name]
                .transpose("valid_time", "latitude", "longitude")
                .values.ravel()
            )
        return pl.DataFrame(columns)


def _remove_null_rows(data: pl.DataFrame) -> pl.DataFrame:
    """Remove rows with null, NaN, or infinite coordinates or measurements."""
    columns = ["latitude", "longitude", *VARIABLES]
    return data.drop_nulls().filter(
        pl.all_horizontal(pl.col(column).is_finite() for column in columns)
    )


def _map_to_nuts3(data: pl.DataFrame) -> pl.DataFrame:
    """Map each unique coordinate once and discard unmatched points."""
    coordinates = ["longitude", "latitude"]
    points = data.select(coordinates).unique()
    mapping = points.with_columns(
        pl.Series(
            "nuts_id",
            [
                get_nuts3_id_from_coordinates(lon, lat)
                for lon, lat in points.iter_rows()
            ],
            dtype=pl.String,
        )
    ).drop_nulls("nuts_id")
    return data.join(mapping, on=coordinates, how="inner", validate="m:1")


def _average_by_nuts3(data: pl.DataFrame) -> pl.DataFrame:
    """Average grid points within each NUTS3 region, year, and month."""
    return (
        data.group_by("nuts_id", "year", "month")
        .agg(pl.col(VARIABLES).mean())
        .sort("nuts_id", "year", "month")
    )


def _fill_missing_nuts3(data: pl.DataFrame) -> pl.DataFrame:
    """Assign each missing region the nearest mapped weather point."""
    regions = _load_nuts3_regions()
    missing = regions[
        ~regions["NUTS_ID"].isin(data["nuts_id"].unique().to_list())
        & regions.geometry.intersects(box(*EUROPE_BOUNDS))
    ]
    if missing.empty:
        return data

    coordinates = ["longitude", "latitude"]
    points = data.select(coordinates).unique().sort(coordinates)
    longitude = points["longitude"].to_numpy()
    latitude = points["latitude"].to_numpy()

    locations = missing.geometry.representative_point()
    assignments = []
    for nuts_id, x, y in zip(missing["NUTS_ID"], locations.x, locations.y):
        dx = (longitude - x) * np.cos(np.radians(y))
        dy = latitude - y
        nearest = int(np.argmin(dx**2 + dy**2))

        lon, lat = points.row(nearest)
        assignments.append((nuts_id, lon, lat))

    mapping = pl.DataFrame(
        assignments,
        schema=["nuts_id", *coordinates],
        orient="row",
    ).cast({column: data.schema[column] for column in coordinates})

    extra = data.drop("nuts_id").join(mapping, on=coordinates, how="inner")
    return pl.concat([data, extra.select(data.columns)])


def preprocess_environment(source: Path, end_year: int, years: int) -> pl.DataFrame:
    """Return monthly NUTS3 means, giving each retained grid point equal weight for the requested years, including end_year."""
    if years < 1:
        raise ValueError("years must be at least 1")
    start_year = end_year - years + 1

    data = _read_environment(source)
    data = data.filter(pl.col("year").is_between(start_year, end_year))
    data = _remove_null_rows(data)
    data = _map_to_nuts3(data)
    data = _fill_missing_nuts3(data)
    data = _average_by_nuts3(data)
    return data


def _region_country_areas() -> pl.DataFrame:
    """Return NUTS 2021 region country codes and full geodesic areas in km²."""
    regions = _load_nuts3_regions()
    required = {"NUTS_ID", "CNTR_CODE", "geometry"}
    if missing := required.difference(regions.columns):
        raise ValueError(f"NUTS3 reference is missing columns: {sorted(missing)}")
    if regions.crs is None:
        raise ValueError("NUTS3 reference is missing a coordinate reference system")
    regions = regions.to_crs("EPSG:4326")
    geod = Geod(ellps="WGS84")
    rows = []
    for region_id, country, geometry in regions[
        ["NUTS_ID", "CNTR_CODE", "geometry"]
    ].itertuples(index=False, name=None):
        if geometry is None or geometry.is_empty:
            area = None
        else:
            area = geod.geometry_area_perimeter(orient_polygons(geometry))[0] / 1e6
        rows.append((region_id, country, area))
    return pl.DataFrame(
        rows,
        schema={"nuts_id": pl.String, "country_id": pl.String, "area_km2": pl.Float64},
        orient="row",
    )


def _aggregate_country_values(mapped: pl.DataFrame) -> pl.DataFrame:
    """Calculate area-weighted means and regional extremes for each country-month."""
    expressions = []
    for name in VARIABLES:
        valid = pl.col(name).is_not_null() & pl.col(name).is_finite().fill_null(False)
        values = pl.col(name).filter(valid)
        weights = pl.col("area_km2").filter(valid)
        expressions.append(
            pl.when(weights.sum() > 0)
            .then((values * weights).sum() / weights.sum())
            .otherwise(None)
            .alias(f"{name}_area_mean")
        )
        if name in ("t2m", "tp"):
            expressions.extend(
                [
                    values.min().alias(f"{name}_region_min"),
                    values.max().alias(f"{name}_region_max"),
                ]
            )
    return mapped.group_by("country_id", "year", "month").agg(expressions)


def _aggregate_environment_to_country(
    regional: pl.DataFrame, region_areas: pl.DataFrame
) -> pl.DataFrame:
    """Aggregate NUTS3 monthly means using full region areas and regional extremes.

    Missing values are excluded per variable; a country-month without a valid
    value remains null. Areas represent whole NUTS3 regions, including portions
    outside the ERA5 extent.
    """
    if region_areas.filter(
        pl.col("country_id").is_null()
        | (pl.col("country_id") == "")
        | pl.col("area_km2").is_null()
        | ~pl.col("area_km2").is_finite()
        | (pl.col("area_km2") <= 0)
    ).height:
        raise ValueError("Region areas need a country code and positive finite area")
    missing_regions = regional.join(
        region_areas.select("nuts_id"), on="nuts_id", how="anti"
    )
    if missing_regions.height:
        _LOGGER.warning(
            "%s environmental rows have no region-to-country mapping; examples: %s",
            missing_regions.height,
            missing_regions.get_column("nuts_id").unique().head(5).to_list(),
        )
    areas = region_areas.filter(~pl.col("country_id").is_in(EXCLUDED_COUNTRIES))
    mapped = regional.join(areas, on="nuts_id", how="inner", validate="m:1")
    if mapped.is_empty():
        _LOGGER.warning("No environmental rows match included countries")
    return _aggregate_country_values(mapped).sort("country_id", "year", "month")


def preprocess_environment_country(
    source: Path, end_year: int, years: int
) -> pl.DataFrame:
    """Return country-month environmental summaries from NUTS3 monthly means."""
    regional = preprocess_environment(source, end_year, years)
    return _aggregate_environment_to_country(regional, _region_country_areas())
