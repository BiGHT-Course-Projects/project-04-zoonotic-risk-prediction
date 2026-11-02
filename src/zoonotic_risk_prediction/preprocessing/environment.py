"""Load monthly ERA5 NetCDF data and average grid points by NUTS3.

Returns nuts_id | year | month | <ERA5 variables>, preserving source units.
Rows missing any selected measurement are removed before aggregation.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import xarray as xr
from shapely.geometry import box

from zoonotic_risk_prediction.constants import EUROPE_BOUNDS
from zoonotic_risk_prediction.geo.nuts3 import get_nuts3_id_from_coordinates
from zoonotic_risk_prediction.paths import ENVIRONMENT_ERA5_PATH, NUTS3_PATH

VARIABLES = ["t2m", "d2m", "tp", "swvl1", "swvl2", "si10", "e", "ro", "tcc", "sp"]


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
    print("HEY-inside")
    regions = gpd.read_file(NUTS3_PATH)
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


def preprocess_environemnt(
    end_year: int, years: int, source: Path = ENVIRONMENT_ERA5_PATH
) -> pl.DataFrame:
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
