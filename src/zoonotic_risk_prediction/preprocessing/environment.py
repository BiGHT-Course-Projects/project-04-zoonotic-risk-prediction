"""Load monthly ERA5 NetCDF data and average grid points by NUTS3.

Returns nuts_id | year | month | <ERA5 variables>, preserving source units.
Rows missing any selected measurement are removed before aggregation.
"""

from pathlib import Path

import numpy as np
import polars as pl
import xarray as xr

from zoonotic_risk_prediction.geo.nuts3 import get_nuts3_id_from_coordinates
from zoonotic_risk_prediction.paths import ENVIRONMENT_ERA5_PATH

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


def preprocess_environemnt(source: Path = ENVIRONMENT_ERA5_PATH) -> pl.DataFrame:
    """Return monthly NUTS3 means, giving each retained grid point equal weight."""
    data = _read_environment(source)
    data = _remove_null_rows(data)
    data = _map_to_nuts3(data)
    data = _average_by_nuts3(data)
    return data
