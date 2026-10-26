from functools import lru_cache
from math import cos, radians
from typing import Any

import numpy as np
import pandas as pd
from fastpynuts import NUTSfinder
from numpy.typing import NDArray
from pyproj import CRS, Transformer
from shapely import transform as shapely_transform
from shapely.geometry import Point, box
from shapely.strtree import STRtree

from zoonotic_risk_prediction.paths import NUTS3_PATH, NUTS_CONVERSION_MATRIX_DIR

# Load the boundaries once when this module is imported.
finder = NUTSfinder(str(NUTS3_PATH), min_level=3, max_level=3)

# These spatial indexes are built once when the module is imported. They keep
# the 5 km coastal fallback fast even when many bird locations are processed.
_region_geometries = [region.geom for region in finder.regions]
_region_ids = [region.id for region in finder.regions]
_region_tree = STRtree(_region_geometries)


def get_nuts3_id_from_coordinates(longitude, latitude):
    """Return the NUTS 3 code of 2021, or None for invalid or unmatched coordinates."""
    try:
        longitude = float(longitude)
        latitude = float(latitude)
    except (TypeError, ValueError):
        return None

    if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
        return None

    regions = finder.find(longitude, latitude)
    return regions[0].id if regions else None


@lru_cache(maxsize=4)
def load_matrix(source_version):
    """Load and cache a conversion matrix targeting NUTS 2021."""
    matrix_path = NUTS_CONVERSION_MATRIX_DIR / f"n3_cm_v{source_version}_v2021.csv"
    return pd.read_csv(matrix_path)


def convert_row_to_2021_nuts_version(nuts3_id, values, source_version, weight="pop18"):
    """Return a list of [target_code, estimated_values] pairs for NUTS 2021, using interpolation.

    Suitable for additive totals, such as case counts, not rates or averages.
    Inputs already using NUTS 2021 are returned unchanged.
    """
    if source_version not in (2006, 2010, 2013, 2016, 2021):
        raise ValueError(f"Unsupported NUTS edition: {source_version}")

    if source_version == 2021:
        return [[nuts3_id, values]]

    matrix = load_matrix(source_version)
    matches = matrix.loc[matrix[f"code_v{source_version}"] == nuts3_id]

    if matches.empty:
        raise ValueError(f"No mapping for {nuts3_id} in NUTS {source_version}.")

    total_weight = matches[weight].sum()
    if total_weight <= 0 or matches[weight].isna().any():
        raise ValueError(f"Invalid weights for {nuts3_id}")

    results = []
    for _, match in matches.iterrows():
        target_code = match["code_v2021"]
        proportion = match[weight] / total_weight
        results.append([target_code, values * proportion])

    return results


def get_nuts3_id_within_distance(
    longitude: Any, latitude: Any, max_distance_km: Any = 15
) -> tuple[str | None, float | None]:
    """Return the closest NUTS-3 ID and its distance in km.

    Points inside a region retain the standard assignment and have a distance
    of ``0.0``. For unmatched points, such as observations just offshore, the
    closest NUTS-3 polygon is returned only when it lies within
    ``max_distance_km``. Invalid inputs or points farther away return
    ``(None, None)``.
    """
    try:
        longitude = float(longitude)
        latitude = float(latitude)
        max_distance_km = float(max_distance_km)
    except (TypeError, ValueError):
        return None, None

    if not (-180 <= longitude <= 180 and -90 <= latitude <= 90) or max_distance_km < 0:
        return None, None

    nuts3_id = get_nuts3_id_from_coordinates(longitude, latitude)
    if nuts3_id is not None:
        return nuts3_id, 0.0

    # 110.574 km per degree of latitude on average
    latitude_delta = max_distance_km / 110.574
    longitude_delta = max_distance_km / max(
        111.320 * abs(cos(radians(latitude))), 1e-12
    )
    search_area = box(
        longitude - longitude_delta,
        latitude - latitude_delta,
        longitude + longitude_delta,
        latitude + latitude_delta,
    )
    candidate_indices = _region_tree.query(search_area)
    if len(candidate_indices) == 0:
        return None, None

    # An azimuthal-equidistant CRS centred on the point gives metre-accurate
    # local distances without treating longitude/latitude degrees as metres.
    local_crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={latitude} +lon_0={longitude} +datum=WGS84 +units=m"
    )
    project = Transformer.from_crs("EPSG:4326", local_crs, always_xy=True).transform

    def project_coordinates(coordinates: NDArray[np.float64]) -> NDArray[np.float64]:
        """Project Shapely's coordinate array into local metre coordinates."""
        x_coordinates, y_coordinates = project(coordinates[:, 0], coordinates[:, 1])
        return np.asarray(
            np.column_stack((x_coordinates, y_coordinates)), dtype=np.float64
        )

    projected_point = shapely_transform(Point(longitude, latitude), project_coordinates)

    nearest_id = None
    nearest_distance_km = None
    for index in candidate_indices:
        projected_region = shapely_transform(
            _region_geometries[index], project_coordinates
        )
        distance_km = projected_region.distance(projected_point) / 1000
        if nearest_distance_km is None or distance_km < nearest_distance_km:
            nearest_id = _region_ids[index]
            nearest_distance_km = distance_km

    if nearest_distance_km is None or nearest_distance_km > max_distance_km:
        return None, None

    return nearest_id, nearest_distance_km
