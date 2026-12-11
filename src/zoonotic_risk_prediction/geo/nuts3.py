from functools import lru_cache
from math import cos, radians
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
from fastpynuts import NUTSfinder
from numpy.typing import NDArray
from pyproj import CRS, Transformer
from shapely import transform as shapely_transform
from shapely.geometry import Point, box
from shapely.strtree import STRtree

from zoonotic_risk_prediction.paths import (
    NUTS3_PATH,
    NUTS_CONVERSION_MATRIX_DIR,
    NUTS_VERSIONS_DIR,
)


def _load_nuts3_regions(
    edition: int | None = None, *, reference_dir: Path = NUTS_VERSIONS_DIR
) -> gpd.GeoDataFrame:
    """Read the geometries and attributes from the default 2021 boundaries or a named 20M edition."""
    path = (
        NUTS3_PATH
        if edition is None
        else reference_dir / f"NUTS_RG_20M_{edition}_4326_LEVL_3.geojson"
    )
    if not path.exists():
        raise FileNotFoundError(path)
    return gpd.read_file(path)


@lru_cache(maxsize=8)
def _load_nuts3_ids(
    edition: int | None = None, *, reference_dir: Path = NUTS_VERSIONS_DIR
) -> tuple[str, ...]:
    """Return sorted IDs from the default 2021 boundaries or a named 20M edition."""
    regions = _load_nuts3_regions(edition, reference_dir=reference_dir)
    if {"LEVL_CODE", "NUTS_ID"}.issubset(regions.columns):
        ids = regions.loc[regions["LEVL_CODE"] == 3, "NUTS_ID"].dropna()
        valid_ids = ids[ids != ""].unique()
        if len(valid_ids):
            return tuple(sorted(valid_ids))
    raise ValueError(f"NUTS3 reference contains no level-3 IDs for {edition or 2021}")


@lru_cache(maxsize=1)
def _spatial_index():
    """Load boundaries only when a coordinate lookup is requested."""
    finder = NUTSfinder(str(NUTS3_PATH), min_level=3, max_level=3)
    geometries = [region.geom for region in finder.regions]
    region_ids = [region.id for region in finder.regions]
    return finder, geometries, region_ids, STRtree(geometries)


def get_nuts3_id_from_coordinates(longitude, latitude):
    """Return the NUTS 3 code of 2021, or None for invalid or unmatched coordinates."""
    try:
        longitude = float(longitude)
        latitude = float(latitude)
    except (TypeError, ValueError):
        return None

    if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
        return None

    finder, _, _, _ = _spatial_index()
    regions = finder.find(longitude, latitude)
    return regions[0].id if regions else None


@lru_cache(maxsize=4)
def load_matrix(source_version):
    """Load and cache a conversion matrix targeting NUTS 2021."""
    matrix_path = NUTS_CONVERSION_MATRIX_DIR / f"n3_cm_v{source_version}_v2021.csv"
    return pd.read_csv(matrix_path)


def convert_row_to_2021_nuts_version(
    nuts3_id, values, source_version, is_rate=False, weight="pop18"
):
    """Return [target_code, value, aggregation_weight] triples for NUTS 2021.

    Counts (is_rate=False): distribute the value proportionally across target
    regions using the selected weight column. Return None as the aggregation
    weight; allocated counts can then be summed.

    Rates (is_rate=True): preserve the original rate for each target region
    and return its mapping weight for subsequent weighted averaging.

    For source_version=2021, preserve the code and value, with an aggregation
    weight of None for counts or 1 for rates.
    """
    if source_version not in (2006, 2010, 2013, 2016, 2021):
        raise ValueError(f"Unsupported NUTS edition: {source_version}")

    if source_version == 2021:
        return [[nuts3_id, values, 1]] if is_rate else [[nuts3_id, values, None]]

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
        if is_rate:
            results.append([target_code, values, match[weight]])
        else:
            proportion = match[weight] / total_weight
            results.append([target_code, values * proportion, None])

    return results


# Unlike the edition-specific converter, this resolves codes whose source
# edition is unknown and checks that historical mappings agree.
@lru_cache(maxsize=4096)
def resolve_nuts3_2021(code: str) -> str | None:
    """Resolve an identifier to one 2021 region without assuming its edition.

    Historical editions must agree on a single destination. Ambiguous, split,
    invalid and unknown codes return None; manual mappings are a fallback for
    codes absent from the historical matrices.
    """
    from zoonotic_risk_prediction.constants import TO_NUTS3_2021

    valid_ids = set(_load_nuts3_ids())
    if code in valid_ids:
        return code
    candidates = set()
    for edition in (2006, 2010, 2013, 2016):
        matrix = load_matrix(edition)
        if code not in matrix[f"code_v{edition}"].dropna().tolist():
            continue
        try:
            converted = convert_row_to_2021_nuts_version(code, 1, edition)
        except ValueError:
            return None
        candidates.add(frozenset(row[0] for row in converted))
    if candidates:
        if len(candidates) == 1:
            destinations = next(iter(candidates))
            if len(destinations) == 1:
                destination = next(iter(destinations))
                if destination in valid_ids:
                    return destination
        return None
    manual = TO_NUTS3_2021.get(code)
    return manual if manual in valid_ids else None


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
    _, region_geometries, region_ids, region_tree = _spatial_index()
    candidate_indices = region_tree.query(search_area)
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
            region_geometries[index], project_coordinates
        )
        distance_km = projected_region.distance(projected_point) / 1000
        if nearest_distance_km is None or distance_km < nearest_distance_km:
            nearest_id = region_ids[index]
            nearest_distance_km = distance_km

    if nearest_distance_km is None or nearest_distance_km > max_distance_km:
        return None, None

    return nearest_id, nearest_distance_km


def convert_and_aggregate_to_2021(
    period_df: pl.DataFrame,
    source_version: int,
    is_rate: bool,
    weight: str = "pop18",
) -> pl.DataFrame:
    """Convert and aggregate one period's data to NUTS 2021 regions.

    Args:
        period_df: Non-empty Polars DataFrame for one period, such as one month
            or one year. It must contain `nuts3_id` and non-null `values` columns.
        source_version: NUTS edition used by the input region codes (2006, 2010, 2013, 2016, 2021).
        is_rate: Whether `values` represents rates rather than counts.
        weight: weight column used to allocate counts or weight rates.

    Returns:
        A Polars DataFrame with `target_code` and aggregated `values`
        columns, containing one row per NUTS 2021 region.

    Raises:
    ValueError: If source_version is not among the supported editions
        (2006, 2010, 2013, 2016, 2021). NUTS 2024 is therefore unsupported.
    """
    converted_rows = []

    for row in period_df.iter_rows(named=True):
        mappings = convert_row_to_2021_nuts_version(
            row["nuts3_id"],
            row["values"],
            source_version,
            is_rate=is_rate,
            weight=weight,
        )

        for mapping in mappings:
            converted_rows.append(
                {
                    "target_code": mapping[0],
                    "values": mapping[1],
                    "aggregation_weight": mapping[2],
                }
            )

    converted_df = pl.DataFrame(converted_rows)

    if is_rate:
        if converted_df["aggregation_weight"].null_count():
            raise ValueError("Rate rows need an aggregation weight.")

        return converted_df.group_by("target_code").agg(
            (
                (pl.col("values") * pl.col("aggregation_weight")).sum()
                / pl.col("aggregation_weight").sum()
            ).alias("values"),
        )

    return converted_df.group_by("target_code").agg(pl.col("values").sum())
