from functools import lru_cache

import pandas as pd
from fastpynuts import NUTSfinder

from zoonotic_risk_prediction.paths import NUTS3_PATH, NUTS_CONVERSION_MATRIX_DIR

# Load the boundaries once when this module is imported.
finder = NUTSfinder(str(NUTS3_PATH), min_level=3, max_level=3)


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
    """Return [target_code, estimated_values] pairs for NUTS 2021, using interpolation.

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
