from fastpynuts import NUTSfinder

from zoonotic_risk_prediction.paths import NUTS3_PATH

## loads the finder only once
finder = NUTSfinder(
    str(NUTS3_PATH),
    min_level=3,
    max_level=3,
)


def get_nuts3_id_from_coordinates(longitude, latitude):
    """Return the NUTS 3 code, or None for invalid or unmatched coordinates."""
    try:
        longitude = float(longitude)
        latitude = float(latitude)
    except (TypeError, ValueError):
        return None

    if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
        return None

    regions = finder.find(longitude, latitude)

    return regions[0].id if (len(regions) > 0) else None
