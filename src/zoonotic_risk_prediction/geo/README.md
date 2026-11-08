# Geographic Utilities

This package contains utilities for assigning observations to NUTS-3 regions
and converting historical NUTS-3 identifiers to the project's NUTS 2021
modeling layer.

## NUTS-3 Lookup

`nuts3.py` provides two coordinate-lookup functions using longitude/latitude in
WGS 84 (`EPSG:4326`):

| Function | Result |
| --- | --- |
| `get_nuts3_id_from_coordinates(longitude, latitude)` | The containing NUTS 2021 ID, or `None` for invalid or unmatched coordinates. |
| `get_nuts3_id_within_distance(longitude, latitude, max_distance_km=15)` | The containing ID with distance `0.0`, or the closest NUTS 2021 region inside the supplied distance; otherwise `(None, None)`. |

The distance fallback is intended for coordinates just outside a boundary, such
as offshore observations. It uses a point-centered local projection to measure
distance in kilometres.

## NUTS Edition Conversion

Historical source data may use NUTS 2006, 2010, 2013, 2016, or 2021
identifiers. `convert_row_to_2021_nuts_version(...)` and
`convert_and_aggregate_to_2021(...)` map these values to NUTS 2021 using the
conversion matrices in `data/reference/nuts_3_correspondance/`.

- Counts are allocated across target regions in proportion to the selected
  weight column and then summed.
- Rates retain their original value and are aggregated with the mapping weights.
- IMPORTANT: NUTS 2024 is not supported by these conversion functions as no conversion matrix exist yet!

The lookup boundaries and conversion matrices are configured in `paths.py`. See
the [data guide](../../../data/README.md) for required reference files and the
[NUTS temporal exploration notebook](../../../sandbox/README.md) for related
exploration.
