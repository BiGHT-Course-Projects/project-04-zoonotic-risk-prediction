"""Dissolve detailed NUTS3 boundaries into countries without simplification.

Run from the repository root:
    uv run python frontend/tools/prepare_country_boundaries.py
"""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

from shapely import union_all
from shapely.geometry import mapping, shape

from zoonotic_risk_prediction.paths import NUTS3_PATH, PROJECT_ROOT


def main() -> None:
    """Read NUTS regions and write validated detailed country boundaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nuts",
        type=Path,
        default=NUTS3_PATH,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "frontend/assets/country-boundaries-01m.geojson.gz",
    )
    args = parser.parse_args()
    geometries = defaultdict(list)
    names = {}
    for feature in json.loads(args.nuts.read_text(encoding="utf-8"))["features"]:
        properties = feature["properties"]
        country = properties["CNTR_CODE"]
        geometries[country].append(shape(feature["geometry"]))
        names[country] = properties.get("NAME_ENGL", country)

    features = []
    for country in sorted(geometries):
        geometry = union_all(geometries[country])
        if not geometry.is_valid or geometry.is_empty:
            raise ValueError(f"Invalid country boundary: {country}")
        features.append(
            {
                "type": "Feature",
                "properties": {"CNTR_CODE": country, "NAME_ENGL": names[country]},
                "geometry": mapping(geometry),
            }
        )
    data = {"type": "FeatureCollection", "features": features}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(
        gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
    )
    print(
        f"Saved {len(features)} detailed countries: {args.output.stat().st_size:,} bytes"
    )


if __name__ == "__main__":
    main()
