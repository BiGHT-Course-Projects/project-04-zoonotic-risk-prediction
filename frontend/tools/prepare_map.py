"""Generate a compact browser map from real NUTS 2021 boundaries.

Display geometry is simplified; this does not change the modelling reference.
Run: .venv/bin/python frontend/tools/prepare_map.py --countries /path/to/natural-earth.geojson
"""

import argparse
import gzip
import json
from math import log, pi, radians, tan
from pathlib import Path

from shapely.geometry import box, shape

ROOT = Path(__file__).resolve().parents[2]
EXTENT = box(-28, 29, 49, 75)


def project(lon: float, lat: float) -> list[float]:
    return [
        round(650 * radians(lon), 2),
        round(-650 * log(tan(pi / 4 + radians(lat) / 2)), 2),
    ]


def path_data(geometry) -> str:
    if geometry.is_empty:
        return ""
    polygons = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)
    paths = []
    for polygon in polygons:
        if polygon.geom_type != "Polygon":
            continue
        for ring in [polygon.exterior, *polygon.interiors]:
            points = [project(lon, lat) for lon, lat in ring.coords]
            if len(points) > 3:
                paths.append("M" + "L".join(f"{x:g},{y:g}" for x, y in points) + "Z")
    return "".join(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--countries", type=Path, required=True)
    parser.add_argument(
        "--nuts",
        type=Path,
        default=ROOT
        / "data/reference/nuts_versions/NUTS_RG_01M_2021_4326_LEVL_3.geojson",
    )
    args = parser.parse_args()
    regions = []
    for feature in json.loads(args.nuts.read_text())["features"]:
        geometry = shape(feature["geometry"])
        if not geometry.intersects(EXTENT):
            continue
        geometry = geometry.intersection(EXTENT).simplify(0.035, preserve_topology=True)
        point = geometry.representative_point()
        props = feature["properties"]
        regions.append(
            {
                "id": props["NUTS_ID"],
                "name": props["NAME_LATN"],
                "country": props["CNTR_CODE"],
                "countryName": props["NAME_ENGL"],
                "center": project(point.x, point.y),
                "lon": round(point.x, 3),
                "lat": round(point.y, 3),
                "path": path_data(geometry),
            }
        )
    countries = []
    for feature in json.loads(args.countries.read_text())["features"]:
        geometry = shape(feature["geometry"])
        if geometry.intersects(EXTENT):
            countries.append({"path": path_data(geometry.intersection(EXTENT))})
    data = {
        "edition": 2021,
        "projection": "Mercator",
        "regions": regions,
        "countries": countries,
    }
    output = ROOT / "frontend/assets/map-data.json.gz"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(
        gzip.compress(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
    print(
        f"Saved {len(regions)} NUTS3 regions; {output.stat().st_size:,} compressed bytes"
    )


if __name__ == "__main__":
    main()
