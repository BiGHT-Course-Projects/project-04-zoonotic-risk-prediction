"""Export saved map data locally, or assemble the static GitHub Pages site."""

import gzip
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
DATA = FRONTEND / "assets" / "pages"
MAP_SCALE = 650  # Must match frontend/map/map-config.js; checked by the map loader.


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as output:
        json.dump(value, output, separators=(",", ":"), allow_nan=False)


def projected_path(geometry):
    """Prepare the same Mercator paths used by the browser, rounded below a pixel."""
    if geometry["type"] not in {"Polygon", "MultiPolygon"}:
        raise ValueError("Unsupported NUTS boundary geometry")
    polygons = (
        [geometry["coordinates"]]
        if geometry["type"] == "Polygon"
        else geometry["coordinates"]
    )
    paths = []
    for polygon in polygons:
        for ring in polygon:
            if len(ring) < 4:
                continue
            points = []
            for longitude, latitude in ring:
                x = round(MAP_SCALE * longitude * math.pi / 180, 2)
                y = round(
                    -MAP_SCALE
                    * math.log(math.tan(math.pi / 4 + latitude * math.pi / 360)),
                    2,
                )
                points.append(f"{x:g},{y:g}")
            paths.append("M" + "L".join(points) + "Z")
    return "".join(paths)


def export_boundaries():
    """Simplify shared edges together so the static map stays seamless on phones."""
    import shapely
    from shapely.geometry import mapping, shape

    boundary = FRONTEND / "assets" / "NUTS_RG_01M_2021_4326_LEVL_3.geojson"
    data = json.loads(boundary.read_text(encoding="utf-8"))
    features = data["features"]
    original = [shape(feature["geometry"]) for feature in features]
    if not shapely.coverage_is_valid(original):
        raise ValueError("NUTS boundaries are not a valid coverage")
    for filename, tolerance in (
        ("boundaries.json.gz", 0.005),
        ("boundaries-mobile-paths.json.gz", 0.01),
    ):
        simplified = shapely.coverage_simplify(original, tolerance)
        if not shapely.coverage_is_valid(simplified) or any(
            new.is_empty
            or (old.is_valid and not new.is_valid)
            or shapely.get_num_geometries(old) != shapely.get_num_geometries(new)
            for old, new in zip(original, simplified, strict=True)
        ):
            raise ValueError("Simplification produced invalid boundaries")
        for feature, geometry in zip(features, simplified, strict=True):
            feature["geometry"] = mapping(geometry)
            feature["properties"] = {
                key: feature["properties"].get(key)
                for key in ("NUTS_ID", "NUTS_NAME", "CNTR_CODE")
            }
            if filename == "boundaries-mobile-paths.json.gz":
                feature["path"] = projected_path(feature.pop("geometry"))
        if filename == "boundaries-mobile-paths.json.gz":
            data["projection_scale"] = MAP_SCALE
        save(DATA / filename, data)


def export():
    from serve_ui import available_runs, read_run

    runs = available_runs()
    if len(runs) != 3:
        raise SystemExit("Expected saved runs for all three horizons")
    manifest = {"runs": [], "horizons": [], "defaults": {}}
    for horizon, path in enumerate(runs.values(), 1):
        name = f"h{horizon}"
        latest = read_run(path)
        if latest["horizon"] != horizon:
            raise SystemExit(f"Unexpected horizon for {path}")
        manifest["runs"].append(name)
        manifest["horizons"].append({"horizon": horizon, "run": name})
        manifest["defaults"][name] = latest["period"]
        for year in sorted({period["year"] for period in latest["periods"]}):
            print(f"Exporting {name}: {year}", flush=True)
            save(DATA / name / f"{year}.json.gz", read_run(path, year))
    save(DATA / "runs.json.gz", manifest)
    export_boundaries()


def build(destination):
    if (
        not (DATA / "runs.json.gz").is_file()
        or not (DATA / "boundaries.json.gz").is_file()
        or not (DATA / "boundaries-mobile-paths.json.gz").is_file()
    ):
        raise SystemExit("Map snapshots are missing; run pages.py export first")
    shutil.copytree(
        FRONTEND,
        destination,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(
            "node_modules",
            "tests",
            "tools",
            "test-results",
            "playwright-report",
            "NUTS_RG_01M_2021_4326_LEVL_3.geojson",
            "tutorial.mp4",
        ),
    )
    index = destination / "index.html"
    html = index.read_text()
    html = html.replace(
        "</head>",
        '<meta name="map-snapshot" content="true"><style>'
        ".workspace-nav{display:none}"
        ".pages-project-link{text-align:center;margin:18px 12px 24px;color:#a3bdca;font-size:13px;line-height:1.5}"
        ".pages-project-link a{color:#80d9f5;text-decoration:underline;text-underline-offset:2px}"
        "</style></head>",
    )
    html = html.replace(
        "</main>",
        '<footer class="pages-project-link">For more details about our project and '
        "to run the model yourself, visit our "
        '<a href="https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction">'
        "GitHub repository</a>.</footer></main>",
    )
    for script in (
        "shared/navigation.js",
        "location/location-preview.js",
        "forecast/forecast.js",
    ):
        html = "\n".join(
            line for line in html.split("\n") if f'src="{script}?' not in line
        )
    index.write_text(html)


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        export()
    elif sys.argv[1:] == ["boundaries"]:
        export_boundaries()
    elif len(sys.argv) == 3 and sys.argv[1] == "build":
        build(Path(sys.argv[2]))
    else:
        raise SystemExit("Usage: pages.py export | boundaries | build DESTINATION")
