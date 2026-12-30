"""Export saved map data locally, or assemble the static GitHub Pages site."""

import gzip
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
DATA = FRONTEND / "assets" / "pages"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as output:
        json.dump(value, output, separators=(",", ":"), allow_nan=False)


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
    boundary = FRONTEND / "assets" / "NUTS_RG_01M_2021_4326_LEVL_3.geojson"
    with (
        boundary.open("rb") as source,
        gzip.open(DATA / "boundaries.json.gz", "wb") as output,
    ):
        shutil.copyfileobj(source, output)


def build(destination):
    if (
        not (DATA / "runs.json.gz").is_file()
        or not (DATA / "boundaries.json.gz").is_file()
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
        '<meta name="map-snapshot" content="true"><style>.workspace-nav{display:none}</style></head>',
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
    elif len(sys.argv) == 3 and sys.argv[1] == "build":
        build(Path(sys.argv[2]))
    else:
        raise SystemExit("Usage: pages.py export | build DESTINATION")
