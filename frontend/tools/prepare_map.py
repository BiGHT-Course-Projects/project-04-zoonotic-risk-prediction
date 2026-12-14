"""Generate compact region names for the browser map from the NUTS reference.

Run from the repository root:
    uv run python frontend/tools/prepare_map.py
Geometry stays in the detailed GeoJSON; the browser alone projects its paths.
"""

import argparse
import gzip
import json
from pathlib import Path

from zoonotic_risk_prediction.paths import NUTS3_PATH, PROJECT_ROOT


def prepare_metadata(source: Path, output: Path) -> int:
    """Read UTF-8 NUTS GeoJSON, write gzipped region labels, and return their count."""
    reference = json.loads(source.read_text(encoding="utf-8"))
    regions = []
    for feature in reference["features"]:
        properties = feature["properties"]
        region_id = properties["NUTS_ID"]
        regions.append(
            {
                "id": region_id,
                "name": properties.get("NAME_LATN")
                or properties.get("NUTS_NAME")
                or region_id,
                "countryName": properties.get("NAME_ENGL") or properties["CNTR_CODE"],
            }
        )
    data = {"edition": 2021, "regions": regions}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(
        gzip.compress(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            mtime=0,
        )
    )
    return len(regions)


def main() -> None:
    """Parse optional input/output paths and generate the map label asset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nuts", type=Path, default=NUTS3_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "frontend/assets/map-data.json.gz",
    )
    args = parser.parse_args()
    count = prepare_metadata(args.nuts, args.output)
    print(
        f"Saved {count} NUTS3 regions; {args.output.stat().st_size:,} compressed bytes"
    )


if __name__ == "__main__":
    main()
