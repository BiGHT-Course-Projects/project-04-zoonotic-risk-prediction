from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
NUTS3_PATH = (
    DATA_DIR / "reference" / "nuts_versions" / "NUTS_RG_01M_2021_4326_LEVL_3.geojson"
)
NUTS_CONVERSION_MATRIX_DIR = DATA_DIR / "reference" / "nuts_3_correspondance"
