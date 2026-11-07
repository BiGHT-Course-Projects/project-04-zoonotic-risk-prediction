from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
NUTS3_PATH = (
    DATA_DIR / "reference" / "nuts_versions" / "NUTS_RG_01M_2021_4326_LEVL_3.geojson"
)
NUTS_CONVERSION_MATRIX_DIR = DATA_DIR / "reference" / "nuts_3_correspondance"
NUTS_VERSIONS_DIR = DATA_DIR / "reference" / "nuts_versions"

# Stable raw inputs used by the demographic preprocessing workflow.
DEMOGRAPHICS_RAW_DIR = DATA_DIR / "raw" / "regional_demographic"
DEMOGRAPHIC_DENSITY_PATH = DEMOGRAPHICS_RAW_DIR / "estat_demo_r_d3dens.tsv.gz"
DEMOGRAPHIC_POPULATION_PATH = DEMOGRAPHICS_RAW_DIR / "estat_demo_r_population.tsv.gz"
DEMOGRAPHIC_GDP_PATH = DEMOGRAPHICS_RAW_DIR / "estat_nama_10r_3gdp.tsv.gz"
DEMOGRAPHIC_URBAN_RURAL_PATH = DEMOGRAPHICS_RAW_DIR / "NUTS2021.numbers"

# Default 2024 boundary reference; the demographic functions load each needed
# source-year edition from NUTS_VERSIONS_DIR.
DEMOGRAPHICS_NUTS3_REFERENCE_PATH = (
    NUTS_VERSIONS_DIR / "NUTS_RG_20M_2024_4326_LEVL_3.geojson"
)

# Stable raw inputs used by the animal-occurrence preprocessing workflow.
GBIF_RAW_DIR = DATA_DIR / "raw" / "GBIF_datasets"
GBIF_ANIMAL_FILENAMES = (
    "birds_reduced_with_provenance.tsv",
    "culex_pipiens.csv",
    "culex_modestus.csv",
)
# Environemnt data
ENVIRONMENT_RAW_DIR = DATA_DIR / "raw" / "environment"
ENVIRONMENT_ERA5_PATH = ENVIRONMENT_RAW_DIR / "era5_monthly_europe.nc"

# Ecdc human case counts yearly
TARGETS_HUMAN_YEARLY_DIR = DATA_DIR / "raw" / "human_yearly"

# Shared output and optional notebook inputs.
PROCESSED_DIR = DATA_DIR / "processed"
ENVIRONMENT_SEA_MASK_PATH = (
    DATA_DIR / "reference" / "sea_mask" / "era5_land_sea_mask.nc"
)
HOST_PREVALENCE_PATH = DATA_DIR / "raw" / "WNV_Host_Prevalence.xlsx"
GBIF_BIRD_SAMPLE_PATH = GBIF_RAW_DIR / "birds_sample_100k.tsv"
