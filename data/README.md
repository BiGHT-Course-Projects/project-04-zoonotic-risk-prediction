# Data

Raw datasets and locally derived data are not committed to Git. The
stable paths are defined in `src/zoonotic_risk_prediction/paths.py`.

## Download and place the data

Download the complete `data` folder from the
[shared Google Drive](https://drive.google.com/drive/folders/1SYI5jADU5gGT13S-1DZ5K5SZOdUq2bZ1?usp=drive_link).
Extract the ZIP produced by Google Drive and place its `data` folder directly
inside the repository root, alongside `src`, `scripts`, and `configs`. Merge
it with the existing `data` directory, preserving this README and the other
tracked documentation. Avoid an extra nesting level such as `data/data/`.

The same shared Drive also contains an `outputs/` folder with predictions used
by the notebooks in `sandbox/results_evaluation/`. To run either evaluation
notebook, replace the repository's local `outputs/` folder with the Drive's
`outputs/` folder, preserving its directory structure.

The shared Drive currently has this structure:

```text
data/
├── preprocessed/
│   └── features_yearly_poc_2022-2025_all.parquet
├── raw/
│   ├── human_yearly/
│   │   ├── data-2022.csv
│   │   ├── data-2023.csv
│   │   ├── data-2024.csv
│   │   └── data-2025.csv
│   ├── regional_demographic/
│   │   ├── estat_demo_r_d3dens.tsv.gz
│   │   ├── estat_demo_r_population.tsv.gz
│   │   ├── estat_nama_10r_3gdp.tsv.gz
│   │   └── NUTS2021.numbers
│   ├── era5_monthly_europe.zip
│   ├── GBIF_datasets.zip
│   └── WNV_Host_Prevalence.xlsx.zip
└── reference/
    ├── nuts_3_correspondance/
    │   ├── n3_cm_v2006_v2021.csv
    │   ├── n3_cm_v2010_v2021.csv
    │   ├── n3_cm_v2013_v2021.csv
    │   └── n3_cm_v2016_v2021.csv
    ├── nuts_versions/
    │   ├── NUTS_RG_01M_2021_4326_LEVL_3.geojson
    │   ├── NUTS_RG_01M_2024_4326_LEVL_3.geojson
    │   ├── NUTS_RG_20M_2006_4326_LEVL_3.geojson
    │   ├── NUTS_RG_20M_2010_4326_LEVL_3.geojson
    │   ├── NUTS_RG_20M_2013_4326_LEVL_3.geojson
    │   ├── NUTS_RG_20M_2016_4326_LEVL_3.geojson
    │   ├── NUTS_RG_20M_2021_4326_LEVL_3.geojson
    │   └── NUTS_RG_20M_2024_4326_LEVL_3.geojson
    └── sea_mask/
        └── era5_land_sea_mask.nc
```

The dataset ZIPs inside the Drive download must also be extracted:

- Extract `GBIF_datasets.zip` into `data/raw/GBIF_datasets/`, with the bird and mosquito files directly inside it.
- Extract `era5_monthly_europe.zip` and put `era5_monthly_europe.nc` in `data/raw/environment/`.
- Extract `WNV_Host_Prevalence.xlsx.zip` so the workbook is at `data/raw/WNV_Host_Prevalence.xlsx`.

Avoid extra nested folders. Keep the demographic `.tsv.gz` files compressed;
the preprocessing code reads them directly. Generated feature outputs go in
`data/preprocessed/`.

The historical 20M boundaries are needed because demographic features use
preceding years. The temporal exploration notebook also uses the 2006 and
2010 editions.

The downloaded Parquet can be used directly.
If you want to rebuild remove the file and run this:

```bash
uv run python scripts/preprocess_yearly_poc.py
```

Switzerland (`CH`) and the UK (`UK`) have NUTS3 identifiers but are excluded
from this ECDC target source because they are not monitored at that geographic
level. They must not be zero-filled: a missing target for them represents absent
surveillance coverage, not evidence of zero cases.

Monthly country targets are read from `data/raw/human_monthly/DataExtraction.csv`.
Country-level demographic preprocessing additionally uses World Bank API JSON
snapshots in `data/raw/world_bank/`: `population_density.json`,
`gdp_per_capita.json`, `population_0_14.json`, `population_15_64.json`, and
`population_65_plus.json`. Each file must contain a complete single-page API
response. Record the download date when updating these snapshots; historical
values may be revised.

## Provenance and License

See [data-provenance.md](data-provenance.md) for dataset sources and processing
details, and [DATASET_LICENSE.md](DATASET_LICENSE.md) for licensing and usage
conditions.
