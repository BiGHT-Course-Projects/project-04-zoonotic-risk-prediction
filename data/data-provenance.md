# Data Provenance

Complete this file before using data. For each dataset, document:

- where it comes from and how it was obtained;
- when it was downloaded or generated;
- how it was processed;
- known limitations or biases.

## ERA5 monthly environmental data

- **Source:** ECMWF via the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means?tab=overview), downloaded using `cdsapi` (details in the jupyter notebook `environment_era5.ipynb`).
- **Coverage:** January 2010–September 2026; 34–72°N, 25°W–40°E; 0.25° grid; 10 variables.
- **Download date:** [8 october 2026].
- **Processing:** This field will be updated later on, as the data will be further processed using scripts.
- **Limitations:** model estimates; monthly means hide daily extremes; grid cells miss local conditions. Recent ERA5T values may be revised.
