# Data Provenance

Complete this file before using data. For each dataset, document:

- where it comes from and how it was obtained;
- when it was downloaded or generated;
- how it was processed;
- known limitations or biases.

## ERA5 monthly environmental data

- **Source:** ECMWF via the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means?tab=overview), downloaded using `cdsapi` (details in the jupyter notebook `environment_era5.ipynb`).
- **Coverage:** January 2010–September 2026; 34–72°N, 25°W–40°E; 0.25° grid; 10 variables.
- **Download date:** 8 october 2026.
- **Processing:** Monthly grid values are mapped to NUTS-3 regions, averaged and
  labelled for the following month. Country summaries use full-region area
  weights and regional minimum/maximum for temperature and precipitation.
- **Limitations:** model estimates; monthly means hide daily extremes; grid cells miss local conditions. Recent ERA5T values may be revised.


## GBIF animal data

### Birds: Corvus cornix, Pica pica, Turdus merula

- **Source:** [GBIF.org (2026), Occurrence Download](https://doi.org/10.15468/dl.wfepa3), TSV format.
- **Coverage:** 2010–2026; no geographic restriction; 22,166,360 records. Coordinates present; no geospatial issues flagged by GBIF.
- **Download date:** 5 October 2026.
- **Processing:** mapped occurrence coordinates to NUTS3 regions using a coordinate mapping function, grouped records by NUTS3 region and month, and retained only observation counts.
- **Limitations:** uneven observation effort; occurrence counts do not directly measure abundance or infection prevalence; coordinates may contain errors.

### Mosquito: Culex pipiens

- **Source:** [GBIF.org (2026), Occurrence Download](https://doi.org/10.15468/dl.kqwwu3), TSV format.
- **Coverage:** no year or geographic restriction; 260,259 records. Coordinates present; no geospatial issues flagged by GBIF.
- **Download date:** 5 October 2026.
- **Processing:** mapped occurrence coordinates to NUTS3 regions using a coordinate mapping function, grouped records by NUTS3 region and month, and retained only observation counts.
- **Limitations:** uneven observation effort; occurrence counts do not directly measure abundance or infection prevalence; coordinates may contain errors.

### Mosquito: Culex modestus

- **Source:** [GBIF.org (2026), Occurrence Download](https://doi.org/10.15468/dl.v622v5), TSV format.
- **Coverage:** no year or geographic restriction; 5,937 records. Coordinates present; no geospatial issues flagged by GBIF.
- **Download date:** 5 October 2026.
- **Processing:** mapped occurrence coordinates to NUTS3 regions using a coordinate mapping function, grouped records by NUTS3 region and month, and retained only observation counts.
- **Limitations:** uneven observation effort; occurrence counts do not directly measure abundance or infection prevalence; coordinates may contain errors.

## ECDC West Nile fever targets

- **Source:** [ECDC historical West Nile virus surveillance data](https://www.ecdc.europa.eu/en/west-nile-fever/surveillance-and-disease-data/historical), annual CSV files.
- **Coverage:** 2022–2025; reported human cases in European regions.
- **Download date:** 27 Octobre 2026.
- **Processing:** harmonised columns, mapped selected GAUL codes to NUTS3 2021, summed human cases by region and year, and zero-filled missing eligible regions (`/src/zoonotic_risk_prediction/preprocessing/targets_yearly.py`). Switzerland (`CH`) and the UK (`UK`) are excluded because, although they have NUTS3 identifiers, they are not monitored by this ECDC source at that level.
- **Limitations:** annual targets have no monthly resolution; reporting varies between countries; some region codes remain unmatched. Switzerland and the UK must not be interpreted as zero-case regions because absent ECDC monitoring is not a zero target. For eligible regions, a zero-filled missing row is still a POC assumption rather than direct proof of no infection.

## Eurostat demographic data

- **Source:** [Eurostat database](https://ec.europa.eu/eurostat/web/main/data/database): population density (`demo_r_d3dens`), population by age (local file `estat_demo_r_population.tsv.gz`), GDP per inhabitant (`nama_10r_3gdp`), and NUTS 2021 urban-rural classification.
- **Coverage:** European NUTS3 regions; density 1990–2024, population 1990–2025, GDP 2000–2024; static NUTS 2021 urban-rural categories.
- **Download date:** 12 Octobre 2026.
- **Processing:** retained reference NUTS3 codes, parsed missing values and flags, and computed available-value means over the preceding five years. Applied `log1p` to density and population age groups (<15, 15–64, ≥65); treated zero population as missing. Repeated annual features and static urban-rural categories across months (`preprocessing/demographics.py`).
- **Limitations:** incomplete regional/year coverage; monthly values contain no within-year variation; NUTS 2021/2024 differences leave some regions unmatched; five-year means may use fewer than five observations.
