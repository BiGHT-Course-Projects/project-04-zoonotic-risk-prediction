# West Nile Europe map

A compact map with original NUTS 2021 level 3 boundaries, annual ECDC cases, and two synthetic prediction scenarios.

## Run locally

From the repository root, download the official boundary file once if it is missing:

```bash
mkdir -p data/reference/nuts_versions
curl -L --fail \
  https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_01M_2021_4326_LEVL_3.geojson \
  -o data/reference/nuts_versions/NUTS_RG_01M_2021_4326_LEVL_3.geojson
```

Start the preview:

```bash
.venv/bin/python -m http.server 4173 --bind 127.0.0.1 --directory frontend
```

Open http://127.0.0.1:4173/. Use a current browser with `DecompressionStream` support.

## Years and modes

- **2022–2025: Data mode.** Reported human WNV cases from `data/raw/human_yearly/data-YYYY.csv`. The default is the latest available year. Classes: 0, 1–5, 6–20, 21–50, and >50 cases. Missing counts are filled with zero by the preprocessing pipeline. Regions absent from the processed file show “No data”. Tooltips show the actual count.
- **2026–2027: Prediction mode.** Synthetic risk scores and predicted annual human case counts from `outputs/mock_output.csv`, not model outputs or infection probabilities. These are the one-year and two-year scenarios after the latest dataset year. Prediction mode uses a subtle blue tint and a brighter cyan indicator.
- Select a year without resetting the current map view. Scroll to zoom, drag to pan, hover to inspect, or click a region to retain its details in the footer.

## Historical case data

The website reads **`frontend/data/ecdc_yearly_cases.csv`** directly. This is the output of the project's `preprocess_targets()` function, copied from `data/processed/ecdc_yearly_cases.csv`.

Expected format:

```csv
nuts_id,year,target
ITI44,2025,217
```

To update the website, run the shared preprocessing pipeline, replace `frontend/data/ecdc_yearly_cases.csv` with its output, and refresh. The year menu updates automatically. The frontend does no GAUL mapping or aggregation. The preprocessing function fills missing counts and missing region/year rows with zero; the map displays those zeros as supplied.

The original geometry asset is a symlink to `data/reference/nuts_versions/NUTS_RG_01M_2021_4326_LEVL_3.geojson`; that file must exist locally. `assets/map-data.json.gz` supplies region and country names. Geometry is loaded locally, without a third-party map service.

Boundaries: Eurostat / GISCO, © EuroGeographics. The `01M` geometry is rendered without simplification. Replace the fake values in `outputs/mock_output.csv` to connect model output; see `outputs/README.md`.

## Region features and predictions

The website reads `outputs/mock_output.csv` directly through `frontend/data/mock_output.csv` (a symlink). It contains fake risk scores and predicted case counts for 2026–2027 and fake average temperatures for the years present in the CSV. No predictions or temperatures are generated in the browser. See `outputs/README.md` for the format.

Add a column to that CSV and a row definition to `frontend/region-features.js` to display more supplementary information. Historical cases still come from the processed ECDC CSV.

## Code guide

- `index.html`: page layout, logos, year selector, map, and permanent details column.
- `styles.css`: only styles used by the current interface, including mobile and prediction mode.
- `data.js`: reads and validates the two CSV files. No preprocessing or fake-value generation.
- `app.js`: map drawing, year changes, colors, rankings, region details, and navigation. Sections are labeled.
- `region-features.js`: the small list of supplementary fields displayed in the details panel.

For data changes, edit the CSVs. For an additional field, add its CSV column and a definition in `region-features.js`. The app matches values by year and NUTS3 ID.

Prediction case counts appear in the selected region details. Map colors and risk rankings depend only on the risk score.
