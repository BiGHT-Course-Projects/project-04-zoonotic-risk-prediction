# West Nile Europe map

Run from the repository root:

```bash
uv run python scripts/serve_ui.py
```

Open http://127.0.0.1:4173/. The server binds to localhost only.
The official NUTS 2021 boundaries must be available at
`frontend/assets/NUTS_RG_01M_2021_4326_LEVL_3.geojson` (the existing symlink points to the local reference dataset).

## Training outputs

The run selector lists `outputs/train/DATE/TIME/predictions.parquet`, newest first.
Reload to discover newly completed runs. The model name comes from the run's
`.hydra/config.yaml`. No prediction copies or mock fallback are used.

Required columns: `nuts_id`, `year`. Optional columns:

- `target`: observed count, used in Data mode for every available year.
- `prediction` or `predicted_cases`: expected annual case count (decimals allowed; `predicted_cases` takes precedence).
- `risk_score`: numeric risk score between 0 and 1.
- `partition`: train/test/validation label shown with predictions.

Prediction mode offers Risk and Expected cases. A metric without values in the
selected year is disabled. Years come from the actual output, including historical
train/test estimates; the UI does not invent future forecasts. Missing regions
remain “No data”. Risk classes use thresholds 0.35 and 0.64; expected cases use
0–0.5, >0.5–5, >5–20, >20–50, >50. Risk is never fabricated from case counts.

Search region details by NUTS code, name, or country. Selecting a result centers
the map. Map colors and rankings follow the active metric.

The server exposes `/api/runs` and `/api/run?id=DATE/TIME`; only discovered runs
can be selected. It reads Parquet without loading the saved model. Static files
are served from `frontend/`.

Negative expected case counts are displayed as zero in the UI only. Saved training outputs and model evaluation values are unchanged.

## Page navigation

The shared selector contains **Europe map**, **Other location**, and **Forecast
with your data**. It stays above page-specific controls; the training run,
model, metric, mode, and year controls belong to the Europe map view.
`navigation.js` handles switching pages independently of the location prototype.
Both manual pages are independent of the selected training run.

## Other location preview

The **Other location** view is a standalone form prototype, available even while
the map is loading or its training data is unavailable. It includes required
inputs for all 28 final features, grouped into case history, climate,
environment, population, and bird/mosquito observations, plus location, observation
month, and a 1–3 month horizon. All feature groups are visible. Every field must
contain a valid value before the demo result can be shown; empty selections and
whitespace-only location names are rejected. Numeric placeholders are examples,
not defaults, and zero remains a valid value where allowed by the field.
For every bird and mosquito species, selecting **Not observed** sets the record
count to zero and makes it read-only. Selecting **Observed** requires a positive
integer count. Switching back to **Observed** clears the automatic zero; resetting
the form restores the initial unselected status and empty, read-only count.

**Preview prediction** displays a fixed, explicitly labeled demo of 12 cases
and moderate risk. Inputs do not affect these illustrative values. Editing any
input clears the result; **Clear inputs** resets the form. No model is loaded,
no data is submitted, and nothing is saved. Friendly input units have no model
conversion or imputation wired up yet. The existing map still reads real saved
training outputs independently.

## Forecast with your data

The forecast page explains the intended monthly API refresh of public weather,
population, and animal observations, with an explicit demo notice: neither the
monthly refresh nor inference is connected yet. Only aggregated case counts are
entered here. `current_human_count` refers to the observation/origin month.
`human_count_lag_12` refers to **the forecast/target month one year earlier**.
For example, observing June 2026 and forecasting July 2026 requires current cases
for June 2026 and historical cases for July 2025. The **Months ahead** control
sits beside the observation month and applies to every country and region.
Switching areas, scopes, months, or clearing an area's inputs never resets it.
Changing the horizon switches each area's historical count to the matching
comparison period, retaining separately entered values for other horizons.
Current-month counts remain unchanged. The shared observation-month selector
controls the entire map and editor. Choose a month before entering case data;
each area has a separate draft for each month, and changing months restores that
month's values. Completion counts reflect the active month, scope, and horizon.

The period definitions and 28 input names were checked against the supplied
`features_nuts3_2010-2026_h1_seed0_all.parquet`. `nuts_id`, `year`, `month`,
`origin_year`, and `origin_month` are identifiers/time metadata; `target` is the
training label, never a user feature. The fixture in `tests/model-features.json`
contains column names only, with no surveillance records. The supplied file
supports a one-month horizon at NUTS3 level; national aggregation and the 2–3
month options remain UI prototypes pending the appropriate model artifacts.

Users choose **Whole country** or **NUTS3 region**, then select an area on the map
or in the equivalent dropdown. Both views use the same detailed 1:1 million
NUTS 2021 boundaries, shared download cache, and Mercator path projection.
Forecast regions use the unsimplified GeoJSON directly. Country polygons are
dissolved from those same detailed regions, preserving coastlines and removing
internal regional borders. This does not perform model aggregation.

The generated country asset can be rebuilt when the source boundaries change:

```bash
uv run python frontend/tools/prepare_country_boundaries.py
```

This writes `assets/country-boundaries-01m.geojson.gz` without simplifying the
geometry. It does not modify the source or the compact metadata file. Keyboard
focus follows the actual geographic boundary instead of drawing a bounding box.
The generated asset is about 3.5 MB and has a dedicated 4 MB pre-commit size
limit; the repository's standard 500 KB limit still applies to all other files.

Draft values remain in memory for each area, scope, and observation month when switching selections.
They are not sent, saved to local storage, or added to the public map. Completed
entries are counted only for the active month and geographic scope. Clearing
an area removes only that month's draft, preserving other months and areas.
The map colors entered reported counts using the same case-count thresholds and
palette as the Europe map, shared through `map-scale.js` and CSS variables.
Missing counts stay dark; a reported zero has its own color. Selection and hover
change the border rather than the fill, preserving the meaning of the colors.
The legend describes reported cases, not modeled risk; no risk score is inferred
from surveillance counts.
Valid entries can show an explicitly illustrative forecast preview, using fixed
values independent of the submitted counts. Previews remain in this tab's memory
for each area, observation month, and horizon. Switching selections restores
the existing result without another submission, and outlined areas retain their
"Forecast preview saved" status on the map. Changing current cases invalidates
all horizons for that area and observation month; changing a historical count
invalidates only its horizon. Clearing a month's draft also removes its results.
Other areas and months are unaffected. Reloading the page clears these tab-local
drafts and previews. Backend validation and the model's
final geographic/data contracts remain part of the future integration.

## Frontend development checks

Shared typography, layout, and navigation live in `styles.css`; map-specific
styles live in `map.css`, the location form lives in `location.css`, and area
selection plus case-entry styles live in `forecast.css`.
Each file keeps its responsive rules together, with one base definition per
selector instead of successive overrides. The form still uses display units;
model input conversion remains part of the future integration.

From `frontend/`, install development tools and run the checks:

```bash
npm ci
npx playwright install chromium
npm run format:check
npm test
```

Use `npm run format` to apply the shared formatting rules. An existing Chrome
installation can be used with `PLAYWRIGHT_CHANNEL=chrome npm test`.

The browser suite runs at desktop and mobile widths. It covers stable navigation,
required fields, numeric bounds, animal status/count consistency, reset behavior,
keyboard focus, and the form working without training data. Tests use small
fixture responses and a temporary static server on port 4185, so no real datasets
or saved models are required. GitHub Actions runs these checks separately from
the Python pipeline tests.
