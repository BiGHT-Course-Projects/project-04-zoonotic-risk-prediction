# West Nile Europe map

Run from the repository root:

```bash
uv run python scripts/serve_ui.py
```

Open http://127.0.0.1:4173/. The server binds to localhost only.
The official NUTS 2021 boundaries must be available at
`frontend/assets/NUTS_RG_01M_2021_4326_LEVL_3.geojson` (the existing symlink points to the local reference dataset).

## Training outputs

The first map displays **XGBoost** directly, with no training-run selector. It
uses the newest completed weighted XGBoost point run on
`features_nuts3_2010-2026_h1_seed0_all.parquet`. Until one exists, it keeps the
existing normal output `outputs/train/2026-12-12/19-07-39/predictions.parquet`.
Annual, quantile and unweighted runs do not replace a matching weighted run. No prediction copies or mock fallback are used.

Required columns: `nuts_id`, `year`. A `month` column enables monthly periods.
Monthly outputs default to their latest available month, in prediction mode.
Only one month's rows are sent to the browser at a time; the calendar loads other
months on demand. Separate **Year** and **Month** menus select the period; the
month menu includes only available months for the selected year. The mode button
switches between predictions and observed cases. Optional columns:

- `target`: observed count, used in Data mode for every available year.
- `prediction` or `predicted_cases`: expected case count for the selected period (decimals allowed; `predicted_cases` takes precedence).
- `partition`: train/test/validation label shown with predictions.

Prediction mode displays the XGBoost expected case counts. The controls contain
the model label, mode button, and separate year/month menus, with matching heights
and aligned bottom edges. Periods come from the actual output, including historical
train/test estimates; the UI does not invent future forecasts. Missing regions
remain “No data”. The legend labels are `0`, `1–4`, `5–9`, and `10+`.
Colors use the exact intervals `[0, 1)`, `[1, 5)`, `[5, 10)`, and `[10, ∞)`.
Values are not floored or rounded to choose a color. For example, 0.7 belongs
to the `0` color, 4.5 to `1–4`, and 10 to `10+`. Displayed predictions retain
their decimal values.

Search region details by NUTS code, name, or country. Selecting a result centers
the map. Map colors and rankings follow the selected period and mode.

The server exposes `/api/runs` with only the selected run and
`/api/run?id=DATE/TIME&year=YYYY&month=MM` for period data. It reads Parquet without loading the saved model. Static files
are served from `frontend/`.

Negative expected case counts are clipped to zero using the shared post-processing function. Raw saved predictions remain available for explanations.

## Prediction intervals

Prediction mode shows a **90% prediction interval** in the map's region hover
bubble and inside the selected region's prediction box, below its case estimate.
A clickable **ⓘ** expands an explanation of the percentiles, nominal coverage,
prediction versus confidence intervals, display rules, and the current model
mismatch. The explanation also supports keyboard and touch interaction.
On touch devices, tap a
region to read its interval in the details panel. These are the saved 5th and 95th percentiles from the newest
compatible **unweighted quantile model**, separate from the weighted point model.
The card labels this source explicitly; it is not a confidence interval for the
weighted model's mean and nominal coverage is not a calibration guarantee.

The server matches the data and split configuration, region, target period,
origin metadata, partition and observed target before attaching bounds. Missing,
non-finite or mismatched bounds are unavailable. Crossed endpoints are reordered
and negative bounds are clipped to zero using shared post-processing, including
for older saved runs. Raw saved quantiles remain unchanged.
Changing year/month updates the interval; observed-data mode hides it.

## SHAP features

The main map's region details show **Top 5 SHAP features** below the prediction
and interval. **This prediction** ranks the selected region/month's contributions
by absolute magnitude, displaying signed values: cyan **+** raises the estimate,
peach **−** lowers it relative to the model baseline. A region's top five can all
have the same sign. **Overall test set** shows the five largest mean absolute SHAP
values on the test partition. Both read saved artifacts from the same point run,
with feature labels, numeric magnitudes and relative bars. Values are in case-count
units, not percentages; the overall absolute averages have no direction. Neither
view establishes causality. Bars are relative to the largest magnitude in the chart.
Local SHAP explains the raw model output before any display floor at zero.

The server matches region, target/origin dates and partition, validates feature
names and finite values, and checks that all signed contributions plus the base
value reproduce the raw saved prediction before showing local values. Missing,
duplicate or mismatched explanations are unavailable. Period/region selection
updates the local ranking; observed-data mode hides the section. No model is
loaded or recomputed for the saved-run map.

## Page navigation

The shared selector contains **Europe map**, **Other location**, **Forecast
with your data**, and **Tutorial**. It stays above page-specific controls; the
model label, mode, and period controls belong to the Europe map view.
`navigation.js` handles switching pages independently of the prediction forms.
Both manual pages are independent of the selected training run.
The Tutorial page plays the three-step walkthrough from `assets/tutorial.mp4`
in a responsive 16:9 native video player, with playback, seeking, volume, and
fullscreen controls. The MP4 contains H.264 video and AAC audio and works as a
static asset, including on GitHub Pages. It loads on demand and pauses when users
switch pages. Replace the MP4 and `assets/tutorial-poster.jpg` to update the video.

## Other location prediction

Page two sends its 28 numeric inputs to `POST /api/predict-location` on the same
Python server. It uses the saved weighted XGBoost model from
`outputs/train/2026-12-12/23-22-19/`; it never trains a model or changes page one's
saved prediction outputs. Country and region text are display labels and stay
in the browser. The saved model was trained on European NUTS3 data.

The current model supports **one month ahead**. The other horizon options are
disabled and the backend rejects them. Current cases refer to the observation
month; historical cases refer to the forecast month one year earlier.

Enter original values in the units shown. The Python helper converts Celsius to
kelvin, mm/day to m/day, percent cloud cover to a fraction, and hPa to Pa. It
applies the training `log1p` transforms to population density and age-bin counts,
then orders all inputs using the saved `feature_names.json`. Animal inputs must
have consistent presence flags and observation-record counts. Missing, extra,
non-finite and invalid inputs are rejected rather than imputed.

The result is a case estimate from the saved model. Negative estimates are shown
as zero and labeled; the raw estimate is retained in the response. The count
model does not supply a risk classification. Editing or resetting inputs clears
the result and cancels in-flight requests. Prediction inputs are not saved.

The same helper can run without the website:

```bash
uv run python scripts/inference_ui.py payload.json
```

`payload.json` contains `observation_month` (YYYY-MM), `horizon` (1), and a
`features` object with all 28 numeric form inputs in their original units. The
optional `--run-dir` selects another compatible saved model folder containing
`model.joblib`, `feature_names.json`, and `.hydra/config.yaml`.

## Forecast with your data

This page calls `POST /api/predict-forecast` to run the saved weighted XGBoost
model from `outputs/train/2026-12-12/23-22-19/`. Select a **NUTS3 region** and an
observation month, enter current cases and the forecast month's case count one
year earlier, then click **Predict cases**. The result is calculated by the
model; no fixed preview or risk classification is shown.

The backend reads the public-feature table named by that model's saved config.
It selects the exact region, origin month and one-month-ahead target month,
replaces `current_human_count` and `human_count_lag_12` with your entries, and
preserves the other 26 features in their saved training units and column order.
The target column and geographic/date metadata are excluded from model inputs.
The source table, model and main-map outputs are never modified.

`GET /api/forecast-options` provides available observation months and region IDs.
The form labels the use of **saved public features**; monthly API refresh is not
connected. With the supplied table, observations run from December 2009 through
October 2026, with predictions one month later. Unsupported dates/regions,
duplicate feature rows and invalid case counts produce an explicit error.
Two- and three-month horizons are disabled until suitable models and features exist.

For **Whole country**, choose the country and observation month, then click
**Download blank CSV**. The template contains every official NUTS3 region from
the full NUTS 2021 reference, including overseas regions, with country/region
identifiers and observation, forecast, and historical month labels already filled.
Fill only `current_human_count` and `human_count_lag_12` for every row. Enter an
explicit `0` for no cases; keep the other columns and dates unchanged. Upload the
completed CSV and click **Predict whole country**. Comma/semicolon separators,
UTF-8 accents and a UTF-8 BOM are supported; the upload limit is 1 MB.

The server rejects missing/duplicate/foreign regions, blank or invalid counts,
wrong country/date labels, and missing public-feature coverage. It makes one
batch prediction for all regions and sums their non-negative displayed estimates
for the country total. The page shows the total and a regional results table,
and offers **Download predictions CSV**. Uploaded inputs/results also become
available in the NUTS3 forecast map/editor. No country total is substituted for
regional inputs. Regional entries are the source for country totals, isolated by
observation month. Editing a NUTS3 count immediately updates the parent country's
reported sum and invalidates its old forecast. Recalculation builds a fresh CSV
from the current regional entries, so an older uploaded CSV cannot overwrite edits.
When every regional forecast is current, the country prediction is their sum.
A new upload replaces regional inputs only after successful backend validation.
Clearing a country's data clears that month's entries for its regions too.

`GET /api/forecast-template?country=IT&observation_month=2026-06` downloads the
blank template. `POST /api/predict-country` accepts `country_code`,
`observation_month`, `horizon: 1`, and the completed CSV as the `csv` string.
CSV contents stay in memory and are not written to the dataset or disk.

Drafts and calculated results stay in this browser tab, independently for each
area and observation month. Clicking Predict sends the selected case counts to
the local server, which does not persist them. Editing inputs, clearing a draft,
or changing the selected month/area cancels pending requests; stale responses
cannot restore an outdated result. Switching back to an unchanged draft restores
its result without another inference request. Reloading clears drafts/results.

NUTS3 colors use the first map's exclusive upper cutoffs: 1, 5, and 10.
Country cutoffs remain **10×** the regional cutoffs: `[0, 10)`, `[10, 50)`,
`[50, 100)`, and `[100, ∞)`, labeled `0–9`, `10–49`, `50–99`, and `100+`.
Country colors use summed counts, with no averaging or
normalization. The legend switches with the geographic scope. Partial national
sums and count coverage appear in details; country colors require a count for
every NUTS3 region, so missing regions are never silently counted as zero.
These are display classes for case counts. A separate outline marks areas with
a current calculated prediction. The map uses
detailed NUTS boundaries and supports keyboard selection, panning and zooming.
Country boundaries can be regenerated with:

```bash
uv run python frontend/tools/prepare_country_boundaries.py
```

## Frontend development checks

Shared typography, layout, and navigation live in `styles.css`; map-specific
styles are split between `map.css` (geometry and legend), `map-controls.css`
(period and mode controls), `region-panel.css` (region details, intervals, SHAP
and search), and `map-loading.css` (startup and loading states). The location form
lives in `location.css`, area selection and case entry in `forecast.css`, and the
tutorial player in `video.css`.
Each file keeps its responsive rules together, with one base definition per
selector instead of successive overrides. The location form uses display units, converted by its prediction helper; the
forecast page uses the feature table’s existing training units.

Browser scripts use native ES modules with explicit imports. `app.js` keeps the
Europe map's state and period selection private; `map-loader.js` draws regions,
`map-navigation.js` handles pan/zoom/centering, `region-search.js` handles search,
and `region-panel.js` renders the selected region. Shared map settings live in
`map-config.js`, and both maps use the projection in `map-geometry.js`.
Observed counts are normalized from the API's `target` field to `observed` in UI state.

`assets/map-data.json.gz` contains only region IDs, labels and country names.
Detailed geometry comes from the NUTS GeoJSON and is projected in the browser;
there are no duplicate precomputed paths or mock prediction CSVs. Regenerate the
label asset from the shared NUTS reference with:

```bash
uv run python frontend/tools/prepare_map.py
```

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
