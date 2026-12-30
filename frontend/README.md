# West Nile Europe map

Run from the repository root:

```bash
uv run python scripts/serve_ui.py
```

Open http://127.0.0.1:4173/. The server binds to localhost only.
The official NUTS 2021 boundaries must be available at
`frontend/assets/NUTS_RG_01M_2021_4326_LEVL_3.geojson` (the existing symlink points to the local reference dataset).

## Training outputs

The first map displays **XGBoost** directly. `configs/modeling/ui_runs.yaml`
explicitly pairs the supplied weighted point and quantile runs for horizons
1, 2 and 3. The **Months ahead** menu switches between verified monthly outputs.
Horizons whose monthly dates cannot yet be verified are disabled. All three
horizons are prepared locally. Switching horizons retains the selected target
month when it exists in the new run.
The original downloaded files are preserved under ignored `outputs/train/ui_imports/`.
When no prepared catalog runs exist, the previous weighted h1 selection remains
available for older local installations.

These exports omit month and origin dates. To restore them, run:

```bash
uv run python scripts/prepare_ui_run.py FEATURE_TABLE POINT_RUN QUANTILE_RUN
```

The script checks row identities/order and reproduces every point and quantile
prediction before writing separate `ui_predictions.parquet` and `ui_shap_values.parquet`
copies. It leaves the original exports unchanged. The h1 table was recovered by
filtering the existing full h1 dataset to the run's selected years; all 234,311
point predictions and three quantiles reproduced exactly. The h2/h3 feature
tables were recovered using the preprocessing code's additional one-/two-month
shift of baseline features; target counts and target-relative lag-12 counts stay
on their target dates. The missing 2009 boundary months were rebuilt with the
existing raw animal and demographic preprocessors. Weather is missing there
because the local ERA5 file starts in January 2010. Every point prediction and
all three quantiles were verified for each horizon before enabling it. Recovery
artifacts and provenance are under `outputs/train/ui_imports/recovery/`.
An unchanged h1 table cannot be substituted for h2 or h3.

To extend the map beyond the last saved target month, run:

```bash
uv run python scripts/extend_ui_forecasts.py
```

This uses the existing h1 observation rows with each horizon's own point and
quantile weights. Origin-month inputs stay fixed, while target dates and
target-relative annual case history are recomputed. The latest prepared origin
is October 2026: h1 reaches November 2026, h2 December 2026, and h3 January 2027.
The h3 run also gains December from September inputs. October weather inputs
are missing in the supplied data and stay missing, following training behavior.
No future weather or case counts are invented.

Generated rows have a `forecast` label and null observed targets. Their intervals
and local SHAP are generated from the same inputs. The original exports, models,
evaluation metrics and feature datasets are preserved; only UI copies are extended.
`ui_features.parquet` supplies matching population and page-three inputs. The
calendar exposes the new target months, disables observed-data mode where counts
are unknown, and shows the forecast origin in region details. Rerunning the
extension replaces generated forecasts without duplicating them. Run it after
`prepare_ui_run.py` if rebuilding monthly UI copies.

Required columns: `nuts_id`, `year`. A `month` column enables monthly periods.
Monthly outputs default to their latest available month, in prediction mode.
The local server sends one month's rows at a time; the calendar loads other
months on demand. The GitHub Pages version downloads and caches snapshots by
year and horizon, then selects the requested month in the browser. Separate
**Year** and **Month** menus select the period; the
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

The server exposes `/api/runs` with verified runs and horizon availability, and
`/api/run?id=DATE/TIME&year=YYYY&month=MM` for period data. It reads Parquet without loading the saved model. Static files
are served from `frontend/`.

Negative expected case counts are clipped to zero using the shared post-processing function. Raw saved predictions remain available for explanations.

## Population comparison

The region's case-count box shows predicted or reported **cases per 100,000
residents** for the selected period. The estimated population is inside the ⓘ
details beside that rate. Population
is recovered from the selected run's feature table by reversing `log1p` with
`expm1` for each of `population_less_15y`, `population_15_64y`, and
`population_over_65y`, then adding the three age groups. The rate is
`displayed cases / population * 100000`; calculations use unrounded values.
The clickable ⓘ also explains the age groups and rate formula.
It explains that high/low interpretation requires comparison with the region's
usual rate for the same month. No historical
benchmark or validated high/low risk categories are calculated by this panel.

Feature rows must match the region and all available target/origin date keys.
Missing, invalid or duplicate population rows are unavailable rather than treated
as zero. A zero population cannot produce a rate. The population values are saved
demographic estimates, not a fresh population lookup. The map still works when
the feature table is absent, with the comparison marked unavailable.

## Prediction intervals

Prediction mode shows a **90% prediction interval** in the map's region hover
bubble and inside the selected region's prediction box, below its case estimate.
A clickable **ⓘ** expands an explanation of the percentiles, nominal coverage,
prediction versus confidence intervals, display rules, and the separate model
objectives. The explanation also supports keyboard and touch interaction.
On touch devices, tap a
region to read its interval in the details panel. These are the saved 5th and 95th
percentiles from the explicitly paired **weighted quantile model** for the same
horizon, data and split, separate from the weighted point model.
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
`shared/navigation.js` handles switching pages independently of the prediction forms.
Both manual pages are independent of the selected training run.
The Tutorial page plays the three-step walkthrough from `assets/tutorial.mp4`
in a responsive 16:9 native video player, with playback, seeking, volume, and
fullscreen controls. The MP4 contains H.264 video and AAC audio. It loads on
demand and pauses when users switch pages. Replace the MP4 and
`assets/tutorial-poster.jpg` to update the video. The map-only GitHub Pages build
does not include the tutorial.

## Other location prediction

Page two sends its 28 numeric inputs to `POST /api/predict-location` on the same
Python server. It selects the saved weighted XGBoost point model for the chosen
horizon from `configs/modeling/ui_runs.yaml`; it never trains a model or changes page one's
saved prediction outputs. Country and region text are display labels and stay
in the browser. The saved model was trained on European NUTS3 data.

The supplied models support **1, 2 or 3 months ahead**. The backend derives the
three extra calendar features (`month`, `origin_year`, `origin_month`) from the
selected observation month and horizon, giving the models their 31 inputs.
Current cases refer to the observation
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

`payload.json` contains `observation_month` (YYYY-MM), `horizon` (1, 2 or 3), and a
`features` object with all 28 numeric form inputs in their original units. The
optional `--run-dir` selects another compatible saved model folder containing
`model.joblib`, `feature_names.json`, and `.hydra/config.yaml`.

## Forecast with your data

This page calls `POST /api/predict-forecast` to run the saved weighted XGBoost
point model for the selected horizon from `configs/modeling/ui_runs.yaml`.
Select a **NUTS3 region** and an
observation month, enter current cases and the forecast month's case count one
year earlier, then click **Predict cases**. The result is calculated by the
model; no fixed preview or risk classification is shown.

The observation-month dropdown lists only months with saved public features,
grouped by year with the latest first. Changing horizons keeps the selected
month when it is available; otherwise, select a month from the new list.

The backend reads the public-feature table named by that model's saved config.
It selects the exact region, origin month and target month for that horizon,
replaces `current_human_count` and `human_count_lag_12` with your entries, and
preserves all other model features in their saved training units and column order,
including the three calendar features expected by the supplied models.
The observed target and geographic identifier are excluded from model inputs.
The source table, model and main-map outputs are never modified.

`GET /api/forecast-options?horizon=1` provides available observation months,
region IDs and horizons with both a model and a local feature table.
The form labels the use of **saved public features**; monthly API refresh is not
connected. Dates come from the selected model's feature table. Unsupported dates/regions,
duplicate feature rows and invalid case counts produce an explicit error.
All three horizons have a verified feature table locally at the paths named in
`.hydra/config.yaml`; installations missing a horizon's table disable that option.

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
regional inputs. Switching to NUTS3 selects a region of the current country and
shows its imported counts and prediction immediately. Returning to Whole country
selects that region's parent country; the previously selected region is remembered.
Importing another horizon retains the existing horizons' predictions when current
case counts are unchanged. Changed current counts invalidate those older predictions.
Regional entries are the source for country totals, isolated by
observation month. Editing a NUTS3 count immediately updates the parent country's
reported sum and invalidates its old forecast. Recalculation builds a fresh CSV
from the current regional entries, so an older uploaded CSV cannot overwrite edits.
When every regional forecast is current, the country prediction is their sum.
A new upload replaces regional inputs only after successful backend validation.
Clearing a country's data clears that month's entries for its regions too.

`GET /api/forecast-template?country=IT&observation_month=2026-06&horizon=1` downloads the
blank template. `POST /api/predict-country` accepts `country_code`,
`observation_month`, `horizon` (1, 2 or 3 when available), and the completed CSV as the `csv` string.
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
Country colors use summed predictions, with no averaging or normalization. The
map shows predictions only. Missing or invalidated forecasts are gray; reported
counts remain available in the editor. After a country prediction, use **View
NUTS3 regions on map** to inspect regional predictions and edit their inputs.
Individual region forecasts and manual location predictions show their top five
SHAP contributions where available. These explain the raw model estimate, before
any zero clipping, and do not establish causality. The map uses detailed NUTS
boundaries and supports keyboard selection, panning and zooming.

Manual location predictions and individual NUTS3 forecasts also show the 90%
prediction interval when the paired quantile model and matching features are
available. For a country upload, intervals belong to the individual regional
predictions; no country-total interval is calculated. The bounds come from a
separate model, so the point prediction can lie outside them.
Country boundaries can be regenerated with:

```bash
uv run python frontend/tools/prepare_country_boundaries.py
```

## Frontend development checks

The frontend is organized by feature:

- `map/`: the Europe map, its controls, and the selected-region panel.
- `forecast/`: forecasts using historical data and the shared forecast periods.
- `location/`: the manual prediction form.
- `shared/`: common data, navigation, presentation helpers, and base styles.
- `tutorial/`: tutorial styling; `assets/`, `tests/`, and `tools/` hold data and development resources.

Shared typography, layout, and navigation live in `shared/styles.css`; map-specific
styles are split between `map/map.css` (geometry and legend), `map/map-controls.css`
(period and mode controls), `map/region-panel.css` (region details, intervals, SHAP
and search), and `map/map-loading.css` (startup and loading states). The location form
lives in `location/location.css`, area selection and case entry in `forecast/forecast.css`, and the
tutorial player in `tutorial/video.css`.
Each file keeps its responsive rules together, with one base definition per
selector instead of successive overrides. The location form uses display units, converted by its prediction helper; the
forecast page uses the feature table’s existing training units.

Browser scripts use native ES modules with explicit imports. `map/app.js` keeps the
Europe map's state and period selection private; `map/map-loader.js` draws regions,
`map/map-navigation.js` handles pan/zoom/centering, `map/region-search.js` handles search,
and `map/region-panel.js` renders the selected region. `forecast/forecast.js` handles the
forecast page's controls and requests; `forecast/forecast-drafts.js` contains the shared
validation, country aggregation, CSV serialization, and response checks for in-memory regional drafts.
`location/location-preview.js` builds and submits the manual form. Shared map settings
live in `map/map-config.js`, and both maps use the projection and zoom calculations
in `map/map-geometry.js`. `shared/data.js` caches map downloads and handles API responses
and read timeouts; `shared/ui.js` contains shared presentation helpers, including SHAP
labels and bars.
Observed counts are normalized from the API's `target` field to `observed` in UI state.

Both maps support keyboard selection: focus a map, use the arrow keys to move
between areas, then press Enter or Space. The Europe map also supports searching
by region name or NUTS code, touch dragging, and two-finger pinch zoom.
The compressed map assets require browser support
for the standard `DecompressionStream` API; without it, the map cannot load.

`assets/map-data.json.gz` contains only region IDs, labels and country names.
The full local website projects the detailed NUTS GeoJSON in the browser. The
Pages version uses separate simplified boundaries, with precomputed paths for
phones. Regenerate the label asset from the shared NUTS reference with:

```bash
uv run python frontend/tools/prepare_map.py
```

The frontend development checks require Node.js 24 or newer. From `frontend/`,
install development tools and run the checks:

```bash
npm ci
npx playwright install chromium
npm run format:check
npm run lint
npm test
```

Use `npm run format` to apply the shared formatting rules. An existing Chrome
installation can be used with `PLAYWRIGHT_CHANNEL=chrome npm test`.

The browser suite runs at desktop and mobile widths. It covers stable navigation,
required fields, numeric bounds, animal status/count consistency, reset behavior,
keyboard navigation, timeout recovery, draft validation, and forms working without training data. Tests use small
fixture responses and a temporary static server on port 4185, so no real datasets
or saved models are required. GitHub Actions runs these checks separately from
the Python pipeline tests.

### GitHub Pages map

The Pages build publishes the Europe map only, using saved snapshots; it does not
run predictions or support the other views. To refresh its data on a machine with
the configured runs and NUTS boundaries, run `./.venv/bin/python scripts/pages.py export` from the repository root and commit `frontend/assets/pages/`. To preview,
run `python scripts/pages.py build /tmp/wnv-pages` and serve that directory with
`python -m http.server --directory /tmp/wnv-pages 8000`.

The Pages map uses simplified NUTS boundaries to reduce loading and drawing time,
with a lighter version for phones. Shared edges are simplified together; all
regions and island components are retained, though the shapes are approximate.
Phone paths are projected in advance to reduce downloads and browser work. To regenerate these assets, run
`./.venv/bin/python scripts/pages.py boundaries`.
The full local website continues to use the detailed boundaries.

After committing and pushing these files, select **GitHub Actions** as the Pages
source in the repository settings. The Pages workflow runs on pushes to `main`
(or can be started manually). The snapshots include derived data; review
`data/DATASET_LICENSE.md` and `data/data-provenance.md` before publishing, including
the non-commercial restrictions and attribution requirements of the GBIF data.
