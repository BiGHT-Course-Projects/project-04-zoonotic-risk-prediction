# Scripts

Scripts are runnable entry points. Reusable implementation belongs under
`src/zoonotic_risk_prediction/`; scripts should remain thin wrappers that load
configuration and call that code.

Run every command from the repository root with `uv`.

## `preprocess_monthly.py`

Build NUTS-3 monthly targets and features for a prediction horizon:

```bash
uv run python scripts/preprocess_monthly.py end_year=2020 years=1 horizon_months=2
```

Configure source paths, feature selection and the target-imputation seed in
`configs/preprocessing/monthly.yaml`. See the
[preprocessing guide](../src/zoonotic_risk_prediction/preprocessing/README.md)
for feature alignment and output details.

Feature selection uses `environment`, `animal`, `density`, `gdp`, `population`,
and `urban_rural`. The regional human target preprocessor must be integrated
before running the full monthly pipeline.

## `create_dataset_subset.py`

Create a new Parquet dataset from an existing one, without rerunning
preprocessing or modifying the source:

```bash
uv run python scripts/create_dataset_subset.py \
  input=data/preprocessed/features_nuts3_2010-2026_h1_seed0_all.parquet \
  'years=[2018,2022,2023,2024,2025,2026]' \
  case_countries=true
```

Settings are defined in `configs/preprocessing/subset.yaml`. Use `years` alone
to retain selected target years, `case_countries=true` alone
to retain countries from their first positive-target year onwards, or both as
above. The country sets are calculated from the full input period **before**
filtering years. They use the first two characters of `nuts_id` and positive
targets in the preprocessed dataset; they do not recover unmapped source
reports. Zero-target rows for eligible countries are retained.

By default, the output goes into `data/preprocessed/`. Its name starts with the
input filename, followed by `_cumulative_case_countries` if that filter is
enabled and `_years-<year>-<year>...` if years are selected. Years are sorted.
For example, `source.parquet` with both filters and `years=[2022,2024]` becomes
`source_cumulative_case_countries_years-2022-2024.parquet`. Set `output_dir` to
change the directory, or `output=path/to/name.parquet` for an explicit path.
The output must not already exist.

**Forecasting caution:** the country filter includes a country in the same year
as its first positive target, potentially using future outcomes to select that
year's rows. Treat this as a descriptive subset, not a leakage-safe forecasting
cohort.

## Yearly POC preprocessing

Builds the retrospective yearly proof-of-concept feature dataset from annual
ECDC targets and monthly demographic, animal, and environmental features.

```bash
uv run python src/zoonotic_risk_prediction/yearly_poc/preprocess.py
```

The default configuration is `src/zoonotic_risk_prediction/yearly_poc/yearly_poc.yaml`. It writes:

```text
data/preprocessed/features_yearly_poc_2022-2025_all.parquet
```

The output must not already exist. To inspect available Hydra settings without
running preprocessing:

```bash
uv run python src/zoonotic_risk_prediction/yearly_poc/preprocess.py --help
```

The yearly POC averages features labelled with the target year; environment and
animal observations use the previous month. It is not a
leakage-safe prospective forecasting dataset.

## `train.py`

Runs one configured tabular training experiment:

```bash
uv run python scripts/train.py split=<split-name> model=<model-name>
```

The data configuration defaults to the monthly subset containing 2018, 2019
and 2022–2026 (excluding 2020–2021), and the split defaults to `temporal`.
The dataset must be created separately and contain non-null targets. A model
configuration is required unless a named experiment selects one. The named
yearly POC experiments explicitly select the yearly dataset.

To inspect the currently composed configuration:

```bash
uv run python scripts/train.py --help
```

### Current POC Runs

Run unweighted XGBoost on the yearly POC dataset:

```bash
uv run python scripts/train.py data=yearly_poc split=temporal_POC model=xgboost
```

Run weighted XGBoost with the named experiment:

```bash
uv run python scripts/train.py experiment=xgboost_yearly_poc
```

Run negative-binomial regression with the named experiment:

```bash
uv run python scripts/train.py experiment=negative_binomial_yearly_poc
```

Hydra creates a timestamped artifact directory at
`outputs/train/<date>/<time>/`. Each run includes its resolved Hydra
configuration, `model.joblib`, `feature_names.json`, `predictions.parquet`, and
`train.log`. See `outputs/README.md` for artifact details and
`src/zoonotic_risk_prediction/modeling/README.md` for the modeling contracts.

## `tune_xgboost.py`

Run a seeded Optuna TPE search for the weighted XGBoost regressor:

```bash
uv run python scripts/tune_xgboost.py experiment=xgboost_tuning
```

This preset runs 100 trials. Override the trial count with, for example,
`tuning.n_trials=10`. Without a named experiment, the default is 40 trials.

The default monthly subset must exist and contain non-null targets. Override
`data.input_path` if necessary. The default split trains before 2024, scores
2024 validation rows, and does not fit or score on the 2025-onward test rows.
The existing splitter requires a non-empty test partition.

Training uses logarithmic sample weights configured by
`training.weighting.enabled` and `training.weighting.alpha`. The objective
minimizes validation weighted MAE, with weights `(1 + actual) ** power`;
`tuning.evaluation_weight_power` controls that separate evaluation weighting.
Search ranges, seed, trial count, and XGBoost thread count are in
`configs/modeling/tuning/xgboost.yaml`. For example:

```bash
uv run python scripts/tune_xgboost.py data.input_path=data/preprocessed/my_data.parquet tuning.n_trials=10
```

Results are written to `outputs/tuning/<date>/<time>/`: `best_params.json`,
`trials.csv` (including secondary validation metrics), `study.db`, and the
resolved `config.yaml`. Each invocation starts a new study and refuses to
overwrite existing result files. The search does not save a final fitted model;
use the selected parameters in a normal training run before evaluating the
held-out test set.

### Quantile interval tuning

The same entry point can tune the 5%, 50%, and 95% quantile model:

```bash
uv run python scripts/tune_xgboost.py experiment=xgboost_quantile_tuning
```

This preset also runs 100 trials. The model and flag can alternatively be set
directly with `model=xgboost_quantile tuning.quantile=true`.

`tuning.quantile` defaults to `false`; use it together with the quantile model.
XGBoost fits `reg:quantileerror`, while Optuna minimizes the balanced 90%
interval score on validation, giving observed zero and positive rows equal
group weight by default (`tuning.positive_share=0.5`). Training sample weights
are separate and remain enabled by default. The objective scores the outer
interval, not the median. The quantile levels must be 0.05, 0.5 and 0.95.

`best_params.json` reports `best_balanced_interval_score`; `trials.csv` also
contains overall and group coverage, widths and interval scores, per-quantile
pinball loss, and crossing rates before endpoint ordering. Interval endpoints
are ordered for scoring, but crossings are not penalized separately. Weighted
training targets weighted rather than necessarily ordinary outcome quantiles.
The search uses the same training/validation split and does not score test rows.


## Predict from the page-two inputs

```bash
uv run python scripts/inference_ui.py payload.json
```

This loads the current saved weighted model and prints a JSON case estimate.
The input contains `observation_month`, `horizon` (1, 2 or 3), and the 28 numeric form
`features` in the units displayed on page two. `--run-dir` selects another
compatible saved run. The website uses the same function through
`POST /api/predict-location`, served by `scripts/serve_ui.py`. The matching model
is selected from `configs/modeling/ui_runs.yaml`; its three calendar inputs are
derived automatically, giving the supplied models their 31 features.

## Forecast from the page-three inputs

Start the same local server with `uv run python scripts/serve_ui.py`.
`POST /api/predict-forecast` accepts `scope` (`region`), `nuts_id`,
`observation_month` (YYYY-MM), `horizon` (1, 2 or 3), `current_human_count`, and
`human_count_lag_12`. It uses the matching public-feature row from the input
Parquet named by the saved model config, preserving training transforms and
overriding only the two case counts. `GET /api/forecast-options` lists the
available observation months and regions. This uses saved public features;
monthly data fetching is not connected. Reusable inference lives in
`models/forecast_prediction.py` and shares model loading/output handling with
`models/location_prediction.py`.

Country forecasts use `GET /api/forecast-template?country=IT&observation_month=2026-06`
to download an empty, dated template for every official NUTS3 region.
`POST /api/predict-country` accepts `country_code`, `observation_month`,
`horizon` (1, 2 or 3), and a `csv` string (up to 1 MB). Every regional case-count pair
is required. The server validates the full roster and date labels, joins the
matching public features, predicts all regions in one batch, and returns their
estimates and national sum. Comma/semicolon-separated UTF-8 CSVs are accepted.
Uploads are not persisted.

Models and verified feature tables for all three horizons are available locally.
Page three enables only horizons with both artifacts. For the saved-run
map, `prepare_ui_run.py FEATURE_TABLE POINT_RUN QUANTILE_RUN` verifies all exported
predictions against their weights before restoring monthly dates in UI copies.

`uv run python scripts/extend_ui_forecasts.py` extends those UI copies with the
saved h1/h2/h3 models from the available observation rows. It preserves original
training artifacts and derives the correct target-month annual case lag for each
horizon. Point predictions, quantiles and SHAP are saved together; future observed
targets remain null. With the current October 2026 origin, the last targets are
November 2026, December 2026 and January 2027. Missing October weather stays missing.
