# Preprocessing

This package transforms raw target and feature sources into tabular datasets
for model training. The NUTS-3 monthly pipeline is run with:

```bash
uv run python scripts/preprocess_monthly.py
```

The monthly script uses `targets.py` for regional human targets. The separate
`human_cases.py` module retains the older country-level implementation.

See the [script guide](../../../scripts/README.md) for commands and
[configuration guide](../../../configs/README.md) for source paths and Hydra
overrides.

## Modules

| Module | Responsibility |
| --- | --- |
| `demographics.py` | Preprocesses population density, GDP, age-group population, and urban-rural features. |
| `animal.py` | Converts selected GBIF bird and mosquito occurrence records into lagged regional features. |
| `environment.py` | Converts ERA5 monthly environmental data into regional monthly features. |
| `combine.py` | Selects preprocessors, validates their keys, joins features to targets, and writes Parquet datasets. |
| `human_cases.py` | Prepares monthly country targets and human case history features. |
| `targets.py` | Prepares monthly NUTS-3 targets and human case history. |

## Monthly country targets

`human_cases.preprocess_targets(source, end_year, years)` reads the monthly
CSV and returns `country_id | year | month | target`. It uses the reporting
country, maps country codes to NUTS conventions, excludes `CH` and `UK`, and
retains only countries in the NUTS 2021 reference. Rows for each country-month
are summed; each `<5` report is independently replaced with 2 or 3, each with
equal probability. The random seed defaults to 0 and can be set with
`target_seed` for reproducible runs. Absent country-months are filled with zero,
including months in partially represented years. The resulting targets are
integer counts, but the replacements are estimates rather than observed counts.

## Human case history features

`preprocess_human_cases(source, end_year, years, horizon_months, target_seed=0)`
returns the monthly country targets together with two features, keyed by target
month. `current_country_cases` is the case count at the prediction origin, and
`same_month_last_year_cases` is the count 12 months before the target. The
latter is null for horizons above 12 months, because that month falls after the
prediction origin.

The function loads the earlier years needed for those features before selecting
the requested target years. History before the first year in the target CSV is
null; absent months within its years use the target preprocessor's zero-fill
rule. Requested target years must be within the source's first and last reporting
years. The same seeded 2/3 replacements are used for targets and their history.

## Regional environmental features

`preprocess_environment(source, end_year, years)` returns monthly NUTS-3
means for the ten ERA5 variables. Each row uses observations from the
previous month, including the preceding December when available. Grid points
are weighted equally within each region, and values retain their source units.
Rows missing any selected variable are removed before regional averaging.

Regions without a mapped point over the requested period use the nearest
mapped point. This fallback is not calculated separately for each month, so
individual months can remain missing and assignments can depend on the period.

## Regional demographic features

The regional preprocessors return population density, GDP per capita, population
in three age groups, and urban-rural classification by NUTS-3 region and month.
Dynamic features use the most recent available observation strictly before the
feature year for the same region and feature, repeated across its months.
Source years before 2008 are ignored because the historical NUTS edition schedule
starts in 2008. A region with no earlier value has no feature row. There is no
maximum age for a carried-forward value. Density and age-group populations use
`log1p`; GDP per capita is in euros per inhabitant. Urban-rural classification
uses the static NUTS 2021 categories.

Historical source values are converted to NUTS 2021 where supported; NUTS 2024
codes are retained unchanged and are not mapped to different 2021 codes.
Coverage and publication timing can affect availability. The yearly POC uses
these shared preprocessors, so rebuilding it uses the latest-value rule too.

## Regional animal features

`preprocess_animal(source, end_year, years)` returns a complete NUTS-3
region-month panel. For each species, it reports the number of retained GBIF
observation records and a binary indicator of whether any were observed. A zero
means no retained observation, not biological absence. Each target month uses
records from the previous month, including December for January.

## NUTS-3 monthly combination

Run the monthly preprocessing pipeline with:

```bash
uv run python scripts/preprocess_monthly.py end_year=2020 years=1 horizon_months=1
```

The target years, `horizon_months`, `target_seed`, `feature_lags`, feature
selection, and source paths are configured in `configs/preprocessing/monthly.yaml`.
`targets.preprocess_targets` reads `final_targets.csv`, maps locations to NUTS
2021, and creates a complete NUTS-3 target-month panel. Switzerland, the UK and
Kosovo are excluded. Each `<5` entry is independently replaced with a seeded
draw of 2 or 3. Missing region-months are assumed zero from January 2010 through
the latest reporting month; values outside that period remain null. Unresolved,
ambiguous and one-to-many locations are logged and excluded, so zero-filled
totals may underestimate cases.

`current_human_count` is the count at the prediction origin (T-h).
Additional lags are measured from target month T: `feature_lags: [12]` adds
`human_count_lag_12` for T-12. A lag shorter than the horizon is null to avoid
using information after the prediction origin. The target is the count in T.
Environment and animal observations have a one-month baseline lag; demographic
features use preceding years. Their rows are shifted by `horizon_months - 1`
before joining on region and target month. The combiner loads earlier feature
years where needed. Human-case lags are already aligned and are not shifted again.

The Parquet output includes the target date (`year`, `month`) and prediction
origin (`origin_year`, `origin_month`). Treat all four date columns and
`nuts_id` as metadata when configuring the model. Rows with null targets or no
available human or selected feature values are removed; individual missing
features are preserved. The output name records the period, horizon, seed and
selection.

## Yearly POC Flow

```text
zoonotic_risk_prediction.yearly_poc.preprocess: main(cfg)
    |
    +-> preprocess_targets(...)
    |       annual ECDC files -> NUTS-3 year-level target rows
    |
    +-> preprocess_density(...)      |
    +-> preprocess_gdp(...)          |
    +-> preprocess_population(...)   |-> monthly NUTS-3 feature rows
    +-> preprocess_urban_rural(...)  |
    +-> preprocess_animal(...)       |
    +-> preprocess_environment(...)  |
    |
    v
combine_yearly_poc_to_parquet(...)
    -> select_features(...)
    -> combine_yearly_poc_features(...)
        -> _annual_mean(...) for each monthly feature table
        -> left-join annual features onto target rows by nuts_id and year
        -> _remove_rows_without_features(...)
    -> write_parquet(...)
    |
    v
data/preprocessed/features_yearly_poc_<period>_<features>.parquet
```

## Yearly POC Contract

The yearly POC combines annual targets with selected monthly features. Monthly
feature values are averaged within each `nuts_id` and labelled target year,
then left-joined to the target table. Environment and animal rows already use
the previous month's observations. The resulting dataset contains:

```text
nuts_id | year | target | <numeric feature columns>
```

It is written by default to:

```text
data/preprocessed/features_yearly_poc_2022-2025_all.parquet
```

Rows with no value for every selected feature are removed. Individual missing
feature values are preserved for models that can handle them; model-specific
handling is configured in the [modeling pipeline](../modeling/README.md).

The POC averages same-year features and is therefore retrospective. It is not a
leakage-safe prospective forecasting dataset.

## Geographic and Target Assumptions

Monthly and yearly POC outputs use NUTS-3 identifiers. Historical demographic data may require conversion between NUTS editions; see the
[geographic utilities](../geo/README.md). Switzerland and the United Kingdom
are excluded from ECDC NUTS-3 target zero-filling because the source does not
provide surveillance coverage at that level. See the [data guide](../../../data/README.md)
for source setup and provenance.

## Adding a Preprocessor

1. Implement a function with the `Preprocessor` signature in `combine.py`:
   `function(source_path, end_year, years) -> polars.DataFrame`.
2. Return a frame with unique, non-null `nuts_id`, `year`, and `month` keys and
   one or more numeric feature columns.
3. Register the function in `scripts/preprocess_monthly.py`.
4. Add its source path to `configs/preprocessing/monthly.yaml` and write
   focused tests.

Monthly features should follow the one-month baseline used by the combiner.
