# Preprocessing

This package transforms raw target and feature sources into tabular datasets
for model training. The yearly proof of concept is run with:

```bash
uv run python scripts/preprocess_yearly_poc.py
```

See the [script guide](../../../scripts/README.md) for commands and
[configuration guide](../../../configs/README.md) for source paths and Hydra
overrides.

## Modules

| Module | Responsibility |
| --- | --- |
| `targets_yearly.py` | Loads and harmonizes annual ECDC human WNV case counts to NUTS-3 targets. |
| `demographics.py` | Preprocesses population density, GDP, age-group population, and urban-rural features. |
| `animal.py` | Converts selected GBIF bird and mosquito occurrence records into lagged regional features. |
| `environment.py` | Converts ERA5 monthly environmental data into regional monthly features. |
| `combine.py` | Selects preprocessors, validates their keys, joins features to targets, and writes Parquet datasets. |

## Yearly POC Flow

```text
scripts/preprocess_yearly_poc.py: main(cfg)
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
feature values are averaged within each `nuts_id` and `year`, then left-joined
to the target table. The resulting dataset contains:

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

Feature data are aligned to NUTS-3 identifiers. Historical demographic data
may require conversion between NUTS editions; see the
[geographic utilities](../geo/README.md). Switzerland and the United Kingdom
are excluded from ECDC NUTS-3 target zero-filling because the source does not
provide surveillance coverage at that level. See the [data guide](../../../data/README.md)
for source setup and provenance.

## Adding a Preprocessor

1. Implement a function with the `Preprocessor` signature in `combine.py`:
   `function(source_path, end_year, years) -> polars.DataFrame`.
2. Return a frame with unique, non-null `nuts_id`, `year`, and `month` keys and
   one or more numeric feature columns.
3. Register the function in `_preprocessors()` in
   `scripts/preprocess_yearly_poc.py`.
4. Add its source path to `configs/preprocessing/yearly_poc.yaml` and write
   focused tests.

For the yearly output, the preprocessor's monthly values are averaged over the
available months in each region-year.
