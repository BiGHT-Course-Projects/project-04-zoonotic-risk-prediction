# Preprocessing

This package transforms raw target and feature sources into tabular datasets
for model training. The country-month pipeline is run with:

```bash
uv run python scripts/preprocess_monthly.py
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
| `human_cases.py` | Prepares monthly country targets and human case history features. |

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

## Country-level environmental features

`preprocess_environment(source, end_year, years)` produces regional means with
a one-month lag: January 2020 uses December 2019 observations. It loads the
preceding year as needed. `preprocess_environment_country(...)` aggregates
these lagged regional values to `country_id | year | month`. Country codes and
full region areas come from the NUTS 2021 boundary reference; Switzerland (`CH`)
and the UK (`UK`) are excluded. Areas are calculated geodesically, including
the full geometry of each region.

Each of `t2m`, `d2m`, `tp`, `swvl1`, `swvl2`, `si10`, `e`, `ro`, `tcc`, and
`sp` has an `<variable>_area_mean` column: the sum of each valid regional mean
times its area, divided by the area of regions with valid values. Temperature
and precipitation also have `<variable>_region_min` and
`<variable>_region_max`, the smallest and largest **regional monthly means**;
these are neither individual grid-point extremes nor daily extremes. Values
retain the ERA5 source units.

This reuses the regional pipeline's cleaning and nearest-point fallback. In
particular, it removes grid-point rows missing any selected variable before
forming regional means. The fallback identifies regions without a mapped point
over the requested period, not separately for each month; a region can therefore
still be missing in individual months, and assignments can depend on the period.
Regions supplied by the fallback receive their full area weight, even where the
ERA5 extent only partly covers a region. The
country aggregator warns about unmatched regions; it does not invent values for
countries outside the reference. It does not currently report country-level
coverage. Missing previous-month observations remain missing.

## Country-level demographic features

`preprocess_demographics_country(world_bank_source, density_source, gdp_source,
urban_rural_source, end_year, years)` combines local World Bank JSON snapshots
with existing Eurostat regional preprocessors. It returns one row per European
country, year, and month, including Türkiye, and excludes `CH` and `UK`.
National density, GDP per capita, and population age groups use exactly the
World Bank value from Y-1, repeated across the target year's months; an absent
value remains null. National density and the three age groups use `log1p`.
National GDP per capita is in current US dollars.

Regional density and GDP min/max are calculated from the existing NUTS-3
outputs. They retain those functions' Y-5 through Y-1 averages, including
`log1p` for density. Regional GDP is in euros per inhabitant, unlike national
GDP. Regional outputs before 2013 are null because the existing historical
NUTS-edition schedule starts in 2008. The static urban-rural index averages
region scores (urban 1, intermediate 0.5, rural 0) weighted by full NUTS-3
area. Regional summaries use available values; incomplete coverage can affect
their results. World Bank Y-1 observations can be released after the start of
the target year, and the static NUTS 2021 classification is also used for
earlier years. These features do not guarantee real-time data availability.

## Country-level animal features

`preprocess_animal_country(source, end_year, years)` runs the existing NUTS-3
preprocessor, then sums observation-record counts across each country's regions
for each target month. The first two characters of each NUTS-3 ID identify the
country; Switzerland (`CH`) and the UK (`UK`) are excluded. Species remain
separate. Country presence is the mean of the regional presence indicators,
that is, the fraction of NUTS-3 regions with a retained observation. Regions
are equally weighted. A zero means no retained observation, not biological absence. The
existing one-month lag is preserved: each target month uses records from the
previous month, including December for January.

## Country-month combination

Run the monthly preprocessing pipeline with:

```bash
uv run python scripts/preprocess_monthly.py end_year=2020 years=1 horizon_months=1
```

The target years, `horizon_months`, `target_seed`, feature selection, and source
paths are configured in `configs/preprocessing/monthly.yaml`. The human-case
preprocessor provides the target and its horizon-aligned history features.
Environment and animal observations have a one-month baseline lag; demographic
features use preceding years. Their rows are shifted by `horizon_months - 1`
before joining on country and target month. The
combiner loads earlier feature years where needed. `same_month_last_year_cases`
remains relative to the target month and is not shifted again.

The Parquet output includes the target date (`year`, `month`) and prediction
origin (`origin_year`, `origin_month`). Treat all four date columns and
`country_id` as metadata when configuring the model. Rows with no available
human or selected feature values are removed; individual missing features are
preserved. The output name records the period, horizon, seed and selection.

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

Country-month output uses country identifiers; the yearly POC uses NUTS-3
identifiers. Historical demographic data may require conversion between NUTS editions; see the
[geographic utilities](../geo/README.md). Switzerland and the United Kingdom
are excluded from ECDC NUTS-3 target zero-filling because the source does not
provide surveillance coverage at that level. See the [data guide](../../../data/README.md)
for source setup and provenance.

## Adding a Preprocessor

1. Implement a function with the `Preprocessor` signature in `combine.py`:
   `function(source_path, end_year, years) -> polars.DataFrame`.
2. Return a frame with unique, non-null `country_id`, `year`, and `month` keys and
   one or more numeric feature columns.
3. Register the function in `scripts/preprocess_monthly.py`.
4. Add its source path to `configs/preprocessing/monthly.yaml` and write
   focused tests.

Monthly features should follow the one-month baseline used by the combiner.
