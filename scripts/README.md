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

The data configuration defaults to the yearly POC dataset, and the split
defaults to `temporal`. A model configuration is required unless a named
experiment selects one.

To inspect the currently composed configuration:

```bash
uv run python scripts/train.py --help
```

### Current POC Runs

Run unweighted XGBoost with the temporal split:

```bash
uv run python scripts/train.py split=temporal_POC model=xgboost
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
