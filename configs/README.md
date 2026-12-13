# Configuration

This directory contains versioned [Hydra](https://hydra.cc/) configuration for
the project. Hydra composes small YAML files into one runtime configuration,
making runs reproducible while allowing command-line overrides.

## Run Current Configurations

Run these commands from the repository root:

```bash
# Build the NUTS-3 monthly feature dataset.
uv run python scripts/preprocess_monthly.py horizon_months=1

# Build the yearly POC feature dataset.
uv run python src/zoonotic_risk_prediction/yearly_poc/preprocess.py

# Train the weighted XGBoost yearly POC.
uv run python scripts/train.py experiment=xgboost_yearly_poc

# Train the unweighted XGBoost yearly POC.
uv run python scripts/train.py split=temporal_POC model=xgboost

# Train the negative-binomial yearly POC.
uv run python scripts/train.py experiment=negative_binomial_yearly_poc
```

Training artifacts, including the resolved configuration, model, and
predictions, are written to `outputs/train/<date>/<time>/`.

## Weights & Biases tracking

W&B is installed with `uv sync`, but tracking is disabled by default. To upload
a run, first join the `ai4gh-zoonotic` W&B team and authenticate once with
`uv run wandb login`. Then run, for example:

```bash
uv run python scripts/train.py experiment=xgboost_yearly_poc tracking.enabled=true
```

The run is logged to the `zoonotic-risk-prediction` project by default; override
`tracking.project` if your W&B project has a different name. Run names follow
`<model>_<dataset filename>_<UTC timestamp>`, for example
`xgboost_monthly-data_20261212-143000123456`. The dataset name comes from
`data.input_path`, so its filename can include the preprocessing horizon.
The pipeline logs
the resolved Hydra configuration, a metrics table with one row per partition, and actual
vs. predicted and residual plots for test and any validation partition. The
plots display individual observations, so check that sharing them with your W&B
team is permitted. When metadata includes `country_id`, `year`, and `month`,
per-country monthly prediction plots are also logged for test and validation.
These require one row per country and month in each partition. The current yearly
configuration does not contain monthly metadata, so it will not generate them.
Model and prediction files remain local and are not uploaded
as W&B artifacts. Configuration values are sent to W&B, so do not include
secrets in them. Use the validation partition for model selection and reserve
test results for final evaluation.

## Layout

```text
configs/
├── modeling/
│   ├── config.yaml
│   ├── data/
│   │   └── yearly_poc.yaml
│   ├── model/
│   │   ├── negative_binomial.yaml
│   │   └── xgboost.yaml
│   ├── split/
│   │   ├── temporal.yaml
│   │   └── temporal_POC.yaml
│   ├── training/
│   │   └── default.yaml
│   └── experiment/
│       ├── negative_binomial_yearly_poc.yaml
│       └── xgboost_yearly_poc.yaml
└── preprocessing/
    └── monthly.yaml
```

The yearly POC preprocessing configuration is stored with its entry point in
`src/zoonotic_risk_prediction/yearly_poc/`.

- `modeling/config.yaml` is the modeling composition root. Its `defaults` list selects one
  configuration from each group.
- `modeling/data/` contains dataset paths plus target and metadata column names.
- `modeling/model/` contains model `_target_` values and constructor parameters.
- `modeling/split/` contains splitter `_target_` values and split parameters.
- `modeling/training/` contains model-independent settings, such as sample
  weighting.
- `modeling/experiment/` contains named, reproducible combinations of overrides.
  `xgboost_yearly_poc` selects the temporal split and weighted XGBoost;
  `negative_binomial_yearly_poc` selects the temporal split and negative-binomial
  model, and removes incomplete feature rows.

Each configuration group may contain multiple named variants. Use descriptive
file names such as `model/random_forest.yaml` or `data/sentinel_2.yaml`, then
select one with `model=random_forest` or `data=sentinel_2`.

## Config Files

Keep each YAML file focused on one concern. The root configuration defines
project-wide values and composes the groups; group files define values within
their corresponding top-level key.

Use the `defaults` list in `modeling/config.yaml` to choose the standard variants:

```yaml
defaults:
  - data: yearly_poc
  - split: temporal
  - task: regression
  - optional model: null
  - optional bins: null
  - training: default
  - optional experiment: null
  - _self_
```

The `temporal` split is selected by default. The optional `model` and
`experiment` groups have no default selection, so a training run must select a model. Selecting an
experiment allows it to compose coordinated overrides without making every run
depend on an experiment file.

See `src/zoonotic_risk_prediction/modeling/README.md` for the training
contracts, how to add a model or splitter, and how to run an experiment.

Use OmegaConf interpolation to reference other settings instead of duplicating
them, for example `checkpoint_dir: ${output_dir}/checkpoints`. Do not commit
credentials, API keys, or machine-specific paths. Supply those from ignored
environment files or at runtime instead.

## Modeling

The default `split=temporal` configuration trains on years before 2024,
validates on 2024, and tests on 2025 and all later years. The
`split=temporal_POC` configuration provides the yearly POC's two-way split.
The data loader rejects missing targets; prepare an input without them before
training, rather than replacing missing targets with zeros.

### Classification bin definitions

`bins=risk_four_levels` defines the proposed classes 0, 1–4, 5–9 and 10+
using thresholds 1, 5 and 10. Each threshold is the inclusive lower bound of
the higher class. The bin definition is optional and does not change regression
training. Run the monthly classifier baseline with:

```bash
uv run python scripts/train.py experiment=xgboost_classification
```

The experiment uses `data=monthly`, `task=classification`,
`model=xgboost_classifier` and `bins=risk_four_levels`. The 2010–2026 monthly
Parquet file must already exist. To define alternative classes, select another
bin config or override `bins.thresholds` and `bins.labels` together. All
configured classes must have at least one training observation.

The default classifier is unweighted. Set
`training.classification_weighting.method=balanced` for inverse-frequency
class weights or `training.classification_weighting.method=count` for
`1 + alpha * log(1 + count)`, with
`training.classification_weighting.alpha=1.0` by default. The regression
`training.weighting` setting cannot be combined with classification.
Weighting may change probability calibration; validation metrics are always
computed on the unweighted validation population.

The classifier saves original counts, class IDs and per-class probabilities,
as well as `class_mapping.json`, `metrics.json`, `confusion_matrices.parquet`,
native feature importance and SHAP values. Macro metrics treat undefined class
scores as zero; undefined individual ratios are omitted. Threshold metrics use
the predicted class, not a separately selected probability cutoff. W&B logs
all partition metrics and a validation confusion matrix when available.
For multiclass SHAP, contributions are saved for each class margin; binary
XGBoost produces only the class-1 margin. Contributions sum to raw margins,
not probabilities. For regression, native and SHAP artifacts are unchanged.

### Available POC Configurations

| Group | Name | Purpose |
| --- | --- | --- |
| `data` | `yearly_poc` | Loads `data/preprocessed/features_yearly_poc_2022-2025_all.parquet` with `target` as the response and `nuts_id`, `year` as metadata. |
| `split` | `temporal_POC` | Trains before `test_year` and tests on `test_year` and later; its current boundary is 2024. |
| `model` | `xgboost` | Untuned `XGBRegressor` baseline using raw-count squared-error regression. |
| `model` | `negative_binomial` | Project negative-binomial count regressor. |
| `experiment` | `xgboost_yearly_poc` | Temporal XGBoost POC with logarithmic count-based sample weighting. |
| `experiment` | `negative_binomial_yearly_poc` | Temporal negative-binomial POC without weighting; drops incomplete feature rows. |

`configs/modeling/config.yaml` composes a dataset, split, and training
configuration by default. A training run also requires a model:

```bash
uv run python scripts/train.py split=<split-name> model=<model-name>
```

For example, select the XGBoost model and use the default split:

```bash
uv run python scripts/train.py model=xgboost
```

Hydra writes the resolved configuration and generated training artifacts to a
timestamped directory under `outputs/train/`.

### Add A Dataset

Add `configs/modeling/data/<name>.yaml`. The tabular loader reads one Parquet
file, uses the configured target and metadata columns, and treats every other
column as a numerical model feature:

```yaml
input_path: data/preprocessed/my_dataset.parquet
target_column: target
metadata_columns:
  - nuts_id
  - year
```

The target must be numerical and non-null. Features must be numerical. Metadata
is retained for splitting and saved predictions, but is never passed to the
model. Select the dataset for one run with:

```bash
uv run python scripts/train.py data=<name> split=<split-name> model=<model-name>
```

### Missing Feature Values

`data.drop_incomplete_rows` defaults to `false`, preserving missing
feature values for models that support them, such as XGBoost.

For negative-binomial regression, set `data.drop_incomplete_rows=true`.
This removes rows with null, NaN, or infinite features before splitting,
while keeping targets and metadata aligned. It does not filter missing
metadata; null targets are rejected separately.

Example:

```bash
uv run python scripts/train.py model=negative_binomial split=temporal data.drop_incomplete_rows=true
```

### Add A Split

First implement a splitter in
`src/zoonotic_risk_prediction/modeling/`. Its `split(dataset)` method must
return `SplitIndices` containing non-empty, non-overlapping integer row indices
for training and testing; validation indices are optional.

Then add `configs/modeling/split/<name>.yaml`:

```yaml
_target_: zoonotic_risk_prediction.modeling.my_splitter.MySplitter

# Settings passed to MySplitter.__init__.
train_end_year: 2024
test_year: 2025
```

Hydra instantiates the configured `_target_` and passes its constructor settings
from the same YAML file. The splitter receives the complete dataset and may use
metadata such as `year` or `nuts_id` to assign rows.

The default `temporal` splitter requires `year` metadata. It trains before
`validation_year`, validates from `validation_year` until `test_year`, and
tests from `test_year` onward. Select it with:

```bash
uv run python scripts/train.py split=temporal model=<model-name>
```

Use `split=temporal_POC` for the two-way yearly POC split, which trains before
`test_year` and tests from that year onward.

Override its boundary for one run without editing the configuration:

```bash
uv run python scripts/train.py split=temporal split.validation_year=2023 split.test_year=2024 model=<model-name>
```

### Add A Model

Add `configs/modeling/model/<name>.yaml`. For a library model that has a
scikit-learn-style interface, target the library class directly:

```yaml
_target_: package.ModelClass

# Constructor parameters passed by Hydra.
parameter_name: value
```

The constructed model must implement:

```python
model.fit(features, target)
model.predict(features)
```

`model=xgboost` is the current POC baseline. It predicts raw case counts with
the `reg:squarederror` objective and otherwise uses XGBoost's library defaults.
Those defaults are not adapted to this dataset; they are kept as a reproducible
baseline until a future validation strategy supports hyperparameter tuning.
Run the weighted yearly POC with:

```bash
uv run python scripts/train.py experiment=xgboost_yearly_poc
```

Run the negative-binomial yearly POC with:

```bash
uv run python scripts/train.py experiment=negative_binomial_yearly_poc
```

If `training.weighting.enabled=true`, it must also accept:

```python
model.fit(features, target, sample_weight=weights)
```

Create a small adapter under `src/zoonotic_risk_prediction/modeling/` when a
model library does not match this interface, then use the adapter's import path
as `_target_`.

### Training Settings

`configs/modeling/training/default.yaml` contains model-independent options.
The current option controls logarithmic count-based training weights:

```yaml
weighting:
  enabled: false
  alpha: 1.0
```

When enabled, the pipeline calculates:

```text
weight = 1 + alpha * log(1 + training target)
```

Override settings without modifying a YAML file:

```bash
uv run python scripts/train.py split=<split-name> model=<model-name> training.weighting.enabled=true training.weighting.alpha=1.0
```

### Add An Experiment

An experiment records a named combination of configuration choices. Add
`configs/modeling/experiment/<name>.yaml`:

```yaml
# @package _global_
defaults:
  - override /data: yearly_poc
  - override /split: temporal_POC
  - override /model: xgboost
  - _self_

training:
  weighting:
    enabled: true
    alpha: 1.0
```

Run it with:

```bash
uv run python scripts/train.py experiment=<name>
```

The generic pipeline currently saves the model, ordered feature names and
row-level predictions. Evaluation metrics are intentionally deferred; use the
saved prediction Parquet to develop metric definitions separately.

## Preprocessing

### Yearly POC

The open-source-target POC uses annual ECDC targets for 2022–2025 and averages
available monthly feature values within each target year:

```bash
uv run python src/zoonotic_risk_prediction/yearly_poc/preprocess.py
```

`src/zoonotic_risk_prediction/yearly_poc/yearly_poc.yaml` controls the POC time range, selected
feature preprocessors, input locations, and output location:

| Setting | Default | Meaning |
| --- | --- | --- |
| `end_year` | `2025` | Last included target year. |
| `years` | `4` | Number of inclusive years ending at `end_year`. |
| `features` | `null` | Feature preprocessors to run; `null` selects all registered preprocessors. |
| `exclude` | `[]` | Registered preprocessors to omit when `features` is `null`. |
| `sources` | See YAML | Project-relative source paths for targets and each feature source. |
| `output_dir` | `data/preprocessed` | Directory receiving the generated Parquet file. |

For example, rebuild only demographic and environmental features for 2022--2025:

```bash
uv run python src/zoonotic_risk_prediction/yearly_poc/preprocess.py features='[density,gdp,population,urban_rural,environment]'
```

Override the time range for one run without editing the YAML file:

```bash
uv run python src/zoonotic_risk_prediction/yearly_poc/preprocess.py end_year=2024 years=3
```

Source and output paths are relative to the repository root unless absolute.
The output file must not already exist; choose a different `output_dir` when
creating an additional dataset.
