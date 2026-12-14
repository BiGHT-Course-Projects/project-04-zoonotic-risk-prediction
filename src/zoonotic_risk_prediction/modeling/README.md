# Modeling Pipeline

This package contains reusable, model-independent pieces for training a tabular
case-count model. A run combines one dataset configuration, one split
configuration, and one model configuration. Comparisons between models, splits,
or datasets use separate runs.

The pipeline is intentionally generic. The current components are
proof-of-concept implementations, not production modeling choices. Add future
models, splitters, and metric implementations through Hydra configuration and,
when needed, small reusable Python components.

## Package Layout

```text
modeling/
├── data.py          # Load Parquet data and separate features, target, metadata
├── splitting.py     # Split contracts and split-result validation
├── temporal_split.py # Temporal holdout splitter for the yearly POC
├── weighting.py     # Logarithmic case-count sample weights
├── training.py      # Generic fit and predict helpers
├── evaluation.py    # Regression metrics and row-level prediction frames
├── visualization.py # Actual vs predicted and residual plots
├── persistence.py   # Save models, feature names, and predictions
├── pipeline.py      # run_training(cfg) orchestration
└── README.md        # This guide
```

## Current POC Components

The generic pipeline currently runs these proof-of-concept components:

| Configuration group | Name | Component |
| --- | --- | --- |
| `split` | `temporal` | Default: trains before 2024, validates in 2024, and tests from 2025 onward. |
| `split` | `temporal_POC` | Two-way yearly POC split, without validation. |
| `model` | `xgboost` | Direct `xgboost.XGBRegressor` baseline. |
| `model` | `xgboost_quantile` | XGBoost quantile regression with configurable quantiles. |
| `model` | `xgboost_classifier` | XGBoost classification using configured count bins. |
| `model` | `negative_binomial` | Project `NegativeBinomialRegressor`; see the [model guide](../models/README.md). |

The [configuration guide](../../../configs/README.md) is the source of truth
for selecting these components, their settings, and runnable commands.

## Monthly risk classification

Run `uv run python scripts/train.py experiment=xgboost_classification` after
creating the configured monthly Parquet dataset. The baseline converts the
original target count into the configured classes 0, 1–4, 5–9 and 10+; it
keeps counts for auditing and never uses the target or class as a feature.
Select a different bin config or override both thresholds and labels to change
the task. Every configured class must be represented in training.

Predictions include original counts, true and predicted class IDs and a
probability for every class. The saved `class_mapping.json` records how IDs map
to bins. The classifier also saves partition metrics, count/row-fraction
confusion matrices, native importance and SHAP values. Undefined individual
class and threshold ratios are omitted from metrics; macro scores use zero for
undefined classes. Threshold metrics evaluate the predicted class, not an
optimized probability cutoff. W&B plots validation when available and saves
metrics for every partition. Probabilities are not automatically calibrated.

For multiclass classifiers, SHAP values and summaries are separate for each
class's raw margin. Binary XGBoost has one raw margin for class 1, so its SHAP
artifact contains `class_1` only. SHAP contributions add to the margin rather
than to predicted probabilities. Set `training.classification_weighting.method`
to `none`, `balanced`, or `count`; count uses the configured alpha. Weights
affect fitting, while evaluation uses the original unweighted observations.
See [configs/README.md](../../../configs/README.md) for weighting details.

## Data Contract

The default `split=temporal` uses target `year` metadata to train before 2024,
validate in 2024, and test from 2025 onward. `split=temporal_POC` remains
available for a two-way split. If validation and test boundaries are more than
one year apart, validation includes all years between them.

The loader rejects null targets before splitting. Rows with missing targets,
such as December 2026 in the current monthly dataset, must be excluded from
the training input separately; missing targets are not converted to zero.

`load_tabular_dataset(...)` creates a `TabularDataset` with three aligned
parts:

```text
features  Every column except the configured target and metadata columns.
target    The configured numerical prediction target.
metadata  Configured columns retained for splitting and result analysis.
```

Features must be numerical. Metadata is never passed to the model. The current
yearly POC configuration uses:

```yaml
target_column: target
metadata_columns:
  - nuts_id
  - year
```

Consequently, `nuts_id` and `year` are available to splitters and in saved
predictions, but are not model features. Feature names retain the Parquet column
order and are saved with every run in `feature_names.json`.

Polars is used while loading, validating, splitting, and reporting. The
pipeline converts the selected feature and target rows to `float64` NumPy arrays
immediately before fitting or predicting. Feature nulls become `NaN`; infinite
feature values and non-finite targets are rejected.

## Training Flow

`run_training(cfg)` in `pipeline.py` performs the following steps:

```text
load configured Parquet dataset
→ instantiate configured splitter
→ validate train/test and optional validation row indices
→ select and convert training rows to NumPy
→ optionally calculate sample weights
→ instantiate configured model
→ fit model
→ predict train, test, and optional validation rows
→ build row-level prediction frames
→ save artifacts
```

The required split result contains non-empty, non-overlapping train and test
indices. Validation indices are optional. A splitter receives the full
`TabularDataset`, so it can use metadata for temporal or geographic splits and
can use target values for an explicitly target-aware strategy.

## Sample Weights

When enabled in `configs/modeling/training/default.yaml`, training uses:

```text
weight = 1 + alpha * log(1 + target)
```

Weights are calculated from training targets only. An unweighted run calls
`model.fit(features, target)`. A weighted run calls
`model.fit(features, target, sample_weight=weights)`.

Models without a `sample_weight` keyword remain usable for unweighted runs. A
weighted run requires that keyword and will raise the model's normal Python
error if it is unsupported.

## Saved Artifacts

Hydra creates one timestamped run directory under `outputs/train/`. The generic
pipeline writes:

```text
outputs/train/<date>/<time>/
├── .hydra/               # Composed Hydra configuration
├── model.joblib          # Serialized fitted model
├── metrics.json          # Final metrics grouped by partition
├── feature_names.json    # Required feature names in input order
├── predictions.parquet   # Metadata, target, prediction, partition
├── shap_values.parquet   # XGBoost only: individual feature contributions
├── shap_importance.parquet # XGBoost only: partition-level importance
├── feature_importance.parquet # XGBoost only: native tree importance
└── train.log             # Hydra and training log output
```

`predictions.parquet` has a `partition` column containing `train`, `test`, or
`validation`. When W&B tracking is enabled, the pipeline logs a table with MAE, RMSE, bias
(predicted minus actual), observation and positive-target counts, nonzero-case
MAE, and R² for each available partition. Nonzero-case MAE is omitted when no
targets are positive; R² is omitted for fewer than two observations or constant
targets. It also reports weighted MAE and RMSE using weights
`(1 + observed cases) ** evaluation_weight_power` (default 1), risk-bin
accuracy, and regression metrics within each observed bin: [0, 1), [1, 5),
[5, 10), [10, 20) and 20+. Predictions are binned without rounding; negative
predictions are assigned to the lowest bin. Empty-bin metrics are omitted.
Actual-vs-predicted, residual and risk-bin confusion plots use validation when
available, otherwise test. Quantile outputs are evaluated separately.
See the
[configuration guide](../../../configs/README.md) for setup and
[outputs/README.md](../../../outputs/README.md) for artifact details.

## Quantile interval calibration

After training a quantile model with 5th and 95th percentile predictions, fit
an unweighted, non-shrinking conformal expansion on the saved 2024 validation
rows with:

```bash
uv run python scripts/calibrate_quantile_interval.py \
  outputs/train/quantile_calibration_2024/weighted/predictions.parquet \
  outputs/train/quantile_calibration_2024/weighted/calibration_2024.json
```

The script orders crossed endpoints and calculates the finite-sample 90% rank
of the nonnegative distances outside those intervals. It stores the expansion,
source and calibration-year diagnostics as JSON without overwriting an existing
artifact. Apply it to new quantile predictions using
`IntervalCalibration.apply`; this must use the exact same model and endpoint
quantiles:

```python
import json
from pathlib import Path

from zoonotic_risk_prediction.modeling.interval_calibration import IntervalCalibration

saved = json.loads(Path("calibration_2024.json").read_text())
calibration = IntervalCalibration(
    coverage=saved["target_coverage"],
    adjustment=saved["expansion"],
    sample_count=saved["calibration_rows"],
    rank=saved["finite_sample_rank"],
)
calibrated_lower, calibrated_upper = calibration.apply(predicted_q05, predicted_q95)
```

Diagnostics on the calibration year are in-sample and are not an
independent coverage assessment. The method targets overall marginal coverage;
the usual split-conformal guarantee requires exchangeability and is not
automatically valid for dependent spatial time series. It does not guarantee
coverage within bins defined by observed case counts.

## XGBoost quantiles and explanations

Run point and quantile models as separate experiments on the same dataset and
split. The current default dataset is still the yearly POC:

```bash
uv run python scripts/train.py split=temporal model=xgboost
uv run python scripts/train.py split=temporal model=xgboost_quantile
uv run python scripts/train.py split=temporal model=xgboost_quantile 'model.quantile_alpha=[0.1,0.9]'
```

Quantiles default to 0.05, 0.5, and 0.95. Their predictions are named
`prediction_q0.05`, `prediction_q0.5`, and `prediction_q0.95`; arbitrary
distinct values between 0 and 1 can be configured. The point model retains
its `prediction` column. Quantile predictions are not automatically sorted,
clipped, or calibrated. Check for crossing, coverage, and interval width on
future periods. If sample weighting is enabled, quantiles reflect the weighted
training objective and are not automatically ordinary outcome quantiles.

For XGBoost models, `shap_values.parquet` has one row per observation and
prediction output, including the original metadata, partition,
`prediction_output`, `base_value`, and a `contributions` struct keyed by
feature name. Contributions plus the base value sum to the raw prediction
margin. For these regression objectives, this is the predicted case count.
`shap_importance.parquet` groups by partition, output, and feature and reports
`mean_abs_shap` and `mean_shap`.

`feature_importance.parquet` provides XGBoost's native tree scores for every
feature, including zeros for features not used in splits. `weight` is the
number of splits, `gain` and `cover` are averages across splits, and
`total_gain` and `total_cover` are the corresponding totals. `gain_normalized`
divides each feature's average gain by the sum of average gains, matching the
standard normalized gain importance. These scores describe the fitted trees,
not a particular evaluation partition. For multi-quantile models they aggregate
across outputs; use the SHAP summary for output-specific importance. Native
scores include all stored trees, including any after an early-stopping iteration.

### Comparing the two global importance measures

The two files summarize different aspects of a fitted model:

| | Native XGBoost (`feature_importance.parquet`) | Global SHAP (`shap_importance.parquet`) |
| --- | --- | --- |
| Question | How did the fitted trees use each feature in their splits? | How much did each feature contribute to predictions for these particular rows? |
| Data | Statistics recorded while fitting the trees on the training data. There is one score per feature for the fitted model, not per partition. | SHAP values calculated on the rows in each train, test, or validation partition. The same model can have different importance on different populations. |
| Main score | `gain` is XGBoost's average gain over splits using the feature. `gain_normalized` divides this value by the sum of average gains across features; it is not the fraction of `total_gain`. | `mean_abs_shap` is the mean of the absolute per-row SHAP contributions. It measures the average size of the contribution, ignoring direction. |
| Direction | Gain, split counts, and cover do not indicate whether a feature increases or decreases predictions. | `mean_shap` is the average signed contribution. Positive and negative contributions can cancel, so it is not a measure of overall strength. |
| Multiple quantiles | Native scores aggregate the fitted trees across quantile outputs. | Scores are reported separately for each `prediction_output`, such as `prediction_q0.05` or `prediction_q0.95`. |

For example, a feature may have high training gain because it helps the trees
split training observations, but low mean absolute SHAP on the test set if its
contributions are small for those test observations. The reverse difference in
ranking is also possible. The scores have different definitions and scales:
do not compare a normalized gain value directly with a SHAP value. For the
current regression objectives, SHAP contributions are in predicted case-count
units; gain is a tree-training score. Neither is a causal effect.

Use the native scores as an overview of the fitted model and compare SHAP
summaries across training and later validation periods. Correlated features can
share or substitute for each other's importance. Use these rankings to propose
feature subsets, then retrain and compare them on temporal validation data;
reserve the final test period for evaluation after feature selection.

For new inputs, load `model.joblib` and `feature_names.json`, prepare a numeric
NumPy matrix in that exact feature order, and call the same explanation helper:

```python
import json
import joblib
from zoonotic_risk_prediction.modeling.xgboost_explanations import (
    explain_xgboost,
    prediction_columns,
)

model = joblib.load(run_dir / "model.joblib")
feature_names = json.loads((run_dir / "feature_names.json").read_text())
# features: NumPy matrix in feature_names order; metadata: one row per input.
predictions = model.predict(features)
explanations = explain_xgboost(
    model, features, feature_names, metadata, "inference", prediction_columns(model)
)
```

The example assumes `run_dir`, `features`, and `metadata` are supplied by the
caller. Metadata must preserve input order; missing feature values should use
NaN, as in training. Older runs do not contain the SHAP files but their saved
XGBoost models can be explained with this helper when their inputs are available.

## Add A Splitter

1. Add an implementation under `src/zoonotic_risk_prediction/modeling/` when
   the splitter is reusable. A project-specific splitter can live in its own
   module in this package.
2. Implement this interface:

   ```python
   from zoonotic_risk_prediction.modeling.data import TabularDataset
   from zoonotic_risk_prediction.modeling.splitting import SplitIndices


   class MySplitter:
       def split(self, dataset: TabularDataset) -> SplitIndices:
           return SplitIndices(train=train_indices, test=test_indices)
   ```

3. Return one-dimensional integer NumPy arrays. Train and test must be
   non-empty, in range, and non-overlapping. Include `validation=...` only when
   it is required.
4. Add `configs/modeling/split/<name>.yaml`:

   ```yaml
   _target_: zoonotic_risk_prediction.modeling.my_splitter.MySplitter
   # Split-specific settings go here.
   ```

5. Add focused tests for the strategy and its boundary cases.

`TemporalSplitter` requires `year` metadata. The default `temporal` configuration
trains before 2024, validates from 2024 to before 2025, and tests from 2025
onward. `temporal_POC` omits validation and uses its configured `test_year` as
the train/test boundary.

## Add A Model

Models are selected directly with Hydra; a factory is not needed. Add
`configs/modeling/model/<name>.yaml` with the model class or adapter target.

For a library model with the expected interface:

```yaml
_target_: package.ModelClass
# Model constructor parameters go here.
```

The constructed model must provide:

```python
model.fit(features, target)
model.predict(features)
```

The included `xgboost` configuration predicts raw case counts with
`reg:squarederror`. Except for that explicit objective, it uses the library
defaults as an intentionally untuned POC baseline.

If the model needs custom behavior, create an adapter in this package and use
that adapter as the Hydra `_target_`. Weighted runs additionally require
`fit(..., sample_weight=...)` support.

## Run A Configured Experiment

Run an explicitly selected splitter and model with:

```bash
uv run python scripts/train.py split=<split-name> model=<model-name>
```

For example, run unweighted XGBoost with the temporal split:

```bash
uv run python scripts/train.py split=temporal model=xgboost
```

The named, weighted yearly POC is configured as
`experiment=xgboost_yearly_poc`:

```bash
uv run python scripts/train.py experiment=xgboost_yearly_poc
```

The negative-binomial yearly POC is configured as:

```bash
uv run python scripts/train.py experiment=negative_binomial_yearly_poc
```

Use Hydra overrides to change settings for one run without editing YAML:

```bash
uv run python scripts/train.py split=temporal model=xgboost training.weighting.enabled=true training.weighting.alpha=1.0
```

See [configs/README.md](../../../configs/README.md) for the complete list of
current configurations and overrides.
