# Modeling Pipeline

This package contains reusable, model-independent pieces for training a tabular
case-count model. A run combines one dataset configuration, one split
configuration, and one model configuration. Comparisons between models, splits,
or datasets use separate runs.

The pipeline is intentionally generic. It currently has no production model,
splitter, or evaluation-metric implementation. Add those through Hydra
configuration and, when needed, small reusable Python components.

## Package Layout

```text
modeling/
├── data.py          # Load Parquet data and separate features, target, metadata
├── splitting.py     # Split contracts and split-result validation
├── weighting.py     # Logarithmic case-count sample weights
├── training.py      # Generic fit and predict helpers
├── evaluation.py    # Build row-level prediction frames; metrics are deferred
├── persistence.py   # Save models, feature names, and predictions
├── pipeline.py      # run_training(cfg) orchestration
└── README.md        # This guide
```

## Data Contract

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
├── feature_names.json    # Required feature names in input order
└── predictions.parquet   # Metadata, target, prediction, partition
```

`predictions.parquet` has a `partition` column containing `train`, `test`, or
`validation`. Metrics are intentionally not implemented yet; use the saved
predictions to develop and validate the future metric design.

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

`TemporalSplitter` is the included strategy. It requires `year` metadata,
trains on rows before its inclusive `test_year` boundary, and tests on that year
and later years. It is a POC holdout split without validation because the POC
does not tune hyperparameters. The default
`configs/modeling/split/temporal.yaml` uses 2025.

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

After adding a splitter and model configuration, run:

```bash
uv run python scripts/train.py split=<split-name> model=<model-name>
```

For example, if `configs/modeling/split/temporal.yaml` and
`configs/modeling/model/xgboost.yaml` exist:

```bash
uv run python scripts/train.py split=temporal model=xgboost
```

The named, weighted yearly POC is configured as
`experiment=xgboost_yearly_poc`:

```bash
uv run python scripts/train.py experiment=xgboost_yearly_poc
```

Use Hydra overrides to change settings for one run without editing YAML:

```bash
uv run python scripts/train.py split=temporal model=xgboost training.weighting.enabled=true training.weighting.alpha=1.0
```

Before a concrete model and splitter are added, the training command correctly
fails with a message that those configurations are required.
