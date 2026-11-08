# Scripts

Scripts are runnable entry points. Reusable implementation belongs under
`src/zoonotic_risk_prediction/`; scripts should remain thin wrappers that load
configuration and call that code.

Run every command from the repository root with `uv`.

## `preprocess_yearly_poc.py`

Builds the retrospective yearly proof-of-concept feature dataset from annual
ECDC targets and monthly demographic, animal, and environmental features.

```bash
uv run python scripts/preprocess_yearly_poc.py
```

The default configuration is `configs/preprocessing/yearly_poc.yaml`. It writes:

```text
data/preprocessed/features_yearly_poc_2022-2025_all.parquet
```

The output must not already exist. To inspect available Hydra settings without
running preprocessing:

```bash
uv run python scripts/preprocess_yearly_poc.py --help
```

The yearly POC averages same-year monthly features, so it is not a
leakage-safe prospective forecasting dataset.

## `train.py`

Runs one configured tabular training experiment:

```bash
uv run python scripts/train.py split=<split-name> model=<model-name>
```

The data configuration defaults to the yearly POC dataset. A concrete splitter
and model configuration are intentionally required; no production splitter or
model has been added yet.

To inspect the currently composed configuration:

```bash
uv run python scripts/train.py --help
```

After adding, for example, `split=temporal` and `model=xgboost`, run:

```bash
uv run python scripts/train.py split=temporal model=xgboost
```

Hydra creates a timestamped artifact directory under `outputs/train/`. It
contains the resolved configuration, saved model, feature names, and row-level
predictions. See `src/zoonotic_risk_prediction/modeling/README.md` for the
modeling contracts and implementation guide.
