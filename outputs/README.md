# Website model output

This directory stores generated artifacts and is ignored by Git. Do not commit
models, predictions, logs, or other run outputs unless explicitly approved.

## What Is Written Here

### Preprocessing Runs

Running:

```bash
uv run python src/zoonotic_risk_prediction/yearly_poc/preprocess.py
```

creates Hydra run metadata and logs under:

```text
outputs/<date>/<time>/
```

The generated yearly feature dataset itself is written to
`data/preprocessed/features_yearly_poc_2022-2025_all.parquet`, not to this
directory.

### Training Runs

Running a model configuration, for example:

```bash
uv run python scripts/train.py experiment=xgboost_yearly_poc
uv run python scripts/train.py experiment=negative_binomial_yearly_poc
```

creates a timestamped training run under:

```text
outputs/train/<date>/<time>/
```

Each training-run directory contains:

| Path | Content |
| --- | --- |
| `.hydra/` | Resolved Hydra configuration and Hydra metadata for the run. |
| `feature_names.json` | Ordered feature names supplied to the trained model. |
| `model.joblib` | Serialized fitted model. |
| `metrics.json` | Final metrics grouped by train, test, and any validation partition. |
| `predictions.parquet` | Row-level train and test predictions, targets, metadata, and partition labels. XGBoost point runs retain raw `prediction` and add `prediction_processed`; multi-quantile runs retain raw quantiles and add ordered, nonnegative interval bounds. |
| `shap_values.parquet` | XGBoost: per-row, per-output SHAP contributions and base values. |
| `shap_importance.parquet` | XGBoost: mean absolute and signed contributions by feature, partition, and output. |
| `feature_importance.parquet` | XGBoost: native tree split, gain, and cover scores for every feature. |
| `train.log` | Training log. |

Native tree importance and global SHAP importance measure different things;
see the [comparison in the modeling guide](../src/zoonotic_risk_prediction/modeling/README.md#comparing-the-two-global-importance-measures).

The timestamp uniquely identifies a run. Record it when referring to a model
or using its predictions in an evaluation notebook.

## Evaluation Notebook Outputs

The prediction artifacts required by both notebooks in
`sandbox/results_evaluation/` are available in the shared Drive's `outputs/`
folder:

<https://drive.google.com/drive/folders/1SYI5jADU5gGT13S-1DZ5K5SZOdUq2bZ1?usp=drive_link>

To run the evaluation notebooks locally, replace this repository's `outputs/`
folder with the `outputs/` folder from the shared Drive, preserving its
directory structure. In particular:

| Notebook | Required artifacts |
| --- | --- |
| `sandbox/results_evaluation/xgboost_yearly_poc_analysis.ipynb` | Weighted and unweighted XGBoost prediction runs under `outputs/train/2026-11-08/`. |
| `sandbox/results_evaluation/negative_binomial_evaluation.ipynb` | The negative-binomial run referenced by its `RUN_DIR` constant, currently `outputs/train/2026-11-08/15-11-16/`. |

If you create a new training run, update the relevant notebook's configured run
directory to point to its timestamped folder.
