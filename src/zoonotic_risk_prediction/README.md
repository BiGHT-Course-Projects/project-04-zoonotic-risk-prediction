# Source Package

`zoonotic_risk_prediction` contains the reusable Python code for preparing
zoonotic-risk data and training proof-of-concept case-count models. Runnable
commands live in [`scripts/`](../../scripts/README.md); this package contains
the implementation those commands call.

## Package Map

| Path | Purpose |
| --- | --- |
| [`preprocessing/`](preprocessing/README.md) | Transforms target, demographic, animal, and environmental sources into model-ready feature datasets. |
| [`geo/`](geo/README.md) | Geographic utilities, including NUTS-3 operations. |
| [`modeling/`](modeling/README.md) | Generic tabular training pipeline: data loading, splitting, weighting, fitting, prediction, and artifact persistence. |
| [`models/`](models/README.md) | Project-specific model implementations, currently negative-binomial regression. |
| `yearly_poc/` | Retrospective yearly POC preprocessing, targets, and configuration. |
| `paths.py` | Defines stable project paths used by code and notebooks. |
| `constants.py` | Stores shared project constants. |

## Data Flow

```text
data/raw/
    -> preprocessing/
    -> data/preprocessed/
    -> modeling/ and models/
    -> outputs/train/<date>/<time>/
```

Preprocessing creates feature datasets under `data/preprocessed/`. Training
loads one configured dataset, splits it into partitions, fits a configured
model, and saves the model and row-level predictions under `outputs/train/`.

## Related Guides

- [Data setup and provenance](../../data/README.md)
- [Configuration and runnable configurations](../../configs/README.md)
- [Runnable scripts](../../scripts/README.md)
- [Training outputs](../../outputs/README.md)
- [Exploratory and evaluation notebooks](../../sandbox/README.md)
