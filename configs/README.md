# Configuration

This directory contains versioned [Hydra](https://hydra.cc/) configuration for
the project. Hydra composes small YAML files into one runtime configuration,
making runs reproducible while allowing command-line overrides.

## Layout

```text
configs/
├── config.yaml
├── data/
│   └── default.yaml
├── model/
│   └── default.yaml
├── training/
│   └── default.yaml
└── experiment/
    └── README.md
```

- `config.yaml` is the composition root. Its `defaults` list selects one
  configuration from each group.
- `data/` contains dataset locations, schema choices, and preprocessing
  options.
- `model/` contains model types and their hyperparameters.
- `training/` contains training procedure settings, such as a random seed,
  split ratio, and number of epochs.
- `experiment/` contains named, reproducible combinations of overrides. For
  example, `experiment/baseline.yaml` can select a model and override its
  training settings.

Each configuration group may contain multiple named variants. Use descriptive
file names such as `model/random_forest.yaml` or `data/sentinel_2.yaml`, then
select one with `model=random_forest` or `data=sentinel_2`.

## Config Files

Keep each YAML file focused on one concern. The root configuration defines
project-wide values and composes the groups; group files define values within
their corresponding top-level key.

Use the `defaults` list in `config.yaml` to choose the standard variants:

```yaml
defaults:
  - data: default
  - model: default
  - training: default
  - optional experiment: null
  - _self_
```

The optional `experiment` group has no default selection. Selecting an
experiment allows it to compose coordinated overrides without making every run
depend on an experiment file.

Use OmegaConf interpolation to reference other settings instead of duplicating
them, for example `checkpoint_dir: ${output_dir}/checkpoints`. Do not commit
credentials, API keys, or machine-specific paths. Supply those from ignored
environment files or at runtime instead.

## Python Entry Point

Decorate an executable module with `@hydra.main`. If the module is placed at
`src/zoonotic_risk_prediction/train.py`, its configuration path is relative to
that file:

```python
import hydra
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(cfg)


if __name__ == "__main__":
    main()
```

## Running And Overriding

After creating the entry point, run the defaults with:

```bash
uv run python -m zoonotic_risk_prediction.train
```

Override a scalar value for one run:

```bash
uv run python -m zoonotic_risk_prediction.train training.max_epochs=100
```

Select a configuration-group variant:

```bash
uv run python -m zoonotic_risk_prediction.train model=random_forest
```

Select a named experiment once one exists:

```bash
uv run python -m zoonotic_risk_prediction.train experiment=baseline
```

Hydra creates a run directory under `outputs/` by default. This repository
ignores generated output contents, so run artifacts do not enter version
control. A `hydra/` config group is intentionally not included yet: add one
only when custom run directories, launchers, sweepers, or other Hydra-specific
settings are needed.
