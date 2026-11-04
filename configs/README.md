# Configuration

This directory contains versioned [Hydra](https://hydra.cc/) configuration for
the project. Hydra composes small YAML files into one runtime configuration,
making runs reproducible while allowing command-line overrides.

## Layout

```text
configs/
├── modeling/
│   ├── config.yaml
│   ├── data/
│   │   └── default.yaml
│   ├── model/
│   │   └── default.yaml
│   ├── training/
│   │   └── default.yaml
│   └── experiment/
│       └── README.md
└── preprocessing/
    └── config.yaml
```

- `modeling/config.yaml` is the modeling composition root. Its `defaults` list selects one
  configuration from each group.
- `modeling/data/` contains dataset locations, schema choices, and preprocessing
  options.
- `modeling/model/` contains model types and their hyperparameters.
- `modeling/training/` contains training procedure settings, such as a random seed,
  split ratio, and number of epochs.
- `modeling/experiment/` contains named, reproducible combinations of overrides. For
  example, `experiment/baseline.yaml` can select a model and override its
  training settings.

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

## Preprocessing

Run the configured target-anchored feature combination with:

```bash
uv run python scripts/preprocess.py
```

The entry point expects `target_preprocessing.preprocess_target` to implement
the shared `(source, end_year, years)` interface and return a `target` column.
Relative source and output paths are resolved from the project root, regardless
of the directory from which the command is run. Absolute paths are unchanged.
It checks the derived output path before preprocessing, then writes the
combined Parquet file.

Override values for one run, for example:

```bash
uv run python scripts/preprocess.py end_year=2023 exclude=[environment]
```

### Yearly POC

The open-source-target POC uses annual ECDC targets for 2022–2025 and averages
available monthly feature values within each target year:

```bash
uv run python scripts/preprocess_yearly_poc.py
```

This intentionally pairs a target year with that same year's complete monthly
feature history. It therefore has look-ahead leakage for a prediction made
before the end of the year. We accept this only for the POC because annual
target information is limited; using the current-year mean better approximates
the signal that will be available to the eventual monthly model. It must not be
used as the evaluation design for the monthly-target pipeline.
