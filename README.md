# AI-Powered Zoonotic Disease Risk Prediction

This project develops a system for predicting West Nile fever case counts
across European NUTS-3 regions. It combines human, animal, environmental, and
demographic data, then displays model predictions on an interactive map.

The system is intended to support researchers and public-health teams in
identifying areas that may warrant closer surveillance. It is a research
prototype, not a replacement for official surveillance or clinical decision
making.

## Team

- Luca Reiter, luca.reiter@epfl.ch
- Alexis Rufer, alexis.rufer@epfl.ch
- Tanguy Vésy, tanguy.vesy@epfl.ch

## Proof Of Concept

The project is currently at the proof-of-concept stage. The current
implementation provides an end-to-end path from data preprocessing to model
training, evaluation, and the map interface. It uses interim yearly ECDC
human-case targets for 2022--2025 while we await the intended monthly target
data.

The full submission description, limitations, and current evaluation results
are in [Milestone 2](docs/milestone-2-proof-of-concept.md).

## Quick Start

Install [uv](https://docs.astral.sh/uv/), clone the repository, and install the
dependencies:

```bash
git clone https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction.git
cd project-04-zoonotic-risk-prediction
uv sync
```

Choose one of the following paths:

| Goal | What to download | Command |
| --- | --- | --- |
| Run preprocessing and training | The complete `data/` folder from the shared Drive | `uv run python src/zoonotic_risk_prediction/yearly_poc/preprocess.py`, then a training command below |
| Train from prepared features | `data/preprocessed/features_yearly_poc_2022-2025_all.parquet` | A training command below |
| Explore saved results and make forecasts in the UI | The saved `outputs/`, NUTS reference boundaries, and the feature tables needed by the selected models | `uv run python scripts/serve_ui.py` |

The shared [Google Drive](https://drive.google.com/drive/folders/1SYI5jADU5gGT13S-1DZ5K5SZOdUq2bZ1?usp=drive_link)
contains the required `data/` and evaluation `outputs/` folders. Preserve their
directory structure when placing or merging them in the repository. See
[data setup](data/README.md) and [output artifacts](outputs/README.md) for
details.

## Train A Model

Run commands from the repository root:

```bash
# Unweighted XGBoost POC.
uv run python scripts/train.py split=temporal_POC model=xgboost

# Weighted XGBoost POC.
uv run python scripts/train.py experiment=xgboost_yearly_poc

# Negative-binomial POC.
uv run python scripts/train.py experiment=negative_binomial_yearly_poc
```

Each run writes its model, configuration, log, and row-level predictions to
`outputs/train/<date>/<time>/`.

## Map Interface

Start the local server:

```bash
uv run python scripts/serve_ui.py
```

Open <http://127.0.0.1:4173/>. The Europe map displays saved predictions from
`outputs/train/`. **Other location** and **Forecast with your data** use saved
models to calculate new forecasts when their required artifacts and inputs are
available. They do not retrain the models. See the [UI guide](frontend/README.md)
for the required files and setup.

The Europe map is also prepared for GitHub Pages as a static site using saved
snapshots. It does not include the live forecast forms. See the [Pages setup](frontend/README.md#github-pages-map)
for preview and deployment instructions.

## Development Checks

Run these checks from the repository root before opening a pull request:

```bash
uv run pre-commit install --install-hooks
uv run pre-commit run --all-files
uv run ruff format --check .
uv run ruff check .
uv run pyright
uv run pytest
```

`pre-commit install --install-hooks` is needed once per clone to install the
Git hook.

## Documentation

- [Data setup, provenance, and licenses](data/README.md)
- [Preprocessing and training configurations](configs/README.md)
- [Runnable scripts](scripts/README.md)
- [Training artifacts and shared evaluation outputs](outputs/README.md)
- [Exploratory and evaluation notebooks](sandbox/README.md)
- [Source package documentation](src/zoonotic_risk_prediction/README.md)
- [Milestone 1 submission](docs/milestone-1-technical-design-and-repository.md)
- [Milestone 2 proof of concept](docs/milestone-2-proof-of-concept.md)
- [Decision log](docs/decision-log.md)
