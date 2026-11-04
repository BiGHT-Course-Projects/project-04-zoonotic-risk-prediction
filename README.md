# AI-Powered Disease Risk Prediction System For Zoonotic Disease Outbreaks

This project develops a machine-learning model that assigns a West Nile fever risk level to geographical areas. It combines available human, animal, and environmental data to identify areas that may require increased public-health surveillance.

The model is intended to support researchers and public-health teams by providing an accessible risk estimate. It is not intended to replace official surveillance systems or clinical decision-making.

## Team

- Luca Reiter, luca.reiter@epfl.ch
- Alexis Rufer, alexis.rufer@epfl.ch
- Tanguy Vésy, tanguy.vesy@epfl.ch

## Setup and Local Health Check

After installing uv, open a terminal in the project folder and run the following commands to install dependencies, enable the commit hooks, and run the project checks.

```bash
uv sync
uv run pre-commit install --install-hooks
uv run pre-commit run --all-files
uv run ruff format --check .
uv run ruff check .
uv run pyright
uv run pytest
```

The `pre-commit install --install-hooks` command needs to be run once for each clone. It installs the Git pre-commit hook, so the configured checks run automatically whenever you commit.

## Risk Map UI Prototype

Run the standalone map interface from the repository root:

```bash
.venv/bin/python -m http.server 4173 --bind 127.0.0.1 --directory frontend
```

Open <http://127.0.0.1:4173/>. The interface uses real NUTS 2021 borders and clearly labeled synthetic risk values. See [the frontend guide](frontend/README.md) for features, data sources, and implementation details.

## Run the Smoke Pipeline

The current smoke pipeline checks that the project can load data, make a simple prediction, and save an output file. It uses the fictional dataset in `data/dummy_data.csv`.

## How to Test

Run the smoke pipeline from the repository root:

```bash
uv run python scripts/run_smoke_pipeline.py
```

Check that `outputs/predictions.csv` has been created and contains the dummy predictions.

The data are fictional. The model simply copies the current week's human case count as the prediction for the next week.

## Data

The current smoke pipeline uses fictional data stored in `data/dummy_data.csv`.
This dataset is included so every contributor can run the same example.

Information about future data sources, licensing, and provenance is available in:

- [`data/README.md`](data/README.md)
- [`data/data-provenance.md`](data/data-provenance.md)
- [`data/DATASET_LICENSE.md`](data/DATASET_LICENSE.md)

## Current Limitations

- The current dataset is fictional and is only used to verify that the pipeline runs.
- The baseline model copies the current week's human case count as the next week's prediction.
- The model has not yet been evaluated with real-world data.
- The system is not intended for clinical decision-making or to replace official surveillance systems.



## Where To Find Things

- [Course overview and schedule](https://bight.light-laboratory.org/)
- [Project Documentation](https://bight.light-laboratory.org/project-documentation/student/index.html) — overview, milestones, rubrics, and guides
- [Project Briefs](https://bight.light-laboratory.org/project-documentation/projects/index.html) — becomes available after the Week 1 lecture
- [Project Setup Guide](https://bight.light-laboratory.org/project-documentation/student/index.html?step=3) — repository setup, `uv`, CI, pre-commit, data expectations
- [Project Management 101](https://bight.light-laboratory.org/project-documentation/student/index.html?step=2) — team roles, scope control, workflow
- Key project decisions — record them in [`docs/decision-log.md`](docs/decision-log.md)
- [Milestone 1 instructions](https://bight.light-laboratory.org/project-documentation/student/index.html?step=6)
- [Milestone 2 instructions](https://bight.light-laboratory.org/project-documentation/student/index.html?step=7)
- [Project Rubrics](https://bight.light-laboratory.org/project-documentation/student/index.html?step=10)
