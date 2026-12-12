# Notebooks

This directory contains exploratory notebooks used to investigate data sources,
audit preprocessing outputs, and inspect proof-of-concept model results. They
are working analyses rather than production pipeline steps.

Run notebooks from the repository root with the project environment:

```bash
uv sync
uv run jupyter lab
```

Some notebooks require source data or model outputs that are not committed to
the repository. See `data/README.md` for data locations and copy any required
artifacts from the shared drive while preserving their project-relative paths.

## Data Exploration

| Notebook | Description |
| --- | --- |
| `data_exploration/animal_gbif.ipynb` | Documents the selection, retrieval, sampling, and exploratory analysis of GBIF occurrence records for WNV-relevant animal species. Full-download cells require GBIF credentials and are marked not to run. |
| `data_exploration/environment_era5.ipynb` | Explores ERA5 monthly environmental variables as potential WNV predictors, including coverage, units, distributions, and spatial aggregation. |
| `data_exploration/nuts3_demographics.ipynb` | Audits source demographic datasets, their coverage, join keys, missingness, distributions, and maps before preprocessing. |
| `data_exploration/nuts3_interactive_map.ipynb` | Provides an interactive map for looking up the NUTS-3 region containing a clicked coordinate. |
| `data_exploration/nuts3_temporal_granularity_exploration.ipynb` | Examines changes between NUTS-3 boundary editions and their impact on assigning historical observations to regions. |
| `data_exploration/targets_ecdc_yearly.ipynb` | Harmonizes the available 2022--2025 ECDC annual WNV case files into region-year target data for the proof of concept. |
| `data_exploration/wnv_host_prevalence_analysis.ipynb` | Explores the WNV host-prevalence dataset and records decisions about whether and how it could become a model feature. |

## Results Evaluation

Predictions for the two annual POC notebooks are available on the shared drive under
`outputs/`. To run them locally, replace the repository's local `outputs/`
folder with the `outputs/` folder from the shared drive, preserving its
directory structure.

| Notebook | Description |
| --- | --- |
| `results_evaluation/negative_binomial_evaluation.ipynb` | Evaluates the negative-binomial proof-of-concept model against simple baselines and examines prediction errors. Update `RUN_DIR` to point to locally available predictions. |
| `results_evaluation/xgboost_yearly_poc_analysis.ipynb` | Compares weighted and unweighted yearly XGBoost proof-of-concept runs using maps, regression metrics, case-detection metrics, annual observed cases, and the largest missed outbreak. It expects model outputs under `outputs/train/`. |
| `results_evaluation/xgboost_hurdle.ipynb` | Trains only the zero-vs-positive XGBoost classifier on the supplied monthly 2010–2026 h1 dataset. Selects its probability threshold on 2025, refits on 2010–2025 and evaluates classification on January–November 2026. Saves the classifier, binary predictions and classification metrics under `outputs/hurdle_classifier/`. |

The annual notebooks use interim proof-of-concept data and outputs. The hurdle
notebook uses the supplied monthly dataset and documents its time alignment,
test coverage and provenance limits. These experiments guide future work;
they do not establish final-model performance.
