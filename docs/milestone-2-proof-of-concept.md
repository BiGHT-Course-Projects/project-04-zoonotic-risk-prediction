# Milestone 2: Proof Of Concept

> Your proof of concept should show a thin vertical slice through the system.
> One meaningful path should work end to end, even if simplified.
> See the full [Milestone 2 instructions] for submission details, presentation
> format, and common problems to avoid.

[the full Milestone 2 instructions]: https://bight.light-laboratory.org/project-documentation/student/index.html?step=7

## Status Of The Proof Of Concept

The proof of concept provides an end-to-end path from data preprocessing to model training, evaluation and UI. 

Preprocessing is implemented for all current feature sources: human demographic data, ERA5 environmental data, and GBIF animal observations. The pipeline also processes interim yearly ECDC human case counts. While preprocessing for the intended final target dataset remains to be implemented once that dataset is available, everything else, including the combination functions are ready.

We have invested significant effort in building a reusable training pipeline. New datasets, models, splits, and configurations can be added with minimal changes to the core pipeline. It currently supports weighted and unweighted XGBoost runs and negative-binomial regression. Hydra configurations and runnable scripts make experiments reproducible, while trained models and predictions are saved for later analysis.

Evaluation is currently performed in notebooks using saved predictions, including regression metrics, case-detection metrics, and geographic visualizations. We have not yet implemented an automated evaluation process. This is because we did not have to perform hyperparameter tuning or compare a large number of models and configurations yet. As the performance on the interim dataset would not be representative of the final task.

All simulations and simplifications are discussed in the dedicated section.

## How To Run The Proof Of Concept

The proof of concept can be run in three ways: from raw data, from the preprocessed dataset, or directly from saved model predictions.

### Common Setup

1. Clone the repository and enter the project directory:

   ```bash
   git clone https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction.git
   cd project-04-zoonotic-risk-prediction
2. Install uv (https://docs.astral.sh/uv/) and the project dependencies:
uv sync
3. Download the files required for your chosen option from the shared Drive (https://drive.google.com/drive/folders/1SYI5jADU5gGT13S-1DZ5K5SZOdUq2bZ1?usp=drive_link).

### Option 1 — Run the Complete Pipeline
1. Download the data/ folder from the shared Drive and merge it into the repository's data/ folder. Extract the dataset archives as described in data/README.md (../data/README.md). The whole folder has already the right structure, but don't forget to unzip the zipped files.
2. If data/preprocessed/features_yearly_poc_2022-2025_all.parquet already exists, remove or move it before running preprocessing. The script does not overwrite existing outputs.
3. Run preprocessing. This step takes a few minutes:
uv run python scripts/preprocess_yearly_poc.py
4. Train a model, for example the negative-binomial model:
uv run python scripts/train.py experiment=negative_binomial_yearly_poc
5. Start the interface:
uv run python scripts/serve_ui.py
6. Open <http://127.0.0.1:4173/> and select the newly created run.

### Option 2 — Start From the Preprocessed Dataset
1. Download data/preprocessed/features_yearly_poc_2022-2025_all.parquet from the shared Drive and place it at the same path in the repository.
2. Train a model:
uv run python scripts/train.py experiment=negative_binomial_yearly_poc
3. Start the interface:
uv run python scripts/serve_ui.py
4. Open <http://127.0.0.1:4173/> and select the newly created run.

### Option 3 — Open the Interface With Saved Predictions
1. Download the outputs/ folder from the shared Drive and merge it into the repository's outputs/ folder, preserving the outputs/train/<date>/<time>/ structure.
2. Start the interface:
uv run python scripts/serve_ui.py
3. Open <http://127.0.0.1:4173/> and select a saved model run. The interface reads its predictions directly; it does not retrain the model.

## What Is Simulated, Mocked, Or Simplified

### Interim Target Data

The largest simplification concerns the target data. The proof of concept currently uses **yearly ECDC human case counts for 2022–2025** available on theri website. For the intended system, we expect to use **monthly case data covering more than 15 years**.

We first contacted ECDC to request access on **6 October**. The process has taken longer than expected. ECDC has confirmed that it can provide the requested data, but we have not yet received it. In the meantime, the interim targets allow us to develop and test the end-to-end pipeline. They do not represent the temporal coverage or granularity of the intended task.

### Feature Construction and Geography

For the yearly proof of concept, we deliberately average monthly features over the same year as the target. We expect environmental conditions to provide an important part of the predictive signal, but averaging them over a full year already removes much of their seasonal variation. Using the previous year's average would place the environmental information even further from the cases being predicted and could weaken its relevance.

We therefore chose same-year averages as an interim approximation of the temporal proximity we intend to achieve with previous-month features in the final system. This introduces **data leakage**: a full year's feature values would not be available when predicting cases in advance. The POC results are consequently retrospective and must not be interpreted as prospective forecasting performance. In the intended monthly pipeline, features will use only information available before the prediction period.

Aggregating data to NUTS-3 region-years also compresses variation within regions. GBIF animal occurrence records are used as proxies for host or vector presence; they are not standardized measures of animal abundance or surveillance.

Geographic harmonization is another source of uncertainty. Eurostat demographic data can contain overlapping regions from different NUTS editions, and the edition associated with a particular value is not always clear. The absence of a 2021-to-2024 conversion matrix also limits how completely we can harmonize editions. We have made interim choices and conducted audits available in the notebooks.

### Modeling and Evaluation

The current models are baselines. XGBoost uses untuned library defaults, while negative-binomial regression provides a simple count-model comparison.

We use a single temporal holdout: the models train on 2022–2024 and are tested on 2025. There is no validation partition yet because we have not tuned hyperparameters or selected among many configurations. The interim targets and resulting performance are not representative enough to justify that process.

Evaluation is performed in notebooks using saved predictions rather than through an automated evaluation pipeline. The results help us test the system and identify lessons, but should not be treated as expected final-model performance.

For future experiments, we plan to implement Weights & Biases to track configurations, metrics, and model comparisons as we develop and tune models using the intended dataset.

### Interface and Stakeholder Input

The interface displays predictions from saved training runs. It does not train a model or generate new predictions itself.

We have not yet had the opportunity to discuss requirements with WHO, so some stakeholder expectations remain unclear. In particular, we have not established an agreed public-health risk classification. Assigning case counts to risk levels without specialist input would be arbitrary; we want to discuss with WHO what each risk level should mean before defining it.

### Simulated or Mocked Data

The core preprocessing and model-training pipeline uses real, publicly available data. The ECDC targets are an interim substitute for the requested dataset, not simulated targets. The interface reads saved model predictions.

## Current Evaluation Results

Show evaluation results even if weak. Explain the split, metric, and what the
numbers mean.

## Unresolved Technical Risks

What is still uncertain or broken. Link to your updated risk assessment.

## Updated Project Scope

What changed since Milestone 1. What stayed, what was cut, what was added.

## Plan For The Remaining Six Weeks

Concrete tasks and milestones for the final six weeks before the final
presentation.

## Features Moved To Stretch Goals

Features that were deprioritized and why. Distinguish "dropped" from "deferred
to final".
