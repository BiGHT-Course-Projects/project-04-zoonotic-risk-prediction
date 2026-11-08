# Milestone 2: Proof Of Concept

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

### No Simulated or Mocked Data

The core preprocessing and model-training pipeline uses real, publicly available data. The ECDC targets are an interim substitute for the requested dataset, not simulated targets. The interface reads saved model predictions.

## Current Evaluation Results

The following results are **exploratory and should be interpreted cautiously**. They come from a short interim dataset and a retrospective task that uses same-year features. They are not representative of the intended monthly prediction task or of the performance we expect from the final model. We report them to identify questions worth investigating when the intended dataset becomes available.

### Evaluation Setup

All models were trained on 2022–2024 and evaluated on the held-out year 2025. No hyperparameter tuning was performed.

We report **mean absolute error (MAE)**, the average absolute difference between predicted and observed cases per region, and **root mean squared error (RMSE)**, which gives more weight to large errors.

### Case-Count Results

| Model | Test regions | MAE | RMSE | Observed cases | Predicted cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weighted XGBoost | 1,309 | 1.650 | 7.910 | 1,110 | 2,049 |
| Unweighted XGBoost | 1,309 | 1.527 | 7.534 | 1,110 | 1,851 |
| Negative binomial | 1,200 | 1.580 | 11.311 | 1,048 | 1,712 |

The negative-binomial model cannot handle missing feature values, so its configuration removes incomplete rows before training and evaluation. Its results are therefore calculated on fewer regions than the XGBoost results and are **not a strictly like-for-like comparison**. For the XGBoost notebook metrics, negative predictions are floored to zero before evaluation.

### Case Detection

We also evaluated whether XGBoost identifies regions with cases, using a threshold of **0.5 cases** on both observed counts and floored predictions.

| Model | Recall | Precision | False positives |
| --- | ---: | ---: | ---: |
| Weighted XGBoost | 80.1% | 27.2% | 334 |
| Unweighted XGBoost | 75.6% | 27.8% | 307 |

The weighted run identifies more affected regions, but also produces more false alerts. Both runs have low precision: only around 27% of regions flagged as having cases actually reported cases.

### Observations and Limitations

- All three runs overpredict the total number of cases in their respective test regions.
- Both XGBoost runs strongly underpredict the largest observed outbreak: the highest-case test region reported **217 cases**, while the weighted and unweighted models predicted approximately **3.25** and **2.37**, respectively.
- XGBoost training errors are much lower than test errors, suggesting overfitting to the small training dataset.
- Both an always-zero prediction and the previous year's observed count achieve lower MAE and RMSE than our models.

These observations are **preliminary lessons from the proof of concept, not conclusions about the final model**. The limited annual data, same-year feature aggregation, and single held-out year make it impossible to assess performance on the intended monthly task reliably. We will revisit the models, metrics, weighting, and validation strategy when the intended dataset is available.

Detailed analyses are available in the [XGBoost evaluation notebook](../sandbox/results_evaluation/xgboost_yearly_poc_analysis.ipynb) and the [negative-binomial evaluation notebook](../sandbox/results_evaluation/negative_binomial_evaluation.ipynb).

## Unresolved Technical Risks

In our [Milestone 1 risk assessment](milestone-1-technical-design-and-repository.md#risks-and-fallback-plans), we identified data availability and quality, harmonization across geographic and temporal resolutions, and the possibility that models might not outperform simple baselines as our main risks. These remain relevant, but the proof of concept has made them more concrete: we now have a working pipeline using interim data, while access to the intended ECDC targets remains delayed. Our data exploration has also highlighted uneven observation and reporting coverage. In addition, stakeholder requirements have emerged as a risk because we have not yet had the opportunity to discuss the system with WHO.

### Delayed ECDC Target Data

The requested monthly ECDC data has not yet arrived, although ECDC has confirmed that it can provide it. Further delay would reduce the time available to preprocess the final targets, train models, and evaluate the intended forecasting task. We will continue to follow up with ECDC and prepare the pipeline for the data.

### Sparse and Biased Observations

Human cases are rare and may be unevenly reported across regions and years. GBIF animal observations also depend on where and how frequently people record species. Models could therefore learn reporting patterns or miss outbreaks in areas with limited observations. We will examine data coverage and model performance across regions and case-count ranges, compare results with simple baselines, and document where evidence is limited.

### Unclear Stakeholder Requirements

We have not yet had the opportunity to discuss the system with WHO. As a result, expectations for risk categories, useful outputs, and the relative importance of false alerts and missed outbreaks remain uncertain. We plan to discuss these requirements with WHO before finalizing risk definitions and evaluation priorities.

## Updated Project Scope

Our overall goal remains the same: combine human, animal, and environmental data to estimate West Nile virus (WNV) risk in Europe and make the results accessible to public-health users. Since Milestone 1, we have made the geographical scope, data sources, and modelling approach more concrete, while adapting the proof of concept to the data currently available.

- **What stayed:** We focus on WNV in Europe, using historical data and batch processing. The intended users remain public-health surveillance teams and field epidemiologists. The project remains a research prototype; global coverage, multiple diseases, real-time surveillance, production deployment, and causal explanations remain outside the core scope.
- **What became more specific:** We selected the **2021 NUTS-3 regions** as the common geographical framework for the features and map. The current dataset combines ERA5 environmental variables, Eurostat demographic indicators, GBIF bird and mosquito observations, and ECDC human case counts. Instead of the provisional linear-regression or random-forest baselines discussed in Milestone 1, we implemented **negative-binomial regression and XGBoost**, including weighted and unweighted XGBoost experiments.
- **What was added or implemented:** We built preprocessing and data-harmonization functions, a combined Parquet dataset, and a reusable **Hydra-configured training pipeline** that saves models, predictions, and experiment configurations. Evaluation notebooks compare saved predictions with observed cases. We also implemented an interactive NUTS-3 map where users can select a model run, inspect observed and predicted case counts, and distinguish training results from test results.
- **What was reduced or deferred:** While waiting for the requested monthly ECDC data covering more than 15 years, the proof of concept uses **annual case counts for 2022–2025**, training on 2022–2024 and testing on 2025. Same-year feature averages make this a retrospective estimation task, rather than the prospective forecasting task planned in Milestone 1. Monthly forecasting remains the intended direction, but this is still open for discussion. A separate validation set, geographical holdouts, automated evaluation, uncertainty estimates, and explanations of contributing factors are not yet implemented. Public-health risk categories also remain to be agreed with WHO.


## Plan For The Remaining Six Weeks

Our priority is to turn the current end-to-end proof of concept into a reproducible, well-evaluated prototype. The exact prediction horizon remains open for discussion and depends on the requested ECDC data and WHO feedback. We will continue work on evaluation and usability while waiting for those data.

| Week | Main tasks | Milestone / deliverable |
| --- | --- | --- |
| **1–3 — Finalize the dataset and improve the models** | If the requested data arrive, implement and test their preprocessing and align them with the NUTS-3 2021 features. Compare negative-binomial regression and XGBoost on the same evaluation rows, tune a limited number of configurations using validation data where sufficient history is available, and examine errors by region and case burden. Test the contribution of each feature group and the effect of weighted training. | A versioned dataset with reproducible preprocessing, a documented model comparison, and a justified model choice with an error analysis. |
| **4–5 — Assess expansion beyond Europe** | Assess the availability and comparability of human case, animal, environmental, and demographic data outside Europe. Identify alternatives to NUTS-3 regions and the adaptations needed in preprocessing. If suitable data are available, pilot the pipeline in one additional country or region and evaluate model transferability against local observations. | A feasibility assessment identifying data gaps, required adaptations, and, if possible, results from a pilot outside Europe. This tests the potential for global expansion without committing to worldwide coverage. |
| **6 — Freeze, verify, and present** | Freeze the selected configuration and run the final evaluation. Verify the workflow from a clean setup, complete the report and decision log, and prepare the presentation and a repeatable demonstration. Clearly distinguish measured results, retrospective estimates, and future work. | A reproducible final release, evaluation summary, final report, andvpresentation. |

**Data contingency:** If the requested ECDC data are still unavailable after Week 2, we will have to change our plans

## Features Moved To Stretch Goals

The main blocker has been access to the requested ECDC data, which we have still not received. Consequently, development and evaluation of the model for the intended prediction task are deferred to the final milestone, subject to receiving suitable data. The models implemented so far are proof-of-concept baselines using the 2022-2025 annual dataset.

Other than that, no core feature has been removed from the project scope.
