### 2026-09-21

- **Decision:** Establish the repository architecture and assign project responsibilities.
- **Context:** The team needed a shared structure and clear responsibilities before starting development.
- **Options considered:** Start development without a defined structure; keep all responsibilities fully shared; create a project structure and assign leads.
- **Rationale:** A clear architecture and task ownership reduce duplicated work and improve collaboration.
- **Impact / follow-up:** Use the `src/`, `data/`, `configs/`, `outputs/`, `tests/`, and `docs/` folders. Alexis leads data preparation, Luca leads modelling, and Tanguy leads the interface, while everyone contributes across tasks.

---

### 2026-09-23

- **Decision:** Narrow the disease scope after meeting with David.
- **Context:** There are too many zoonotic diseases to address within the project scope. The team needs to focus on diseases with sufficient data availability and relevance to the WHO.
- **Options considered:** Keep a broad multi-disease scope; select a disease immediately; discuss possible diseases with the coordinator first.
- **Rationale:** The meeting helped the team identify realistic disease candidates and a feasible scope.
- **Impact / follow-up:** Compare candidate diseases based on data availability, relevance, and feasibility before making the final selection.

---

### 2026-09-25

- **Decision:** Focus the prototype on West Nile fever.
- **Context:** After reviewing possible zoonotic diseases, the team needed to select one disease for the prototype.
- **Options considered:** Support multiple zoonotic diseases; focus on one disease; postpone the selection.
- **Rationale:** West Nile fever gives the project a clear and achievable scope. It is also highly relevant to the WHO’s public-health priorities.
- **Impact / follow-up:** Data exploration, modelling, and evaluation will initially focus on West Nile fever. Other diseases can be considered as future extensions.

---

### 2026-10-02

- **Decision:** This log is to complete and explain decisions that were not clear enough in our millestone 1 submission:
1. Data exploration, dataset selection, and preprocessing

The limited amount of detailed data exploration and preprocessing described in Milestone 1 was intentional. A central research challenge of our project is precisely the integration of heterogeneous human, animal, and environmental data. We therefore consider dataset selection, exploration, and harmonization to be a core part of the project rather than merely a preprocessing step before the modelling stage.

At this stage, we had identified and investigated a large number of potential data sources and made initial assumptions about their characteristics, such as the expected predominance of zero or low case counts. However, the exact preprocessing pipeline depends on the actual spatial and temporal resolutions, missingness, reporting delays, and coverage of the selected datasets. We therefore planned to perform this detailed analysis during the first 4 weeks of the project, as explicitly reflected in our work plan.

2. Model selection

We deliberately did not commit to a specific final model before completing the data exploration. In particular, the final prediction target itself had not yet been fixed: we were considering predicting future human case counts as a regression problem, with risk-level classification as a possible alternative.

Consequently, we considered it premature to make a definitive model choice before understanding the target and the available data. Our current leading hypothesis is a tree-based boosting approach such as XGBoost, LightGBM, or CatBoost, but we want to compare this with simpler baselines and finalize the model choice based on the characteristics of the data and the prediction task.

3. Evaluation metrics

For the same reason, we did not intend to define the final evaluation metric before finalizing the prediction target. MAE was proposed as a straightforward provisional metric for the case-count regression formulation, not as a definitive choice. We do not understand the concern that MAE would be invalid because our target cannot take negative values. MAE is based on the absolute difference between predicted and observed values, so non-negative case counts do not make it invalid.

We expect the final metric to be selected after examining the target distribution and the project's actual notion of predictive usefulness. In particular, the expected strong imbalance between zero/low-count observations and elevated case counts may require weighting, complementary metrics, or reporting performance separately across different case-count regimes. We therefore intend to revisit this choice during data exploration.

4. Geographical scope

Our current datasets provide coverage across Europe, so our ideal objective would be to cover the whole of Europe. However, this is not yet definitive, as we still need to assess whether the data quality, coverage, and reporting consistency are sufficiently good across all countries.

We therefore did not want to arbitrarily select a subset of countries before completing this assessment. The final geographical scope and spatial resolution will depend on the results of our data exploration and harmonization.

5. Causal explanations and contributing factors

The mention of “contributing factors” in our proposed interface refers to model-level predictive explanations, i.e. identifying which input variables contribute to a model's prediction. This should not be interpreted as claiming that these factors cause the outbreak.

In fact, our Milestone 1 explicitly listed “Causal explanations” as a non-goal, stating that we would show factors contributing to model predictions without claiming that they establish the causes of an outbreak.

- **Context:** After our weekly meeting with david we noticed that he was very much aligned with us once we discussed and that most of his doubts came from a lack of precision on some of our decision in the millestone 1. We thus wanted to add this decision log to avoid as much ambiguity as possible.
- **Options considered:** -
- **Rationale:** -
- **Impact / follow-up:** -

---

### 2026-10-02

- **Decision:**
We have decided to adapt our plan to the already existing reasearch.
The main decisions are the followings:
1. We are pursuing West Nile Fever as a main disease. The closest paper to our plan was predicting a boolean for an outbreak on a six months forecasting window. We would like to have a better granularity on predictions (regression or at least multiple risk categories) and well as a shorter window. The following extensions will only be done once we have obtained satisfiable results.
2. The first major extension we want to explore is geographical generalization.
From our literature review, we found that, in most of the studies we examined, the features with the highest importance were environmental and weather-related variables, rather than the previous signal from human cases. This makes us believe that a geographical expansion could be possible, since environmental and weather data are generally much easier to obtain, even in lower-income regions or areas where health-related data are more limited.
To assess geographical generalization in regions with limited target data, we could compare predictions with outbreak reports or articles, even where precise case counts are unavailable. We could also use non-open-source datasets solely for validation(not training)to further test whether the approach generalizes beyond areas with readily available open-source data.
3. Another possible extension would be to consider other diseases that depend on similar environmental and climatic factors.
We could create a set of such diseases and investigate whether, by changing only the target variable while keeping a similar approach, we can obtain reasonable performance across different diseases
4. Finally, arguably the biggest addition we can provide to the WHO users is a good plateform for them to get and use the results.
We will thus put a great effort in making our predictions performant but also accessible and comprehensible for non ML users.
- **Context:** After a deeper litterature search, we realized that there are already existing research doing the exact same things as we planned to do. We then read again the papers to look for flaws or missing points given the needs of WHO. We then presented to David a list of possible improvements we thought were reasonable and usefull. The ones validated are presented here.
- **Options considered:** Targeting another disease on the list.
- **Rationale:** Even though some of the papers are great, none of them are perfectly adapted to the needs of WHO. Actually, the paper give us confidence that are initial assumptions and ideas were good. This could allow us to move faster and implement ideas we couldn't have done before.
- **Impact / follow-up:** We will pursue the early stages as planned. We will then try to go a bit faster over the modeling part to give us the possibility to explore the extensions a bit better.

---

### 2026-10-05

- **Decision:** Select ERA5 temperature, dewpoint, precipitation, soil moisture (layers 1–2), wind speed, evaporation, runoff, cloud cover and surface pressure (among 262 possible features).
- **Context:** Environmental signals are needed for West Nile risk modelling.
- **Options considered:** A focused subset or a broader variable selection.
- **Rationale:** These variables describe potentially relevant thermal, moisture and weather conditions.
- **Impact / follow-up:** Test predictive value and remove redundant features.

---

### 2026-10-08

- **Decision:** Use monthly averages for data, with coarser aggregation if needed.
- **Context:** Discussed temporal granularity with teammates.
- **Options considered:** Daily, weekly, monthly or coarser data.
- **Rationale:** Finer granularity may introduce too much noise.
- **Impact / follow-up:** Align datasets monthly and reassess during modelling.

---

### 2026-10-22

- **Decision:** Aggregate data from all datasets across Europe at the NUTS 3 regional level.
- **Context:** Datasets need a common spatial resolution.
- **Options considered:** Grid cells, NUTS 2 or NUTS 3 regions.
- **Rationale:** NUTS 3 provides a consistent regional framework for combining datasets.
- **Impact / follow-up:** Assign locations to NUTS 3 regions and aggregate data accordingly.

---

### 2026-10-26

- **Decision:** Use the 2021 version of the NUTS 3 classification as the common regional framework.
- **Context:** The datasets need to be aggregated on a consistent NUTS 3 classification. The 2021 is the latest version that includes the UK, and existing tools can convert regions to NUTS 2021, but they have not been updated to the 2024 version.
- **Options considered:** NUTS 3 2021 version or NUTS 3 2024 version.
- **Rationale:** NUTS 2021 covers the UK and is supported by existing conversion tools, whereas the 2024 version would require additional conversion work without tool support.
- **Impact / follow-up:** Convert datasets that use a different NUTS version to NUTS 2021, using interpolation based on population proportions where regions have changed.

---

### 2026-10-31

- **Decision:** Assign the nearest mapped weather point to NUTS 3 regions without ERA5 grid points.
- **Context:** The 0.25° ERA5 grid leaves some small or narrow nuts regions without a grid-point centre inside their boundaries.
- **Options considered:** Remove these regions or assign nearby weather data.
- **Rationale:** Preserve geographical coverage and avoid excluding regions solely because of the weather grid’s resolution.
- **Impact / follow-up:** Use the nearest mapped point to a representative location inside each missing region, consistently across months. Treat these values as spatial approximations and assess their impact during modelling.

---

### 2026-11-03

- **Decision:** Use publicly available annual ECDC regional human WNV case counts for 2022–2025 as targets for the POC.
- **Context:** The more detailed surveillance data requested from ECDC are not yet available from them.
- **Options considered:** Wait for the requested data or proceed with the available annual counts.
- **Rationale:** Allow pipeline development and preliminary modelling to proceed with a limited dataset.
- **Impact / follow-up:** This is a temporary, imperfect solution. Annual aggregation and limited historical coverage constrain analysis, and treating absent records as zero may introduce bias. Revisit the targets and these assumptions when the requested ECDC data become available.

---

### 2026-11-05

- **Decision:** Use annual features from the same year as the case counts for the initial POC.
- **Context:** We initially planned to predict monthly cases using lagged features. However, the available public ECDC targets contain annual regional counts.
- **Options considered:** Use previous-year features, use current-year features or wait for monthly targets.
- **Rationale:** We initially planned to lag monthly features to avoid using "future" information. At an annual scale, however, the previous year’s environmental conditions may be less relevant to cases in the target year. For this POC, we therefore use current-year features, acknowledging the resulting leakage if interpreted as forecasting.
- **Impact / follow-up:** Aggregate monthly features annually without applying a lag for the POC.

---

### 2026-11-05

- **Decision:** Use a temporal train/test split without a separate validation set for the POC.
- **Context:** Evaluation should reflect performance on future years. Only four years of data are available for the moment, and no hyperparameter tuning is planned for XGBoost or negative-binomial regression.
- **Options considered:** Random splitting; temporal splitting with or without a validation set.
- **Rationale:** A temporal split matches the intended prediction setting. Without hyperparameter tuning, keeping all earlier years for training makes better use of the limited data.
- **Impact / follow-up:** Train on 2022–2024 and test on 2025. Do not use test results to tune model settings. Introduce temporal validation when tuning is added.

---

### 2026-11-07

- **Decision:** Make missing-feature handling model-specific.
- **Context:** The current negative-binomial implementation requires complete, finite features, while XGBoost supports missing feature values well.
- **Options considered:** Remove incomplete rows for all models or impute missing values.
- **Rationale:** Preserving missing values in the shared dataset avoids discarding observations unnecessarily. However, filtering rows may change which regions are represented.
- **Impact / follow-up:** Drop rows with incomplete features for negative-binomial regression and retain them for XGBoost.

---

### 2026-11-07

- **Decision:** Use negative-binomial regression to predict case counts.
- **Context:** Human WNV case counts vary widely across regions and years, motivating a model that can accommodate overdispersion.
- **Options considered:** Poisson regression, negative-binomial regression.
- **Rationale:** Poisson regression assumes equal conditional mean and variance, which may be too restrictive. Negative-binomial regression allows greater variations, making it a useful choice for epidemic case counts.
- **Impact / follow-up:** Implement NB2 regression using statsmodels.

---

### 2026-11-07

- **Decision:** Use XGBoost as a second model to predict human case counts.
- **Context:** Relationships between environmental, demographic, animal features, and human cases may be complex and nonlinear.
- **Options considered:** XGBoost, LightGBM, CatBoost.
- **Rationale:** XGBoost can capture nonlinear patterns and interactions between features. It also supports missing feature values, allowing us to retain more regions without imputation.
- **Impact / follow-up:** Compare XGBoost with negative-binomial regression and simple baselines on the same test regions.

---

### 2026-11-08

- **Decision:** Connect the UI directly to the Parquet files generated by our models. Users can select a training run and view training predictions, test predictions, and observed data.
- **Context:** The UI previously displayed mock results from a CSV file.
- **Options considered:** Convert the model outputs to CSV or read the Parquet files through a Python server before displaying their contents in the web app.
- **Rationale:** Reading Parquet through a Python server requires more setup but makes the UI easier to use and avoids maintaining duplicate prediction files.
- **Impact / follow-up:** Run the UI through the Python server and retain clear labels distinguishing training predictions, test predictions, and observed data.

---

### 2026-12-02

- **Decision:** Replace each reported `<5` case count with a random draw of 2 or 3.
- **Context:** When reported count is under 5 cases, ECDC does not provide the exact values.
- **Options considered:** Exclude suppressed reports; use a fixed replacement; use a random replacement.
- **Rationale:** A replacement retains these reports for modelling while acknowledging that their exact counts are unavailable.
- **Impact / follow-up:** Draw 2 or 3 with equal probability using a reproducible seed. These values are estimates, not observed counts.

---

### 2026-12-02

- **Decision:** Provide a manual GAUL-to-NUTS mapping for the final dataset, assisted by an LLM, to retain as much geographical information as possible.
- **Context:** Location classifications differ between data sources, and automatic mapping may leave locations unresolved.
- **Options considered:** Discard unmatched locations; rely only on automatic mapping; supplement it with a manually prepared mapping.
- **Rationale:** A reviewed manual mapping can recover information that would otherwise be lost.
- **Impact / follow-up:** Check the proposed mappings, especially ambiguous and one-to-many matches, before using them. Document unresolved locations and any exclusions.

---

### 2026-12-02

- **Decision:** Exclude Kosovo, the UK and Switzerland from the monthly regional target dataset.
- **Context:** Reporting is not consistent across all locations. Switzerland is not part of the EU, the UK is no longer part of the EU, and Kosovo's reports lack precise locations.
- **Options considered:** Include all reported countries; exclude locations that cannot be consistently included.
- **Rationale:** Inconsistent reporting and insufficient geographical detail prevent these locations from being included consistently in the regional target dataset.
- **Impact / follow-up:** Apply the exclusions during preprocessing and document their effect on geographical coverage. This limits the earlier objective of UK coverage under NUTS 2021.

---

### 2026-12-06

- **Decision:** Use provisional risk-level bins of `<1`, `1 to 5`, `5 to 10`, and `10+` cases while waiting for WHO guidance.
- **Context:** The team has not received an answer from WHO on suitable risk levels.
- **Options considered:** Wait for WHO guidance; use project-defined bins; revise the bins when guidance becomes available.
- **Rationale:** The project needs an interpretable way to present risk while acknowledging that the thresholds have not been validated by WHO.
- **Impact / follow-up:** Clarify how values exactly at 1, 5, and 10 are assigned so that the bins are mutually exclusive and exhaustive. Revisit the thresholds if WHO provides guidance.

---

### 2026-12-08

- **Decision:** Exclude the COVID-19 years, without additionally restricting the dataset to recent years or countries that have reported cases.
- **Context:** Pandemic conditions and reporting may be out of distribution. Reporting also appeared more complete from 2018 onwards, and some countries may not report cases, potentially introducing bias.
- **Options considered:** Retain all data; exclude COVID-19 years; use only years from 2018 onwards; use only countries that have reported cases.
- **Rationale:** We compared restricted datasets and chose to remove the unusual pandemic period rather than apply the other restrictions.
- **Impact / follow-up:** Document the excluded years and compare results with data that retains them, without assuming that any improvement proves its cause.

---

### 2026-12-09

- **Decision:** Use Optuna for hyperparameter tuning with weighted MAE as the point-model objective.
- **Context:** Model settings need systematic tuning, and errors across case-count levels may not be equally important.
- **Options considered:** Manual tuning; automated tuning with unweighted MAE; automated tuning with weighted MAE.
- **Rationale:** Optuna delegates the search, while weighting allows the tuning objective to reflect the project's priorities across case counts.
- **Impact / follow-up:** Document the weights and search space, tune on a validation set, and keep the test set separate from tuning. This supersedes the earlier no-tuning approach for the POC when tuning is introduced.

---

### 2026-12-09

- **Decision:** Use a multi-criterion objective when tuning quantile models with Optuna.
- **Context:** A quantile model's usefulness cannot necessarily be captured by a single point-prediction error.
- **Options considered:** Tune using a single error measure; use an objective that accounts for multiple aspects of quantile predictions.
- **Rationale:** Considering multiple aspects can better reflect the intended use of prediction intervals.
- **Impact / follow-up:** Specify and justify the objective, its component metrics and their relative weights before interpreting tuning results; evaluate on held-out data.
