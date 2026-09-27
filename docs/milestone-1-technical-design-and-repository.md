# Milestone 1: Technical Design and Reproducible Repository

> This template gives you the structure. Fill each section with content from your
> assigned project brief. See the full [Milestone 1 instructions] for the required
> content, rubric, and repository state requirements.

[the full Milestone 1 instructions]: https://bight.light-laboratory.org/project-documentation/student/index.html?step=6

## Team

We are a team of three friends who have known each other since high school: Alexis, Luca, and Tanguy.We have worked together before and know each other well. Each of us brings different skills and strengths to the team.
Alexis completed a computer vision Bachelor’s thesis at the ECEO lab in collaboration with the Swiss Federal Office of Topography (Swisstopo) to detect large rocks across Switzerland. Swisstopo now uses his model to support its rock annotation workflow. He has been working with multimodal data and is confortbale with it. He also built an Android app during the Software Construction course, which would support the project’s mobile app development.
During a six-month internship at Migros Online, Luca independently developed a product-popularity forecasting system that is now used in production. His work covered data mining, feature engineering, training, evaluation, code restructuring, cloud integration, documentation, and knowledge transfer. 
As for Tanguy, he has already worked with the LiGHT lab on LegiTron with David Sasu as an ML4Science project. 
He also brings experience working with ONG's like CSCS, as well as project in the scope of master courses.

We are all have a general interest in the whole process of the project and are mostly excited about collaborating with a real organisation giving not only purpose to our project but also responsabilities.

## Problem Statement

Zoonotic disease risks are increasing because of emerging pathogens, increased human-animal interaction, environmental change, and global mobility. Currently, the main problem is that the data for all those interlinked factors are usually fragmented across sectors and rarely analysed together in time to support early warning. This makes it very challenging to identify areas at elevated risk of outbreaks to prioritize surveillance and preparedness activities. On top of that, the GIS and modelling expertise required can limit accessibility for public health surveillance teams and field epidemiologists. 
The goal of this project for WHO is to build a scalable automated risk detection platform which integrates and analyses human, animal, and environmental data to map the risks and predict zoonotic disease outbreaks. It will support users in identifying locations that may need closer surveillance and exploring the evidence contributing to each risk estimate.
This is important as it would enable automated country-owned hotspot detection, while making decisions reproducible and consistent. 
We will focus on their highest relevance disease, the West Nile Fever, with the aim that it would be possible to reproduce, scale and adapt our project and pipeline to other zoonotic diseases. It is an ideal disease to tackle first as it is very dependent on all of our three main factors that we want to incorporate  (human, animal and climate/environment).


## Intended Users And Context

The intended users include Ministries of Health, Surveillance Teams, Epidemic Preparedness and Response Teams​ and Field Epidemiologists​.
These users are public health professionals who understand disease surveillance but may have little experience with programming, GIS, or machine learning. They should be comfortable with basic digital tools, such as using a web browser, navigating dashboards, selecting filters, and reading charts or maps. They would use the tool from an office or coordination centre with internet access.
The goal is that the modelling is country owned and that the tool can be used independently. The tool should help reduce the users workload and enable faster responses, while keeping the results reproducible.
They would use a web dashboard to inspect geographical risk estimates and identify areas that may warrant closer surveillance.


## Core Use Cases

Identify high-risk areas to support surveillance and preparedness planning.
Public health surveillance and epidemic preparedness teams review predicted West Nile fever risk to identify areas that may warrant closer surveillance and prioritize preparedness efforts. They can inspect the evidence contributing to each risk estimate and its uncertainty.


## Non-Goals

1. Multiple diseases: We will focus on West Nile fever. Adapting the pipeline to other zoonotic diseases is a possible future extension.
2. Global coverage: We will develop and evaluate the prototype for a selected geographical area, depending on data availability.
3. A production-ready surveillance system: We will build a research prototype. Operational deployment, integration into national health systems, and ongoing maintenance are outside this semester’s scope.
4. Real-time surveillance: We will use historical data and batch processing, without continuously ingesting live surveillance feeds.
5. Causal explanations: We will show factors contributing to model predictions, without claiming that these establish the causes of an outbreak.


## System Architecture

We would retrieve three different types of data: weather data, animal data, and human case data. The first step would be to retrieve and curate these datasets separately. Then, we would harmonize the data (for example, in terms of temporal granularity, geographical resolution, units, and missing values) and join the records based on time and location. We will train on earlier periods and validate on later periods, using only predictors available at each prediction date. Any preprocessing learned from data, such as imputation or scaling, will be fitted on the training data only. Geographical holdouts will separately assess generalization to unseen locations.
The data collection and curation steps could run as separate pipelines. The harmonized data would be stored in a common database, and the model would take data from this database to produce risk predictions for each location.
The next step would be to build the model. We were thinking about simple architectures for the baseline, such as linear regression or a random forest. We could then upgrade the model based on our performance and the amount of data we have to justify using a more complex architecture. Given the relatively simple architecture and modest computational requirements, we will initially run the data pipelines and model on our personal computers. For further improvements, we will probably need to use SCITAS to train potentially bigger models.
The user would then have to fill the input field of his current state data in the interface, which will output a map showcasing the areas of risk in three possible states: high risk, medium risk and low risk, as well as the number of reported human cases in that unit during the forecast window and the most contributing factors to the result.
main constraints: Data access, data heterogeneity, especially differences in geographical and temporal resolution, as well as data quantity and quality. It is very difficult to know how reliable the data and the reporting are. For example a problem could be the delay between an event and its reporting, particularly for animal and human cases. 

Trust: As its intended use is for high stakes decisions, we would like to have a model that we can trust and that is able to recognize its limitations by providing uncertainty estimates. It should also indicate which factors increase or decrease the predicted risk in order to explain its reasoning.

Evidence: We would evaluate the model using historical data and test whether it can predict reported human case counts. that were not included during training. We would use a temporal and geographical split to avoid evaluating the model on data that are too similar to the training data.

Scale: We will choose a geographical and temporal resolution supported by data coverage, reporting consistency, and sufficient observations for meaningful evaluation. We will initially focus on a selected European region or set of countries, expanding only if data availability permits. But the goal is that our methods and pipeline are robust and structured so that it can be reproduced and scaled for the others regions and diseases.

Uncertainty: We will evaluate uncertainty using a method appropriate to the selected prediction target. We will separately flag missing or outdated inputs and assess sensitivity to plausible reporting delays and missing data. Underreporting and other sources of uncertainty that we cannot quantify will be documented explicitly.


## Data, Models, APIs, And Dependencies

Datasets:
Ideally the datasets should all be opensourced. We will continuously try to find more datasets during the projects as we narrow down our exact needs. We will also see the data available from WHO as David told us about potential data from them. If needed we will also look and ask for access to extra datasets from the likes of national health agencies (for example we read that in Turkey enhanced surveillance and reporting has been in place since 2011 by the national health agency, but we could find their data). Currently our potential open sourced datasets are the following: 
Open Meteo (https://open-meteo.com/): Provides reliable weather data across the whole world and also provides forecasts.
ERA5 (https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land?tab=download): Provides long-term data on temperature, precipitation, soil moisture, and other environmental variables, which could be useful for predicting mosquito populations.
ECDC (https://www.ecdc.europa.eu/en/topics-z/west-nile-virus-infection/surveillance-and-updates-west-nile-virus-infection): Provides European human West Nile case counts and regional informations.
CDC ArboNet (https://www.cdc.gov/west-nile-virus/data-maps/historic-data.html): Provides long-term US county-level annual case data, useful for training and evaluating yearly risk predictions.
Turkish national surveillance data (access pending): Could provide additional human West Nile case records for evaluating the model in Türkiye, subject to confirming availability and resolution.
WAHIS (https://wahis.woah.org/#/dashboards/country-or-disease-dashboard): World per country presence of West Nile Fever on 6 months intervals.
FAO EMPRES-i+ (https://empres-i.apps.fao.org/diseases): Provides publicly reported animal disease events, potentially useful for identifying West Nile circulation before human cases occur.
VectorByte (https://vectorbyte.crc.nd.edu/explore-vecdyn): Provides vector abundance time series, useful for investigating how mosquito populations relate to weather and human cases.
GBIF (https://www.gbif.org/occurrence/search): Global georeferenced species observations, including mosquitoes and birds

Models: We still have to decide whether we want to use linear regression from Scikit-learn or use a tree-based algorithm, such as a random forest from Scikit-learn,  as a baseline. This will depend on the prediction target, data availability, and initial data exploration. We have not had enough time to deeply inspect the data yet, so it is difficult to make a precise decision at this stage. More complex models will be considered only if their performance on validation data justifies the added complexity. 
Prediction target: Our provisional target is the number of reported human West Nile fever cases per geographical unit during a defined future window. We will confirm the spatial unit and forecast horizon after auditing dataset coverage and resolution. We can then use this predicted value to bin it in the 3 risk categories (How we chose the conditions of those risk categories still has to be determined). The fallback is annotating the datasets with a label of the risk level and then do classification.
Data assumptions: We assume that weather, animal, and human case data can be matched by location and time, and also that enough historical observations are available to train and evaluate the model. 

Split: For temporal evaluation, we will divide the data chronologically into training, validation, and test sets. We will train on the earliest periods, use a later period for model selection and tuning, and reserve the latest period for final testing after model selection. Separately, we will use geographical holdouts to assess generalization to unseen regions. Preprocessing steps learned from data will be fitted only on the training set, and predictors will include only information available at the prediction date. The exact dates and geographical holdouts will be determined after inspecting data coverage.
Baseline: We would start with a simple linear regression for predicting the number of cases or a decision tree/random forest for predicting risk levels.

Metrics: The evaluation metrics will depend on the final prediction target and initial data exploration. We will consider MAE for case-count prediction, or precision, recall, and F1-score for classification. We expect an imbalance between observations with few or no cases and those with elevated case counts, so weighting or reporting performance separately across these groups will likely be necessary to ensure that common low-risk observations do not dominate the evaluation.

Failure modes: The model could fail because of missing data, underreporting, reporting delays, or differences in temporal / geographical resolution.

Validity risks: The relationships learned from historical data may change over time or may not generalize to other regions. Predictions may also be less reliable in areas with limited data.


## Evaluation Strategy

As mentioned before, we will evaluate forecasts using chronological training, validation, and test sets, reserving the latest period for final testing. Separate geographical holdouts will assess generalization to unseen regions. We will use different metrics depending on the type of model to assess the quality of its predictions. Later, we could use the baseline to compare the performance of more complex models. We will also check whether the model is able to identify cases where its predictions are less reliable. If we find similar technologies for other diseases, we could also compare their performance with ours. For us, the project must reproducibly connect data ingestion, harmonization, prediction, and an interactive risk map. Users must be able to inspect a location’s prediction, its contributing factors, and available uncertainty information. Predictive success will mean improving on the predefined baseline on the primary held-out metric, with results also examined across regions and periods. We will conduct a small walkthrough of the core user task to identify usability problems.
Operational deployment is a longer-term objective. If the model does not outperform the baseline, a rigorous evaluation identifying the limitations and necessary improvements will still provide a useful research outcome.


## Risks And Fallback Plans

The main risks are related to the availability and quality of the data. Some regions probably have missing or less accurate data, which would make the predictions less reliable. If this happens, we could focus on the regions with better quality data. 
Another risk is that the weather, animal, and human datasets cannot be correctly matched because they use different locations and time periods. In this case, we can adjust the geographical or temporal granularity, or use interpolation to fill some of the gaps.
Finally, the final model may not perform better than a simple baseline. If this happens, we would keep the baseline as the main result (and try to understand where the model failed).


## Team Responsibilities

We are starting by all exploring the data and the project together to have a common base knowledge of the problem, the context and the data that we have available.
On a general basis, we like to collaborate closely throughout the project. This allows us to continuously challenge our ideas and build a deeper knowledge of the overall subject. Nonetheless, given the time constraint, it is important that we are efficient and that our work is not overlapping too much (Doing 3 times the same task). Thus the three main parts of the project have a single person in charge of it. That person has the responsibility of overviewing the whole task as well as coordinating the subtasks given to each member. The ownership has been given based on our strength. Alexis is responsible for the data mining and data harmonization, as he already encountered a similar challenge for his bachelor project. Luca is focusing on the modeling part as he already did a project for time series prediction in his internship. Finally, Tanguy has the most experience with UI so he will take ownership over that part.


## Work Plan

This work plan is provisional and will evolve as we explore the data and discuss the project with WHO. We will explore related components in parallel where useful (model search for example), while keeping the core proof of concept achievable within the semester.

Weeks 1–2: Data retrieval and exploration: Retrieve and inspect the datasets, verify access and quality, and define the provisional prediction target, geographical scope, and forecast horizon. In parallel, explore suitable baseline models and sketch the interface based on the intended user workflow.

Weeks 2–3: Data harmonization and initial development: Create initial features and define evaluation splits. In parallel, implement an initial baseline and develop a basic map interface using sample predictions.

Week 4-5: Integration and Proof-of-concept: Connect data processing, modelling, and visualization into a working pipeline. Produce initial evaluation results and include an explanation signal for predictions.

Weeks 6–9: Model and UI improvement: Improve data coverage and features where needed, compare candidate models against the baseline, and assess errors, robustness, and uncertainty. In parallel, improve the interface and presentation of explanations and prediction reliability, incorporating feedback.

Week 10-11: Optional extensions and contingency margin: Depending on results, WHO priorities, and remaining work, implement a limited extension or consolidate the core functionality. This time will also be used in case of unexpected delays.

Week 12 and the final half-week: Final evaluation and delivery: Finalize model selection, evaluate on the held-out test set, verify reproducibility, complete documentation, and prepare the final demonstration.
