# Contribution Statement

Complete this statement before the final submission. This is one shared team document,
signed or explicitly approved by all team members.

| Member | Main contributions | Evidence |
|---|---|---|
| Tanguy Vésy (@TonyVesy) | Led the forecast interface, built the animal data pipeline, and evaluated modelling alternatives. | [Animal features][39] · [Forecast map][90] · [Hurdle experiment][83] · [Detailed contributions](#tanguy-vésy) |

## Tanguy Vésy

### Animal data and preprocessing

I [explored GBIF bird and mosquito records][24] and [assessed a separate dataset of animals tested for West Nile virus][29]. The testing records were too sparse across European regions and years to support a monthly feature. I kept that analysis for reference and used GBIF observation records in the pipeline. A zero means that no qualifying report was available, so it cannot establish that a species was absent.

In [PR #39][39], I aggregated observations by species, NUTS-3 region and month. After team review, I aligned the preprocessor with our shared NUTS 2021 boundaries and function signature. I used the previous month's observations to avoid using information from the forecast month. I [tested the December-to-January shift, invalid records and aggregation across batches](../tests/test_animal_preprocessing.py).

### Forecast interface and integration

I built the [interactive Europe map][47] and replaced its demo predictions with model outputs. I added [monthly XGBoost forecasts, SHAP explanations and a tutorial][87], then [one-, two- and three-month horizons and rates per 100,000 residents][90] so users could compare regions of different sizes.

The training exports lacked target months and forecast origin dates. I [recovered the dates from the feature tables](../frontend/README.md) and verified that the models reproduced the point and quantile predictions before enabling each horizon. I added [tests that reject mismatched exports](../tests/test_prepare_ui_run.py) and [browser tests](../frontend/tests/ui.spec.js) covering horizon changes, touch navigation and a bug where fractional predictions could disagree with the map legend.

I built the [GitHub Pages version][92] so visitors could explore saved forecasts on a phone without installing the project. I reduced the map download size and tested it on my Mac, iPad and iPhone. The static site needs refreshed snapshots when forecasts change. Users still need the local Python app to run predictions on their own inputs.

### Modelling and evaluation

In [PR #83][83], I explored the first stage of a hurdle model. Most region-months had zero reported cases, so I tested whether XGBoost could identify months with at least one case. I selected the threshold on 2025 data by maximising F1 to balance false alerts against missed cases. On the [January–November 2026 holdout][hurdle], the classifier achieved 67.4% precision and 53.3% recall. It missed 216 of 462 positive region-months. I recommended against adding this stage to the forecasting pipeline, and we closed the PR without merging it.

I also [analysed the negative binomial model][70], translating standardised coefficients into changes in expected case counts and explaining how to interpret binary presence features.

### Documentation and presentation

I [documented data sources and licences][51], updated the [Milestone 2 forecast scope and remaining work](milestone-2-proof-of-concept.md), and [added the team's presentation slides][69]. I also integrated the three-step video walkthrough into the local interface to demonstrate how to use the forecasts.

## Confirmation

Each member confirms that the contributions above are accurate.

> Ideally, each contributor should add their own confirmation in a separate commit
> so that repository history confirms who approved the statement.

| Member | Date | Signature or signed approval |
|---|---|---|
| Tanguy Vésy | | Pending personal approval |

[24]: https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction/pull/24
[29]: https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction/pull/29
[39]: https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction/pull/39
[47]: https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction/pull/47
[51]: https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction/pull/51
[69]: https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction/pull/69
[70]: https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction/pull/70
[83]: https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction/pull/83
[87]: https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction/pull/87
[90]: https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction/pull/90
[92]: https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction/pull/92
[hurdle]: https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction/blob/c075947b3cc35b87c46432ec785a43dd01e6673b/sandbox/results_evaluation/xgboost_hurdle.ipynb
