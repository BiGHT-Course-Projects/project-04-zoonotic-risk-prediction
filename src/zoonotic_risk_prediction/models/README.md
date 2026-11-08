# Project Models

This package contains model implementations that need project-specific Python
code. Models available directly from third-party libraries, such as XGBoost,
are configured through Hydra and do not require a module here.

## Negative-Binomial Regressor

`negative_binomial.py` provides `NegativeBinomialRegressor`, an NB2 count
regression model built on `statsmodels`. It standardizes numeric features,
fits an intercept plus feature coefficients, and predicts expected case counts.

The model requires:

- A two-dimensional numeric feature matrix with no missing or infinite values.
- A one-dimensional target vector of non-negative integer counts containing at
  least one positive count.
- Matching feature counts during prediction.

Besides `fit(X, y)` and `predict(X)`, it provides:

- `predict_occurrence(X)` for `P(Y > 0)`.
- `predict_positive_mean(X)` for `E[Y | Y > 0]`.
- `describe(feature_names)` for the fitted `statsmodels` summary.

The named configuration `negative_binomial_yearly_poc` removes incomplete
feature rows before training because this model rejects missing values:

```bash
uv run python scripts/train.py experiment=negative_binomial_yearly_poc
```

See the [modeling pipeline](../modeling/README.md) for model contracts and the
[configuration guide](../../../configs/README.md) for available runs.

## Adding a Model

Use a direct Hydra `_target_` when a library model already implements
`fit(features, target)` and `predict(features)`. Add a project adapter here
only when custom validation, transformation, or prediction behavior is needed.
Weighted training additionally requires a `sample_weight` keyword in `fit`.
