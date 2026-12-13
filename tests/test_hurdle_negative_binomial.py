import joblib
import numpy as np
import pytest
from scipy.stats import nbinom

from zoonotic_risk_prediction.models.hurdle_negative_binomial import (
    HurdleNegativeBinomialRegressor,
)


@pytest.fixture(scope="module")
def fitted_hurdle():
    rng = np.random.default_rng(42)
    features = rng.normal(size=(3000, 2))
    occurrence = rng.random(3000) < 1 / (1 + np.exp(-(-0.4 + 0.5 * features[:, 0])))
    mean = np.exp(1.5 + 0.2 * features[:, 1])
    counts = rng.negative_binomial(2, 2 / (2 + mean))
    while (counts[occurrence] == 0).any():
        replace = occurrence & (counts == 0)
        counts[replace] = rng.negative_binomial(2, 2 / (2 + mean[replace]))
    counts[~occurrence] = 0
    model = HurdleNegativeBinomialRegressor()
    assert model.fit(features, counts) is model
    return model, features


def test_hurdle_predictions_and_truncation(fitted_hurdle, tmp_path):
    model, features = fitted_hurdle
    X = features[:20]
    probability = model.predict_occurrence(X)
    positive_mean = model.predict_positive_mean(X)
    assert np.all((probability >= 0) & (probability <= 1))
    assert np.all(positive_mean >= 1)
    np.testing.assert_allclose(model.predict(X), probability * positive_mean)
    scaled = model.scaler_.transform(X)
    params = model.positive_model_.params
    base_mean = np.exp(model._add_bias(scaled) @ params[:-1])
    alpha = params[-1]
    zero_prob = nbinom.pmf(0, 1 / alpha, 1 / (1 + alpha * base_mean))
    np.testing.assert_allclose(positive_mean, base_mean / (1 - zero_prob))
    path = tmp_path / "hurdle.joblib"
    joblib.dump(model, path)
    np.testing.assert_allclose(joblib.load(path).predict(X), model.predict(X))


@pytest.mark.parametrize("y", [[0, 0, 0], [1, 2, 3], [0, -1, 2], [0, 0.5, 2]])
def test_invalid_counts(y):
    with pytest.raises(ValueError):
        HurdleNegativeBinomialRegressor().fit([[0], [1], [2]], y)


def test_prediction_requires_fit_and_feature_count(fitted_hurdle):
    with pytest.raises(RuntimeError, match="Fit the model"):
        HurdleNegativeBinomialRegressor().predict([[1]])
    model, _ = fitted_hurdle
    with pytest.raises(ValueError, match="match training features"):
        model.predict([[1]])
