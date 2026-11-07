import numpy as np
import pytest
from scipy.stats import nbinom

from zoonotic_risk_prediction.models.negative_binomial import NegativeBinomialRegressor


@pytest.fixture(scope="module")
def fitted_data():
    """Fit once on reproducible synthetic NB2 counts."""
    rng = np.random.default_rng(42)
    features = rng.normal(size=(600, 2)) * [3, 10] + [10, 100]
    standardized = (features - features.mean(axis=0)) / features.std(axis=0)
    mean = np.exp(0.8 + standardized @ np.array([0.3, -0.2]))
    target = rng.negative_binomial(1 / 0.7, 1 / (1 + 0.7 * mean))
    model = NegativeBinomialRegressor()
    assert model.fit(features, target) is model
    return model, features


def test_predictions_and_training_scaler(fitted_data):
    model, features = fitted_data
    new_features = features[:8] + [2, -5]
    predictions = model.predict(new_features)
    coefficients = model.result_.params
    expected = np.exp(
        coefficients[0] + model.scaler_.transform(new_features) @ coefficients[1:-1]
    )

    assert predictions.shape == (8,)
    assert np.isfinite(predictions).all() and (predictions > 0).all()
    np.testing.assert_allclose(model.scaler_.mean_, features.mean(axis=0))
    np.testing.assert_allclose(model.scaler_.scale_, features.std(axis=0))
    np.testing.assert_allclose(predictions, expected)
    np.testing.assert_allclose(predictions[:1], model.predict(new_features[:1]))


def test_nb_probability_and_conditional_mean(fitted_data):
    model, features = fitted_data
    features = features[:20]
    mean = model.predict(features)
    alpha = model.result_.params[-1]
    probability = model.predict_occurrence(features)
    positive_mean = model.predict_positive_mean(features)

    assert alpha > 0
    assert ((probability >= 0) & (probability <= 1)).all()
    assert (positive_mean >= 1).all()
    np.testing.assert_allclose(
        probability, nbinom.sf(0, 1 / alpha, 1 / (1 + alpha * mean))
    )
    np.testing.assert_allclose(probability * positive_mean, mean)


def test_prediction_requires_fit_and_matching_features(fitted_data):
    with pytest.raises(RuntimeError, match="Fit the model"):
        NegativeBinomialRegressor().predict(np.ones((3, 2)))
    model, _ = fitted_data
    with pytest.raises(ValueError, match="match training features"):
        model.predict(np.ones((3, 1)))


@pytest.mark.parametrize(
    ("features", "target", "message"),
    [
        ([[np.nan], [1], [2]], [0, 1, 2], "missing or infinite"),
        ([[0], [1], [2]], [0, -1, 2], "nonnegative integer"),
        ([[0], [1], [2]], [0, 0.5, 2], "nonnegative integer"),
        ([[0], [1], [2]], [0, 0, 0], "at least one positive"),
    ],
)
def test_invalid_training_data(features, target, message):
    with pytest.raises(ValueError, match=message):
        NegativeBinomialRegressor().fit(features, target)


def test_summary_includes_feature_names(fitted_data):
    model, _ = fitted_data
    summary = model.describe(["temperature", "population"])
    for name in ["intercept", "temperature", "population", "alpha"]:
        assert name in summary
