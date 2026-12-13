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


def test_regularized_model_shrinks_coefficients(fitted_data):
    unregularized, features = fitted_data
    rng = np.random.default_rng(7)
    means = np.exp(
        0.8 + 0.5 * (features[:, 0] - features[:, 0].mean()) / features[:, 0].std()
    )
    target = rng.negative_binomial(2, 2 / (2 + means))
    plain = NegativeBinomialRegressor().fit(features, target)
    regularized = NegativeBinomialRegressor(regularization_strength=0.05).fit(
        features, target
    )
    assert regularized.result_ is not None
    assert plain.result_ is not None
    assert regularized.result_.mle_retvals["converged"]
    assert np.linalg.norm(regularized.result_.params[1:-1], 1) < np.linalg.norm(
        plain.result_.params[1:-1], 1
    )
    assert np.isfinite(regularized.predict(features[:10])).all()
    assert regularized.result_.params[-1] > 0
    assert unregularized.regularization_strength == 0


@pytest.mark.parametrize("strength", [-1, float("inf"), float("nan")])
def test_invalid_regularization_strength(strength):
    with pytest.raises(ValueError, match="regularization_strength"):
        NegativeBinomialRegressor(regularization_strength=strength).fit(
            [[0], [1]], [0, 1]
        )


def test_log1p_feature_transform_is_preserved(fitted_data, tmp_path):
    import joblib

    _, features = fitted_data
    features = np.abs(features)
    rng = np.random.default_rng(42)
    target = rng.negative_binomial(2, 0.5, len(features))
    model = NegativeBinomialRegressor(log1p_features=["current_human_count"])
    model.set_feature_names(["current_human_count", "other"])
    model.fit(features, target)
    assert model.scaler_ is not None
    np.testing.assert_allclose(
        np.asarray(model.scaler_.mean_)[0], np.log1p(features[:, 0]).mean()
    )
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_allclose(
        joblib.load(path).predict(features[:5]), model.predict(features[:5])
    )
    with pytest.raises(ValueError, match="non-negative"):
        model.predict([[-1, 1]])
    with pytest.raises(ValueError, match="missing"):
        NegativeBinomialRegressor(log1p_features=["unknown"]).set_feature_names(
            ["other"]
        )
