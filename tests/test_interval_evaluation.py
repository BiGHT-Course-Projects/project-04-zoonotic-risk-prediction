import numpy as np
import pytest

from zoonotic_risk_prediction.modeling.interval_evaluation import interval_metrics


def test_interval_metrics_balancing_crossing_and_quantile_order():
    actual = np.array([0.0, 2.0, 4.0])
    # Columns deliberately in q95, q05, q50 order; first row has crossed endpoints.
    predictions = np.array([[0, 1, 0.5], [3, 1, 2], [2, 0, 1]])
    metrics = interval_metrics(actual, predictions, np.array([0.95, 0.05, 0.5]))
    # Scores: 1, 2 and 42. Zero and positive groups receive equal weight.
    assert metrics["balanced_interval_score"] == pytest.approx(11.5)
    assert metrics["interval_score"] == pytest.approx(15)
    assert metrics["coverage"] == pytest.approx(2 / 3)
    assert metrics["crossing_rate"] == pytest.approx(1 / 3)
    assert metrics["endpoint_crossing_rate"] == pytest.approx(1 / 3)
    assert metrics["positive_count"] == 2


@pytest.mark.parametrize(
    ("actual", "predictions", "quantiles", "share", "message"),
    [
        ([0, 1], [[0, 0, 1]], [0.05, 0.5, 0.95], 0.5, "Predictions"),
        ([0, 0], [[0, 0, 1]] * 2, [0.05, 0.5, 0.95], 0.5, "both zero"),
        ([0, 1], [[0, 0, 1]] * 2, [0.1, 0.5, 0.9], 0.5, "Quantile"),
        ([0, 1], [[0, 0, 1]] * 2, [0.05, 0.5, 0.95], 1.1, "positive_share"),
        ([0, -1], [[0, 0, 1]] * 2, [0.05, 0.5, 0.95], 0.5, "non-negative"),
    ],
)
def test_interval_metrics_reject_invalid_inputs(
    actual, predictions, quantiles, share, message
):
    with pytest.raises(ValueError, match=message):
        interval_metrics(
            np.array(actual), np.array(predictions), np.array(quantiles), share
        )
