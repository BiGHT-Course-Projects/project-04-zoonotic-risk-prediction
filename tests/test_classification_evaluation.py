import numpy as np
import pytest

from zoonotic_risk_prediction.modeling.bins import CountBins
from zoonotic_risk_prediction.modeling.classification_evaluation import (
    classification_confusion,
    classification_metrics,
)


def test_classification_metrics_support_missing_classes_and_ordered_errors() -> None:
    bins = CountBins([1, 5], ["0", "1–4", "5+"])
    actual = np.array([0, 1, 1])
    predicted = np.array([1, 0, 1])
    probabilities = np.array([[0.4, 0.5, 0.1], [0.6, 0.3, 0.1], [0.1, 0.8, 0.1]])
    metrics = classification_metrics(actual, predicted, probabilities, bins)
    assert metrics["accuracy"] == pytest.approx(1 / 3)
    assert metrics["class_2_support"] == 0
    assert "class_2_recall" not in metrics
    assert metrics["underestimated_count"] == 1
    assert metrics["overestimated_count"] == 1
    assert metrics["threshold_1_tp"] == 1
    assert metrics["threshold_1_fp"] == 1
    assert metrics["threshold_1_fn"] == 1
    assert "threshold_5_recall" not in metrics
    confusion = classification_confusion(actual, predicted, bins)
    assert confusion.height == 9
    assert (
        confusion.filter(confusion["true_class"] == 2)["row_fraction"].null_count() == 3
    )


def test_classification_metrics_reject_invalid_probabilities() -> None:
    with pytest.raises(ValueError, match="Invalid classification"):
        classification_metrics(
            np.array([0]),
            np.array([0]),
            np.array([[0.9, 0.9]]),
            CountBins([1], ["0", "1+"]),
        )
