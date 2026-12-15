"""Evaluation for ordered case-count classes."""

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.metrics import log_loss

from zoonotic_risk_prediction.modeling.bins import CountBins


def classification_metrics(
    actual: NDArray[np.int64],
    predicted: NDArray[np.int64],
    probabilities: NDArray[np.float64],
    bins: CountBins,
) -> dict[str, float | int]:
    """Return overall, per-class and threshold metrics on unweighted rows.

    Undefined per-class precision/recall and threshold ratios are omitted.
    Macro scores use zero for undefined classes, including absent classes.
    """
    classes = np.arange(len(bins.labels))
    if (
        actual.ndim != 1
        or actual.size == 0
        or predicted.shape != actual.shape
        or probabilities.shape != (actual.size, len(classes))
        or not np.isin(actual, classes).all()
        or not np.isin(predicted, classes).all()
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1.0)
    ):
        raise ValueError("Invalid classification labels or probabilities")
    support = np.bincount(actual, minlength=len(classes))
    predicted_support = np.bincount(predicted, minlength=len(classes))
    correct = np.bincount(actual[actual == predicted], minlength=len(classes))
    precision = np.divide(
        correct,
        predicted_support,
        out=np.zeros(len(classes)),
        where=predicted_support != 0,
    )
    recall = np.divide(correct, support, out=np.zeros(len(classes)), where=support != 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(len(classes)),
        where=(precision + recall) != 0,
    )
    result: dict[str, float | int] = {
        "count": int(actual.size),
        "accuracy": float(np.mean(actual == predicted)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_precision": float(np.average(precision, weights=support)),
        "weighted_recall": float(np.average(recall, weights=support)),
        "weighted_f1": float(np.average(f1, weights=support)),
        "log_loss": float(log_loss(actual, probabilities, labels=classes)),
        "underestimated_count": int(np.sum(predicted < actual)),
        "overestimated_count": int(np.sum(predicted > actual)),
        "underestimated_fraction": float(np.mean(predicted < actual)),
        "overestimated_fraction": float(np.mean(predicted > actual)),
        "mean_class_distance": float(np.mean(np.abs(predicted - actual))),
        "higher_class_predicted_lowest": int(np.sum((actual > 0) & (predicted == 0))),
    }
    for i in classes:
        result[f"class_{i}_support"] = int(support[i])
        result[f"class_{i}_correct"] = int(np.sum((actual == i) & (predicted == i)))
        if predicted_support[i]:
            result[f"class_{i}_precision"] = float(precision[i])
        if support[i]:
            result[f"class_{i}_recall"] = float(recall[i])
        if support[i] or predicted_support[i]:
            result[f"class_{i}_f1"] = float(f1[i])
    for i, threshold in enumerate(bins.thresholds, start=1):
        event, alert = actual >= i, predicted >= i
        tp = int(np.sum(event & alert))
        fp = int(np.sum(~event & alert))
        fn = int(np.sum(event & ~alert))
        prefix = f"threshold_{threshold}"
        result.update({f"{prefix}_tp": tp, f"{prefix}_fp": fp, f"{prefix}_fn": fn})
        if tp + fp:
            result[f"{prefix}_precision"] = tp / (tp + fp)
        if tp + fn:
            result[f"{prefix}_recall"] = tp / (tp + fn)
    return result


def classification_confusion(
    actual: NDArray[np.int64], predicted: NDArray[np.int64], bins: CountBins
) -> pl.DataFrame:
    """Return every observed/predicted class pair, including empty rows."""
    counts = np.zeros((len(bins.labels), len(bins.labels)), dtype=np.int64)
    np.add.at(counts, (actual, predicted), 1)
    totals = counts.sum(axis=1)
    return pl.DataFrame(
        [
            {
                "true_class": i,
                "true_label": label,
                "predicted_class": j,
                "predicted_label": predicted_label,
                "count": int(counts[i, j]),
                "row_fraction": float(counts[i, j] / totals[i]) if totals[i] else None,
            }
            for i, label in enumerate(bins.labels)
            for j, predicted_label in enumerate(bins.labels)
        ]
    )
