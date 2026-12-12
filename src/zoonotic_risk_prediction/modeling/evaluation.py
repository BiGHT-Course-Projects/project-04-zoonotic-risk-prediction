"""Calculate regression metrics and prepare predictions for persistence."""

from collections.abc import Sequence

import numpy as np
import polars as pl
from numpy.typing import NDArray

from zoonotic_risk_prediction.modeling.data import TabularDataset


def regression_metrics(
    actual: NDArray[np.float64], predicted: NDArray[np.float64]
) -> dict[str, float | int]:
    """Calculate count metrics, omitting metrics undefined for the partition.

    Bias is predicted minus actual. R² is omitted for fewer than two rows or
    constant targets; nonzero MAE is omitted when there are no positive targets.
    """
    if actual.ndim != 1 or predicted.ndim != 1 or actual.size == 0:
        raise ValueError("Actual and predicted values must be non-empty 1D arrays")
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted values must have matching shapes")
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted)):
        raise ValueError("Actual and predicted values must be finite")

    errors = predicted - actual
    positive = actual > 0
    metrics: dict[str, float | int] = {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "bias": float(np.mean(errors)),
        "count": int(actual.size),
        "nonzero_count": int(np.count_nonzero(positive)),
    }
    if np.any(positive):
        metrics["nonzero_mae"] = float(np.mean(np.abs(errors[positive])))
    total_variation = float(np.sum((actual - np.mean(actual)) ** 2))
    if actual.size >= 2 and total_variation > 0:
        metrics["r2"] = float(1 - np.sum(errors**2) / total_variation)
    return metrics


RISK_LABELS = ("[0, 1)", "[1, 5)", "[5, 10)", "[10, 20)", "20+")
RISK_NAMES = ("0_1", "1_5", "5_10", "10_20", "20_plus")


def risk_bins(values: NDArray[np.float64]) -> NDArray[np.int64]:
    """Assign counts using thresholds 1, 5, 10 and 20.

    Negative predictions are assigned to the lowest bin without changing the
    values used for regression metrics.
    """
    return np.asarray(np.digitize(values, [1, 5, 10, 20]), dtype=np.int64)


def count_metrics(
    actual: NDArray[np.float64], predicted: NDArray[np.float64], power: float = 1.0
) -> dict[str, float | int]:
    """Return regression, count-weighted, and observed-risk-bin metrics."""
    metrics = regression_metrics(actual, predicted)
    if not np.isfinite(power) or power < 0:
        raise ValueError("Evaluation weight power must be finite and non-negative")
    if np.any(actual < 0):
        raise ValueError("Actual case counts must be non-negative")
    # Normalizing before exponentiation avoids unnecessary overflow.
    weights = ((1 + actual) / (1 + actual.max())) ** power
    error = predicted - actual
    metrics["weighted_mae"] = float(np.average(np.abs(error), weights=weights))
    metrics["weighted_rmse"] = float(np.sqrt(np.average(error**2, weights=weights)))
    observed_bin = risk_bins(actual)
    predicted_bin = risk_bins(predicted)
    metrics["risk_bin_accuracy"] = float(np.mean(observed_bin == predicted_bin))
    for index, name in enumerate(RISK_NAMES):
        selected = observed_bin == index
        metrics[f"bin_{name}_count"] = int(selected.sum())
        if selected.any():
            for metric, value in regression_metrics(
                actual[selected], predicted[selected]
            ).items():
                if metric != "count":
                    metrics[f"bin_{name}_{metric}"] = value
            metrics[f"bin_{name}_accuracy"] = float(
                np.mean(predicted_bin[selected] == index)
            )
    return metrics


def prediction_frame(
    dataset: TabularDataset,
    indices: NDArray[np.int64],
    predictions: NDArray[np.float64],
    partition: str,
    prediction_columns: Sequence[str] = ("prediction",),
) -> pl.DataFrame:
    """Return metadata, observed target, and predictions for one partition."""
    if not partition:
        raise ValueError("Prediction partition name must not be empty")
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError("Prediction indices must be a non-empty one-dimensional array")
    if np.any(indices < 0) or np.any(indices >= dataset.features.height):
        raise ValueError("Prediction indices are outside the dataset row range")
    if predictions.ndim == 1:
        predictions = predictions[:, None]
    if predictions.ndim != 2 or predictions.shape != (
        indices.shape[0],
        len(prediction_columns),
    ):
        raise ValueError("Predictions must align with the selected dataset rows")

    return dataset.metadata.gather(indices).with_columns(
        dataset.target.gather(indices),
        *[
            pl.Series(name, predictions[:, i])
            for i, name in enumerate(prediction_columns)
        ],
        pl.lit(partition).alias("partition"),
    )
