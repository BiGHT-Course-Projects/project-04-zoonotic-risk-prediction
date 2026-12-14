"""Evaluate 90% prediction intervals and individual quantiles."""

import numpy as np
from numpy.typing import NDArray


def interval_metrics(
    actual: NDArray[np.float64],
    predictions: NDArray[np.float64],
    quantiles: NDArray[np.float64],
    positive_share: float = 0.5,
) -> dict[str, float | int]:
    """Score q05–q95 intervals, balancing observed zero and positive rows."""
    actual = np.asarray(actual, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)
    if actual.ndim != 1 or actual.size == 0 or not np.isfinite(actual).all():
        raise ValueError("Actual counts must be non-empty, finite and one-dimensional")
    if (actual < 0).any():
        raise ValueError("Actual counts must be non-negative")
    if (
        quantiles.shape != (3,)
        or not np.isfinite(quantiles).all()
        or not np.allclose(np.sort(quantiles), [0.05, 0.5, 0.95], rtol=0, atol=1e-8)
    ):
        raise ValueError("Quantile tuning requires exactly 0.05, 0.5 and 0.95")
    if predictions.shape != (actual.size, 3) or not np.isfinite(predictions).all():
        raise ValueError(
            "Predictions must be a finite array with one column per quantile"
        )
    if not np.isfinite(positive_share) or not 0 <= positive_share <= 1:
        raise ValueError("positive_share must be finite and between 0 and 1")
    zero, positive = actual == 0, actual > 0
    if not zero.any() or not positive.any():
        raise ValueError("Validation must contain both zero and positive cases")

    order = np.argsort(quantiles)
    q05, q50, q95 = predictions[:, order].T
    lower, upper = np.minimum(q05, q95), np.maximum(q05, q95)
    width = upper - lower
    covered = (actual >= lower) & (actual <= upper)
    score = width + 20 * (np.maximum(lower - actual, 0) + np.maximum(actual - upper, 0))
    result: dict[str, float | int] = {
        "balanced_interval_score": float(
            (1 - positive_share) * score[zero].mean()
            + positive_share * score[positive].mean()
        ),
        "interval_score": float(score.mean()),
        "coverage": float(covered.mean()),
        "mean_width": float(width.mean()),
        "crossing_rate": float(np.mean((q05 > q50) | (q50 > q95))),
        "endpoint_crossing_rate": float(np.mean(q05 > q95)),
    }
    for name, mask in (("zero", zero), ("positive", positive)):
        result[f"{name}_count"] = int(mask.sum())
        result[f"{name}_coverage"] = float(covered[mask].mean())
        result[f"{name}_mean_width"] = float(width[mask].mean())
        result[f"{name}_interval_score"] = float(score[mask].mean())
    for name, q, prediction in (
        ("q05", 0.05, q05),
        ("q50", 0.5, q50),
        ("q95", 0.95, q95),
    ):
        error = actual - prediction
        result[f"pinball_{name}"] = float(np.maximum(q * error, (q - 1) * error).mean())
    return result
