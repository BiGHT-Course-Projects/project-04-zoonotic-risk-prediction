"""Model-independent fitting and prediction helpers."""

from collections.abc import Callable
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray


class Regressor(Protocol):
    """Minimum scikit-learn-style interface required for unweighted training."""

    def fit(
        self, features: NDArray[np.float64], target: NDArray[np.float64], /
    ) -> object:
        """Fit the model to feature rows and their targets."""
        ...

    def predict(self, features: NDArray[np.float64], /) -> NDArray[np.float64]:
        """Return one prediction for every feature row."""
        ...


def _validate_training_arrays(
    features: NDArray[np.float64],
    target: NDArray[np.float64],
    sample_weight: NDArray[np.float64] | None,
) -> None:
    """Validate aligned, non-empty arrays before calling a model."""
    if features.ndim != 2:
        raise ValueError("Training features must be two-dimensional")
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("Training features must contain at least one row and column")
    if target.ndim != 1:
        raise ValueError("Training targets must be one-dimensional")
    if target.shape[0] != features.shape[0]:
        raise ValueError("Training features and targets must have the same row count")
    if sample_weight is not None:
        if sample_weight.ndim != 1:
            raise ValueError("Sample weights must be one-dimensional")
        if sample_weight.shape[0] != features.shape[0]:
            raise ValueError("Sample weights must have the same row count as features")


def fit_regressor(
    model: Regressor,
    features: NDArray[np.float64],
    target: NDArray[np.float64],
    sample_weight: NDArray[np.float64] | None = None,
) -> Regressor:
    """Fit a regressor, requiring sample-weight support when weights are supplied."""
    _validate_training_arrays(features, target, sample_weight)
    if sample_weight is None:
        model.fit(features, target)
        return model

    # The base protocol permits unweighted models; weighted fitting is a runtime
    # capability required only when sample weights are configured.
    fit = cast(Callable[..., object], model.fit)
    fit(features, target, sample_weight=sample_weight)
    return model


def predict_regressor(
    model: Regressor, features: NDArray[np.float64], *, outputs: int = 1
) -> NDArray[np.float64]:
    """Return validated predictions for a non-empty two-dimensional feature matrix."""
    if features.ndim != 2:
        raise ValueError("Prediction features must be two-dimensional")
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("Prediction features must contain at least one row and column")
    predictions = np.asarray(model.predict(features), dtype=np.float64)
    if outputs == 1 and predictions.ndim == 2 and predictions.shape[1] == 1:
        predictions = predictions[:, 0]
    if outputs == 1 and predictions.ndim != 1:
        raise ValueError("Model predictions must be one-dimensional")
    if outputs > 1 and (predictions.ndim != 2 or predictions.shape[1] != outputs):
        raise ValueError("Model predictions must match the configured outputs")
    if predictions.shape[0] != features.shape[0]:
        raise ValueError("Model predictions must have the same row count as features")
    return predictions
