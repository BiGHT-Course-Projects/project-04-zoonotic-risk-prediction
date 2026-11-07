"""Calculate logarithmic sample weights for count-regression training rows."""

import numpy as np
from numpy.typing import NDArray


def log_count_sample_weights(
    target: NDArray[np.float64], alpha: float = 1.0
) -> NDArray[np.float64]:
    """Return ``1 + alpha * log(1 + target)`` for training case counts."""
    if target.ndim != 1:
        raise ValueError("Training targets for weighting must be one-dimensional")
    if target.size == 0:
        raise ValueError("Training targets for weighting must not be empty")
    if not np.isfinite(target).all():
        raise ValueError("Training targets for weighting must be finite")
    if (target < 0).any():
        raise ValueError("Training targets for weighting must be non-negative")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("Sample-weight alpha must be finite and non-negative")
    return 1 + alpha * np.log1p(target)
