"""Calibrate quantile prediction intervals using held-out observations."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class IntervalCalibration:
    """A nonnegative split-conformal expansion learned from calibration rows."""

    coverage: float
    adjustment: float
    sample_count: int
    rank: int

    def apply(
        self, lower: NDArray[np.float64], upper: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Order crossed endpoints, then expand both sides by the fitted amount."""
        lower, upper = _validate_bounds(lower, upper)
        return np.minimum(lower, upper) - self.adjustment, np.maximum(
            lower, upper
        ) + self.adjustment


def _validate_bounds(
    lower: NDArray[np.float64], upper: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    if lower.ndim != 1 or lower.size == 0 or upper.shape != lower.shape:
        raise ValueError(
            "Interval bounds must be non-empty aligned one-dimensional arrays"
        )
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise ValueError("Interval bounds must be finite")
    return lower, upper


def calibrate_interval(
    observed: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    coverage: float = 0.9,
) -> IntervalCalibration:
    """Fit an unweighted non-shrinking split-conformal interval adjustment.

    Quantile endpoints are ordered before scoring. Scores are the distance
    outside the interval, floored at zero. Coverage is marginal and its usual
    finite-sample guarantee requires exchangeability of calibration and future
    observations; it is not guaranteed for spatially dependent time series.
    """
    lower, upper = _validate_bounds(lower, upper)
    observed = np.asarray(observed, dtype=np.float64)
    if observed.shape != lower.shape or not np.isfinite(observed).all():
        raise ValueError("Observed counts must be finite and aligned with intervals")
    if (observed < 0).any():
        raise ValueError("Observed counts must be non-negative")
    if not np.isfinite(coverage) or not 0 < coverage < 1:
        raise ValueError("Coverage must be strictly between zero and one")
    rank = ceil((len(observed) + 1) * coverage)
    if rank > len(observed):
        raise ValueError(
            "Not enough calibration observations for the requested coverage"
        )
    low = np.minimum(lower, upper)
    high = np.maximum(lower, upper)
    scores = np.maximum(np.maximum(low - observed, observed - high), 0.0)
    adjustment = float(np.partition(scores, rank - 1)[rank - 1])
    return IntervalCalibration(coverage, adjustment, len(observed), rank)
