"""Configurable, deterministic class labels for observed case counts."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from numbers import Integral

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CountBins:
    """Define classes using inclusive lower bounds for the higher classes."""

    thresholds: Sequence[int]
    labels: Sequence[str]

    def __post_init__(self) -> None:
        """Validate and freeze the configured boundaries and labels."""
        thresholds = tuple(self.thresholds)
        labels = tuple(self.labels)
        if not thresholds or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value <= 0
            for value in thresholds
        ):
            raise ValueError("Bin thresholds must be positive integers")
        if any(left >= right for left, right in pairwise(thresholds)):
            raise ValueError("Bin thresholds must be strictly increasing")
        if len(labels) != len(thresholds) + 1:
            raise ValueError("Bin labels must have one more entry than thresholds")
        if any(not isinstance(label, str) or not label.strip() for label in labels):
            raise ValueError("Bin labels must be non-empty strings")
        if len({label.strip() for label in labels}) != len(labels):
            raise ValueError("Bin labels must be unique")
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "labels", labels)

    def transform(self, counts: NDArray[np.float64]) -> NDArray[np.int64]:
        """Assign zero-based class IDs to finite non-negative case counts."""
        values = np.asarray(counts)
        if values.ndim != 1:
            raise ValueError("Case counts must be one-dimensional")
        if not np.issubdtype(values.dtype, np.number) or np.issubdtype(
            values.dtype, np.complexfloating
        ):
            raise ValueError("Case counts must be numeric")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Case counts must be finite and non-negative")
        return np.asarray(np.digitize(values, self.thresholds), dtype=np.int64)

    def to_dict(self) -> dict[str, list[int] | list[str]]:
        """Return the JSON-compatible mapping needed to interpret class IDs."""
        return {
            "thresholds": [int(value) for value in self.thresholds],
            "labels": list(self.labels),
        }
