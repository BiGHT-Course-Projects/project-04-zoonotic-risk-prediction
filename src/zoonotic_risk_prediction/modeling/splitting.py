"""Contracts for assigning tabular dataset rows to training partitions."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from zoonotic_risk_prediction.modeling.data import TabularDataset


@dataclass(frozen=True)
class SplitIndices:
    """Row indices for required train/test and optional validation partitions."""

    train: NDArray[np.int64]
    test: NDArray[np.int64]
    validation: NDArray[np.int64] | None = None

    def validate(self, row_count: int) -> None:
        """Check partition shape, bounds, required rows, and non-overlap."""
        if row_count < 1:
            raise ValueError("row_count must be positive")
        partitions = {"train": self.train, "test": self.test}
        if self.validation is not None:
            partitions["validation"] = self.validation

        for name, indices in partitions.items():
            if indices.ndim != 1:
                raise ValueError(f"{name} indices must be one-dimensional")
            if not np.issubdtype(indices.dtype, np.integer):
                raise ValueError(f"{name} indices must have an integer dtype")
            if indices.size == 0:
                raise ValueError(f"{name} indices must not be empty")
            if np.any(indices < 0) or np.any(indices >= row_count):
                raise ValueError(f"{name} indices are outside the dataset row range")

        all_indices = np.concatenate(list(partitions.values()))
        if np.unique(all_indices).size != all_indices.size:
            raise ValueError("Split partitions must not overlap")


class Splitter(Protocol):
    """Create row assignments without modifying the dataset."""

    def split(self, dataset: TabularDataset) -> SplitIndices:
        """Return required train/test and optional validation row indices."""
        ...


def split_dataset(dataset: TabularDataset, splitter: Splitter) -> SplitIndices:
    """Create and validate row assignments for a loaded dataset."""
    split = splitter.split(dataset)
    split.validate(dataset.features.height)
    return split
