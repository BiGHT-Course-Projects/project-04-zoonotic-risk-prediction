"""Temporal train/test splitting for tabular datasets."""

from dataclasses import dataclass

import numpy as np

from zoonotic_risk_prediction.modeling.data import TabularDataset
from zoonotic_risk_prediction.modeling.splitting import SplitIndices


@dataclass(frozen=True)
class TemporalSplitter:
    """POC holdout split without validation or hyperparameter tuning.

    Train before ``test_year`` and test on it and every later year.
    """

    test_year: int

    def split(self, dataset: TabularDataset) -> SplitIndices:
        """Assign rows using the required ``year`` metadata column."""
        if "year" not in dataset.metadata.columns:
            raise ValueError("Temporal splitting requires a 'year' metadata column")
        years = dataset.metadata.get_column("year")
        if years.null_count():
            raise ValueError("Temporal splitting does not allow null years")
        if years.dtype.is_numeric() is False:
            raise ValueError("Temporal splitting requires numeric years")

        values = np.asarray(years, dtype=np.int64)
        return SplitIndices(
            train=np.flatnonzero(values < self.test_year).astype(np.int64),
            test=np.flatnonzero(values >= self.test_year).astype(np.int64),
        )
