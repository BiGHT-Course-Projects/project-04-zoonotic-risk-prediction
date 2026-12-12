"""Temporal train/test splitting for tabular datasets."""

from dataclasses import dataclass

import numpy as np

from zoonotic_risk_prediction.modeling.data import TabularDataset
from zoonotic_risk_prediction.modeling.splitting import SplitIndices


@dataclass(frozen=True)
class TemporalSplitter:
    """Split by target year, with an optional validation boundary.

    Without validation, train before ``test_year``. Otherwise, train before
    ``validation_year`` and validate from that year until ``test_year``.
    Test includes ``test_year`` and all later years.
    """

    test_year: int
    validation_year: int | None = None

    def split(self, dataset: TabularDataset) -> SplitIndices:
        """Assign rows using the required ``year`` metadata column."""
        if self.validation_year is not None and self.validation_year >= self.test_year:
            raise ValueError("validation_year must be before test_year")
        if "year" not in dataset.metadata.columns:
            raise ValueError("Temporal splitting requires a 'year' metadata column")
        years = dataset.metadata.get_column("year")
        if years.null_count():
            raise ValueError("Temporal splitting does not allow null years")
        if years.dtype.is_numeric() is False:
            raise ValueError("Temporal splitting requires numeric years")

        values = np.asarray(years, dtype=np.int64)
        train_end = (
            self.validation_year if self.validation_year is not None else self.test_year
        )
        return SplitIndices(
            train=np.flatnonzero(values < train_end).astype(np.int64),
            test=np.flatnonzero(values >= self.test_year).astype(np.int64),
            validation=(
                np.flatnonzero(
                    (values >= self.validation_year) & (values < self.test_year)
                ).astype(np.int64)
                if self.validation_year is not None
                else None
            ),
        )
