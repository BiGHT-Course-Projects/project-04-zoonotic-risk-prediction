"""Prepare model predictions for later evaluation and persistence."""

import numpy as np
import polars as pl
from numpy.typing import NDArray

from zoonotic_risk_prediction.modeling.data import TabularDataset


def prediction_frame(
    dataset: TabularDataset,
    indices: NDArray[np.int64],
    predictions: NDArray[np.float64],
    partition: str,
) -> pl.DataFrame:
    """Return metadata, observed target, and predictions for one partition."""
    if not partition:
        raise ValueError("Prediction partition name must not be empty")
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError("Prediction indices must be a non-empty one-dimensional array")
    if np.any(indices < 0) or np.any(indices >= dataset.features.height):
        raise ValueError("Prediction indices are outside the dataset row range")
    if predictions.ndim != 1 or predictions.shape[0] != indices.shape[0]:
        raise ValueError("Predictions must align with the selected dataset rows")

    return dataset.metadata.gather(indices).with_columns(
        dataset.target.gather(indices),
        pl.Series("prediction", predictions),
        pl.lit(partition).alias("partition"),
    )
