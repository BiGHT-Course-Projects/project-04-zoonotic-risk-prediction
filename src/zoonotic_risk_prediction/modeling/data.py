"""Load and represent validated tabular modeling datasets."""

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray


@dataclass(frozen=True)
class TabularDataset:
    """Keep model features, target, and non-feature metadata aligned by row."""

    features: pl.DataFrame
    target: pl.Series
    metadata: pl.DataFrame
    feature_names: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate row alignment and the declared feature-column order."""
        row_count = self.features.height
        if self.target.len() != row_count or self.metadata.height != row_count:
            raise ValueError(
                "Features, target, and metadata must have the same row count"
            )
        if self.feature_names != tuple(self.features.columns):
            raise ValueError(
                "feature_names must match the feature DataFrame column order"
            )


def load_tabular_dataset(
    input_path: Path,
    target_column: str,
    metadata_columns: Collection[str],
    drop_incomplete_rows: bool = False,
) -> TabularDataset:
    """Load a Parquet dataset, separating its target, metadata, and numeric features."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Model input must be a Parquet file: {input_path}")
    if target_column in metadata_columns:
        raise ValueError("The target column must not also be metadata")
    if len(metadata_columns) != len(set(metadata_columns)):
        raise ValueError("Metadata columns must not contain duplicates")

    data = pl.read_parquet(input_path)
    required = {target_column, *metadata_columns}
    if missing := sorted(required.difference(data.columns)):
        raise ValueError(f"Dataset is missing configured columns: {missing}")
    if data.schema[target_column].is_numeric() is False:
        raise ValueError(f"Target column must be numeric: {target_column}")
    if data.get_column(target_column).null_count():
        raise ValueError(f"Target column must not contain null values: {target_column}")

    feature_names = tuple(column for column in data.columns if column not in required)
    if not feature_names:
        raise ValueError("Dataset must contain at least one feature column")
    non_numeric = [
        column for column in feature_names if data.schema[column].is_numeric() is False
    ]
    if non_numeric:
        raise ValueError(f"Feature columns must be numeric: {non_numeric}")

    if drop_incomplete_rows:
        data = data.drop_nulls(subset=list(feature_names))
        data = data.filter(
            pl.all_horizontal(pl.col(column).is_finite() for column in feature_names)
        )

    if data.height == 0:
        raise ValueError("No complete rows remain")

    return TabularDataset(
        features=data.select(feature_names),
        target=data.get_column(target_column),
        metadata=data.select(metadata_columns),
        feature_names=feature_names,
    )


def to_model_arrays(
    dataset: TabularDataset, indices: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Select rows and convert numerical model inputs to aligned NumPy arrays."""
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError("Partition indices must be a non-empty one-dimensional array")
    if np.any(indices < 0) or np.any(indices >= dataset.features.height):
        raise ValueError("Partition indices are outside the dataset row range")

    feature_rows = dataset.features.gather(indices).with_columns(
        pl.all().cast(pl.Float64).fill_null(float("nan"))
    )
    target_rows = dataset.target.gather(indices).cast(pl.Float64)
    features = np.asarray(feature_rows.to_numpy(), dtype=np.float64)
    target = np.asarray(target_rows.to_numpy(), dtype=np.float64)
    if np.isinf(features).any():
        raise ValueError("Model features must be finite or NaN")
    if not np.isfinite(target).all():
        raise ValueError("Model targets must be finite")
    return features, target
