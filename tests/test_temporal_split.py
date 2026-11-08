import numpy as np
import polars as pl

from zoonotic_risk_prediction.modeling.data import TabularDataset
from zoonotic_risk_prediction.modeling.temporal_split import TemporalSplitter


def test_temporal_split_uses_test_year_as_an_inclusive_boundary() -> None:
    dataset = TabularDataset(
        features=pl.DataFrame({"feature": [1.0, 2.0, 3.0, 4.0]}),
        target=pl.Series("target", [1, 2, 3, 4]),
        metadata=pl.DataFrame({"year": [2025, 2023, 2024, 2022]}),
        feature_names=("feature",),
    )

    split = TemporalSplitter(test_year=2024).split(dataset)

    np.testing.assert_array_equal(split.train, [1, 3])
    np.testing.assert_array_equal(split.test, [0, 2])
