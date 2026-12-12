from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hydra import compose, initialize_config_dir

from zoonotic_risk_prediction.modeling.data import TabularDataset
from zoonotic_risk_prediction.modeling.temporal_split import TemporalSplitter


@pytest.mark.parametrize(
    ("overrides", "validation_year", "test_year"),
    [
        (["model=xgboost"], 2024, 2025),
        (["experiment=xgboost_yearly_poc"], None, 2024),
        (["experiment=negative_binomial_yearly_poc"], None, 2024),
        (["split=temporal_POC", "model=xgboost"], None, 2024),
    ],
)
def test_temporal_split_configuration(
    overrides: list[str], validation_year: int | None, test_year: int
) -> None:
    config_dir = Path(__file__).resolve().parents[1] / "configs" / "modeling"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        config = compose(config_name="config", overrides=overrides)

    assert config.split.get("validation_year") == validation_year
    assert config.split.test_year == test_year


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


def test_temporal_split_with_validation() -> None:
    dataset = TabularDataset(
        features=pl.DataFrame({"feature": [1.0] * 7}),
        target=pl.Series("target", [0] * 7),
        metadata=pl.DataFrame({"year": [2025, 2023, 2024, 2022, 2026, 2027, 2024]}),
        feature_names=("feature",),
    )
    split = TemporalSplitter(test_year=2025, validation_year=2024).split(dataset)
    split.validate(dataset.features.height)
    np.testing.assert_array_equal(split.train, [1, 3])
    np.testing.assert_array_equal(split.validation, [2, 6])
    np.testing.assert_array_equal(split.test, [0, 4, 5])


def test_validation_can_span_multiple_years() -> None:
    dataset = TabularDataset(
        features=pl.DataFrame({"feature": [1.0] * 5}),
        target=pl.Series("target", [0] * 5),
        metadata=pl.DataFrame({"year": [2022, 2023, 2024, 2025, 2026]}),
        feature_names=("feature",),
    )
    split = TemporalSplitter(test_year=2025, validation_year=2023).split(dataset)
    split.validate(dataset.features.height)
    np.testing.assert_array_equal(split.train, [0])
    np.testing.assert_array_equal(split.validation, [1, 2])
    np.testing.assert_array_equal(split.test, [3, 4])


@pytest.mark.parametrize(
    ("splitter", "message"),
    [
        (TemporalSplitter(test_year=2025, validation_year=2025), "validation_year"),
        (TemporalSplitter(test_year=2025, validation_year=2026), "validation_year"),
    ],
)
def test_temporal_split_rejects_invalid_boundaries(
    splitter: TemporalSplitter, message: str
) -> None:
    dataset = TabularDataset(
        features=pl.DataFrame({"feature": [1.0]}),
        target=pl.Series("target", [0]),
        metadata=pl.DataFrame({"year": [2024]}),
        feature_names=("feature",),
    )
    with pytest.raises(ValueError, match=message):
        splitter.split(dataset)
