from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from zoonotic_risk_prediction.modeling.bins import CountBins


def test_count_bins_assigns_inclusive_boundaries() -> None:
    bins = CountBins([1, 5, 10], ["0", "1–4", "5–9", "10+"])

    np.testing.assert_array_equal(
        bins.transform(np.array([0, 1, 4, 5, 9, 10, 100], dtype=np.float64)),
        [0, 1, 1, 2, 2, 3, 3],
    )
    assert bins.to_dict() == {
        "thresholds": [1, 5, 10],
        "labels": ["0", "1–4", "5–9", "10+"],
    }


@pytest.mark.parametrize(
    ("thresholds", "labels", "message"),
    [
        ([], ["all"], "positive integers"),
        ([0], ["0", "1+"], "positive integers"),
        ([True], ["0", "1+"], "positive integers"),
        ([1.5], ["0", "1+"], "positive integers"),
        ([1, 1], ["a", "b", "c"], "strictly increasing"),
        ([5, 1], ["a", "b", "c"], "strictly increasing"),
        ([1], ["0"], "one more"),
        ([1], ["0", "  "], "non-empty"),
        ([1], ["0", " 0 "], "unique"),
    ],
)
def test_count_bins_rejects_invalid_config(
    thresholds: list, labels: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        CountBins(thresholds, labels)


@pytest.mark.parametrize(
    "counts",
    [
        np.array([-1.0]),
        np.array([np.nan]),
        np.array([np.inf]),
        np.array([[0.0]]),
        np.array(["1"]),
    ],
)
def test_count_bins_rejects_invalid_counts(counts: np.ndarray) -> None:
    with pytest.raises(ValueError, match="Case counts"):
        CountBins([1], ["0", "1+"]).transform(counts)


def test_count_bins_config_composes_and_instantiates() -> None:
    config_dir = Path(__file__).resolve().parents[1] / "configs" / "modeling"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        config = compose(config_name="config", overrides=["bins=risk_four_levels"])

    bins = instantiate(config.bins)
    assert isinstance(bins, CountBins)
    np.testing.assert_array_equal(bins.transform(np.array([0.0, 5.0])), [0, 2])
