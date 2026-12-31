"""New forecast months keep observed inputs and the correct annual case lag."""

import importlib.util
from pathlib import Path

import polars as pl
import pytest

spec = importlib.util.spec_from_file_location(
    "extend_ui_forecasts",
    Path(__file__).resolve().parents[1] / "scripts/extend_ui_forecasts.py",
)
assert spec and spec.loader
extension = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extension)


@pytest.fixture
def reference():
    return pl.DataFrame(
        {
            "nuts_id": ["IT001"] * 4,
            "year": [2025, 2026, 2026, 2026],
            "month": [12, 1, 10, 11],
            "origin_year": [2025, 2025, 2026, 2026],
            "origin_month": [11, 12, 9, 10],
            "target": [5, 7, 9, 11],
            "current_human_count": [0, 0, 2, 3],
            "human_count_lag_12": [0, 0, 20, 30],
            "t2m": [280.0, 281.0, 289.0, None],
            "population_less_15y": [1.0, 1.1, 1.2, 1.3],
        }
    )


@pytest.mark.parametrize(
    "horizon,dates,counts,histories",
    [
        (1, [], [], []),
        (2, [(2026, 12)], [3], [5]),
        (3, [(2026, 12), (2027, 1)], [2, 3], [5, 7]),
    ],
)
def test_extension_uses_each_original_origin_and_target_relative_history(
    reference, horizon, dates, counts, histories
):
    original = reference.clone()
    result = extension.extend_features(reference, horizon, 2026 * 12 + 10)
    assert result.select("year", "month").rows() == dates
    assert result["current_human_count"].to_list() == counts
    assert result["human_count_lag_12"].to_list() == histories
    assert result["target"].null_count() == result.height
    if result.height:
        assert result["origin_month"][-1] == 10
        assert result["t2m"][-1] is None
        assert result["population_less_15y"][-1] == 1.3
    assert reference.equals(original)


def test_missing_historical_counts_are_rejected_instead_of_filled_with_zero(reference):
    reference = reference.filter(pl.col("month") != 1)
    with pytest.raises(ValueError, match="case history is missing"):
        extension.extend_features(reference, 3, 2026 * 12 + 10)


def test_reference_horizon_is_validated(reference):
    with pytest.raises(ValueError, match="one-month-ahead"):
        extension.extend_features(
            reference.with_columns(pl.col("origin_month") - 1), 2, 2026 * 12 + 10
        )
