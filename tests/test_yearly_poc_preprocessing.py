import logging
from pathlib import Path

import polars as pl
import pytest

from zoonotic_risk_prediction.preprocessing.combine import (
    combine_yearly_poc_features,
    yearly_poc_output_path,
)


def _targets(_: Path, __: int, ___: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "nuts_id": ["AA001", "AA002", "AA003"],
            "year": [2024, 2024, 2024],
            "target": [0, 2, 3],
        }
    )


def _monthly_feature(_: Path, __: int, ___: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "nuts_id": ["AA001", "AA001", "AA002", "AA002"],
            "year": [2024, 2024, 2024, 2024],
            "month": [1, 2, 1, 2],
            "value": [1.0, 3.0, float("nan"), 5.0],
        }
    )


def test_yearly_poc_averages_available_months_and_removes_uncovered_targets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    result = combine_yearly_poc_features(
        Path("targets"),
        {"feature": Path("source")},
        2024,
        1,
        target_preprocessor=_targets,
        preprocessors={"feature": _monthly_feature},
    )

    assert result.to_dicts() == [
        {"nuts_id": "AA001", "year": 2024, "target": 0, "value": 2.0},
        {"nuts_id": "AA002", "year": 2024, "target": 2, "value": 5.0},
    ]
    assert "Removing 1 non-zero target rows" in caplog.text


def test_yearly_poc_output_name_distinguishes_the_open_source_poc() -> None:
    path = yearly_poc_output_path(
        Path("output"), 2025, 4, ["density"], {"density": _monthly_feature}
    )

    assert path == Path("output/features_yearly_poc_2022-2025_all.parquet")
