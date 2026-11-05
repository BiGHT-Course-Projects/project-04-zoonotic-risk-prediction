import logging
from pathlib import Path

import polars as pl
import pytest

from zoonotic_risk_prediction.preprocessing.combine import (
    combine_features,
    combine_to_parquet,
    ensure_output_absent,
    output_path,
    select_features,
    write_parquet,
)


def _targets(_: Path, end_year: int, years: int) -> pl.DataFrame:
    assert (end_year, years) == (2024, 1)
    return pl.DataFrame(
        {
            "nuts_id": ["AA001", "AA002", "AA003", "AA004", "AA005"],
            "year": [2024] * 5,
            "month": [1] * 5,
            "target": [0, 2, None, 1, None],
        }
    )


def _density(_: Path, __: int, ___: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "nuts_id": ["AA001", "AA003"],
            "year": [2024, 2024],
            "month": [1, 1],
            "density": [0.0, 3.0],
        }
    )


def _gdp(_: Path, __: int, ___: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "nuts_id": ["AA001"],
            "year": [2024],
            "month": [1],
            "gdp": [4.0],
        }
    )


def test_combine_left_joins_features_and_removes_uncovered_targets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    result = combine_features(
        Path("targets"),
        {"density": Path("density"), "gdp": Path("gdp")},
        2024,
        1,
        target_preprocessor=_targets,
        preprocessors={"density": _density, "gdp": _gdp},
    )

    assert result.to_dicts() == [
        {
            "nuts_id": "AA001",
            "year": 2024,
            "month": 1,
            "target": 0,
            "density": 0.0,
            "gdp": 4.0,
        },
        {
            "nuts_id": "AA003",
            "year": 2024,
            "month": 1,
            "target": None,
            "density": 3.0,
            "gdp": None,
        },
    ]
    assert "Removing 2 non-zero target rows" in caplog.text
    assert "density: 2 rows, 1 feature columns, coverage 2/5 target rows" in caplog.text
    assert "gdp: 1 rows, 1 feature columns, coverage 1/5 target rows" in caplog.text


def test_combine_supports_inclusion_and_exclusion() -> None:
    result = combine_features(
        Path("targets"),
        {"density": Path("density"), "gdp": Path("gdp")},
        2024,
        1,
        target_preprocessor=_targets,
        preprocessors={"density": _density, "gdp": _gdp},
        features=["density", "gdp"],
        exclude=["gdp"],
    )

    assert result.columns == ["nuts_id", "year", "month", "target", "density"]


def test_combine_rejects_duplicate_feature_keys() -> None:
    def duplicates(_: Path, __: int, ___: int) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "nuts_id": ["AA001", "AA001"],
                "year": [2024, 2024],
                "month": [1, 1],
                "x": [1, 2],
            }
        )

    with pytest.raises(ValueError, match="duplicate NUTS3-month rows"):
        combine_features(
            Path("targets"),
            {"duplicates": Path("source")},
            2024,
            1,
            target_preprocessor=_targets,
            preprocessors={"duplicates": duplicates},
        )


def test_selection_and_output_name() -> None:
    preprocessors = {"density": _density, "gdp": _gdp}
    selected = select_features(preprocessors, exclude=["gdp"])

    assert selected == ["density"]
    assert select_features(preprocessors, features=["gdp", "density"]) == [
        "density",
        "gdp",
    ]
    assert output_path(Path("output"), 2024, 2, selected, preprocessors) == Path(
        "output/features_2023-2024_density.parquet"
    )
    with pytest.raises(ValueError, match="Duplicate preprocessors"):
        select_features(preprocessors, features=["density", "density"])


def test_combine_treats_nan_features_as_missing() -> None:
    def targets(_: Path, __: int, ___: int) -> pl.DataFrame:
        return pl.DataFrame(
            {"nuts_id": ["AA001"], "year": [2024], "month": [1], "target": [0]}
        )

    def nan_feature(_: Path, __: int, ___: int) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "nuts_id": ["AA001"],
                "year": [2024],
                "month": [1],
                "value": [float("nan")],
            }
        )

    result = combine_features(
        Path("targets"),
        {"feature": Path("source")},
        2024,
        1,
        target_preprocessor=targets,
        preprocessors={"feature": nan_feature},
    )

    assert result.is_empty()


def test_write_parquet_refuses_existing_output(tmp_path: Path) -> None:
    path = tmp_path / "features.parquet"
    frame = pl.DataFrame({"value": [1]})

    write_parquet(frame, path)
    assert pl.read_parquet(path).to_dicts() == [{"value": 1}]
    with pytest.raises(FileExistsError, match="remove the previous file"):
        ensure_output_absent(path)
    with pytest.raises(FileExistsError, match="remove the previous file"):
        write_parquet(frame, path)


def test_combine_to_parquet_fails_before_running_preprocessors(tmp_path: Path) -> None:
    destination = tmp_path / "features_2024-2024_all.parquet"
    destination.touch()

    def should_not_run(_: Path, __: int, ___: int) -> pl.DataFrame:
        raise AssertionError("preprocessor should not run when output exists")

    with pytest.raises(FileExistsError, match="remove the previous file"):
        combine_to_parquet(
            Path("targets"),
            {"density": Path("density")},
            tmp_path,
            2024,
            1,
            target_preprocessor=should_not_run,
            preprocessors={"density": should_not_run},
        )
