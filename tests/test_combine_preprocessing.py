import logging
from pathlib import Path

import polars as pl
import pytest

from zoonotic_risk_prediction.preprocessing import human_cases
from zoonotic_risk_prediction.preprocessing.combine import (
    combine_features,
    combine_to_parquet,
    ensure_output_absent,
    output_path,
    select_features,
    write_parquet,
)


def _targets(
    _: Path, end_year: int, years: int, horizon: int, seed: int
) -> pl.DataFrame:
    assert (end_year, years) == (2024, 1)
    assert (horizon, seed) == (1, 0)
    return pl.DataFrame(
        {
            "country_id": ["AA001", "AA002", "AA003", "AA004", "AA005"],
            "year": [2024] * 5,
            "month": [1] * 5,
            "target": [0, 2, None, 1, None],
        }
    )


def _density(_: Path, __: int, ___: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "country_id": ["AA001", "AA003"],
            "year": [2024, 2024],
            "month": [1, 1],
            "density": [0.0, 3.0],
        }
    )


def _gdp(_: Path, __: int, ___: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "country_id": ["AA001"],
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
            "country_id": "AA001",
            "year": 2024,
            "month": 1,
            "target": 0,
            "density": 0.0,
            "gdp": 4.0,
            "origin_year": 2023,
            "origin_month": 12,
        },
        {
            "country_id": "AA003",
            "year": 2024,
            "month": 1,
            "target": None,
            "density": 3.0,
            "gdp": None,
            "origin_year": 2023,
            "origin_month": 12,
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

    assert result.columns == [
        "country_id",
        "year",
        "month",
        "target",
        "density",
        "origin_year",
        "origin_month",
    ]


def test_combine_rejects_duplicate_feature_keys() -> None:
    def duplicates(_: Path, __: int, ___: int) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "country_id": ["AA001", "AA001"],
                "year": [2024, 2024],
                "month": [1, 1],
                "x": [1, 2],
            }
        )

    with pytest.raises(
        ValueError, match="duplicate rows for keys: country_id, year, month"
    ):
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
        "output/features_country_2023-2024_h1_seed0_density.parquet"
    )
    with pytest.raises(ValueError, match="Duplicate preprocessors"):
        select_features(preprocessors, features=["density", "density"])


def test_combine_treats_nan_features_as_missing() -> None:
    def targets(_: Path, __: int, ___: int, ____: int, _____: int) -> pl.DataFrame:
        return pl.DataFrame(
            {"country_id": ["AA001"], "year": [2024], "month": [1], "target": [0]}
        )

    def nan_feature(_: Path, __: int, ___: int) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "country_id": ["AA001"],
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
    destination = tmp_path / "features_country_2024-2024_h1_seed0_all.parquet"
    destination.touch()

    def should_not_run(_: Path, __: int, ___: int) -> pl.DataFrame:
        raise AssertionError("preprocessor should not run when output exists")

    def target_should_not_run(
        _: Path, __: int, ___: int, ____: int, _____: int
    ) -> pl.DataFrame:
        raise AssertionError("target preprocessor should not run when output exists")

    with pytest.raises(FileExistsError, match="remove the previous file"):
        combine_to_parquet(
            Path("targets"),
            {"density": Path("density")},
            tmp_path,
            2024,
            1,
            target_preprocessor=target_should_not_run,
            preprocessors={"density": should_not_run},
        )


@pytest.mark.parametrize(
    ("horizon", "current", "last_year", "feature", "feature_years", "origin"),
    [
        (1, 22, 11, 10.0, (2020, 1), (2019, 12)),
        (2, 17, 11, 5.0, (2020, 2), (2019, 11)),
        (12, 11, 11, 8.0, (2020, 2), (2019, 1)),
        (13, 7, None, 6.0, (2019, 1), (2018, 12)),
    ],
)
def test_country_combination_aligns_horizon_and_preserves_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    horizon: int,
    current: int,
    last_year: int | None,
    feature: float,
    feature_years: tuple[int, int],
    origin: tuple[int, int],
) -> None:
    source = tmp_path / "targets.csv"
    pl.DataFrame(
        {
            "ReportingCountry": ["FR"] * 5,
            "ReportYear": [2018, 2019, 2019, 2019, 2020],
            "ReportMonth": [12, 1, 11, 12, 1],
            "NumberOfCases": ["7", "11", "17", "22", "33"],
        }
    ).write_csv(source)
    monkeypatch.setattr(human_cases, "_load_nuts3_ids", lambda: ("FR001",))
    calls = []

    def feature_preprocessor(_: Path, end_year: int, years: int) -> pl.DataFrame:
        calls.append((end_year, years))
        return pl.DataFrame(
            {
                "country_id": ["FR", "FR", "FR", "FR"],
                "year": [2019, 2019, 2019, 2020],
                "month": [1, 2, 12, 1],
                "value": [6.0, 8.0, 5.0, 10.0],
            }
        )

    result = combine_features(
        source,
        {"environment": Path("unused")},
        2020,
        1,
        target_preprocessor=human_cases.preprocess_human_cases,
        preprocessors={"environment": feature_preprocessor},
        horizon_months=horizon,
    )
    january = result.filter(pl.col("month") == 1).row(0, named=True)
    assert calls == [feature_years]
    assert january["target"] == 33
    assert january["current_country_cases"] == current
    assert january["same_month_last_year_cases"] == last_year
    assert january["value"] == feature
    assert (january["origin_year"], january["origin_month"]) == origin


def test_human_history_keeps_row_when_other_features_missing() -> None:
    def targets(_: Path, __: int, ___: int, ____: int, _____: int) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "country_id": ["FR"],
                "year": [2020],
                "month": [1],
                "target": [3],
                "current_country_cases": [0],
            }
        )

    def missing(_: Path, __: int, ___: int) -> pl.DataFrame:
        return pl.DataFrame(
            schema={
                "country_id": pl.String,
                "year": pl.Int64,
                "month": pl.Int64,
                "weather": pl.Float64,
            }
        )

    result = combine_features(
        Path("targets"),
        {"environment": Path("source")},
        2020,
        1,
        target_preprocessor=targets,
        preprocessors={"environment": missing},
    )
    assert result.height == 1
    assert result["current_country_cases"].item() == 0
    assert result["weather"].item() is None
