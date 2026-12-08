from pathlib import Path

import polars as pl
import pytest

from zoonotic_risk_prediction.preprocessing import human_cases


def _write_source(path: Path, rows: list[tuple[int, int, str]]) -> None:
    pl.DataFrame(
        {
            "ReportingCountry": ["FR"] * len(rows),
            "ReportYear": [year for year, _, _ in rows],
            "ReportMonth": [month for _, month, _ in rows],
            "NumberOfCases": [count for _, _, count in rows],
        }
    ).write_csv(path)


@pytest.mark.parametrize(
    ("horizon", "current", "last_year"),
    [(1, 22, 11), (2, 17, 11), (12, 11, 11), (13, 7, None)],
)
def test_human_features_use_history_before_target_period(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    horizon: int,
    current: int,
    last_year: int | None,
) -> None:
    source = tmp_path / "targets.csv"
    _write_source(
        source,
        [
            (2018, 12, "7"),
            (2019, 1, "11"),
            (2019, 11, "17"),
            (2019, 12, "22"),
            (2020, 1, "33"),
        ],
    )
    monkeypatch.setattr(human_cases, "_load_nuts3_ids", lambda: ("FR001",))

    result = human_cases.preprocess_human_cases(source, 2020, 1, horizon)

    january = result.filter(pl.col("month") == 1).row(0, named=True)
    assert result.height == 12
    assert january["target"] == 33
    assert january["current_country_cases"] == current
    assert january["same_month_last_year_cases"] == last_year


def test_history_before_source_is_missing_not_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "targets.csv"
    _write_source(source, [(2020, 2, "2")])
    monkeypatch.setattr(human_cases, "_load_nuts3_ids", lambda: ("FR001",))

    result = human_cases.preprocess_human_cases(source, 2020, 1, 1)
    january = result.filter(pl.col("month") == 1).row(0, named=True)
    february = result.filter(pl.col("month") == 2).row(0, named=True)
    assert january["current_country_cases"] is None
    assert january["same_month_last_year_cases"] is None
    assert february["current_country_cases"] == 0


def test_seeded_imputation_matches_target_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "targets.csv"
    _write_source(source, [(2023, 12, "<5")] * 20 + [(2024, 1, "1")])
    monkeypatch.setattr(human_cases, "_load_nuts3_ids", lambda: ("FR001",))

    targets = human_cases.preprocess_targets(source, 2024, 2, target_seed=8)
    result = human_cases.preprocess_human_cases(source, 2024, 1, 1, target_seed=8)
    december = targets.filter((pl.col("year") == 2023) & (pl.col("month") == 12))[
        "target"
    ].item()
    assert (
        result.filter(pl.col("month") == 1)["current_country_cases"].item() == december
    )


def test_rejects_unavailable_target_year_and_invalid_horizon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "targets.csv"
    _write_source(source, [(2020, 1, "2")])
    monkeypatch.setattr(human_cases, "_load_nuts3_ids", lambda: ("FR001",))
    with pytest.raises(ValueError, match="outside the source data years"):
        human_cases.preprocess_human_cases(source, 2021, 1, 1)
    with pytest.raises(ValueError, match="horizon"):
        human_cases.preprocess_human_cases(source, 2020, 1, 0)
