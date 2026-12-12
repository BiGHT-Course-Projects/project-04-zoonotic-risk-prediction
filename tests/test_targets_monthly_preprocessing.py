from pathlib import Path

import polars as pl
import pytest

from zoonotic_risk_prediction.preprocessing import human_cases


def _write_targets(path: Path, rows: list[dict[str, str]]) -> None:
    pl.DataFrame(rows).write_csv(path)


def test_monthly_targets_aggregate_and_fill_reference_countries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "targets.csv"
    _write_targets(
        source,
        [
            {
                "ReportingCountry": "GR",
                "ReportYear": "2023",
                "ReportMonth": "12",
                "NumberOfCases": "<5",
                "PlaceOfNotification": "UNK",
            },
            {
                "ReportingCountry": "EL",
                "ReportYear": "2023",
                "ReportMonth": "12",
                "NumberOfCases": "<5",
                "PlaceOfNotification": "EL123",
            },
            {
                "ReportingCountry": "EL",
                "ReportYear": "2023",
                "ReportMonth": "12",
                "NumberOfCases": "6",
                "PlaceOfNotification": "EL",
            },
            {
                "ReportingCountry": "FR",
                "ReportYear": "2024",
                "ReportMonth": "1",
                "NumberOfCases": "<5",
                "PlaceOfNotification": "UNK",
            },
            {
                "ReportingCountry": "FR",
                "ReportYear": "2022",
                "ReportMonth": "1",
                "NumberOfCases": "99",
                "PlaceOfNotification": "UNK",
            },
            {
                "ReportingCountry": "BA",
                "ReportYear": "2023",
                "ReportMonth": "12",
                "NumberOfCases": "10",
                "PlaceOfNotification": "UNK",
            },
            {
                "ReportingCountry": "CH",
                "ReportYear": "2023",
                "ReportMonth": "12",
                "NumberOfCases": "3",
                "PlaceOfNotification": "UNK",
            },
            {
                "ReportingCountry": "GB",
                "ReportYear": "2023",
                "ReportMonth": "12",
                "NumberOfCases": "3",
                "PlaceOfNotification": "UNK",
            },
        ],
    )
    monkeypatch.setattr(
        human_cases,
        "_load_nuts3_ids",
        lambda: ("EL001", "FR001", "FR002", "DE001", "CH001", "UK001"),
    )

    result = human_cases.preprocess_targets(source, end_year=2024, years=2)

    assert result.columns == ["country_id", "year", "month", "target"]
    assert result.height == 3 * 2 * 12
    assert result["country_id"].unique().sort().to_list() == ["DE", "EL", "FR"]
    el_cases = result.filter(
        (pl.col("country_id") == "EL")
        & (pl.col("year") == 2023)
        & (pl.col("month") == 12)
    )["target"].item()
    fr_cases = result.filter(
        (pl.col("country_id") == "FR")
        & (pl.col("year") == 2024)
        & (pl.col("month") == 1)
    )["target"].item()
    assert el_cases in (10, 11, 12)  # Two independent 2/3 draws plus six cases.
    assert fr_cases in (2, 3)
    assert result.filter(pl.col("country_id") == "DE")["target"].sum() == 0
    assert result["target"].sum() == el_cases + fr_cases
    assert result.schema["target"] == pl.Int64
    assert not result.select("country_id", "year", "month").is_duplicated().any()


def test_suppressed_rows_use_reproducible_independent_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "targets.csv"
    row = {
        "ReportingCountry": "FR",
        "ReportYear": "2024",
        "ReportMonth": "1",
        "NumberOfCases": "<5",
    }
    _write_targets(source, [row] * 64)
    monkeypatch.setattr(human_cases, "_load_nuts3_ids", lambda: ("FR001",))

    first, _, _, _ = human_cases._read_targets(source, target_seed=3)
    repeated, _, _, _ = human_cases._read_targets(source, target_seed=3)
    different, _, _, _ = human_cases._read_targets(source, target_seed=4)
    assert set(first["target"].to_list()) == {2, 3}
    assert first["target"].to_list() == repeated["target"].to_list()
    assert first["target"].to_list() != different["target"].to_list()

    summed = human_cases.preprocess_targets(source, 2024, 1, target_seed=3)
    assert summed.filter(pl.col("month") == 1)["target"].item() == first["target"].sum()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ReportYear", "invalid"),
        ("ReportMonth", "13"),
        ("NumberOfCases", "missing"),
        ("NumberOfCases", "-1"),
    ],
)
def test_monthly_targets_reject_invalid_source_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: str
) -> None:
    source = tmp_path / "targets.csv"
    row = {
        "ReportingCountry": "FR",
        "ReportYear": "2024",
        "ReportMonth": "1",
        "NumberOfCases": "3",
    }
    row[field] = value
    _write_targets(source, [row])
    monkeypatch.setattr(human_cases, "_load_nuts3_ids", lambda: ("FR001",))
    with pytest.raises(ValueError, match="valid years, months, and case counts"):
        human_cases.preprocess_targets(source, 2024, 1)


@pytest.mark.parametrize(("end_year", "years"), [(2024, 0), (0, 1), (9999, 10000)])
def test_monthly_targets_reject_invalid_period(end_year: int, years: int) -> None:
    with pytest.raises(ValueError):
        human_cases.preprocess_targets(Path("unused.csv"), end_year, years)
