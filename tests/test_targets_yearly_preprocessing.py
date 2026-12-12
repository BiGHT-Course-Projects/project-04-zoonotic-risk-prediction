from pathlib import Path

import polars as pl
import pytest

from zoonotic_risk_prediction.yearly_poc import targets as targets_yearly


def _write_csv(path: Path, regions: list[str], counts: list[str | None]) -> None:
    pl.DataFrame(
        {
            "NUTS and GAUL level code": regions,
            "Number of human WNV cases": counts,
        }
    ).write_csv(path)


def test_read_targets_cleans_counts_and_uses_filename_year(tmp_path: Path) -> None:
    """Strip whitespace and replace missing or nonnumeric counts with zero."""
    _write_csv(
        tmp_path / "data-2022.csv",
        [" AL031 ", "AL012", "RS110", "RS222"],
        [" 12 ", None, "unknown", "0"],
    )
    _write_csv(tmp_path / "data-2023.csv", ["AL031"], ["3"])
    _write_csv(tmp_path / "ignored.csv", ["AL031"], ["999"])

    data = targets_yearly._read_targets_data(tmp_path)

    assert data.columns == ["nuts_id", "year", "target"]
    assert data.rows() == [
        ("AL031", 2022, 12),
        ("AL012", 2022, 0),
        ("RS110", 2022, 0),
        ("RS222", 2022, 0),
        ("AL031", 2023, 3),
    ]


def test_read_targets_rejects_missing_annual_files(tmp_path: Path) -> None:
    """Raise a clear error when no matching annual CSV files exist."""
    with pytest.raises(FileNotFoundError, match="No data-YYYY.csv files found"):
        targets_yearly._read_targets_data(tmp_path)


def test_mapping_and_aggregation_keep_regions_and_years_separate() -> None:
    """Combine GAUL districts in their parent region without mixing years."""
    data = pl.DataFrame(
        {
            "nuts_id": ["ALG1305", "ALG1320", "AL031", "ALG1305", "RSG125373"],
            "year": [2020, 2020, 2020, 2021, 2020],
            "target": [2, 3, 4, 7, 6],
        }
    )

    mapped = targets_yearly._map_gaul_to_nuts3(data)
    result = targets_yearly._aggregate_by_nuts3_and_year(mapped)

    assert result.rows() == [
        ("AL031", 2020, 9),
        ("AL031", 2021, 7),
        ("RS110", 2020, 6),
    ]


def test_preprocessing_maps_filters_and_fills_missing_regions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test the complete pipeline with temporary CSVs and synthetic valid IDs."""
    _write_csv(
        tmp_path / "data-2022.csv",
        ["ALG1305", "ALG1320", "INVALID"],
        ["2", "3", "999"],
    )
    _write_csv(tmp_path / "data-2023.csv", ["RSG125373"], ["4"])
    monkeypatch.setattr(
        targets_yearly, "_load_nuts3_ids", lambda: ("AL012", "AL031", "RS110")
    )

    result = targets_yearly.preprocess_targets(tmp_path, end_year=2023, years=2)

    assert isinstance(result, pl.DataFrame)
    assert result.columns == ["nuts_id", "year", "target"]
    assert result.rows() == [
        ("AL012", 2022, 0),
        ("AL012", 2023, 0),
        ("AL031", 2022, 5),
        ("AL031", 2023, 0),
        ("RS110", 2022, 0),
        ("RS110", 2023, 4),
    ]


def test_preprocessing_returns_only_the_requested_inclusive_years(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_csv(tmp_path / "data-2022.csv", ["AL031"], ["2"])
    _write_csv(tmp_path / "data-2023.csv", ["AL031"], ["3"])
    monkeypatch.setattr(targets_yearly, "_load_nuts3_ids", lambda: ("AL031",))

    result = targets_yearly.preprocess_targets(tmp_path, end_year=2023, years=1)

    assert result.rows() == [("AL031", 2023, 3)]


def test_preprocessing_excludes_unmonitored_swiss_and_uk_regions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Do not zero-fill countries outside the ECDC target monitoring coverage."""
    _write_csv(tmp_path / "data-2022.csv", ["AL031", "CH001"], ["2", "9"])
    _write_csv(tmp_path / "data-2023.csv", ["UKI11"], ["7"])
    monkeypatch.setattr(
        targets_yearly,
        "_load_nuts3_ids",
        lambda: ("AL031", "CH001", "UKI11"),
    )

    result = targets_yearly.preprocess_targets(tmp_path, end_year=2023, years=2)

    assert result.rows() == [("AL031", 2022, 2), ("AL031", 2023, 0)]


def test_preprocessing_requires_each_requested_annual_file(tmp_path: Path) -> None:
    _write_csv(tmp_path / "data-2022.csv", ["AL031"], ["2"])

    with pytest.raises(
        FileNotFoundError, match=r"Missing target data files for years: \[2023\]"
    ):
        targets_yearly.preprocess_targets(tmp_path, end_year=2023, years=2)


@pytest.mark.parametrize(
    ("end_year", "years"),
    [(2021, 1), (2022, 2), (2025, 5), (2026, 1), (2024, 0)],
)
def test_preprocessing_rejects_periods_outside_available_years(
    tmp_path: Path, end_year: int, years: int
) -> None:
    with pytest.raises(ValueError, match="available range|at least 1"):
        targets_yearly.preprocess_targets(tmp_path, end_year, years)
