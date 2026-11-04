from pathlib import Path

import polars as pl
import pytest

from zoonotic_risk_prediction.preprocessing import targets_yearly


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
        tmp_path / "data-2020.csv",
        [" AL031 ", "AL012", "RS110", "RS222"],
        [" 12 ", None, "unknown", "0"],
    )
    _write_csv(tmp_path / "data-2021.csv", ["AL031"], ["3"])
    _write_csv(tmp_path / "ignored.csv", ["AL031"], ["999"])

    data = targets_yearly._read_targets_data(tmp_path)

    assert data.columns == ["nuts_id", "year", "target"]
    assert data.rows() == [
        ("AL031", 2020, 12),
        ("AL012", 2020, 0),
        ("RS110", 2020, 0),
        ("RS222", 2020, 0),
        ("AL031", 2021, 3),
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
        tmp_path / "data-2020.csv",
        ["ALG1305", "ALG1320", "INVALID"],
        ["2", "3", "999"],
    )
    _write_csv(tmp_path / "data-2021.csv", ["RSG125373"], ["4"])
    monkeypatch.setattr(
        targets_yearly, "_load_nuts3_ids", lambda: ("AL012", "AL031", "RS110")
    )

    result = targets_yearly.preprocess_targets(source=tmp_path)

    assert isinstance(result, pl.DataFrame)
    assert result.columns == ["nuts_id", "year", "target"]
    assert result.rows() == [
        ("AL012", 2020, 0),
        ("AL012", 2021, 0),
        ("AL031", 2020, 5),
        ("AL031", 2021, 0),
        ("RS110", 2020, 0),
        ("RS110", 2021, 4),
    ]
