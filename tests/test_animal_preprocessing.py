from collections.abc import Callable
from inspect import Parameter, signature
from pathlib import Path
from threading import get_ident

import polars as pl
import pytest

from zoonotic_risk_prediction.paths import GBIF_ANIMAL_FILENAMES
from zoonotic_risk_prediction.preprocessing import animal

# Run from the repository root:
# .venv/bin/python -m pytest tests/test_animal_preprocessing.py -v


def _record(**changes: object) -> dict[str, object]:
    return {
        "species": "Pica pica",
        "year": "2024.0",
        "month": "7.0",
        "decimalLatitude": "46.0",
        "decimalLongitude": "7.0",
        "individualCount": "",
        **changes,
    }


def _write_occurrences(
    path: Path, rows: list[dict[str, object]], separator: str = "\t"
) -> None:
    columns = set(_record()).union(*(row.keys() for row in rows))
    schema = {column: pl.String for column in columns}
    pl.DataFrame(rows, schema=schema).write_csv(path, separator=separator)


def _animal_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "GBIF_datasets"
    directory.mkdir()
    for filename in GBIF_ANIMAL_FILENAMES:
        _write_occurrences(directory / filename, [], separator="\t")
    return directory


@pytest.fixture
def fake_regions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(animal, "_load_nuts3_ids", lambda: ("CH001", "CH002"))
    monkeypatch.setattr(
        animal, "_lookup_nuts3_id", lambda lon, lat: "CH001" if lon == 7 else None
    )


def test_preprocessing_uses_the_agreed_signature() -> None:
    parameters = signature(animal.preprocess_animal).parameters
    assert list(parameters) == ["source", "end_year", "years"]
    assert parameters["source"].default is Parameter.empty
    assert parameters["end_year"].default is Parameter.empty
    assert parameters["years"].default is Parameter.empty


def test_country_preprocessing_sums_lagged_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sum counts and average the regional presence indicators per country-month."""
    regional = pl.DataFrame(
        {
            "nuts_id": ["FR001", "FR002", "FR001", "IT001", "CH001", "UK001"],
            "year": [2024, 2024, 2025, 2024, 2024, 2024],
            "month": [8, 8, 1, 8, 8, 8],
            "bird_observed_present_lag1": [1, 1, 0, 0, 1, 1],
            "bird_observation_record_count_lag1": [2, 3, 0, 0, 7, 9],
            "mosquito_observed_present_lag1": [0, 1, 1, 1, 0, 0],
            "mosquito_observation_record_count_lag1": [0, 4, 1, 2, 0, 0],
        }
    )
    calls = []

    def preprocess(source: Path, end_year: int, years: int) -> pl.DataFrame:
        calls.append((source, end_year, years))
        return regional

    monkeypatch.setattr(animal, "preprocess_animal", preprocess)
    result = animal.preprocess_animal_country(Path("gbif"), 2025, 2)

    assert calls == [(Path("gbif"), 2025, 2)]
    assert result.select("country_id", "year", "month").rows() == [
        ("FR", 2024, 8),
        ("FR", 2025, 1),
        ("IT", 2024, 8),
    ]
    assert result["bird_observation_record_count_lag1"].to_list() == [5, 0, 0]
    assert result["bird_observed_present_lag1"].to_list() == [1, 0, 0]
    assert result["mosquito_observation_record_count_lag1"].to_list() == [4, 1, 2]
    assert result["mosquito_observed_present_lag1"].to_list() == [0.5, 1.0, 1.0]


def test_default_source_processes_all_three_animal_files(
    tmp_path: Path, fake_regions: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _animal_directory(tmp_path)
    species_by_path = dict(
        zip(
            (directory / filename for filename in GBIF_ANIMAL_FILENAMES),
            ("Pica pica", "Culex pipiens", "Culex modestus"),
            strict=True,
        )
    )
    read_paths: list[Path] = []

    def batches(path: Path):
        read_paths.append(path)
        yield pl.DataFrame([_record(species=species_by_path[path])])

    monkeypatch.setattr(animal, "_source_batches", batches)
    monkeypatch.setattr(animal, "_source_row_count", lambda path: 1)
    result = animal.preprocess_animal(directory, end_year=2024, years=1)

    assert read_paths == [directory / filename for filename in GBIF_ANIMAL_FILENAMES]
    for prefix in ("pica_pica", "culex_pipiens", "culex_modestus"):
        assert result[f"{prefix}_observation_record_count_lag1"].sum() == 1


def test_species_have_separate_columns_and_complete_region_months(
    tmp_path: Path, fake_regions: None
) -> None:
    directory = _animal_directory(tmp_path)
    birds = directory / "birds_reduced_with_provenance.tsv"
    mosquitoes = directory / "culex_pipiens.csv"
    _write_occurrences(
        birds,
        [
            _record(individualCount="2"),
            _record(),
            _record(species="Turdus merula", individualCount="4"),
        ],
    )
    # GBIF's .csv mosquito extracts actually contain tabs.
    _write_occurrences(
        mosquitoes,
        [
            _record(species="Culex pipiens"),
            _record(species="Culex pipiens", month="13.0"),
        ],
    )

    result = animal.preprocess_animal(directory, 2024, 1)

    assert result.height == 2 * 12
    assert "species" not in result.columns
    assert not any("individual_count" in column for column in result.columns)
    assert not result.select("nuts_id", "year", "month").is_duplicated().any()
    assert set(result.columns) == {
        "nuts_id",
        "year",
        "month",
        "pica_pica_observed_present_lag1",
        "pica_pica_observation_record_count_lag1",
        "turdus_merula_observed_present_lag1",
        "turdus_merula_observation_record_count_lag1",
        "culex_pipiens_observed_present_lag1",
        "culex_pipiens_observation_record_count_lag1",
    }
    august = result.filter((pl.col("nuts_id") == "CH001") & (pl.col("month") == 8)).row(
        0, named=True
    )
    assert august["pica_pica_observation_record_count_lag1"] == 2
    assert august["turdus_merula_observation_record_count_lag1"] == 1
    assert august["culex_pipiens_observation_record_count_lag1"] == 1
    for prefix in ("pica_pica", "turdus_merula", "culex_pipiens"):
        assert august[f"{prefix}_observed_present_lag1"] == 1
        # No same-month leakage or invented reports in another region.
        assert (
            result.filter(pl.col("month") == 7)[
                f"{prefix}_observation_record_count_lag1"
            ].sum()
            == 0
        )
        assert (
            result.filter(pl.col("nuts_id") == "CH002")[
                f"{prefix}_observed_present_lag1"
            ].sum()
            == 0
        )


def test_one_month_lag_includes_previous_december_and_excludes_future_reports(
    tmp_path: Path, fake_regions: None
) -> None:
    directory = _animal_directory(tmp_path)
    source = directory / "birds_reduced_with_provenance.tsv"
    _write_occurrences(
        source,
        [
            _record(year="2023", month="11"),  # Outside the target window.
            _record(year="2023", month="12"),  # January 2024.
            _record(month="1"),
            _record(month="1"),  # February 2024.
            _record(month="11"),  # December 2024.
            _record(month="12"),  # January 2025: exclude.
            _record(year="2025", month="1"),  # Future: exclude.
        ],
        separator=",",
    )
    result = animal.preprocess_animal(directory, end_year=2024, years=1)
    region = result.filter(pl.col("nuts_id") == "CH001")
    count = "pica_pica_observation_record_count_lag1"
    assert region.filter(pl.col("month") == 1)[count].item() == 1
    assert region.filter(pl.col("month") == 2)[count].item() == 2
    assert region.filter(pl.col("month") == 12)[count].item() == 1
    assert result[count].sum() == 4
    assert result["year"].unique().to_list() == [2024]


def test_missing_invalid_and_fractional_fields_are_removed(
    tmp_path: Path, fake_regions: None
) -> None:
    directory = _animal_directory(tmp_path)
    source = directory / "birds_reduced_with_provenance.tsv"
    _write_occurrences(
        source,
        [
            _record(species="  Pica pica  "),  # Only valid report.
            _record(year=None),
            _record(year=""),
            _record(year="unknown"),
            _record(year="2024.5"),
            _record(year="inf"),
            _record(month="0"),
            _record(month="13"),
            _record(month="7.5"),
            _record(month=None),
            _record(decimalLatitude="91"),
            _record(decimalLatitude="NaN"),
            _record(decimalLongitude="181"),
            _record(decimalLongitude="inf"),
            _record(decimalLatitude=None),
            _record(decimalLongitude="8"),  # No valid NUTS match.
            _record(species=None),
            _record(species=" "),
        ],
    )
    result = animal.preprocess_animal(directory, 2024, 1)
    assert result["pica_pica_observation_record_count_lag1"].sum() == 1


def test_regional_establishment_records_are_not_counted_as_occurrences(
    tmp_path: Path, fake_regions: None
) -> None:
    directory = _animal_directory(tmp_path)
    source = directory / "culex_pipiens.csv"
    _write_occurrences(
        source,
        [
            _record(datasetKey="43411a7a-1503-4391-9791-e33801752053"),
            _record(datasetKey="b2390da7-9704-4215-b038-3727df6e7fee"),
            _record(datasetKey="observation-dataset"),
            _record(datasetKey=None),
        ],
    )
    result = animal.preprocess_animal(directory, 2024, 1)
    assert result["pica_pica_observation_record_count_lag1"].sum() == 2


def test_batches_preserve_counts_and_lookup_stays_on_the_calling_thread(
    tmp_path: Path, fake_regions: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    batch = pl.DataFrame([_record(), _record()])
    monkeypatch.setattr(animal, "_BATCH_SIZE", 2)
    calls: list[tuple[float, float, int]] = []

    def lookup(lon: float, lat: float) -> str:
        calls.append((lon, lat, get_ident()))
        return "CH001"

    monkeypatch.setattr(animal, "_lookup_nuts3_id", lookup)
    directory = _animal_directory(tmp_path)
    birds = directory / GBIF_ANIMAL_FILENAMES[0]
    monkeypatch.setattr(
        animal, "_source_row_count", lambda path: 4 if path == birds else 0
    )
    monkeypatch.setattr(
        animal,
        "_source_batches",
        lambda path: iter([batch, batch]) if path == birds else iter(()),
    )
    result = animal.preprocess_animal(directory, 2024, 1)
    assert result["pica_pica_observation_record_count_lag1"].sum() == 4
    assert calls == [(7.0, 46.0, get_ident())]


def test_batch_progress_counts_csv_records_and_reports_remaining(
    tmp_path: Path,
    fake_regions: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    directory = _animal_directory(tmp_path)
    source = directory / "birds_reduced_with_provenance.tsv"
    # A quoted multiline field must still count as one record, not two lines.
    _write_occurrences(source, [_record(locality="line one\nline two")] * 5)
    monkeypatch.setattr(animal, "_BATCH_SIZE", 2)

    result = animal.preprocess_animal(directory, 2024, 1)

    output = capsys.readouterr().out
    assert "5 rows, 3 batches (up to 2 rows each)" in output
    assert "batch 1/3 — 2 remaining" in output
    assert "batch 2/3 — 1 remaining" in output
    assert "batch 3/3 — 0 remaining" in output
    assert result["pica_pica_observation_record_count_lag1"].sum() == 5


def test_no_reports_in_target_window_keeps_species_features_at_zero(
    tmp_path: Path, fake_regions: None
) -> None:
    directory = _animal_directory(tmp_path)
    source = directory / "birds_reduced_with_provenance.tsv"
    _write_occurrences(source, [_record(year="2030")])
    result = animal.preprocess_animal(directory, 2024, 2)
    assert result.height == 2 * 12 * 2
    assert result["pica_pica_observation_record_count_lag1"].sum() == 0
    assert result["year"].unique().sort().to_list() == [2023, 2024]


def test_missing_required_columns_raise_a_clear_error(
    tmp_path: Path, fake_regions: None
) -> None:
    directory = _animal_directory(tmp_path)
    source = directory / "birds_reduced_with_provenance.tsv"
    pl.DataFrame({"species": ["Pica pica"]}).write_csv(source, separator="\t")
    with pytest.raises(ValueError, match="missing columns"):
        animal.preprocess_animal(directory, 2024, 1)


@pytest.mark.parametrize(
    ("end_year", "years"),
    [(2024, 0), (2024, -1), (0, 1), (10000, 1), (2024, 2025)],
)
def test_invalid_time_window(tmp_path: Path, end_year: int, years: int) -> None:
    with pytest.raises(ValueError):
        animal.preprocess_animal(_animal_directory(tmp_path), end_year, years)


def test_missing_required_source_file_is_rejected(tmp_path: Path) -> None:
    directory = _animal_directory(tmp_path)
    (directory / GBIF_ANIMAL_FILENAMES[0]).unlink()
    with pytest.raises(FileNotFoundError, match="Missing required GBIF source files"):
        animal.preprocess_animal(directory, 2024, 1)


def test_file_source_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "not-a-directory.tsv"
    source.touch()
    with pytest.raises(ValueError, match="GBIF source must be a directory"):
        animal.preprocess_animal(source, 2024, 1)


@pytest.mark.parametrize(
    ("longitude", "latitude", "coastal_region", "radius", "expected_count"),
    [
        pytest.param(19.45025, 41.29386, "AL012", 5, 2, id="albania-within-5-km"),
        pytest.param(19.45025, 41.29386, "AL012", 1, 0, id="albania-beyond-1-km"),
        pytest.param(-1.37557, 44.93918, "FRI12", 15, 2, id="france-within-15-km"),
        pytest.param(-1.37557, 44.93918, "FRI12", 10, 0, id="france-beyond-10-km"),
    ],
)
def test_preprocessing_coastal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    longitude: float,
    latitude: float,
    coastal_region: str,
    radius: float,
    expected_count: int,
) -> None:
    """Run the existing coastal examples through preprocessing and the lag."""
    from zoonotic_risk_prediction.geo.nuts3 import (
        get_nuts3_id_from_coordinates,
        get_nuts3_id_within_distance,
    )

    assert get_nuts3_id_from_coordinates(longitude, latitude) is None
    directory = _animal_directory(tmp_path)
    source = directory / "birds_reduced_with_provenance.tsv"
    _write_occurrences(
        source,
        [
            _record(decimalLongitude="6.57", decimalLatitude="46.52"),
            _record(decimalLongitude=str(longitude), decimalLatitude=str(latitude)),
            _record(decimalLongitude=str(longitude), decimalLatitude=str(latitude)),
        ],
    )
    monkeypatch.setattr(animal, "_load_nuts3_ids", lambda: ("CH011", coastal_region))
    lookup: Callable[[float, float], str | None] = lambda lon, lat: (
        get_nuts3_id_within_distance(lon, lat, radius)[0]
    )
    monkeypatch.setattr(animal, "_lookup_nuts3_id", lookup)
    result = animal.preprocess_animal(directory, 2024, 1)
    count = "pica_pica_observation_record_count_lag1"
    present = "pica_pica_observed_present_lag1"
    assert result.height == 24
    assert not result.select("nuts_id", "year", "month").is_duplicated().any()
    august = result.filter(pl.col("month") == 8)
    coast = august.filter(pl.col("nuts_id") == coastal_region).row(0, named=True)
    assert coast[count] == expected_count
    assert coast[present] == int(expected_count > 0)
    assert august.filter(pl.col("nuts_id") == "CH011")[count].item() == 1
    assert result[count].sum() == 1 + expected_count
    assert result.filter(pl.col("month") != 8)[present].sum() == 0
