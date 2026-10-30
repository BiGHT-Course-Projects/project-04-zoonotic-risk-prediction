from pathlib import Path

import polars as pl
import pytest

from zoonotic_risk_prediction.geo.nuts3 import (
    get_nuts3_id_from_coordinates,
    get_nuts3_id_within_distance,
)
from zoonotic_risk_prediction.preprocessing.animal import preprocess_occurrences

# How to run:
# .venv/bin/python -m pytest tests/test_animal_preprocessing.py -v


def _write_occurrences(
    path: Path, rows: list[dict[str, object]], separator: str | None = None
) -> None:
    pl.DataFrame(rows).write_csv(
        path, separator=separator or ("\t" if path.suffix == ".tsv" else ",")
    )


def test_preprocess_occurrences_keeps_species_separate_and_builds_full_panel(
    tmp_path: Path,
) -> None:
    birds = tmp_path / "birds.tsv"
    mosquitoes = tmp_path / "mosquitoes.csv"
    _write_occurrences(
        birds,
        [
            {
                "species": "Pica pica",
                "year": "2024.0",
                "month": "7.0",
                "decimalLatitude": "46.0",
                "decimalLongitude": "7.0",
                "individualCount": "2",
            },
            {
                "species": "Pica pica",
                "year": "2024",
                "month": "7",
                "decimalLatitude": "46.1",
                "decimalLongitude": "7.1",
                "individualCount": "",
            },
            {
                "species": "Turdus merula",
                "year": "2024",
                "month": "7",
                "decimalLatitude": "46.1",
                "decimalLongitude": "7.1",
                "individualCount": "4",
            },
        ],
    )
    _write_occurrences(
        mosquitoes,
        [
            {
                "species": "Culex pipiens",
                "year": "2024",
                "month": "7",
                "decimalLatitude": "46.2",
                "decimalLongitude": "7.2",
                "individualCount": "3",
            },
            {
                "species": "Culex pipiens",
                "year": "2024.0",
                "month": "13.0",
                "decimalLatitude": "46.2",
                "decimalLongitude": "7.2",
                "individualCount": "99",
            },
        ],
        separator="\t",  # Matches the extension/content mismatch in GBIF files.
    )

    result = preprocess_occurrences(
        [birds, mosquitoes],
        valid_nuts3_ids={"CH001", "CH002"},
        end_year=2024,
        years=1,
        nuts3_lookup=lambda longitude, latitude: "CH001",
    )

    assert result.height == 2 * 12 * 3
    assert "reported_individual_count" not in result.columns
    july_pica = result.filter(
        (pl.col("nuts_id") == "CH001")
        & (pl.col("year") == 2024)
        & (pl.col("month") == 7)
        & (pl.col("species") == "Pica pica")
    ).row(0, named=True)
    assert july_pica == {
        "nuts_id": "CH001",
        "year": 2024,
        "month": 7,
        "species": "Pica pica",
        "observed_present": 1,
        "observation_record_count": 2,
        # "reported_individual_count": 2.0,
    }
    assert result.filter(
        (pl.col("nuts_id") == "CH002")
        & (pl.col("month") == 7)
        & (pl.col("species") == "Culex pipiens")
    ).row(0, named=True) == {
        "nuts_id": "CH002",
        "year": 2024,
        "month": 7,
        "species": "Culex pipiens",
        "observed_present": 0,
        "observation_record_count": 0,
        # "reported_individual_count": 0.0,
    }


def test_preprocess_occurrences_rejects_invalid_time_window(tmp_path: Path) -> None:
    source = tmp_path / "birds.tsv"
    _write_occurrences(
        source,
        [
            {
                "species": "Pica pica",
                "year": "2024",
                "month": "7",
                "decimalLatitude": "46.0",
                "decimalLongitude": "7.0",
                "individualCount": "1",
            }
        ],
    )

    with pytest.raises(ValueError, match="years must be at least 1"):
        preprocess_occurrences([source], {"CH001"}, 2024, 0, lambda lon, lat: "CH001")


def test_preprocess_occurrences_can_limit_each_source(
    tmp_path: Path,
) -> None:
    source = tmp_path / "birds.tsv"
    _write_occurrences(
        source,
        [
            {
                "species": "Pica pica",
                "year": "2024",
                "month": "7",
                "decimalLatitude": "46.0",
                "decimalLongitude": "7.0",
                "individualCount": "1",
            },
            {
                "species": "Turdus merula",
                "year": "2024",
                "month": "7",
                "decimalLatitude": "46.0",
                "decimalLongitude": "7.0",
                "individualCount": "1",
            },
        ],
    )

    result = preprocess_occurrences(
        [source],
        {"CH001"},
        2024,
        1,
        lambda lon, lat: "CH001",
        max_rows_per_source=1,
    )

    assert result.get_column("species").to_list() == ["Pica pica"] * 12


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
    longitude: float,
    latitude: float,
    coastal_region: str,
    radius: float,
    expected_count: int,
) -> None:
    """Pass the real coastal examples from test_nuts3 through preprocessing."""
    assert get_nuts3_id_from_coordinates(longitude, latitude) is None
    source = tmp_path / "coastal_occurrences.csv"
    pl.DataFrame(
        {
            "species": ["Culex pipiens"] * 3,
            "year": ["2024.0"] * 3,
            "month": ["7.0"] * 3,
            # One inland EPFL report and two reports at the coastal point.
            "decimalLongitude": [6.57, longitude, longitude],
            "decimalLatitude": [46.52, latitude, latitude],
        }
    ).write_csv(source, separator="\t")

    def lookup(lon: float, lat: float) -> str | None:
        return get_nuts3_id_within_distance(lon, lat, radius)[0]

    result = preprocess_occurrences(
        [source], {"CH011", coastal_region}, 2024, 1, lookup
    )

    assert result.height == 24  # Two regions, twelve months, one species.
    assert (
        not result.select("nuts_id", "year", "month", "species").is_duplicated().any()
    )
    july = result.filter(pl.col("month") == 7)
    coast = july.filter(pl.col("nuts_id") == coastal_region).row(0, named=True)
    assert coast["observation_record_count"] == expected_count
    assert coast["observed_present"] == int(expected_count > 0)
    assert (
        july.filter(pl.col("nuts_id") == "CH011")["observation_record_count"].item()
        == 1
    )
    assert result["observation_record_count"].sum() == 1 + expected_count
    assert result.filter(pl.col("month") != 7)["observed_present"].sum() == 0
