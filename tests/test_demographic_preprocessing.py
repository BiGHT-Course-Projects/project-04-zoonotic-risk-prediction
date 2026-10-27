import math
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from zoonotic_risk_prediction.preprocessing import demographics

VALID_IDS = {"FRI12", "NO0B1"}


def _write_tsv(path: Path, dimensions: str, rows: list[tuple[str, list[str]]]) -> None:
    header = f"{dimensions}\\TIME_PERIOD\t2019 \t2020 \t2021 \t2022 \t2023\n"
    body = "".join(
        f"{metadata}\t" + "\t".join(values) + "\n" for metadata, values in rows
    )
    path.write_text(header + body)


def test_read_urban_rural_ignores_duplicate_blank_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read the two required fields without constructing duplicate blank columns."""
    rows = [
        ["NUTS_ID", "URBAN-RURAL CATEGORY ", None, None],
        ["FRI12", 2.0, None, None],
    ]
    table = SimpleNamespace(rows=lambda *, values_only: rows)
    document = SimpleNamespace(
        sheets=[SimpleNamespace(name="Urban-rural", tables=[table])]
    )
    monkeypatch.setattr(demographics, "Document", lambda source: document)

    data = demographics._read_urban_rural(tmp_path / "urban-rural.numbers")

    assert data.to_dicts() == [{"NUTS_ID": "FRI12", "URBAN-RURAL CATEGORY": 2.0}]


def test_dynamic_features_use_available_previous_five_year_values(
    tmp_path: Path,
) -> None:
    """Test flagged values, NUTS3 filtering, five-year means, and monthly output."""
    density_source = tmp_path / "density.tsv"
    gdp_source = tmp_path / "gdp.tsv"
    _write_tsv(
        density_source,
        "freq,unit,geo",
        [
            ("A,PER_KM2,FRI12", ["1 b", ":", "3", "5 @N", "7"]),
            ("A,PER_KM2,FRXXX", ["100", "100", "100", "100", "100"]),
        ],
    )
    _write_tsv(
        gdp_source,
        "freq,unit,geo",
        [
            ("A,EUR_HAB,FRI12", ["10", "20", "30", "40", "50"]),
            ("A,EUR_HAB,ESZZZ", ["100", "100", "100", "100", "100"]),
        ],
    )

    density = demographics.preprocess_density(density_source, VALID_IDS, 2024, 1)
    gdp = demographics.preprocess_gdp(gdp_source, VALID_IDS, 2024, 1)

    assert isinstance(density, pl.DataFrame)
    assert isinstance(gdp, pl.DataFrame)
    assert len(density) == 12
    assert density.filter(pl.col("nuts_id") == "FRI12").get_column(
        "population_density"
    ).to_list() == pytest.approx([math.log1p(4)] * 12)
    assert "NO0B1" not in density.get_column("nuts_id").to_list()
    assert (
        gdp.filter(pl.col("nuts_id") == "FRI12").get_column("gdp_per_capita").to_list()
        == [30.0] * 12
    )


def test_population_bins_drop_unk_and_treat_zero_as_missing(tmp_path: Path) -> None:
    """Test age-bin selection, zero-to-missing policy, and log1p transformation."""
    population_source = tmp_path / "population.tsv"
    _write_tsv(
        population_source,
        "freq,unit,sex,age,geo",
        [
            ("A,NR,T,Y_LT15,FRI12", ["0", "10 b", ":", "30", "40"]),
            ("A,NR,T,Y15-64,FRI12", ["100", "110", "120", "130", "140"]),
            ("A,NR,T,Y_GE65,FRI12", ["50", "60", "70", "80", "90"]),
            ("A,NR,T,UNK,FRI12", ["999", "999", "999", "999", "999"]),
            ("A,NR,T,Y_LT15,FRXXX", ["999", "999", "999", "999", "999"]),
        ],
    )

    population = demographics.preprocess_population(
        population_source, VALID_IDS, 2024, 1
    )
    assert isinstance(population, pl.DataFrame)
    fri12 = population.filter(pl.col("nuts_id") == "FRI12")

    assert fri12.get_column("population_less_15y").to_list() == pytest.approx(
        [math.log1p(80 / 3)] * 12
    )
    assert fri12.get_column("population_15_64y").to_list() == pytest.approx(
        [math.log1p(120)] * 12
    )
    assert fri12.get_column("population_over_65y").to_list() == pytest.approx(
        [math.log1p(70)] * 12
    )


def test_urban_rural_is_static_for_available_regions_and_all_target_months(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test NUTS3 filtering and static urban-rural expansion over years and months."""
    urban_rural_source = tmp_path / "urban-rural.numbers"
    monkeypatch.setattr(
        demographics,
        "_read_urban_rural",
        lambda source: pl.DataFrame(
            {
                "NUTS_ID": ["FRI12", "FRXXX"],
                "URBAN-RURAL CATEGORY": [2, 1],
            }
        ),
    )

    urban_rural = demographics.preprocess_urban_rural(
        urban_rural_source, VALID_IDS, 2024, 2
    )

    assert isinstance(urban_rural, pl.DataFrame)
    assert len(urban_rural) == 24
    assert (
        urban_rural.filter(pl.col("nuts_id") == "FRI12")
        .get_column("urban_rural_classification")
        .to_list()
        == [2.0] * 24
    )
    assert "NO0B1" not in urban_rural.get_column("nuts_id").to_list()
