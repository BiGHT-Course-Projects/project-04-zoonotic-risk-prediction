from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from zoonotic_risk_prediction.preprocessing import demographics

VALID_IDS = {"FRI12", "NO0B1"}


def _write_tsv(path: Path, dimensions: str, rows: list[tuple[str, list[str]]]) -> None:
    header = f"{dimensions}\\TIME_PERIOD\t2019 \t2020 \t2021 \t2022 \t2023\n"
    body = "".join(
        f"{metadata}\t" + "\t".join(values) + "\n" for metadata, values in rows
    )
    path.write_text(header + body)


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

    assert len(density) == 12
    assert density.loc[
        density["nuts_id"].eq("FRI12"), "population_density"
    ].tolist() == pytest.approx([np.log1p(4)] * 12)
    assert "NO0B1" not in density["nuts_id"].tolist()
    assert gdp.loc[gdp["nuts_id"].eq("FRI12"), "gdp_per_capita"].tolist() == [30.0] * 12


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
    fri12 = population.loc[population["nuts_id"].eq("FRI12")]

    assert fri12["population_less_15y"].tolist() == pytest.approx(
        [np.log1p(80 / 3)] * 12
    )
    assert fri12["population_15_64y"].tolist() == pytest.approx([np.log1p(120)] * 12)
    assert fri12["population_over_65y"].tolist() == pytest.approx([np.log1p(70)] * 12)


def test_urban_rural_is_static_for_available_regions_and_all_target_months(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test NUTS3 filtering and static urban-rural expansion over years and months."""
    urban_rural_source = tmp_path / "urban-rural.numbers"
    monkeypatch.setattr(
        demographics,
        "_read_urban_rural",
        lambda source: pd.DataFrame(
            {
                "NUTS_ID": ["FRI12", "FRXXX"],
                "URBAN-RURAL CATEGORY": [2, 1],
            }
        ),
    )

    urban_rural = demographics.preprocess_urban_rural(
        urban_rural_source, VALID_IDS, 2024, 2
    )

    assert len(urban_rural) == 24
    assert (
        urban_rural.loc[
            urban_rural["nuts_id"].eq("FRI12"), "urban_rural_classification"
        ].tolist()
        == [2] * 24
    )
    assert "NO0B1" not in urban_rural["nuts_id"].tolist()
