import subprocess
import sys
from pathlib import Path

import polars as pl

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/create_dataset_subset.py"


def test_subset_filters_cumulatively_and_preserves_source(tmp_path):
    source = tmp_path / "source.parquet"
    output = tmp_path / "subset.parquet"
    original = pl.DataFrame(
        {
            "nuts_id": ["AA001", "BB001"] * 3,
            "year": [2020, 2020, 2021, 2021, 2022, 2022],
            "target": [1, 0, 0, 2, 0, 0],
        }
    )
    original.write_parquet(source)
    command = [
        sys.executable,
        str(SCRIPT),
        f"input={source}",
        f"output={output}",
        "case_countries=true",
        "years=[2021,2022]",
        f"hydra.run.dir={tmp_path / 'hydra'}",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    subset = pl.read_parquet(output)
    assert set(subset["nuts_id"]) == {"AA001", "BB001"}
    assert subset.height == 4
    assert pl.read_parquet(source).equals(original)
    assert "2020: AA" in result.stdout
    assert "2021: AA, BB" in result.stdout
    assert subprocess.run(command, capture_output=True, check=False).returncode != 0
    country_output = tmp_path / "country.parquet"
    country_command = [
        sys.executable,
        str(SCRIPT),
        f"input={source}",
        f"output={country_output}",
        "case_countries=true",
        f"hydra.run.dir={tmp_path / 'hydra'}",
    ]
    assert (
        subprocess.run(country_command, capture_output=True, check=False).returncode
        == 0
    )
    retained = pl.read_parquet(country_output)
    assert retained.filter(pl.col("year") == 2020)["nuts_id"].to_list() == ["AA001"]
    assert retained.height == 5


def test_subset_years_only_and_invalid_year(tmp_path):
    source = tmp_path / "source.parquet"
    output = tmp_path / "subset.parquet"
    pl.DataFrame(
        {"nuts_id": ["AA001", "BB001"], "year": [2020, 2021], "target": [0, 0]}
    ).write_parquet(source)
    base = [
        sys.executable,
        str(SCRIPT),
        f"input={source}",
        f"output={output}",
        f"hydra.run.dir={tmp_path / 'hydra'}",
    ]
    result = subprocess.run(
        [*base, "years=[2020]"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert pl.read_parquet(output)["year"].to_list() == [2020]
    invalid = subprocess.run(
        [*base, "years=[2019]", f"output={tmp_path / 'invalid.parquet'}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid.returncode != 0
    assert "Years not present" in invalid.stderr


def test_automatic_output_name(tmp_path):
    source = tmp_path / "source.parquet"
    pl.DataFrame(
        {"nuts_id": ["AA001", "AA001"], "year": [2020, 2021], "target": [1, 0]}
    ).write_parquet(source)
    command = [
        sys.executable,
        str(SCRIPT),
        f"input={source}",
        f"output_dir={tmp_path}",
        "case_countries=true",
        "years=[2021,2020,2021]",
        f"hydra.run.dir={tmp_path / 'hydra'}",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    output = tmp_path / "source_cumulative_case_countries_years-2020-2021.parquet"
    assert pl.read_parquet(output).height == 2
    assert subprocess.run(command, capture_output=True, check=False).returncode != 0
