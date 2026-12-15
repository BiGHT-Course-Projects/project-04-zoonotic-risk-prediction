import runpy
from pathlib import Path

import polars as pl
import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/preprocessing/subset.yaml"
main = runpy.run_path(str(ROOT / "scripts/create_dataset_subset.py"))["main"]


def run_subset(**overrides):
    """Exercise subset processing with the real defaults, without Hydra's CLI."""
    cfg = OmegaConf.merge(OmegaConf.load(CONFIG), OmegaConf.create(overrides))
    main(cfg)


def test_subset_filters_cumulatively_and_preserves_source(tmp_path, capsys):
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
    options = {
        "input": str(source),
        "output": str(output),
        "case_countries": True,
        "years": [2021, 2022],
    }
    run_subset(**options)
    subset = pl.read_parquet(output)
    assert set(subset["nuts_id"]) == {"AA001", "BB001"}
    assert subset.height == 4
    assert pl.read_parquet(source).equals(original)
    stdout = capsys.readouterr().out
    assert "2020: AA" in stdout
    assert "2021: AA, BB" in stdout
    with pytest.raises(FileExistsError, match="Output already exists"):
        run_subset(**options)

    country_output = tmp_path / "country.parquet"
    run_subset(input=str(source), output=str(country_output), case_countries=True)
    retained = pl.read_parquet(country_output)
    assert retained.filter(pl.col("year") == 2020)["nuts_id"].to_list() == ["AA001"]
    assert retained.height == 5


def test_subset_years_only_and_invalid_year(tmp_path):
    source = tmp_path / "source.parquet"
    output = tmp_path / "subset.parquet"
    pl.DataFrame(
        {"nuts_id": ["AA001", "BB001"], "year": [2020, 2021], "target": [0, 0]}
    ).write_parquet(source)
    run_subset(input=str(source), output=str(output), years=[2020])
    assert pl.read_parquet(output)["year"].to_list() == [2020]
    with pytest.raises(ValueError, match="Years not present"):
        run_subset(
            input=str(source), output=str(tmp_path / "invalid.parquet"), years=[2019]
        )


def test_automatic_output_name(tmp_path):
    source = tmp_path / "source.parquet"
    pl.DataFrame(
        {"nuts_id": ["AA001", "AA001"], "year": [2020, 2021], "target": [1, 0]}
    ).write_parquet(source)
    options = {
        "input": str(source),
        "output_dir": str(tmp_path),
        "case_countries": True,
        "years": [2021, 2020, 2021],
    }
    run_subset(**options)
    output = tmp_path / "source_cumulative_case_countries_years-2020-2021.parquet"
    assert pl.read_parquet(output).height == 2
    with pytest.raises(FileExistsError, match="Output already exists"):
        run_subset(**options)
