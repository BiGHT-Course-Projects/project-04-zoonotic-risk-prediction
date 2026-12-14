"""Create a year and/or cumulative case-country subset of a Parquet dataset."""

from pathlib import Path

import hydra
import polars as pl
from omegaconf import DictConfig


@hydra.main(
    version_base=None, config_path="../configs/preprocessing", config_name="subset"
)
def main(cfg: DictConfig) -> None:
    """Read the configured dataset and write the requested subset."""
    root = Path(__file__).resolve().parents[1]
    source = root / str(cfg.input)
    years = list(cfg.years) if cfg.years is not None else []
    if not years and not cfg.case_countries:
        raise ValueError("Choose years, case_countries, or both")
    if any(not isinstance(year, int) or isinstance(year, bool) for year in years):
        raise ValueError("years must contain integers")
    years = sorted(set(years))
    suffix = []
    if cfg.case_countries:
        suffix.append("cumulative_case_countries")
    if years:
        suffix.append("years-" + "-".join(map(str, years)))
    filename = f"{source.stem}_{'_'.join(suffix)}.parquet"
    output_path = (
        root / str(cfg.output)
        if cfg.output is not None
        else root / str(cfg.output_dir) / filename
    )
    if source.resolve() == output_path.resolve():
        raise ValueError("Input and output must be different files")
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")

    data = pl.read_parquet(source)
    required = {"nuts_id", "year", "target"}
    if missing := required.difference(data.columns):
        raise ValueError(f"Input is missing columns: {sorted(missing)}")
    print(f"Input: {data.height:,} rows")
    available_years = set(data["year"].unique().to_list())

    if cfg.case_countries:
        with_country = data.with_columns(
            pl.col("nuts_id").str.slice(0, 2).alias("_subset_country")
        )
        first_cases = (
            with_country.filter(pl.col("target") > 0)
            .group_by("_subset_country")
            .agg(pl.col("year").min().alias("_first_case_year"))
            .sort("_subset_country")
        )
        if first_cases.is_empty():
            raise ValueError("No countries with positive targets in the input")
        for year in sorted(data["year"].unique().to_list()):
            countries = first_cases.filter(pl.col("_first_case_year") <= year)[
                "_subset_country"
            ].to_list()
            print(f"{year}: {', '.join(countries) if countries else '(none)'}")
        data = (
            with_country.join(
                first_cases, on="_subset_country", how="inner", validate="m:1"
            )
            .filter(pl.col("year") >= pl.col("_first_case_year"))
            .drop("_subset_country", "_first_case_year")
        )
        print(
            "Warning: selecting countries using cases in the target year can "
            "leak future information into forecasting."
        )

    if years:
        missing_years = sorted(set(years) - available_years)
        if missing_years:
            raise ValueError(f"Years not present in the input: {missing_years}")
        data = data.filter(pl.col("year").is_in(years))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as output:
        data.write_parquet(output)
    print(f"Saved {data.height:,} rows to {output_path}")


if __name__ == "__main__":
    main()
