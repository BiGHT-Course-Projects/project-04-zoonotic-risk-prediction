"""Build the country-month dataset for a configurable forecast horizon."""

import logging
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zoonotic_risk_prediction.paths import PROJECT_ROOT
from zoonotic_risk_prediction.preprocessing.animal import preprocess_animal_country
from zoonotic_risk_prediction.preprocessing.combine import (
    combine_to_parquet,
    select_features,
)
from zoonotic_risk_prediction.preprocessing.demographics import (
    preprocess_demographics_country,
)
from zoonotic_risk_prediction.preprocessing.environment import (
    preprocess_environment_country,
)
from zoonotic_risk_prediction.preprocessing.human_cases import preprocess_human_cases


@hydra.main(
    version_base=None, config_path="../configs/preprocessing", config_name="monthly"
)
def main(cfg: DictConfig) -> None:
    """Run the selected country preprocessors and write the combined dataset."""
    sources = {
        name: PROJECT_ROOT / Path(str(path)) for name, path in cfg.sources.items()
    }

    def demographics(source: Path, end_year: int, years: int):
        return preprocess_demographics_country(
            source,
            sources["density"],
            sources["gdp"],
            sources["urban_rural"],
            end_year,
            years,
        )

    preprocessors = {
        "environment": preprocess_environment_country,
        "animal": preprocess_animal_country,
        "demographics": demographics,
    }
    requested = list(cfg.features) if cfg.features is not None else None
    selected = select_features(preprocessors, requested, list(cfg.exclude))
    required = {"targets", *selected}
    if "demographics" in selected:
        required.update({"density", "gdp", "urban_rural"})
    for name in required:
        if not sources[name].exists():
            raise FileNotFoundError(f"Missing source for {name}: {sources[name]}")

    output = combine_to_parquet(
        sources["targets"],
        sources,
        PROJECT_ROOT / Path(str(cfg.output_dir)),
        cfg.end_year,
        cfg.years,
        target_preprocessor=preprocess_human_cases,
        preprocessors=preprocessors,
        features=selected,
        horizon_months=cfg.horizon_months,
        target_seed=cfg.target_seed,
    )
    logging.getLogger(__name__).info("Monthly preprocessing complete: %s", output)


if __name__ == "__main__":
    main()
