"""Build the NUTS-3 monthly dataset for a configurable forecast horizon."""

import logging
import sys
from functools import partial
from pathlib import Path

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zoonotic_risk_prediction.paths import PROJECT_ROOT
from zoonotic_risk_prediction.preprocessing.animal import preprocess_animal
from zoonotic_risk_prediction.preprocessing.combine import (
    combine_to_parquet,
    select_features,
)
from zoonotic_risk_prediction.preprocessing.demographics import (
    preprocess_density,
    preprocess_gdp,
    preprocess_population,
    preprocess_urban_rural,
)
from zoonotic_risk_prediction.preprocessing.environment import preprocess_environment
from zoonotic_risk_prediction.preprocessing.targets import preprocess_targets


@hydra.main(
    version_base=None, config_path="../configs/preprocessing", config_name="monthly"
)
def main(cfg: DictConfig) -> None:
    """Run the selected regional preprocessors and write the combined dataset."""
    sources = {
        name: PROJECT_ROOT / Path(str(path)) for name, path in cfg.sources.items()
    }

    preprocessors = {
        "environment": preprocess_environment,
        "animal": preprocess_animal,
        "density": preprocess_density,
        "gdp": preprocess_gdp,
        "population": preprocess_population,
        "urban_rural": preprocess_urban_rural,
    }
    requested = list(cfg.features) if cfg.features is not None else None
    selected = select_features(preprocessors, requested, list(cfg.exclude))
    required = {"targets", *selected}
    for name in required:
        if not sources[name].exists():
            raise FileNotFoundError(f"Missing source for {name}: {sources[name]}")

    output = combine_to_parquet(
        sources["targets"],
        sources,
        PROJECT_ROOT / Path(str(cfg.output_dir)),
        cfg.end_year,
        cfg.years,
        target_preprocessor=partial(
            preprocess_targets, feature_lags=list(cfg.feature_lags)
        ),
        preprocessors=preprocessors,
        features=selected,
        horizon_months=cfg.horizon_months,
        target_seed=cfg.target_seed,
    )
    logging.getLogger(__name__).info("Monthly preprocessing complete: %s", output)


if __name__ == "__main__":
    main()
