"""Hydra entry point for the yearly open-source-target preprocessing POC."""

import logging
import sys
from collections.abc import Collection, Mapping
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import hydra
from omegaconf import DictConfig, OmegaConf

from zoonotic_risk_prediction.preprocessing.animal import preprocess_animal
from zoonotic_risk_prediction.preprocessing.combine import (
    Preprocessor,
    combine_yearly_poc_to_parquet,
    select_features,
)
from zoonotic_risk_prediction.preprocessing.demographics import (
    preprocess_density,
    preprocess_gdp,
    preprocess_population,
    preprocess_urban_rural,
)
from zoonotic_risk_prediction.preprocessing.environment import preprocess_environment
from zoonotic_risk_prediction.preprocessing.targets_yearly import preprocess_targets


def _project_path(value: str) -> Path:
    """Resolve an absolute path as-is or a relative path from the project root."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _source_paths(
    sources: DictConfig, required_names: Collection[str]
) -> dict[str, Path]:
    """Resolve and validate only the sources required for this POC run."""
    configured = OmegaConf.to_container(sources, resolve=True)
    if not isinstance(configured, dict):
        raise TypeError("sources must be a mapping")
    paths: dict[str, Path] = {}
    for name in required_names:
        if name not in configured or configured[name] is None:
            raise ValueError(f"Missing source path for {name}")
        value = configured[name]
        if isinstance(value, list):
            raise TypeError(f"Source path for {name} must be a single path")
        path = _project_path(str(value))
        if not path.exists():
            raise FileNotFoundError(f"Missing source file for {name}: {path}")
        paths[name] = path
    return paths


def _preprocessors() -> Mapping[str, Preprocessor]:
    """Return the monthly feature registry used by the yearly POC."""
    return {
        "density": preprocess_density,
        "gdp": preprocess_gdp,
        "population": preprocess_population,
        "urban_rural": preprocess_urban_rural,
        "animal": preprocess_animal,
        "environment": preprocess_environment,
    }


@hydra.main(
    version_base=None,
    config_path="../configs/preprocessing",
    config_name="yearly_poc",
)
def main(cfg: DictConfig) -> None:
    """Build a yearly POC table from annual targets and monthly feature means."""
    logger = logging.getLogger(__name__)
    preprocessors = _preprocessors()
    features = list(cfg.features) if cfg.features is not None else None
    exclude = list(cfg.exclude)
    selected = select_features(preprocessors, features, exclude)
    sources = _source_paths(cfg.sources, ["targets", *selected])
    output = combine_yearly_poc_to_parquet(
        sources.pop("targets"),
        sources,
        _project_path(cfg.output_dir),
        cfg.end_year,
        cfg.years,
        target_preprocessor=preprocess_targets,
        preprocessors=preprocessors,
        features=selected,
        logger=logger,
    )
    logger.info("Yearly POC preprocessing complete: %s", output)


if __name__ == "__main__":
    main()
