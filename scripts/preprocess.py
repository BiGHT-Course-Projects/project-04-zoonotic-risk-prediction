"""Hydra entry point for combining targets and preprocessed feature frames."""

import logging
import sys
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import cast

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import hydra
from omegaconf import DictConfig, OmegaConf
from zoonotic_risk_prediction.preprocessing.target_preprocessing import (
    preprocess_target,
)

from zoonotic_risk_prediction.preprocessing.animal import preprocess_animal
from zoonotic_risk_prediction.preprocessing.combine import (
    Preprocessor,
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


def _project_path(value: str) -> Path:
    """Resolve an absolute path as-is or a relative path from the project root."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _source_paths(
    sources: DictConfig, required_names: Collection[str]
) -> dict[str, object]:
    """Resolve and validate only the sources required for this run."""
    configured = OmegaConf.to_container(sources, resolve=True)
    if not isinstance(configured, dict):
        raise TypeError("sources must be a mapping")
    paths: dict[str, object] = {}
    for name in required_names:
        if name not in configured or configured[name] is None:
            raise ValueError(f"Missing source path for {name}")
        value = configured[name]
        raw_paths = value if isinstance(value, list) else [value]
        resolved = [_project_path(str(path)) for path in raw_paths]
        missing = [path for path in resolved if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing source files for {name}: {missing}")
        paths[name] = resolved if isinstance(value, list) else resolved[0]
    return paths


def _preprocessors() -> Mapping[str, Preprocessor]:
    """Return the feature registry with the shared preprocessing signature."""
    return cast(
        Mapping[str, Preprocessor],
        {
            "density": preprocess_density,
            "gdp": preprocess_gdp,
            "population": preprocess_population,
            "urban_rural": preprocess_urban_rural,
            "animal": preprocess_animal,
            "environment": preprocess_environment,
        },
    )


@hydra.main(
    version_base=None, config_path="../configs/preprocessing", config_name="config"
)
def main(cfg: DictConfig) -> None:
    """Build one target-anchored feature table from the configured sources."""
    logger = logging.getLogger(__name__)
    preprocessors = _preprocessors()
    features = list(cfg.features) if cfg.features is not None else None
    exclude = list(cfg.exclude)
    selected = select_features(preprocessors, features, exclude)
    sources = _source_paths(cfg.sources, ["targets", *selected])
    output = combine_to_parquet(
        sources.pop("targets"),
        sources,
        _project_path(cfg.output_dir),
        cfg.end_year,
        cfg.years,
        target_preprocessor=preprocess_target,
        preprocessors=preprocessors,
        features=selected,
        logger=logger,
    )
    logger.info("Feature combination complete: %s", output)


if __name__ == "__main__":
    main()
