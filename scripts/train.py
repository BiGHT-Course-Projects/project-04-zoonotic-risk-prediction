"""Hydra entry point for one configured model-training experiment."""

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import hydra
from omegaconf import DictConfig

from zoonotic_risk_prediction.modeling.pipeline import run_training


@hydra.main(version_base=None, config_path="../configs/modeling", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run one configured training experiment and log its artifact directory."""
    output_dir = run_training(cfg)
    logging.getLogger(__name__).info("Training complete: %s", output_dir)


if __name__ == "__main__":
    main()
