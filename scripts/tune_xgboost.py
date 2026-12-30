"""Run an Optuna search for weighted XGBoost regression."""

import logging
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zoonotic_risk_prediction.modeling.tuning import run_xgboost_tuning


@hydra.main(
    version_base=None, config_path="../configs/modeling", config_name="tune_xgboost"
)
def main(cfg: DictConfig) -> None:
    """Run the configured study and report where its results were written."""
    output = run_xgboost_tuning(cfg)
    logging.getLogger(__name__).info("Tuning complete: %s", output)


if __name__ == "__main__":
    main()
