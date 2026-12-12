import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from xgboost import XGBClassifier

from zoonotic_risk_prediction.modeling.pipeline import run_training


def _config(tmp_path: Path, *, missing_class: bool = False):
    counts = [0, 2, 6, 6 if missing_class else 12]
    input_path = tmp_path / "input.parquet"
    pl.DataFrame(
        {
            "nuts_id": [f"AA{i:03d}" for i in range(12)],
            "year": [2023] * 4 + [2024] * 4 + [2025] * 4,
            "target": counts + [0, 2, 6, 12] * 2,
            "feature": [0.0, 2.0, 6.0, 12.0] * 3,
        }
    ).write_parquet(input_path)
    config_dir = Path(__file__).resolve().parents[1] / "configs" / "modeling"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(
            config_name="config",
            overrides=[
                "task=classification",
                "model=xgboost_classifier",
                "bins=risk_four_levels",
                "+model.n_estimators=4",
                "+model.n_jobs=1",
            ],
        )
    cfg.data.input_path = str(input_path)
    cfg.output_dir = str(tmp_path / "output")
    return cfg


def test_classifier_pipeline_saves_classes_counts_and_probabilities(
    tmp_path: Path,
) -> None:
    cfg = _config(tmp_path)
    output = run_training(cfg)
    assert isinstance(joblib.load(output / "model.joblib"), XGBClassifier)
    assert json.loads((output / "class_mapping.json").read_text()) == {
        "thresholds": [1, 5, 10],
        "labels": ["0", "1–4", "5–9", "10+"],
    }
    assert json.loads((output / "feature_names.json").read_text()) == ["feature"]
    predictions = pl.read_parquet(output / "predictions.parquet")
    assert set(predictions["partition"]) == {"train", "validation", "test"}
    assert predictions["target"].to_list() == [0, 2, 6, 12] * 3
    assert predictions["true_class"].to_list() == [0, 1, 2, 3] * 3
    probabilities = predictions.select(
        [f"probability_class_{i}" for i in range(4)]
    ).to_numpy()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(
        predictions["predicted_class"].to_numpy(), probabilities.argmax(axis=1)
    )


def test_classifier_rejects_missing_training_class(tmp_path: Path) -> None:
    cfg = _config(tmp_path, missing_class=True)
    with pytest.raises(ValueError, match=r"3 \(10\+\)"):
        run_training(cfg)
    assert not (tmp_path / "output" / "model.joblib").exists()


@pytest.mark.parametrize("option", ["tracking", "weighting"])
def test_classifier_rejects_not_yet_supported_options(
    tmp_path: Path, option: str
) -> None:
    cfg = _config(tmp_path)
    if option == "tracking":
        cfg.tracking.enabled = True
    else:
        cfg.training.weighting.enabled = True
    with pytest.raises(ValueError, match="not yet supported"):
        run_training(cfg)


def test_classifier_rejects_unknown_task(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.task = OmegaConf.create({"type": "unknown"})
    with pytest.raises(ValueError, match="Unknown modeling task"):
        run_training(cfg)
