import json
from pathlib import Path
from unittest.mock import MagicMock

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
            "month": [2] * 12,
            "origin_year": [2023] * 4 + [2024] * 4 + [2025] * 4,
            "origin_month": [1] * 12,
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
    metrics = json.loads((output / "metrics.json").read_text())
    assert set(metrics) == {"train", "validation", "test"}
    assert metrics["validation"]["count"] == 4
    assert pl.read_parquet(output / "confusion_matrices.parquet").height == 48
    assert (output / "feature_importance.parquet").exists()
    assert pl.read_parquet(output / "shap_importance.parquet").height == 12
    shap = pl.read_parquet(output / "shap_values.parquet").filter(
        pl.col("partition") == "validation"
    )
    assert shap.height == 16
    model = joblib.load(output / "model.joblib")
    margins = model.predict(np.array([[0.0], [2.0], [6.0], [12.0]]), output_margin=True)
    for i in range(4):
        one = shap.filter(pl.col("prediction_output") == f"class_{i}").unnest(
            "contributions"
        )
        np.testing.assert_allclose(
            one["base_value"].to_numpy() + one["feature"].to_numpy(),
            margins[:, i],
            atol=1e-5,
        )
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


def test_classifier_rejects_regression_weighting(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.training.weighting.enabled = True
    with pytest.raises(ValueError, match="classification_weighting"):
        run_training(cfg)


@pytest.mark.parametrize("method", ["balanced", "count"])
def test_classification_weighting_uses_training_labels_or_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    cfg = _config(tmp_path)
    cfg.training.classification_weighting.method = method
    input_path = Path(str(cfg.data.input_path))
    data = pl.read_parquet(input_path)
    extra = data.head(1).with_columns(pl.lit("AA999").alias("nuts_id"))
    pl.concat([data, extra]).write_parquet(input_path)
    original = XGBClassifier.fit
    recorded = {}

    def fit(self, *args, **kwargs):
        recorded["weights"] = kwargs["sample_weight"]
        return original(self, *args, **kwargs)

    monkeypatch.setattr(XGBClassifier, "fit", fit)
    run_training(cfg)
    expected = (
        np.array([5 / 8, 5 / 4, 5 / 4, 5 / 4, 5 / 8])
        if method == "balanced"
        else 1 + np.log1p([0, 2, 6, 12, 0])
    )
    np.testing.assert_allclose(recorded["weights"], expected)


def test_classifier_wandb_logs_validation_confusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path)
    cfg.tracking.enabled = True
    run = MagicMock()
    init = MagicMock()
    init.return_value.__enter__.return_value = run
    monkeypatch.setattr("zoonotic_risk_prediction.modeling.pipeline.wandb.init", init)
    monkeypatch.setattr(
        "zoonotic_risk_prediction.modeling.classification.wandb_image",
        lambda fig: "image",
    )
    run_training(cfg)
    logged = run.log.call_args.args[0]
    assert set(logged) == {"metrics", "validation/risk_confusion"}


def test_binary_classifier_saves_positive_class_margin_shap(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.bins.thresholds = [1]
    cfg.bins.labels = ["0", "1+"]
    output = run_training(cfg)
    shap = (
        pl.read_parquet(output / "shap_values.parquet")
        .filter(pl.col("partition") == "validation")
        .unnest("contributions")
    )
    assert shap["prediction_output"].unique().to_list() == ["class_1"]
    model = joblib.load(output / "model.joblib")
    margins = model.predict(np.array([[0.0], [2.0], [6.0], [12.0]]), output_margin=True)
    np.testing.assert_allclose(
        shap["base_value"].to_numpy() + shap["feature"].to_numpy(), margins, atol=1e-5
    )


def test_classifier_rejects_unknown_task(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.task = OmegaConf.create({"type": "unknown"})
    with pytest.raises(ValueError, match="Unknown modeling task"):
        run_training(cfg)
