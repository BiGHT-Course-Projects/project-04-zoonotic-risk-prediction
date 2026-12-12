import json
from pathlib import Path
from unittest.mock import MagicMock

import joblib
import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf
from xgboost import XGBRegressor

from zoonotic_risk_prediction.modeling.pipeline import run_training
from zoonotic_risk_prediction.modeling.xgboost_explanations import (
    explain_xgboost,
    native_importance,
    prediction_columns,
)


@pytest.mark.parametrize("quantiles", [[0.0, 0.5], [0.1, 1.0], [0.5, 0.5], []])
def test_invalid_quantiles_are_rejected(quantiles) -> None:
    model = XGBRegressor(objective="reg:quantileerror", quantile_alpha=quantiles)
    with pytest.raises(ValueError, match="distinct values between 0 and 1"):
        prediction_columns(model)


def test_native_importance_includes_unused_features() -> None:
    features = np.column_stack((np.arange(20), np.ones(20)))
    model = XGBRegressor(n_estimators=5, n_jobs=1)
    model.fit(features, np.arange(20))
    importance = native_importance(model, ["signal", "constant"])
    unused = importance.filter(pl.col("feature") == "constant").row(0, named=True)
    assert all(
        unused[name] == 0
        for name in (
            "weight",
            "gain",
            "cover",
            "total_gain",
            "total_cover",
            "gain_normalized",
        )
    )
    assert importance["gain_normalized"].sum() == pytest.approx(1.0)


@pytest.mark.parametrize("quantiles", [None, [0.05, 0.5, 0.95], [0.25]])
def test_xgboost_predictions_and_explanations(tmp_path: Path, quantiles) -> None:
    source = tmp_path / "input.parquet"
    pl.DataFrame(
        {
            "nuts_id": [f"AA{i:03d}" for i in range(12)],
            "year": [2023] * 8 + [2024] * 4,
            "target": [0, 1, 4, 2, 3, 8, 1, 4, 2, 7, 3, 9],
            "temperature": list(range(12)),
            "rain": [2.0, None, 1.0] * 4,
        }
    ).write_parquet(source)
    model = {"_target_": "xgboost.XGBRegressor", "n_estimators": 5, "n_jobs": 1}
    if quantiles:
        model.update(objective="reg:quantileerror", quantile_alpha=quantiles)
    else:
        model.update(objective="reg:squarederror")
    cfg = OmegaConf.create(
        {
            "data": {
                "input_path": str(source),
                "target_column": "target",
                "metadata_columns": ["nuts_id", "year"],
            },
            "split": {
                "_target_": "zoonotic_risk_prediction.modeling.temporal_split.TemporalSplitter",
                "test_year": 2024,
            },
            "model": model,
            "training": {"weighting": {"enabled": False, "alpha": 1}},
            "output_dir": str(tmp_path / "run"),
        }
    )
    output = run_training(cfg)
    predictions = pl.read_parquet(output / "predictions.parquet")
    metrics = json.loads((output / "metrics.json").read_text())
    explanations = pl.read_parquet(output / "shap_values.parquet")
    importance = pl.read_parquet(output / "shap_importance.parquet")
    native = pl.read_parquet(output / "feature_importance.parquet")
    columns = [f"prediction_q{q:g}" for q in quantiles] if quantiles else ["prediction"]
    expected_metrics = (
        {
            f"{partition}/{column}"
            for partition in ("train", "test")
            for column in columns
        }
        if quantiles
        else {"train", "test"}
    )
    assert set(metrics) == expected_metrics
    assert set(columns).issubset(predictions.columns)
    assert explanations.height == 12 * len(columns)
    assert importance.height == 2 * len(columns) * 2
    assert set(native["feature"]) == {"temperature", "rain"}
    loaded = joblib.load(output / "model.joblib")
    for metric in ("weight", "gain", "cover", "total_gain", "total_cover"):
        scores = loaded.get_booster().get_score(importance_type=metric)
        for index, feature in enumerate(("temperature", "rain")):
            assert native.filter(pl.col("feature") == feature)[
                metric
            ].item() == pytest.approx(scores.get(f"f{index}", 0.0))
    if native["gain"].sum():
        assert native["gain_normalized"].sum() == pytest.approx(1.0)
        normalized = [
            native.filter(pl.col("feature") == name)["gain_normalized"].item()
            for name in ("temperature", "rain")
        ]
        np.testing.assert_allclose(normalized, loaded.feature_importances_, rtol=1e-6)
    for column in columns:
        rows = explanations.filter(pl.col("prediction_output") == column).unnest(
            "contributions"
        )
        joined = rows.join(
            predictions, on=["nuts_id", "year", "partition"], validate="1:1"
        )
        np.testing.assert_allclose(
            joined["base_value"] + joined["temperature"] + joined["rain"],
            joined[column],
            rtol=1e-5,
            atol=1e-5,
        )
        test_rows = rows.filter(pl.col("partition") == "test")
        summary = importance.filter(
            (pl.col("partition") == "test")
            & (pl.col("prediction_output") == column)
            & (pl.col("feature") == "temperature")
        )
        assert summary["mean_abs_shap"].item() == pytest.approx(
            test_rows["temperature"].abs().mean()
        )

    # The saved model supports the same named explanations for new observations.
    new = np.array([[3.0, np.nan], [5.0, 2.0]])
    inferred = explain_xgboost(
        loaded,
        new,
        ["temperature", "rain"],
        pl.DataFrame({"id": [1, 2]}),
        "inference",
        columns,
    )
    assert inferred.height == 2 * len(columns)


def test_tracking_logs_each_quantile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "data.parquet"
    pl.DataFrame(
        {"year": [2023, 2023, 2024], "target": [0, 1, 2], "temperature": [1, 2, 3]}
    ).write_parquet(source)
    run = MagicMock()
    init = MagicMock()
    init.return_value.__enter__.return_value = run
    monkeypatch.setattr("zoonotic_risk_prediction.modeling.pipeline.wandb.init", init)
    monkeypatch.setattr(
        "zoonotic_risk_prediction.modeling.pipeline.wandb_image", lambda fig: "image"
    )
    cfg = OmegaConf.create(
        {
            "data": {
                "input_path": str(source),
                "target_column": "target",
                "metadata_columns": ["year"],
            },
            "split": {
                "_target_": "zoonotic_risk_prediction.modeling.temporal_split.TemporalSplitter",
                "test_year": 2024,
            },
            "model": {
                "_target_": "xgboost.XGBRegressor",
                "objective": "reg:quantileerror",
                "quantile_alpha": [0.25, 0.75],
                "n_estimators": 2,
                "n_jobs": 1,
            },
            "training": {"weighting": {"enabled": False}},
            "tracking": {"enabled": True, "entity": "team", "project": "project"},
            "output_dir": str(tmp_path / "run"),
        }
    )
    run_training(cfg)
    logged = run.log.call_args.args[0]
    assert set(logged) == {
        "metrics",
        "test/prediction_q0.25/actual_vs_predicted",
        "test/prediction_q0.25/residuals_vs_actual",
        "test/prediction_q0.25/risk_confusion",
        "test/prediction_q0.75/actual_vs_predicted",
        "test/prediction_q0.75/residuals_vs_actual",
        "test/prediction_q0.75/risk_confusion",
    }
    assert {row[0] for row in logged["metrics"].data} == {
        "train/prediction_q0.25",
        "train/prediction_q0.75",
        "test/prediction_q0.25",
        "test/prediction_q0.75",
    }
