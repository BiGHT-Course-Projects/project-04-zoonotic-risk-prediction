import json
from pathlib import Path
from unittest.mock import MagicMock

import joblib
import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from zoonotic_risk_prediction.modeling.data import TabularDataset
from zoonotic_risk_prediction.modeling.pipeline import _run_name, run_training
from zoonotic_risk_prediction.modeling.splitting import SplitIndices


class _MeanRegressor:
    fitted_weights: np.ndarray | None = None

    def fit(
        self,
        features: np.ndarray,
        target: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "_MeanRegressor":
        self.mean = target.mean()
        self.fitted_weights = sample_weight
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.full(features.shape[0], self.mean)


@pytest.mark.parametrize(
    ("model", "tracking", "expected"),
    [
        (
            {"_target_": "xgboost.XGBRegressor"},
            {"horizon_months": 1},
            "xgboost_h1_monthly-data_",
        ),
        (
            {"_target_": "xgboost.XGBRegressor", "objective": "reg:quantileerror"},
            {"horizon_months": 3},
            "xgboost-quantile_h3_monthly-data_",
        ),
        (
            {"_target_": "example.NegativeBinomialRegressor"},
            {},
            "neg-bin_hunknown_monthly-data_",
        ),
    ],
)
def test_wandb_run_names(model: dict, tracking: dict, expected: str) -> None:
    name = _run_name(
        OmegaConf.create(
            {
                "model": model,
                "tracking": tracking,
                "data": {"input_path": "data/monthly-data.parquet"},
            }
        )
    )
    assert name.startswith(expected)


@pytest.mark.parametrize("tracking_enabled", [False, True])
def test_training_pipeline_loads_trains_and_saves_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tracking_enabled: bool
) -> None:
    input_path = tmp_path / "input.parquet"
    pl.DataFrame(
        {
            "nuts_id": ["AA001", "AA002", "AA003"],
            "year": [2023, 2024, 2025],
            "target": [0, 1, 2],
            "feature": [1.0, 2.0, 3.0],
        }
    ).write_parquet(input_path)

    class FixedSplitter:
        def split(self, dataset: TabularDataset) -> SplitIndices:
            return SplitIndices(
                train=np.array([0, 1], dtype=np.int64),
                test=np.array([2], dtype=np.int64),
            )

    splitter = FixedSplitter()
    model = _MeanRegressor()
    run = MagicMock()
    run.summary = {}
    init = MagicMock()
    init.return_value.__enter__.return_value = run
    monkeypatch.setattr("zoonotic_risk_prediction.modeling.pipeline.wandb.init", init)
    image = MagicMock(side_effect=["actual_plot", "residual_plot", "risk_plot"])
    monkeypatch.setattr("zoonotic_risk_prediction.modeling.pipeline.wandb.Image", image)
    monkeypatch.setattr(
        "zoonotic_risk_prediction.modeling.pipeline.instantiate",
        lambda config: splitter if config.kind == "split" else model,
    )
    output_dir = tmp_path / "outputs" / "run"
    config = OmegaConf.create(
        {
            "data": {
                "input_path": str(input_path),
                "target_column": "target",
                "metadata_columns": ["nuts_id", "year"],
            },
            "split": {"kind": "split"},
            "model": {"kind": "model"},
            "training": {"weighting": {"enabled": True, "alpha": 1.0}},
            "output_dir": str(output_dir),
            "tracking": {
                "enabled": tracking_enabled,
                "entity": "ai4gh-zoonotic",
                "project": "test-project",
            },
        }
    )

    assert run_training(config) == output_dir
    saved_metrics = json.loads((output_dir / "metrics.json").read_text())
    assert saved_metrics["train"]["mae"] == 0.5
    assert saved_metrics["test"]["rmse"] == 1.5
    assert "r2" not in saved_metrics["test"]
    if tracking_enabled:
        init.assert_called_once()
        assert init.call_args.kwargs["entity"] == "ai4gh-zoonotic"
        assert init.call_args.kwargs["config"]["model"] == {"kind": "model"}
        run.log.assert_called_once()
        logged = run.log.call_args.args[0]
        assert set(logged) == {
            "metrics",
            "test/actual_vs_predicted",
            "test/residuals_vs_actual",
            "test/risk_confusion",
        }
        assert logged["test/actual_vs_predicted"] == "actual_plot"
        assert logged["test/residuals_vs_actual"] == "residual_plot"
        table = logged["metrics"]
        rows = [dict(zip(table.columns, row, strict=True)) for row in table.data]
        for row in rows:
            expected = saved_metrics[row["partition"]]
            assert all(row[key] == value for key, value in expected.items())
            assert all(
                value is None
                for key, value in row.items()
                if key != "partition" and key not in expected
            )
        assert image.call_count == 3
        init.return_value.__exit__.assert_called_once()
    else:
        init.assert_not_called()
        image.assert_not_called()
    assert model.fitted_weights is not None
    np.testing.assert_allclose(model.fitted_weights, [1.0, 1 + np.log(2)])
    assert json.loads((output_dir / "feature_names.json").read_text()) == ["feature"]
    assert isinstance(joblib.load(output_dir / "model.joblib"), _MeanRegressor)
    assert pl.read_parquet(output_dir / "predictions.parquet").to_dicts() == [
        {
            "nuts_id": "AA001",
            "year": 2023,
            "target": 0,
            "prediction": 0.5,
            "partition": "train",
        },
        {
            "nuts_id": "AA002",
            "year": 2024,
            "target": 1,
            "prediction": 0.5,
            "partition": "train",
        },
        {
            "nuts_id": "AA003",
            "year": 2025,
            "target": 2,
            "prediction": 0.5,
            "partition": "test",
        },
    ]


def test_tracking_prefers_validation_plots_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "monthly.parquet"
    pl.DataFrame(
        {
            "country_id": ["FR", "FR", "DE", "FR"],
            "year": [2023, 2024, 2024, 2025],
            "month": [1, 2, 1, 1],
            "target": [1.0, 2.0, 3.0, 4.0],
            "feature": [1.0, 2.0, 3.0, 4.0],
        }
    ).write_parquet(input_path)

    class FixedSplitter:
        def split(self, dataset: TabularDataset) -> SplitIndices:
            return SplitIndices(
                train=np.array([0]),
                validation=np.array([1, 2]),
                test=np.array([3]),
            )

    monkeypatch.setattr(
        "zoonotic_risk_prediction.modeling.pipeline.instantiate",
        lambda config: FixedSplitter() if config.kind == "split" else _MeanRegressor(),
    )
    run = MagicMock()
    init = MagicMock()
    init.return_value.__enter__.return_value = run
    monkeypatch.setattr("zoonotic_risk_prediction.modeling.pipeline.wandb.init", init)
    monkeypatch.setattr(
        "zoonotic_risk_prediction.modeling.pipeline.wandb_image", lambda fig: "image"
    )
    config = OmegaConf.create(
        {
            "data": {
                "input_path": str(input_path),
                "target_column": "target",
                "metadata_columns": ["country_id", "year", "month"],
            },
            "split": {"kind": "split"},
            "model": {"kind": "model"},
            "training": {"weighting": {"enabled": False}},
            "output_dir": str(tmp_path / "out"),
            "tracking": {"enabled": True, "entity": "team", "project": "project"},
        }
    )
    run_training(config)
    logged = run.log.call_args.args[0]
    assert set(logged) == {
        "metrics",
        "validation/actual_vs_predicted",
        "validation/residuals_vs_actual",
        "validation/risk_confusion",
    }
    assert logged["validation/actual_vs_predicted"] == "image"
    assert logged["validation/residuals_vs_actual"] == "image"
    assert {row[0] for row in logged["metrics"].data} == {"train", "validation", "test"}
    saved_metrics = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert set(saved_metrics) == {"train", "validation", "test"}
