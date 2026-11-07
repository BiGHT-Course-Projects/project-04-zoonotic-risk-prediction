import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from zoonotic_risk_prediction.modeling.data import TabularDataset
from zoonotic_risk_prediction.modeling.pipeline import run_training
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


def test_training_pipeline_loads_trains_and_saves_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
        }
    )

    assert run_training(config) == output_dir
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
