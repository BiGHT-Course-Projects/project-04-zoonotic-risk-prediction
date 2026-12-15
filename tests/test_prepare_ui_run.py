"""Reject mismatched exports before adding dates to saved UI predictions."""

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

spec = importlib.util.spec_from_file_location(
    "prepare_ui_run", Path(__file__).resolve().parents[1] / "scripts/prepare_ui_run.py"
)
assert spec and spec.loader
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


@pytest.fixture
def pair(tmp_path, monkeypatch):
    source = tmp_path / "features.parquet"
    features = pl.DataFrame(
        {
            "nuts_id": ["IT001", "IT001"],
            "year": [2024, 2025],
            "month": [12, 1],
            "origin_year": [2024, 2024],
            "origin_month": [11, 12],
            "target": [2, 3],
            "x": [4.0, 6.0],
        }
    )
    features.write_parquet(source)
    config = OmegaConf.create(
        {
            "data": {"input_path": str(source)},
            "split": {"validation_year": None, "test_year": 2025},
            "training": {"weighting": {"enabled": True, "alpha": 1}},
        }
    )
    saved = features.select("nuts_id", "year", "target").with_columns(
        pl.Series("partition", ["train", "test"])
    )
    point, quantile = tmp_path / "point", tmp_path / "quantile"
    for run in (point, quantile):
        (run / ".hydra").mkdir(parents=True)
        OmegaConf.save(config, run / ".hydra/config.yaml")
        (run / "feature_names.json").write_text('["x"]')
    saved.with_columns(pl.Series("prediction", [4.0, 6.0])).write_parquet(
        point / "predictions.parquet"
    )
    saved.with_columns(
        pl.Series("prediction_q0.05", [3.0, 5.0]),
        pl.Series("prediction_q0.5", [4.0, 6.0]),
        pl.Series("prediction_q0.95", [5.0, 7.0]),
    ).write_parquet(quantile / "predictions.parquet")
    saved.select("nuts_id", "year", "partition").write_parquet(
        point / "shap_values.parquet"
    )

    class Model:
        def __init__(self, quantiles):
            self.quantiles = quantiles

        def predict(self, matrix):
            x = matrix[:, 0]
            return np.column_stack([x - 1, x, x + 1]) if self.quantiles else x

    monkeypatch.setattr(
        prepare.joblib, "load", lambda path: Model(path.parent == quantile)
    )
    return source, point, quantile


def test_verified_pairs_get_exact_dates_without_changing_original_exports(pair):
    source, point, quantile = pair
    originals = [
        (run / "predictions.parquet").read_bytes() for run in (point, quantile)
    ]
    prepare.prepare_pair(source, point, quantile)
    for run, original in zip((point, quantile), originals, strict=True):
        dates = pl.read_parquet(run / "ui_predictions.parquet")
        assert dates["month"].to_list() == [12, 1]
        assert dates["origin_month"].to_list() == [11, 12]
        assert (run / "predictions.parquet").read_bytes() == original
    assert (point / "ui_shap_values.parquet").is_file()


@pytest.mark.parametrize(
    "corruption", ["feature", "identity", "quantile", "shap", "weight"]
)
def test_any_pair_mismatch_prevents_all_prepared_outputs(pair, corruption):
    source, point, quantile = pair
    if corruption == "feature":
        pl.read_parquet(source).with_columns(pl.col("x") + 1).write_parquet(source)
    elif corruption == "identity":
        path = point / "predictions.parquet"
        pl.read_parquet(path).with_columns(pl.lit(9).alias("target")).write_parquet(
            path
        )
    elif corruption == "quantile":
        path = quantile / "predictions.parquet"
        pl.read_parquet(path).with_columns(
            pl.col("prediction_q0.95") + 1
        ).write_parquet(path)
    elif corruption == "shap":
        path = point / "shap_values.parquet"
        pl.read_parquet(path).reverse().write_parquet(path)
    else:
        path = quantile / ".hydra/config.yaml"
        config = OmegaConf.load(path)
        config.training.weighting.alpha = 2
        OmegaConf.save(config, path)
    with pytest.raises(ValueError):
        prepare.prepare_pair(source, point, quantile)
    assert not (point / "ui_predictions.parquet").exists()
    assert not (quantile / "ui_predictions.parquet").exists()
    assert not (point / "ui_shap_values.parquet").exists()
