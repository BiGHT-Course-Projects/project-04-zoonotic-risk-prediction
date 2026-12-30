import json

import numpy as np
import optuna
import polars as pl
import pytest
from omegaconf import OmegaConf

from zoonotic_risk_prediction.modeling import tuning
from zoonotic_risk_prediction.modeling.weighting import log_count_sample_weights


def _config(source, output):
    return OmegaConf.create(
        {
            "data": {
                "input_path": str(source),
                "target_column": "target",
                "metadata_columns": ["year"],
                "drop_incomplete_rows": False,
            },
            "split": {
                "_target_": "zoonotic_risk_prediction.modeling.temporal_split.TemporalSplitter",
                "validation_year": 2024,
                "test_year": 2025,
            },
            "model": {
                "_target_": "xgboost.XGBRegressor",
                "objective": "reg:squarederror",
            },
            "training": {"weighting": {"enabled": True, "alpha": 1.0}},
            "tuning": {
                "n_trials": 2,
                "seed": 42,
                "n_jobs": 1,
                "evaluation_weight_power": 1.0,
                "search_space": {
                    "n_estimators": {"low": 2, "high": 3},
                    "max_depth": {"low": 1, "high": 2},
                    "learning_rate": {"low": 0.05, "high": 0.1, "log": True},
                    "min_child_weight": {"low": 1, "high": 2, "log": True},
                    "subsample": {"low": 0.8, "high": 1.0},
                    "colsample_bytree": {"low": 0.8, "high": 1.0},
                    "reg_lambda": {"low": 1.0, "high": 2.0, "log": True},
                },
            },
            "output_dir": str(output),
        }
    )


def test_objective_uses_training_weights_and_validation_score(monkeypatch, tmp_path):
    cfg = _config(tmp_path / "unused", tmp_path / "unused-output")
    train_X = np.array([[1.0], [2.0]])
    train_y = np.array([0.0, 4.0])
    validation_X = np.array([[3.0], [4.0]])
    validation_y = np.array([0.0, 2.0])
    seen = {}

    def fit(model, X, y, sample_weight):
        seen.update(X=X.copy(), y=y.copy(), weights=sample_weight.copy())
        return model

    monkeypatch.setattr(tuning, "fit_regressor", fit)
    monkeypatch.setattr(
        tuning, "predict_regressor", lambda model, X: np.array([1.0, 4.0])
    )
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(
        tuning.make_objective(train_X, train_y, validation_X, validation_y, cfg),
        n_trials=1,
    )
    np.testing.assert_array_equal(seen["X"], train_X)
    np.testing.assert_array_equal(seen["y"], train_y)
    np.testing.assert_allclose(seen["weights"], log_count_sample_weights(train_y, 1.0))
    assert study.best_value == pytest.approx((1 * 1 + 3 * 2) / 4)
    assert study.best_trial.user_attrs["weighted_mae"] == pytest.approx(
        study.best_value
    )


def test_study_saves_results_and_does_not_use_test_rows(monkeypatch, tmp_path):
    source = tmp_path / "data.parquet"
    pl.DataFrame(
        {
            "year": [2022, 2023, 2024, 2024, 2025],
            "target": [0, 2, 1, 4, 999],
            "feature": [1.0, 2.0, 3.0, 4.0, 999.0],
        }
    ).write_parquet(source)
    output = tmp_path / "run"
    cfg = _config(source, output)
    original = tuning.to_model_arrays
    accessed = []

    def capture(dataset, indices):
        X, y = original(dataset, indices)
        accessed.append(y.tolist())
        return X, y

    monkeypatch.setattr(tuning, "to_model_arrays", capture)
    assert tuning.run_xgboost_tuning(cfg) == output
    assert accessed == [[0.0, 2.0], [1.0, 4.0]]
    assert {p.name for p in output.iterdir()} == {
        "study.db",
        "best_params.json",
        "trials.csv",
        "config.yaml",
    }
    best = json.loads((output / "best_params.json").read_text())
    assert best["best_weighted_mae"] >= 0
    assert 2 <= best["best_params"]["n_estimators"] <= 3
    assert pl.read_csv(output / "trials.csv").height == 2
    with pytest.raises(FileExistsError):
        tuning.run_xgboost_tuning(cfg)


def test_validation_partition_required(tmp_path):
    source = tmp_path / "data.parquet"
    pl.DataFrame(
        {"year": [2023, 2025], "target": [0, 1], "feature": [1, 2]}
    ).write_parquet(source)
    cfg = _config(source, tmp_path / "out")
    cfg.split.validation_year = None
    with pytest.raises(ValueError, match="validation partition"):
        tuning.run_xgboost_tuning(cfg)


def test_quantile_study_on_synthetic_data(tmp_path):
    source = tmp_path / "data.parquet"
    pl.DataFrame(
        {
            "year": [2022, 2022, 2023, 2023, 2024, 2024, 2025],
            "target": [0, 1, 0, 4, 0, 2, 999],
            "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 999.0],
        }
    ).write_parquet(source)
    output = tmp_path / "quantile"
    cfg = _config(source, output)
    cfg.model.objective = "reg:quantileerror"
    cfg.model.quantile_alpha = [0.05, 0.5, 0.95]
    cfg.tuning.quantile = True
    cfg.tuning.positive_share = 0.5
    tuning.run_xgboost_tuning(cfg)
    best = json.loads((output / "best_params.json").read_text())
    trials = pl.read_csv(output / "trials.csv")
    assert best["best_balanced_interval_score"] == pytest.approx(trials["value"].min())
    assert trials.height == 2
    assert "user_attrs_crossing_rate" in trials.columns
    assert "user_attrs_positive_coverage" in trials.columns
    assert trials["user_attrs_positive_count"].to_list() == [1, 1]


def test_quantile_mode_rejects_point_objective(tmp_path):
    cfg = _config(tmp_path / "unused", tmp_path / "unused")
    cfg.tuning.positive_share = 0.5
    objective = tuning.make_quantile_objective(
        np.array([[1.0], [2.0]]),
        np.array([0.0, 1.0]),
        np.array([[1.0], [2.0]]),
        np.array([0.0, 1.0]),
        cfg,
    )
    with pytest.raises(ValueError, match="reg:quantileerror"):
        optuna.create_study().optimize(objective, n_trials=1)
