"""Run a configured tabular training experiment."""

from pathlib import Path

import polars as pl
from hydra.utils import instantiate
from omegaconf import DictConfig
from xgboost import XGBRegressor

from zoonotic_risk_prediction.modeling.data import load_tabular_dataset, to_model_arrays
from zoonotic_risk_prediction.modeling.evaluation import prediction_frame
from zoonotic_risk_prediction.modeling.persistence import (
    save_feature_names,
    save_model,
    save_predictions,
)
from zoonotic_risk_prediction.modeling.splitting import split_dataset
from zoonotic_risk_prediction.modeling.training import fit_regressor, predict_regressor
from zoonotic_risk_prediction.modeling.weighting import log_count_sample_weights
from zoonotic_risk_prediction.modeling.xgboost_explanations import (
    explain_xgboost,
    global_importance,
    native_importance,
    prediction_columns,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _project_path(value: str) -> Path:
    """Resolve an absolute path as-is or a relative path from the project root."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _required_config(cfg: DictConfig, name: str) -> DictConfig:
    """Return a required configuration section or explain how to provide it."""
    section = cfg.get(name)
    if section is None:
        raise ValueError(f"A {name} configuration is required for training")
    if not isinstance(section, DictConfig):
        raise TypeError(f"The {name} configuration must be a mapping")
    return section


def run_training(cfg: DictConfig) -> Path:
    """Load data, split, fit, predict, and persist one configured experiment."""
    data_config = _required_config(cfg, "data")
    split_config = _required_config(cfg, "split")
    model_config = _required_config(cfg, "model")
    training_config = _required_config(cfg, "training")
    dataset = load_tabular_dataset(
        _project_path(str(data_config.input_path)),
        str(data_config.target_column),
        list(data_config.metadata_columns),
        drop_incomplete_rows=bool(data_config.get("drop_incomplete_rows", False)),
    )
    split = split_dataset(dataset, instantiate(split_config))
    train_features, train_target = to_model_arrays(dataset, split.train)
    weighting_config = _required_config(training_config, "weighting")
    weights = (
        log_count_sample_weights(train_target, float(weighting_config.alpha))
        if weighting_config.enabled
        else None
    )
    # Hydra constructs the configured model; quantile XGBoost has one output
    # column per quantile, while other regressors return one prediction column.
    model = instantiate(model_config)
    columns = (
        prediction_columns(model) if isinstance(model, XGBRegressor) else ["prediction"]
    )
    model = fit_regressor(model, train_features, train_target, sample_weight=weights)

    frames: list[pl.DataFrame] = []
    explanations: list[pl.DataFrame] = []
    partitions = [("train", split.train), ("test", split.test)]
    if split.validation is not None:
        partitions.append(("validation", split.validation))
    for partition, indices in partitions:
        features, _ = to_model_arrays(dataset, indices)
        frames.append(
            prediction_frame(
                dataset,
                indices,
                predict_regressor(model, features, outputs=len(columns)),
                partition,
                columns,
            )
        )
        # Explain each partition separately so importance can be compared on
        # training and held-out observations, including each quantile output.
        if isinstance(model, XGBRegressor):
            explanations.append(
                explain_xgboost(
                    model,
                    features,
                    dataset.feature_names,
                    dataset.metadata.gather(indices),
                    partition,
                    columns,
                )
            )

    output_dir = _project_path(str(cfg.output_dir))
    save_model(model, output_dir / "model.joblib")
    save_feature_names(dataset.feature_names, output_dir / "feature_names.json")
    save_predictions(
        pl.concat(frames, how="vertical"), output_dir / "predictions.parquet"
    )
    if explanations:
        contributions = pl.concat(explanations)
        assert isinstance(model, XGBRegressor)
        # Native importance summarizes the fitted trees; SHAP summarizes their
        # contributions to individual predictions and to each partition.
        save_predictions(
            native_importance(model, dataset.feature_names),
            output_dir / "feature_importance.parquet",
        )
        save_predictions(contributions, output_dir / "shap_values.parquet")
        save_predictions(
            global_importance(contributions), output_dir / "shap_importance.parquet"
        )
    return output_dir
