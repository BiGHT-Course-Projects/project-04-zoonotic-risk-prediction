"""Tune weighted XGBoost regression using training and validation data only."""

import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import optuna
from hydra.utils import instantiate
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from xgboost import XGBRegressor

from zoonotic_risk_prediction.modeling.data import load_tabular_dataset, to_model_arrays
from zoonotic_risk_prediction.modeling.evaluation import count_metrics
from zoonotic_risk_prediction.modeling.interval_evaluation import interval_metrics
from zoonotic_risk_prediction.modeling.splitting import split_dataset
from zoonotic_risk_prediction.modeling.training import fit_regressor, predict_regressor
from zoonotic_risk_prediction.modeling.weighting import log_count_sample_weights
from zoonotic_risk_prediction.modeling.xgboost_explanations import prediction_columns
from zoonotic_risk_prediction.paths import PROJECT_ROOT

logger = logging.getLogger(__name__)


def suggest_xgboost_params(trial: optuna.Trial, space: DictConfig) -> dict:
    """Suggest tree parameters using the configured numeric bounds."""
    params = {}
    for name in ("n_estimators", "max_depth"):
        bounds = space[name]
        params[name] = trial.suggest_int(name, int(bounds.low), int(bounds.high))
    for name in (
        "learning_rate",
        "min_child_weight",
        "subsample",
        "colsample_bytree",
        "reg_lambda",
    ):
        bounds = space[name]
        params[name] = trial.suggest_float(
            name,
            float(bounds.low),
            float(bounds.high),
            log=bool(bounds.get("log", False)),
        )
    return params


def make_objective(
    train_features: NDArray[np.float64],
    train_target: NDArray[np.float64],
    validation_features: NDArray[np.float64],
    validation_target: NDArray[np.float64],
    cfg: DictConfig,
) -> Callable[[optuna.Trial], float]:
    """Build an objective that trains on train rows and scores validation rows."""
    weights = (
        log_count_sample_weights(train_target, float(cfg.training.weighting.alpha))
        if cfg.training.weighting.enabled
        else None
    )

    def objective(trial: optuna.Trial) -> float:
        params = suggest_xgboost_params(trial, cfg.tuning.search_space)
        model = instantiate(
            cfg.model,
            **params,
            random_state=int(cfg.tuning.seed),
            n_jobs=int(cfg.tuning.n_jobs),
        )
        if not isinstance(model, XGBRegressor) or model.objective != "reg:squarederror":
            raise ValueError("Tuning requires an XGBRegressor with reg:squarederror")
        fitted = fit_regressor(
            model, train_features, train_target, sample_weight=weights
        )
        predictions = predict_regressor(fitted, validation_features)
        metrics = count_metrics(
            validation_target,
            predictions,
            power=float(cfg.tuning.evaluation_weight_power),
        )
        for name, value in metrics.items():
            trial.set_user_attr(name, value)
        return float(metrics["weighted_mae"])

    return objective


def make_quantile_objective(
    train_features: NDArray[np.float64],
    train_target: NDArray[np.float64],
    validation_features: NDArray[np.float64],
    validation_target: NDArray[np.float64],
    cfg: DictConfig,
) -> Callable[[optuna.Trial], float]:
    """Build an objective for balanced validation interval score."""
    weights = (
        log_count_sample_weights(train_target, float(cfg.training.weighting.alpha))
        if cfg.training.weighting.enabled
        else None
    )

    def objective(trial: optuna.Trial) -> float:
        model = instantiate(
            cfg.model,
            **suggest_xgboost_params(trial, cfg.tuning.search_space),
            random_state=int(cfg.tuning.seed),
            n_jobs=int(cfg.tuning.n_jobs),
        )
        if (
            not isinstance(model, XGBRegressor)
            or model.objective != "reg:quantileerror"
        ):
            raise ValueError(
                "Quantile tuning requires an XGBRegressor with reg:quantileerror"
            )
        columns = prediction_columns(model)
        quantiles = np.asarray(model.get_params()["quantile_alpha"], dtype=float)
        # Validate configuration and group presence before fitting.
        interval_metrics(
            validation_target,
            np.zeros((validation_target.size, len(columns))),
            quantiles,
            float(cfg.tuning.positive_share),
        )
        fitted = fit_regressor(
            model, train_features, train_target, sample_weight=weights
        )
        predictions = predict_regressor(
            fitted, validation_features, outputs=len(columns)
        )
        metrics = interval_metrics(
            validation_target, predictions, quantiles, float(cfg.tuning.positive_share)
        )
        for name, value in metrics.items():
            trial.set_user_attr(name, value)
        return float(metrics["balanced_interval_score"])

    return objective


def run_xgboost_tuning(cfg: DictConfig) -> Path:
    """Run a new seeded TPE study and save its validation-only results."""
    if int(cfg.tuning.n_trials) < 1 or int(cfg.tuning.n_jobs) < 1:
        raise ValueError("n_trials and n_jobs must be positive")
    if not cfg.training.weighting.enabled:
        logger.warning("Training weights are disabled for this tuning run")

    source = PROJECT_ROOT / str(cfg.data.input_path)
    dataset = load_tabular_dataset(
        source,
        str(cfg.data.target_column),
        list(cfg.data.metadata_columns),
        drop_incomplete_rows=bool(cfg.data.get("drop_incomplete_rows", False)),
    )
    split = split_dataset(dataset, instantiate(cfg.split))
    if split.validation is None:
        raise ValueError("XGBoost tuning requires a non-empty validation partition")
    train_features, train_target = to_model_arrays(dataset, split.train)
    validation_features, validation_target = to_model_arrays(dataset, split.validation)
    logger.info(
        "Tuning with %s training and %s validation rows; test rows are not evaluated",
        len(train_target),
        len(validation_target),
    )

    output_dir = PROJECT_ROOT / str(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = ["study.db", "best_params.json", "trials.csv", "config.yaml"]
    if existing := [name for name in artifacts if (output_dir / name).exists()]:
        raise FileExistsError(f"Tuning output already exists: {existing}")
    (output_dir / "config.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8"
    )

    quantile = bool(cfg.tuning.get("quantile", False))
    metric = "balanced_interval_score" if quantile else "weighted_mae"
    objective_factory = make_quantile_objective if quantile else make_objective
    study = optuna.create_study(
        study_name=f"xgboost_{metric}",
        storage=f"sqlite:///{(output_dir / 'study.db').resolve()}",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=int(cfg.tuning.seed)),
    )
    study.optimize(
        objective_factory(
            train_features, train_target, validation_features, validation_target, cfg
        ),
        n_trials=int(cfg.tuning.n_trials),
        n_jobs=1,
    )
    result = {f"best_{metric}": study.best_value, "best_params": study.best_params}
    (output_dir / "best_params.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    study.trials_dataframe().to_csv(output_dir / "trials.csv", index=False)
    logger.info(
        "Best validation %s: %.6f; parameters: %s",
        metric,
        study.best_value,
        study.best_params,
    )
    return output_dir
