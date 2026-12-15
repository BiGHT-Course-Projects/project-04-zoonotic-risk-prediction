"""Run a configured tabular training experiment."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import polars as pl
import wandb
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from wandb.sdk.wandb_run import Run
from xgboost import XGBClassifier, XGBRegressor

from zoonotic_risk_prediction.modeling.bins import CountBins
from zoonotic_risk_prediction.modeling.classification import train_classifier
from zoonotic_risk_prediction.modeling.data import load_tabular_dataset, to_model_arrays
from zoonotic_risk_prediction.modeling.evaluation import (
    count_metrics,
    prediction_frame,
)
from zoonotic_risk_prediction.modeling.persistence import (
    save_feature_names,
    save_metrics,
    save_model,
    save_predictions,
)
from zoonotic_risk_prediction.modeling.postprocessing import post_process_predictions
from zoonotic_risk_prediction.modeling.splitting import split_dataset
from zoonotic_risk_prediction.modeling.training import fit_regressor, predict_regressor
from zoonotic_risk_prediction.modeling.visualization import (
    actual_vs_predicted,
    residuals_vs_actual,
    risk_confusion,
    wandb_image,
)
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


def _run_name(cfg: DictConfig) -> str:
    """Name a W&B run using explicitly configured dataset metadata."""
    model = _required_config(cfg, "model")
    model_name = str(model.get("_target_", "model")).rsplit(".", 1)[-1]
    label = {
        "NegativeBinomialRegressor": "neg-bin",
        "XGBRegressor": "xgboost",
        "XGBClassifier": "xgboost-classifier",
    }.get(model_name, model_name.lower())
    if model_name == "XGBRegressor" and model.get("objective") == "reg:quantileerror":
        label = "xgboost-quantile"
    dataset = Path(str(_required_config(cfg, "data").input_path)).stem
    return f"{label}_{dataset}_{datetime.now(UTC):%Y%m%d-%H%M%S%f}"


def run_training(cfg: DictConfig) -> Path:
    """Load data, split, fit, predict, and persist one configured experiment."""
    task = cfg.get("task")
    task_type = str(task.get("type")) if isinstance(task, DictConfig) else "regression"
    if task is not None and not isinstance(task, DictConfig):
        raise TypeError("The task configuration must be a mapping")
    if task_type not in {"regression", "classification"}:
        raise ValueError(f"Unknown modeling task: {task_type}")
    tracking = cfg.get("tracking")
    if tracking is not None and tracking.enabled:
        with wandb.init(
            entity=str(tracking.entity),
            project=str(tracking.project),
            name=_run_name(cfg),
            config=cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True)),
        ) as run:
            return _run_training(cfg, run)
    return _run_training(cfg)


def _run_training(cfg: DictConfig, run: Run | None = None) -> Path:
    """Execute training and optionally log final partition metrics."""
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
    task = cfg.get("task")
    if isinstance(task, DictConfig) and task.get("type") == "classification":
        weighting = _required_config(training_config, "weighting")
        if weighting.enabled:
            raise ValueError("Use training.classification_weighting for classification")
        classification_weighting = _required_config(
            training_config, "classification_weighting"
        )
        bins = instantiate(_required_config(cfg, "bins"))
        if not isinstance(bins, CountBins):
            raise TypeError("Classification requires a CountBins configuration")
        classifier = instantiate(model_config)
        if not isinstance(classifier, XGBClassifier):
            raise TypeError("Classification requires an XGBClassifier model")
        return train_classifier(
            dataset,
            split,
            classifier,
            bins,
            _project_path(str(cfg.output_dir)),
            weighting_method=str(classification_weighting.method),
            weighting_alpha=float(classification_weighting.alpha),
            run=run,
        )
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
    if isinstance(model, XGBClassifier):
        raise TypeError("XGBClassifier requires task=classification")
    columns = (
        prediction_columns(model) if isinstance(model, XGBRegressor) else ["prediction"]
    )
    model = fit_regressor(model, train_features, train_target, sample_weight=weights)

    frames: dict[str, pl.DataFrame] = {}
    explanations: list[pl.DataFrame] = []
    evaluation_columns = list(columns)
    partitions = [("train", split.train), ("test", split.test)]
    if split.validation is not None:
        partitions.append(("validation", split.validation))
    for partition, indices in partitions:
        features, _ = to_model_arrays(dataset, indices)
        frame = prediction_frame(
            dataset,
            indices,
            predict_regressor(model, features, outputs=len(columns)),
            partition,
            columns,
        )
        frame, evaluation_columns = post_process_predictions(model, frame, columns)
        frames[partition] = frame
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

    target_column = str(data_config.target_column)
    power = float(training_config.get("evaluation_weight_power", 1.0))
    metrics = {
        (
            partition
            if column in {"prediction", "prediction_processed"}
            else f"{partition}/{column}"
        ): count_metrics(
            frame[target_column].to_numpy(), frame[column].to_numpy(), power=power
        )
        for partition, frame in frames.items()
        for column in evaluation_columns
    }
    output_dir = _project_path(str(cfg.output_dir))
    save_model(model, output_dir / "model.joblib")
    save_feature_names(dataset.feature_names, output_dir / "feature_names.json")
    save_predictions(
        pl.concat(list(frames.values()), how="vertical"),
        output_dir / "predictions.parquet",
    )
    save_metrics(metrics, output_dir / "metrics.json")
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
    if run is not None:
        _log_evaluation(run, frames, target_column, metrics, evaluation_columns)
    return output_dir


def _log_evaluation(
    run: Run,
    frames: dict[str, pl.DataFrame],
    target_column: str,
    partition_metrics: dict[str, dict[str, float | int]],
    prediction_columns: list[str],
) -> None:
    """Log partition metrics and diagnostic plots for each prediction output."""
    rows = [
        {"partition": partition, **values}
        for partition, values in partition_metrics.items()
    ]
    metrics = pl.DataFrame(rows, infer_schema_length=None)

    plot_split = "validation" if "validation" in frames else "test"
    frame = frames[plot_split]
    actual = frame[target_column].to_numpy()

    table = wandb.Table(columns=[])
    for column in metrics.columns:
        table.add_column(column, metrics[column].to_list(), optional=True)

    logged: dict[str, Any] = {"metrics": table}
    for column in prediction_columns:
        predicted = frame[column].to_numpy()
        is_point = column in {"prediction", "prediction_processed"}
        prefix = plot_split if is_point else f"{plot_split}/{column}"
        logged[f"{prefix}/actual_vs_predicted"] = wandb_image(
            actual_vs_predicted(actual, predicted)
        )
        logged[f"{prefix}/residuals_vs_actual"] = wandb_image(
            residuals_vs_actual(actual, predicted)
        )
        logged[f"{prefix}/risk_confusion"] = wandb_image(
            risk_confusion(
                actual,
                predicted,
                metrics=partition_metrics[
                    plot_split if is_point else f"{plot_split}/{column}"
                ],
            )
        )
    run.log(logged)
