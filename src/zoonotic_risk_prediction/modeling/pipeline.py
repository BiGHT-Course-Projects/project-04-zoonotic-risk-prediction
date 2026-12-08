"""Run a configured tabular training experiment."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import polars as pl
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from wandb.sdk.wandb_run import Run

import wandb
from zoonotic_risk_prediction.modeling.data import load_tabular_dataset, to_model_arrays
from zoonotic_risk_prediction.modeling.evaluation import (
    prediction_frame,
    regression_metrics,
)
from zoonotic_risk_prediction.modeling.persistence import (
    save_feature_names,
    save_metrics,
    save_model,
    save_predictions,
)
from zoonotic_risk_prediction.modeling.splitting import split_dataset
from zoonotic_risk_prediction.modeling.training import fit_regressor, predict_regressor
from zoonotic_risk_prediction.modeling.visualization import (
    actual_vs_predicted,
    residuals_vs_actual,
    wandb_image,
)
from zoonotic_risk_prediction.modeling.weighting import log_count_sample_weights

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
    tracking = cfg.get("tracking")
    if tracking is not None and tracking.enabled:
        target = str(_required_config(cfg, "model").get("_target_", "model"))
        model_name = target.rsplit(".", 1)[-1]
        model_label = {
            "NegativeBinomialRegressor": "neg-bin",
            "XGBRegressor": "xgboost",
        }.get(model_name, model_name)
        with wandb.init(
            entity=str(tracking.entity),
            project=str(tracking.project),
            name=f"{model_label}-{datetime.now(UTC):%Y%m%d%H%M%S%f}",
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
    train_features, train_target = to_model_arrays(dataset, split.train)
    weighting_config = _required_config(training_config, "weighting")
    weights = (
        log_count_sample_weights(train_target, float(weighting_config.alpha))
        if weighting_config.enabled
        else None
    )
    model = fit_regressor(
        instantiate(model_config), train_features, train_target, sample_weight=weights
    )

    partitions = {"train": split.train, "test": split.test}
    if split.validation is not None:
        partitions["validation"] = split.validation

    frames = {}
    for partition, indices in partitions.items():
        features, _ = to_model_arrays(dataset, indices)
        predictions = predict_regressor(model, features)
        frames[partition] = prediction_frame(dataset, indices, predictions, partition)

    target_column = str(data_config.target_column)
    metrics = {
        partition: regression_metrics(
            frame[target_column].to_numpy(), frame["prediction"].to_numpy()
        )
        for partition, frame in frames.items()
    }
    output_dir = _project_path(str(cfg.output_dir))
    save_model(model, output_dir / "model.joblib")
    save_feature_names(dataset.feature_names, output_dir / "feature_names.json")
    save_predictions(
        pl.concat(list(frames.values()), how="vertical"),
        output_dir / "predictions.parquet",
    )
    save_metrics(metrics, output_dir / "metrics.json")

    if run is not None:
        _log_evaluation(run, frames, target_column, metrics)

    return output_dir


def _log_evaluation(
    run: Run,
    frames: dict[str, pl.DataFrame],
    target_column: str,
    partition_metrics: dict[str, dict[str, float | int]],
) -> None:
    """Log a metrics table and two diagnostic plots."""
    rows = [
        {"partition": partition, **values}
        for partition, values in partition_metrics.items()
    ]
    metrics = pl.DataFrame(rows)

    plot_split = "validation" if "validation" in frames else "test"
    frame = frames[plot_split]
    actual = frame[target_column].to_numpy()
    predicted = frame["prediction"].to_numpy()

    table = wandb.Table(columns=[])
    for column in metrics.columns:
        table.add_column(column, metrics[column].to_list(), optional=True)

    run.log(
        {
            "metrics": table,
            f"{plot_split}/actual_vs_predicted": wandb_image(
                actual_vs_predicted(actual, predicted)
            ),
            f"{plot_split}/residuals_vs_actual": wandb_image(
                residuals_vs_actual(actual, predicted)
            ),
        }
    )
