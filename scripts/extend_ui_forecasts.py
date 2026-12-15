"""Extend the saved UI map through h1/h2/h3 from existing observation rows."""

import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from omegaconf import OmegaConf

from zoonotic_risk_prediction.modeling.training import predict_regressor
from zoonotic_risk_prediction.modeling.xgboost_explanations import (
    explain_xgboost,
    prediction_columns,
)
from zoonotic_risk_prediction.models.forecast_prediction import prepared_matrix
from zoonotic_risk_prediction.models.location_prediction import ROOT
from zoonotic_risk_prediction.models.ui_runs import configured_run, run_horizon

DATE_KEYS = ["nuts_id", "year", "month", "origin_year", "origin_month"]


def extend_features(reference, horizon, last_target):
    """Keep origin inputs fixed; derive target dates and target-relative history."""
    if horizon not in (1, 2, 3):
        raise ValueError("Select a horizon of 1, 2 or 3 months")
    if reference.select("nuts_id", "year", "month").is_duplicated().any():
        raise ValueError("Reference has duplicate region/target rows")
    origin = pl.col("origin_year") * 12 + pl.col("origin_month") - 1
    original_target = pl.col("year") * 12 + pl.col("month") - 1
    if not reference.select((original_target == origin + 1).all()).item():
        raise ValueError("Reference must contain one-month-ahead feature rows")
    target = origin + horizon
    future = (
        reference.filter(target > last_target)
        .drop("target", "human_count_lag_12")
        .with_columns((target // 12).alias("year"), (target % 12 + 1).alias("month"))
    )
    history = reference.select(
        "nuts_id",
        (pl.col("year") + 1).alias("year"),
        "month",
        pl.col("target").alias("human_count_lag_12"),
    )
    future = future.join(
        history, on=["nuts_id", "year", "month"], how="left", validate="1:1"
    )
    if (
        future.height
        and future.select(
            pl.any_horizontal(
                pl.col("current_human_count").is_null(),
                pl.col("human_count_lag_12").is_null(),
            ).any()
        ).item()
    ):
        raise ValueError("Forecast case history is missing; no counts were invented")
    return (
        future.with_columns(
            pl.lit(None, dtype=reference.schema["target"]).alias("target")
        )
        .select(reference.columns)
        .sort("year", "month", "nuts_id")
    )


def atomic_parquet(frame, path):
    """Replace one generated UI artifact without exposing a partial Parquet."""
    temporary = path.with_suffix(".tmp.parquet")
    frame.write_parquet(temporary)
    temporary.replace(path)


def main():
    """Generate point estimates, matching quantiles and SHAP without retraining."""
    reference_run = configured_run(1)
    if reference_run is None:
        raise ValueError("The configured h1 model is unavailable")
    config = OmegaConf.load(reference_run / ".hydra/config.yaml")
    source = Path(str(config.data.input_path))
    reference = pl.read_parquet(source if source.is_absolute() else ROOT / source)
    # Read the original feature table, never the previously extended UI table.
    prepared = []
    for horizon in (1, 2, 3):
        point = configured_run(horizon)
        quantile = configured_run(horizon, "quantile")
        if point is None or quantile is None:
            raise ValueError(f"Missing configured models for horizon {horizon}")
        if any(run_horizon(run) != horizon for run in (point, quantile)):
            raise ValueError("Configured model does not match its forecast horizon")
        point_config = OmegaConf.load(point / ".hydra/config.yaml")
        quantile_config = OmegaConf.load(quantile / ".hydra/config.yaml")
        for key in ("data", "split", "training.weighting"):
            if OmegaConf.select(point_config, key) != OmegaConf.select(
                quantile_config, key
            ):
                raise ValueError(f"Point/quantile models disagree on {key}")
        historical = pl.read_parquet(point / "ui_predictions.parquet").filter(
            pl.col("partition") != "forecast"
        )
        last_target = historical.select(
            (pl.col("year") * 12 + pl.col("month") - 1).max()
        ).item()
        future = extend_features(reference, horizon, last_target)
        if future.is_empty():
            print(
                f"h{horizon}: already reaches the last available observation month",
                flush=True,
            )
            continue
        metadata = future.select(DATE_KEYS).with_columns(
            pl.lit(None, dtype=reference.schema["target"]).alias("target"),
            pl.lit("forecast").alias("partition"),
        )
        for run in (point, quantile):
            names = json.loads((run / "feature_names.json").read_text())
            model = joblib.load(run / "model.joblib")
            matrix = prepared_matrix(future, names)
            columns = prediction_columns(model)
            values = predict_regressor(model, matrix, outputs=len(columns))
            if not np.isfinite(values).all():
                raise ValueError("Model returned non-finite forecasts")
            values = values.reshape(future.height, len(columns))
            predictions = metadata.with_columns(
                *[pl.Series(name, values[:, i]) for i, name in enumerate(columns)]
            )
            existing = pl.read_parquet(run / "ui_predictions.parquet").filter(
                pl.col("partition") != "forecast"
            )
            prepared.append(
                (
                    pl.concat([existing, predictions], how="diagonal_relaxed"),
                    run / "ui_predictions.parquet",
                )
            )
            if run == point:
                explanations = explain_xgboost(
                    model, matrix, names, future.select(DATE_KEYS), "forecast", columns
                )
                base = explanations["base_value"].to_numpy()
                summed = (
                    explanations["contributions"].struct.unnest().to_numpy().sum(axis=1)
                )
                if not np.allclose(base + summed, values[:, 0], rtol=1e-5, atol=1e-4):
                    raise ValueError("Forecast SHAP does not reproduce the prediction")
                existing_shap = pl.read_parquet(run / "ui_shap_values.parquet").filter(
                    pl.col("partition") != "forecast"
                )
                prepared.append(
                    (
                        pl.concat(
                            [existing_shap, explanations], how="diagonal_relaxed"
                        ),
                        run / "ui_shap_values.parquet",
                    )
                )
        feature_source = Path(str(point_config.data.input_path))
        original_features = pl.read_parquet(
            feature_source if feature_source.is_absolute() else ROOT / feature_source
        )
        prepared.append(
            (
                pl.concat([original_features, future], how="vertical_relaxed"),
                point / "ui_features.parquet",
            )
        )
        print(
            f"h{horizon}: prepared {future.height:,} forecast rows for {future.select('year', 'month').unique().sort('year', 'month').to_dicts()}",
            flush=True,
        )
    # Validate all horizons before publishing any generated artifact.
    for frame, path in prepared:
        atomic_parquet(frame, path)


if __name__ == "__main__":
    main()
