"""XGBoost feature importance and SHAP contributions."""

from collections.abc import Sequence

import numpy as np
import polars as pl
import xgboost as xgb
from numpy.typing import NDArray


def native_importance(
    model: xgb.XGBRegressor | xgb.XGBClassifier, feature_names: Sequence[str]
) -> pl.DataFrame:
    """Return XGBoost's tree-based scores, including unused features."""
    booster = model.get_booster()
    if booster.num_features() != len(feature_names):
        raise ValueError("Feature names must match the fitted model")
    keys = booster.feature_names or [f"f{i}" for i in range(len(feature_names))]
    scores = {
        metric: booster.get_score(importance_type=metric)
        for metric in ("weight", "gain", "cover", "total_gain", "total_cover")
    }
    result = pl.DataFrame(
        {
            "feature": list(feature_names),
            **{
                metric: [values.get(key, 0.0) for key in keys]
                for metric, values in scores.items()
            },
        }
    )
    total_gain = result["gain"].sum()
    return result.with_columns(
        (pl.col("gain") / total_gain if total_gain else pl.lit(0.0)).alias(
            "gain_normalized"
        )
    ).sort("gain", descending=True)


def prediction_columns(model: xgb.XGBRegressor) -> list[str]:
    """Name point predictions or configured quantile predictions."""
    if model.objective != "reg:quantileerror":
        return ["prediction"]
    alpha = np.atleast_1d(
        np.asarray(model.get_params().get("quantile_alpha"), dtype=float)
    )
    if (
        alpha.ndim != 1
        or not alpha.size
        or not np.isfinite(alpha).all()
        or (alpha <= 0).any()
        or (alpha >= 1).any()
        or np.unique(alpha).size != alpha.size
    ):
        raise ValueError("quantile_alpha must contain distinct values between 0 and 1")
    # XGBoost accepts Python lists; Hydra may supply an OmegaConf ListConfig.
    model.set_params(quantile_alpha=alpha.tolist())
    return [f"prediction_q{float(value)}" for value in alpha]


def explain_xgboost(
    model: xgb.XGBRegressor | xgb.XGBClassifier,
    features: NDArray[np.float64],
    feature_names: Sequence[str],
    metadata: pl.DataFrame,
    partition: str,
    outputs: Sequence[str],
) -> pl.DataFrame:
    """Return one row per observation and output, with named SHAP contributions.

    Contributions and the base value sum to the model's raw prediction margin.
    """
    booster = model.get_booster()
    best_iteration = booster.attr("best_iteration")
    iteration_range = (0, int(best_iteration) + 1) if best_iteration else (0, 0)
    values = np.asarray(
        booster.predict(
            xgb.DMatrix(features),
            pred_contribs=True,
            iteration_range=iteration_range,
        )
    )
    if values.ndim == 2:
        values = values[:, None, :]
    if values.shape != (len(features), len(outputs), len(feature_names) + 1):
        raise ValueError("SHAP contributions do not match features and outputs")
    frames = []
    for index, output in enumerate(outputs):
        contributions = pl.DataFrame(
            values[:, index, :-1], schema=list(feature_names), orient="row"
        ).to_struct("contributions")
        frames.append(
            metadata.with_columns(
                pl.lit(partition).alias("partition"),
                pl.lit(output).alias("prediction_output"),
                pl.Series("base_value", values[:, index, -1]),
                contributions,
            )
        )
    return pl.concat(frames)


def global_importance(explanations: pl.DataFrame) -> pl.DataFrame:
    """Summarize signed and absolute SHAP values by partition and output."""
    return (
        explanations.unnest("contributions")
        .unpivot(
            index=["partition", "prediction_output"],
            on=explanations["contributions"].struct.fields,
            variable_name="feature",
            value_name="contribution",
        )
        .group_by("partition", "prediction_output", "feature")
        .agg(
            pl.col("contribution").abs().mean().alias("mean_abs_shap"),
            pl.col("contribution").mean().alias("mean_shap"),
        )
        .sort(
            "partition",
            "prediction_output",
            "mean_abs_shap",
            descending=[False, False, True],
        )
    )
