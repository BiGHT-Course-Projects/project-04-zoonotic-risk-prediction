"""Post-process XGBoost count predictions without modifying raw outputs."""

from collections.abc import Sequence

import numpy as np
import polars as pl
from numpy.typing import NDArray
from xgboost import XGBRegressor


def post_process_predictions(
    model: object, frame: pl.DataFrame, prediction_columns: Sequence[str]
) -> tuple[pl.DataFrame, list[str]]:
    """Add processed predictions and return the columns to use for evaluation.

    Raw predictions remain available for inspection and explanations. Models other
    than XGBoost regressors, and single quantile outputs, are left unchanged.
    """
    columns = list(prediction_columns)
    if not isinstance(model, XGBRegressor):
        return frame, columns

    if model.objective != "reg:quantileerror":
        processed = {
            "prediction_processed": clip_point_predictions(
                frame["prediction"].to_numpy()
            )
        }
        evaluation_columns = ["prediction_processed"]
    elif len(columns) >= 2:
        ordered = sorted(
            columns, key=lambda column: float(column.removeprefix("prediction_q"))
        )
        endpoints = (ordered[0], ordered[-1])
        lower, upper = order_interval_bounds(
            frame[endpoints[0]].to_numpy(), frame[endpoints[1]].to_numpy()
        )
        processed = {
            "prediction_interval_lower": lower,
            "prediction_interval_upper": upper,
        }
        evaluation_columns = [column for column in columns if column not in endpoints]
        evaluation_columns.extend(processed)
    else:
        return frame, columns

    if overlap := processed.keys() & set(frame.columns):
        raise ValueError(
            f"Post-processing columns conflict with input: {sorted(overlap)}"
        )
    return frame.with_columns(
        [pl.Series(name, values) for name, values in processed.items()]
    ), evaluation_columns


def clip_point_predictions(raw: NDArray[np.float64]) -> NDArray[np.float64]:
    """Clip predicted case counts to zero without changing the raw values."""
    return np.maximum(raw, 0)


def order_interval_bounds(
    raw_lower: NDArray[np.float64], raw_upper: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Order two endpoint predictions and clip both to nonnegative counts.

    Other quantiles are not reordered; original outputs remain unchanged.
    """
    if raw_lower.shape != raw_upper.shape:
        raise ValueError("Interval endpoint predictions must have the same shape")
    return (
        np.maximum(np.minimum(raw_lower, raw_upper), 0),
        np.maximum(np.maximum(raw_lower, raw_upper), 0),
    )
