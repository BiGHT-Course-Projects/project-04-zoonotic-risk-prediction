import numpy as np
import polars as pl
import pytest
from xgboost import XGBRegressor

from zoonotic_risk_prediction.modeling.postprocessing import (
    clip_point_predictions,
    order_interval_bounds,
    post_process_predictions,
)


def test_clips_point_predictions_without_modifying_raw() -> None:
    raw = np.array([-2.0, 0.0, 3.0])
    values = clip_point_predictions(raw)
    np.testing.assert_array_equal(values, [0.0, 0.0, 3.0])
    np.testing.assert_array_equal(raw, [-2.0, 0.0, 3.0])


def test_orders_and_clips_interval_bounds() -> None:
    lower = np.array([4.0, -3.0, -2.0, 0.0])
    upper = np.array([2.0, -1.0, 5.0, 0.0])
    lo, hi = order_interval_bounds(lower, upper)
    np.testing.assert_array_equal(lo, [2.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(hi, [4.0, 0.0, 5.0, 0.0])
    np.testing.assert_array_equal(lower, [4.0, -3.0, -2.0, 0.0])


def test_rejects_misaligned_interval_endpoints() -> None:
    with pytest.raises(ValueError, match="same shape"):
        order_interval_bounds(np.array([1.0]), np.array([1.0, 2.0]))


def test_post_process_selects_quantile_endpoints_and_preserves_raw_values() -> None:
    columns = ["prediction_q0.95", "prediction_q0.5", "prediction_q0.05"]
    frame = pl.DataFrame({columns[0]: [2.0], columns[1]: [1.0], columns[2]: [4.0]})
    result, evaluation = post_process_predictions(
        XGBRegressor(objective="reg:quantileerror"), frame, columns
    )
    assert result["prediction_q0.05"].to_list() == [4.0]
    assert result["prediction_interval_lower"].to_list() == [2.0]
    assert result["prediction_interval_upper"].to_list() == [4.0]
    assert evaluation == [
        "prediction_q0.5",
        "prediction_interval_lower",
        "prediction_interval_upper",
    ]


def test_post_process_leaves_other_models_and_single_quantiles_unchanged() -> None:
    frame = pl.DataFrame({"prediction_q0.5": [-1.0]})
    for model in (object(), XGBRegressor(objective="reg:quantileerror")):
        result, evaluation = post_process_predictions(model, frame, ["prediction_q0.5"])
        assert result.equals(frame)
        assert evaluation == ["prediction_q0.5"]
