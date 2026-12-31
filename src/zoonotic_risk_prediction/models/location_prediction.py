"""Use the saved case models with the location form's original units."""

import json
import math
from datetime import date
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from omegaconf import OmegaConf
from xgboost.core import XGBoostError

from zoonotic_risk_prediction.modeling.postprocessing import (
    clip_point_predictions,
    order_interval_bounds,
)
from zoonotic_risk_prediction.modeling.training import predict_regressor
from zoonotic_risk_prediction.models.ui_runs import configured_run, run_horizon

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUN = ROOT / "outputs/train/2026-12-12/23-22-19"
LOG_FEATURES = {
    "population_density",
    "population_less_15y",
    "population_15_64y",
    "population_over_65y",
}
SPECIES = (
    "corvus_cornix",
    "pica_pica",
    "turdus_merula",
    "culex_pipiens",
    "culex_modestus",
)
BOUNDS = {
    "current_human_count": (0, None),
    "human_count_lag_12": (0, None),
    "t2m": (-90, 65),
    "d2m": (-100, 65),
    "tp": (0, None),
    "si10": (0, None),
    "swvl1": (0, 1),
    "swvl2": (0, 1),
    "e": (None, None),
    "ro": (0, None),
    "tcc": (0, 100),
    "sp": (0, None),
    "population_density": (0, None),
    "gdp_per_capita": (0, None),
    "population_less_15y": (0, None),
    "population_15_64y": (0, None),
    "population_over_65y": (0, None),
    "urban_rural_classification": (1, 3),
}
for species in SPECIES:
    BOUNDS[f"{species}_observed_present_lag1"] = (0, 1)
    BOUNDS[f"{species}_observation_record_count_lag1"] = (0, None)


def prepare_features(features, feature_names, calendar=None):
    """Validate original form values and convert them to training units/order."""
    if not isinstance(features, dict):
        raise TypeError("features must be an object containing all 28 numeric inputs")
    calendar_names = {"month", "origin_year", "origin_month"}
    manual_names = [name for name in feature_names if name not in calendar_names]
    if set(manual_names) != set(BOUNDS):
        raise ValueError("This script supports the location model's 28 manual features")
    if set(features) != set(manual_names):
        missing = sorted(set(manual_names) - set(features))
        extra = sorted(set(features) - set(manual_names))
        raise ValueError(
            f"Feature names do not match the model. Missing: {missing}; extra: {extra}"
        )
    values = {}
    for name in manual_names:
        value = features[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")
        low, high = BOUNDS[name]
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f"{name} is outside the allowed range")
        if (
            name
            in {
                "current_human_count",
                "human_count_lag_12",
                "urban_rural_classification",
            }
            or name.startswith("population_")
            and name != "population_density"
            or name.endswith("_lag1")
        ) and value != int(value):
            raise ValueError(f"{name} must be an integer")
        values[name] = float(value)
    for species in SPECIES:
        present = values[f"{species}_observed_present_lag1"]
        count = values[f"{species}_observation_record_count_lag1"]
        if (present == 0 and count != 0) or (present == 1 and count < 1):
            raise ValueError(
                f"{species}: observation status and record count do not agree"
            )
    for name in ("t2m", "d2m"):
        values[name] += 273.15  # Celsius -> ERA5 kelvin.
    for name in ("tp", "e", "ro"):
        values[name] /= 1000  # mm/day -> ERA5 m/day; preserve evaporation sign.
    values["tcc"] /= 100
    values["sp"] *= 100
    for name in LOG_FEATURES:
        values[name] = math.log1p(values[name])
    values.update(calendar or {})
    if not set(feature_names).issubset(values):
        raise ValueError(
            "Calendar features must be derived from the selected forecast period"
        )
    return np.array([[values[name] for name in feature_names]], dtype=float)


@lru_cache(maxsize=6)
def load_model(run_directory):
    """Load trusted local model artifacts once per run, without retraining."""
    run = Path(run_directory)
    names = json.loads((run / "feature_names.json").read_text())
    model = joblib.load(run / "model.joblib")
    if len(names) != len(set(names)) or model.n_features_in_ != len(names):
        raise ValueError("Saved feature names do not match the model")
    config = OmegaConf.load(run / ".hydra/config.yaml")
    if OmegaConf.select(config, "model.objective") != "reg:squarederror":
        raise ValueError("The location endpoint requires a point-prediction model")
    return (
        model,
        names,
        bool(OmegaConf.select(config, "training.weighting.enabled", default=False)),
    )


def prediction_period(payload):
    """Validate a one-, two- or three-month forecast and return its dates."""
    if not isinstance(payload, dict):
        raise TypeError(
            "Send a JSON object with observation_month, horizon and features"
        )
    if type(payload.get("horizon")) is not int or payload["horizon"] not in (1, 2, 3):
        raise ValueError("Select a horizon of 1, 2 or 3 months ahead")
    try:
        observation = payload["observation_month"]
        if (
            not isinstance(observation, str)
            or len(observation) != 7
            or observation[4] != "-"
        ):
            raise ValueError("Invalid observation month")
        year, month = map(int, observation.split("-"))
        date(year, month, 1)
        target_index = year * 12 + month - 1 + payload["horizon"]
        target = date(target_index // 12, target_index % 12 + 1, 1)
    except (KeyError, AttributeError, TypeError, ValueError) as error:
        raise ValueError("observation_month must be a valid YYYY-MM date") from error
    return date(year, month, 1), target


def predict_cases(model, matrix, weighted, target, horizon=1):
    """Evaluate prepared model inputs and format one count prediction."""
    prediction = predict_regressor(model, matrix)
    if not np.isfinite(prediction).all():
        raise ValueError("The model did not return a finite point prediction")
    raw = float(prediction[0])
    return {
        "predicted_cases": float(clip_point_predictions(prediction)[0]),
        "raw_prediction": raw,
        "clipped_to_zero": raw < 0,
        "model": "XGBoost",
        "weighted": weighted,
        "forecast_month": f"{target.year:04d}-{target.month:02d}",
        "horizon": horizon,
    }


@lru_cache(maxsize=6)
def load_interval_model(point_directory, horizon):
    """Load only the quantile model explicitly paired with this point run."""
    point = configured_run(horizon)
    quantile = configured_run(horizon, "quantile")
    if (
        point is None
        or quantile is None
        or point.resolve() != Path(point_directory).resolve()
    ):
        return None
    try:
        point_config = OmegaConf.load(point / ".hydra/config.yaml")
        config = OmegaConf.load(quantile / ".hydra/config.yaml")
        if (
            OmegaConf.select(config, "model.objective") != "reg:quantileerror"
            or list(OmegaConf.select(config, "model.quantile_alpha"))
            != [0.05, 0.5, 0.95]
            or OmegaConf.select(config, "training.weighting.enabled")
            != OmegaConf.select(point_config, "training.weighting.enabled")
            or OmegaConf.select(config, "data")
            != OmegaConf.select(point_config, "data")
            or OmegaConf.select(config, "split")
            != OmegaConf.select(point_config, "split")
        ):
            return None
        names = json.loads((quantile / "feature_names.json").read_text())
        model = joblib.load(quantile / "model.joblib")
        if len(names) != len(set(names)) or model.n_features_in_ != len(names):
            return None
        return model, names
    except (OSError, EOFError, ValueError, TypeError, AttributeError, XGBoostError):
        return None


def prediction_intervals(run, horizon, matrix, names):
    """Calculate independent 5th–95th percentile bounds for each region."""
    unavailable = [None] * len(matrix)
    try:
        paired = load_interval_model(str(Path(run).resolve()), horizon)
        if paired is None:
            return unavailable
        model, quantile_names = paired
        if len(names) != len(quantile_names) or set(names) != set(quantile_names):
            return unavailable
        indices = [names.index(name) for name in quantile_names]
        values = predict_regressor(model, matrix[:, indices], outputs=3)
        lower, upper = order_interval_bounds(values[:, 0], values[:, 2])
        return [
            {"lower": float(low), "upper": float(high)}
            if np.isfinite(raw_low) and np.isfinite(raw_high)
            else None
            for low, high, raw_low, raw_high in zip(
                lower, upper, values[:, 0], values[:, 2], strict=True
            )
        ]
    except (OSError, ValueError, TypeError, AttributeError, XGBoostError):
        return unavailable


def prediction_explanations(model, matrix, names, predictions):
    """Return validated top contributions for each raw prediction, when available."""
    import xgboost as xgb

    try:
        booster = model.get_booster()
        best = booster.attr("best_iteration")
        values = np.asarray(
            booster.predict(
                xgb.DMatrix(matrix),
                pred_contribs=True,
                iteration_range=(0, int(best) + 1) if best is not None else (0, 0),
            )
        )
        if (
            values.shape != (len(matrix), len(names) + 1)
            or not np.isfinite(values).all()
        ):
            return [None] * len(matrix)
        result = []
        for row, prediction in zip(values, predictions, strict=True):
            if not np.isclose(row.sum(), prediction, rtol=1e-5, atol=1e-4):
                result.append(None)
                continue
            ranked = sorted(
                zip(names, row[:-1], strict=True), key=lambda item: -abs(item[1])
            )[:5]
            result.append(
                [{"feature": name, "value": float(value)} for name, value in ranked]
            )
        return result
    except (AttributeError, TypeError, ValueError, xgb.core.XGBoostError):
        return [None] * len(matrix)


def point_run(horizon, run_directory=None):
    """Resolve a saved point model and reject mismatched forecast horizons."""
    run = Path(run_directory) if run_directory is not None else configured_run(horizon)
    if run is None:
        if horizon != 1:
            raise ValueError("No saved model is available for this forecast horizon")
        run = DEFAULT_RUN
    if run_horizon(run) != horizon:
        raise ValueError("The selected saved model does not match the forecast horizon")
    return run


def predict_location(payload, run_directory=None):
    """Select the matching saved model and derive calendar inputs automatically."""
    observation, target = prediction_period(payload)
    horizon = payload["horizon"]
    run = point_run(horizon, run_directory)
    model, names, weighted = load_model(str(run.resolve()))
    calendar = {
        "month": target.month,
        "origin_year": observation.year,
        "origin_month": observation.month,
    }
    matrix = prepare_features(payload.get("features"), names, calendar)
    result = predict_cases(model, matrix, weighted, target, horizon)
    result["prediction_interval"] = prediction_intervals(run, horizon, matrix, names)[0]
    result["shap_top5"] = prediction_explanations(
        model, matrix, names, [result["raw_prediction"]]
    )[0]
    return result
