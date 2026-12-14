"""Use the saved one-month case model with the location form's original units."""

import json
import math
from datetime import date
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from omegaconf import OmegaConf

from zoonotic_risk_prediction.modeling.postprocessing import clip_point_predictions
from zoonotic_risk_prediction.modeling.training import predict_regressor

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


def prepare_features(features, feature_names):
    """Validate original form values and convert them to training units/order."""
    if not isinstance(features, dict):
        raise TypeError("features must be an object containing all 28 numeric inputs")
    if set(feature_names) != set(BOUNDS):
        raise ValueError("This script supports the current 28-feature location model")
    if set(features) != set(feature_names):
        missing = sorted(set(feature_names) - set(features))
        extra = sorted(set(features) - set(feature_names))
        raise ValueError(
            f"Feature names do not match the model. Missing: {missing}; extra: {extra}"
        )
    values = {}
    for name in feature_names:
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
    return np.array([[values[name] for name in feature_names]], dtype=float)


@lru_cache(maxsize=2)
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
    """Validate the shared one-month forecast contract and return its dates."""
    if not isinstance(payload, dict):
        raise TypeError(
            "Send a JSON object with observation_month, horizon and features"
        )
    if type(payload.get("horizon")) is not int or payload["horizon"] != 1:
        raise ValueError("The saved model supports only 1 month ahead")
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
        target = date(year + (month == 12), month % 12 + 1, 1)
    except (KeyError, AttributeError, TypeError, ValueError) as error:
        raise ValueError("observation_month must be a valid YYYY-MM date") from error
    return date(year, month, 1), target


def predict_cases(model, matrix, weighted, target):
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
        "horizon": 1,
    }


def predict_location(payload, run_directory=DEFAULT_RUN):
    """Predict one month ahead from the form's JSON payload."""
    _, target = prediction_period(payload)
    model, names, weighted = load_model(str(Path(run_directory).resolve()))
    matrix = prepare_features(payload.get("features"), names)
    return predict_cases(model, matrix, weighted, target)
