"""Original-unit form inputs must reproduce the saved model's feature contract."""

import json
import math
from copy import deepcopy

import joblib
import numpy as np
import pytest
from omegaconf import OmegaConf
from xgboost import XGBRegressor

from zoonotic_risk_prediction.models.location_prediction import (
    BOUNDS,
    load_model,
    predict_location,
    prepare_features,
)


@pytest.fixture
def form_payload():
    features: dict[str, int | float] = dict.fromkeys(BOUNDS, 0)
    features.update(
        current_human_count=12,
        human_count_lag_12=8,
        t2m=25,
        d2m=18,
        tp=3.5,
        e=-2.5,
        ro=0.5,
        si10=2.5,
        swvl1=0.25,
        swvl2=0.3,
        tcc=40,
        sp=1013,
        population_density=250,
        gdp_per_capita=2500,
        population_less_15y=45000,
        population_15_64y=120000,
        population_over_65y=15000,
        urban_rural_classification=1,
    )
    return {"observation_month": "2026-12", "horizon": 1, "features": features}


def test_original_units_are_converted_and_saved_order_is_preserved(form_payload):
    features = form_payload["features"]
    original = deepcopy(features)
    names = list(reversed(features))
    matrix = prepare_features(features, names)
    converted = dict(zip(names, matrix[0]))
    assert converted["t2m"] == pytest.approx(298.15)
    assert converted["d2m"] == pytest.approx(291.15)
    assert converted["tp"] == pytest.approx(0.0035)
    assert converted["e"] == pytest.approx(-0.0025)
    assert converted["ro"] == pytest.approx(0.0005)
    assert converted["tcc"] == pytest.approx(0.4)
    assert converted["sp"] == 101300
    assert converted["population_density"] == pytest.approx(math.log1p(250))
    assert converted["population_less_15y"] == pytest.approx(math.log1p(45000))
    assert converted["gdp_per_capita"] == 2500
    assert converted["current_human_count"] == 12
    assert features == original


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tp", -1),
        ("tcc", 101),
        ("sp", float("nan")),
        ("current_human_count", 1.5),
        ("urban_rural_classification", 1.5),
        ("current_human_count", True),
        ("t2m", "25"),
        ("corvus_cornix_observation_record_count_lag1", 2),
    ],
)
def test_invalid_inputs_are_rejected(form_payload, field, value):
    form_payload["features"][field] = value
    with pytest.raises(ValueError):
        prepare_features(form_payload["features"], list(BOUNDS))


def test_missing_or_unknown_features_are_rejected(form_payload):
    features = form_payload["features"]
    features.pop("tp")
    features["unexpected"] = 1
    with pytest.raises(ValueError, match="Missing.*tp.*extra.*unexpected"):
        prepare_features(features, list(BOUNDS))


@pytest.mark.parametrize("horizon", [2, 3, True, "1"])
def test_other_horizons_are_not_silently_predicted(form_payload, horizon):
    form_payload["horizon"] = horizon
    with pytest.raises(ValueError, match="only 1 month"):
        predict_location(form_payload)


@pytest.mark.parametrize("month", ["2026-1", "2026-13", "invalid", None, "9999-12"])
def test_invalid_dates_are_rejected_before_inference(form_payload, month):
    form_payload["observation_month"] = month
    with pytest.raises(ValueError, match="YYYY-MM"):
        predict_location(form_payload)


def test_inference_uses_saved_model_without_retraining(tmp_path, form_payload):
    # Deliberately use a different feature order from the browser form.
    names = list(reversed(BOUNDS))
    base = prepare_features(form_payload["features"], names)
    current_column = names.index("current_human_count")
    matrix = np.repeat(base, 30, axis=0)
    matrix[:, current_column] = np.arange(30)
    model = XGBRegressor(n_estimators=5, max_depth=2, n_jobs=1)
    model.fit(matrix, np.arange(30) * 2)
    run = tmp_path / "run"
    (run / ".hydra").mkdir(parents=True)
    joblib.dump(model, run / "model.joblib")
    (run / "feature_names.json").write_text(json.dumps(names))
    OmegaConf.save(
        OmegaConf.create(
            {
                "model": {"objective": "reg:squarederror"},
                "training": {"weighting": {"enabled": True}},
            }
        ),
        run / ".hydra/config.yaml",
    )
    original = (run / "model.joblib").read_bytes()
    output = predict_location(form_payload, run)
    assert output["predicted_cases"] == pytest.approx(model.predict(base)[0])
    assert output["weighted"] is True
    assert output["forecast_month"] == "2027-01"
    assert output["horizon"] == 1
    assert load_model(str(run.resolve()))[0] is load_model(str(run.resolve()))[0]
    assert (run / "model.joblib").read_bytes() == original
