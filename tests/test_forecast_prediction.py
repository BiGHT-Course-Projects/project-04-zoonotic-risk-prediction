"""Verify forecast feature alignment, user overrides, and supported inputs."""

import csv
import io
from copy import deepcopy

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from zoonotic_risk_prediction.models import forecast_prediction as forecast


@pytest.fixture
def saved_forecast(tmp_path, monkeypatch):
    source = tmp_path / "features.parquet"
    # Include another region and a wrong target date for the same origin.
    pl.DataFrame(
        {
            "nuts_id": ["ITI44", "FR101", "ITI44", "ITI44"],
            "origin_year": [2026] * 4,
            "origin_month": [6, 6, 7, 6],
            "year": [2026] * 4,
            "month": [7, 7, 8, 8],
            "current_human_count": [99] * 4,
            "human_count_lag_12": [999] * 4,
            "t2m": [299.0, 275.0, 290.0, 310.0],
            "population_density": [5.5] * 4,
            "optional_feature": [None, 1.0, 2.0, 3.0],
            "target": [1000000] * 4,
        }
    ).write_parquet(source)
    run = tmp_path / "run"
    (run / ".hydra").mkdir(parents=True)
    OmegaConf.save(
        OmegaConf.create({"data": {"input_path": str(source)}}),
        run / ".hydra/config.yaml",
    )
    names = [
        "population_density",
        "human_count_lag_12",
        "t2m",
        "current_human_count",
        "optional_feature",
    ]

    class Model:
        matrix = None

        def predict(self, matrix):
            self.matrix = matrix.copy()
            return matrix[:, 3] * 2 + matrix[:, 1] / 2

    model = Model()
    monkeypatch.setattr(forecast, "load_model", lambda _: (model, names, True))
    monkeypatch.setattr(
        forecast,
        "country_catalog",
        lambda: {
            "IT": {"ITI44": "Latina"},
            "FR": {"FR101": "Paris"},
        },
    )
    payload = {
        "scope": "region",
        "nuts_id": "ITI44",
        "observation_month": "2026-06",
        "horizon": 1,
        "current_human_count": 12,
        "human_count_lag_12": 8,
    }
    return run, source, model, payload


def test_exact_row_and_user_cases_reach_model_in_saved_order_without_double_conversion(
    saved_forecast,
):
    run, source, model, payload = saved_forecast
    original = source.read_bytes()
    original_payload = deepcopy(payload)
    result = forecast.predict_forecast(payload, run)
    np.testing.assert_allclose(
        model.matrix, [[5.5, 8, 299, 12, np.nan]], equal_nan=True
    )
    assert result["predicted_cases"] == 28
    assert result["forecast_month"] == "2026-07"
    assert result["nuts_id"] == "ITI44"
    assert result["weighted"] is True
    assert result["feature_source"] == source.name
    payload["current_human_count"] = 2
    assert forecast.predict_forecast(payload, run)["predicted_cases"] == 8
    assert source.read_bytes() == original
    payload["current_human_count"] = 12
    assert payload == original_payload


def test_options_come_from_available_origin_months_and_regions(saved_forecast):
    run, _, _, _ = saved_forecast
    options = forecast.forecast_options(run)
    assert options["observation_months"] == ["2026-06", "2026-07"]
    assert options["region_ids"] == ["FR101", "ITI44"]
    assert options["horizon"] == 1


@pytest.mark.parametrize("horizon", [2, 3])
def test_longer_horizons_use_the_matching_model_and_exact_target_row(
    saved_forecast, horizon
):
    run, source, model, payload = saved_forecast
    # Change the trusted run's horizon and retain a misleading h1 feature row.
    longer_source = source.with_name(f"features_h{horizon}_all.parquet")
    frame = pl.read_parquet(source)
    correct = frame.head(1).with_columns(
        pl.lit(6 + horizon, dtype=pl.Int64).alias("month"), pl.lit(301.0).alias("t2m")
    )
    pl.concat([frame.head(1), correct]).write_parquet(longer_source)
    OmegaConf.save(
        OmegaConf.create({"data": {"input_path": str(longer_source)}}),
        run / ".hydra/config.yaml",
    )
    result = forecast.predict_forecast({**payload, "horizon": horizon}, run)
    assert result["horizon"] == horizon
    assert result["forecast_month"] == f"2026-{6 + horizon:02d}"
    np.testing.assert_allclose(
        model.matrix, [[5.5, 8, 301, 12, np.nan]], equal_nan=True
    )


@pytest.mark.parametrize("horizon", [2, 3])
def test_country_longer_horizons_share_template_dates_and_matching_features(
    saved_country, horizon
):
    run, source, _, _ = saved_country
    longer_source = source.with_name(f"features_h{horizon}_all.parquet")
    pl.read_parquet(source).head(2).with_columns(
        pl.lit(2027).alias("year"),
        pl.lit(horizon).alias("month"),
        pl.lit(2026).alias("origin_year"),
        pl.lit(12).alias("origin_month"),
    ).write_parquet(longer_source)
    OmegaConf.save(
        OmegaConf.create({"data": {"input_path": str(longer_source)}}),
        run / ".hydra/config.yaml",
    )
    rows = list(
        csv.DictReader(
            io.StringIO(
                forecast.country_template("IT", "2026-12", run, horizon=horizon)
            )
        )
    )
    assert all(row["forecast_month"] == f"2027-{horizon:02d}" for row in rows)
    assert all(row["history_month"] == f"2026-{horizon:02d}" for row in rows)
    for row in rows:
        row.update(current_human_count="2", human_count_lag_12="4")
    result = forecast.predict_country(
        {
            "country_code": "IT",
            "observation_month": "2026-12",
            "horizon": horizon,
            "csv": encode_rows(rows),
        },
        run,
    )
    assert result["horizon"] == horizon
    assert result["forecast_month"] == f"2027-{horizon:02d}"
    assert result["predicted_cases"] == 12


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"scope": "country", "nuts_id": "IT"}, "whole-country"),
        ({"nuts_id": "UNKNOWN"}, "No saved public features"),
        ({"observation_month": "2026-08"}, "No saved public features"),
        ({"horizon": 4}, "1, 2 or 3"),
        ({"current_human_count": -1}, "whole number"),
        ({"current_human_count": 1.5}, "whole number"),
        ({"current_human_count": True}, "whole number"),
        ({"human_count_lag_12": None}, "whole number"),
        ({"human_count_lag_12": float("nan")}, "whole number"),
    ],
)
def test_unsupported_or_invalid_inputs_do_not_predict(saved_forecast, changes, message):
    run, _, model, payload = saved_forecast
    with pytest.raises(ValueError, match=message):
        forecast.predict_forecast({**payload, **changes}, run)
    assert model.matrix is None


def test_duplicate_matching_rows_fail_instead_of_using_an_arbitrary_row(saved_forecast):
    run, source, _, payload = saved_forecast
    frame = pl.read_parquet(source)
    pl.concat([frame, frame.head(1)]).write_parquet(source)
    with pytest.raises(ValueError, match="Multiple feature rows"):
        forecast.predict_forecast(payload, run)


@pytest.fixture
def saved_country(saved_forecast, monkeypatch):
    run, source, model, payload = saved_forecast
    frame = pl.read_parquet(source).with_columns(
        pl.col("nuts_id").replace({"FR101": "ITI45"})
    )
    frame.write_parquet(source)
    monkeypatch.setattr(
        forecast,
        "country_catalog",
        lambda: {
            "IT": {"ITI44": "Latina", "ITI45": "A region, with accents é"},
        },
    )
    return run, source, model, payload


def encode_rows(rows, delimiter=","):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=forecast.CSV_FIELDS, delimiter=delimiter)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def country_rows(run):
    template = forecast.country_template("IT", "2026-06", run)
    rows = list(csv.DictReader(io.StringIO(template)))
    for row in rows:
        row.update(current_human_count="2", human_count_lag_12="4")
    return rows


def test_country_template_has_every_official_region_with_blank_case_counts(
    saved_country,
):
    run, _, _, _ = saved_country
    rows = list(
        csv.DictReader(io.StringIO(forecast.country_template("IT", "2026-06", run)))
    )
    assert [r["nuts_id"] for r in rows] == ["ITI44", "ITI45"]
    assert all(r["current_human_count"] == r["human_count_lag_12"] == "" for r in rows)
    assert all(
        r["observation_month"] == "2026-06"
        and r["forecast_month"] == "2026-07"
        and r["history_month"] == "2025-07"
        for r in rows
    )
    assert rows[1]["nuts_name"] == "A region, with accents é"


@pytest.mark.parametrize("delimiter", [",", ";"])
def test_country_batch_aligns_all_rows_preserves_units_and_sums_regional_predictions(
    saved_country, delimiter, monkeypatch
):
    run, source, model, _ = saved_country
    original = source.read_bytes()
    rows = country_rows(run)
    rows[1].update(current_human_count="0", human_count_lag_12="0")
    payload = {
        "country_code": "IT",
        "observation_month": "2026-06",
        "horizon": 1,
        "csv": "\ufeff" + encode_rows(list(reversed(rows)), delimiter),
    }
    monkeypatch.setattr(
        forecast,
        "prediction_intervals",
        lambda *_: [{"lower": 1, "upper": 8}, {"lower": 0, "upper": 2}],
    )
    result = forecast.predict_country(payload, run)
    assert result["region_count"] == 2
    assert [r["nuts_id"] for r in result["regions"]] == ["ITI44", "ITI45"]
    assert [r["predicted_cases"] for r in result["regions"]] == [6, 0]
    assert [r["prediction_interval"] for r in result["regions"]] == [
        {"lower": 1, "upper": 8},
        {"lower": 0, "upper": 2},
    ]
    assert "prediction_interval" not in result
    assert result["predicted_cases"] == 6
    np.testing.assert_allclose(
        model.matrix, [[5.5, 4, 299, 2, np.nan], [5.5, 0, 275, 0, 1]], equal_nan=True
    )
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    "change, message",
    [
        ("missing", "CSV is missing"),
        ("duplicate", "duplicate NUTS3"),
        ("foreign", "unknown or foreign"),
        ("blank", "fill current_human_count"),
        ("negative", "non-negative whole number"),
        ("fraction", "non-negative whole number"),
        ("nan", "non-negative whole number"),
        ("wrong_month", "country or dates"),
        ("wrong_country", "country or dates"),
        ("wrong_history", "country or dates"),
        ("wrong_target", "country or dates"),
        ("bad_columns", "CSV columns"),
    ],
)
def test_incomplete_or_invalid_country_csv_never_predicts(
    saved_country, change, message
):
    run, _, model, _ = saved_country
    rows = country_rows(run)
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows.append(rows[0].copy())
    elif change == "foreign":
        rows[0]["nuts_id"] = "FR101"
    elif change == "blank":
        rows[0]["current_human_count"] = ""
    elif change == "negative":
        rows[0]["current_human_count"] = "-1"
    elif change == "fraction":
        rows[0]["current_human_count"] = "1.5"
    elif change == "nan":
        rows[0]["current_human_count"] = "NaN"
    elif change == "wrong_month":
        rows[0]["observation_month"] = "2026-07"
    elif change == "wrong_country":
        rows[0]["country_code"] = "FR"
    elif change == "wrong_history":
        rows[0]["history_month"] = "2025-06"
    elif change == "wrong_target":
        rows[0]["forecast_month"] = "2026-08"
    text = encode_rows(rows)
    if change == "bad_columns":
        text = text.replace("current_human_count", "cases", 1)
    with pytest.raises(ValueError, match=message):
        forecast.predict_country(
            {
                "country_code": "IT",
                "observation_month": "2026-06",
                "horizon": 1,
                "csv": text,
            },
            run,
        )
    assert model.matrix is None


def test_country_forecast_requires_complete_public_feature_coverage(saved_country):
    run, source, model, _ = saved_country
    text = encode_rows(country_rows(run))
    frame = pl.read_parquet(source).filter(pl.col("nuts_id") != "ITI45")
    frame.write_parquet(source)
    payload = {
        "country_code": "IT",
        "observation_month": "2026-06",
        "horizon": 1,
        "csv": text,
    }
    with pytest.raises(ValueError, match="complete country forecast is unavailable"):
        forecast.predict_country(payload, run)
    with pytest.raises(ValueError, match="complete country forecast is unavailable"):
        forecast.country_template("IT", "2026-06", run)
    assert model.matrix is None


def test_country_sum_floors_each_negative_regional_prediction_before_summing(
    saved_country,
):
    run, _, model, _ = saved_country
    model.predict = lambda matrix: np.array([-2.0, 3.0])
    result = forecast.predict_country(
        {
            "country_code": "IT",
            "observation_month": "2026-06",
            "horizon": 1,
            "csv": encode_rows(country_rows(run)),
        },
        run,
    )
    assert result["predicted_cases"] == 3
    assert result["regions"][0]["raw_prediction"] == -2
    assert result["regions"][0]["predicted_cases"] == 0
    assert result["clipped_to_zero"] is True
