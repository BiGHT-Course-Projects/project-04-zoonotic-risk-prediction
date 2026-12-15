"""Serve the map and read prediction data directly from training runs."""

import argparse
import json
import math
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from zoonotic_risk_prediction.modeling.postprocessing import (
    clip_point_predictions,
    order_interval_bounds,
)
from zoonotic_risk_prediction.models.forecast_prediction import (
    country_template,
    forecast_options,
    predict_country,
    predict_forecast,
)
from zoonotic_risk_prediction.models.location_prediction import predict_location
from zoonotic_risk_prediction.models.ui_runs import configured_run, run_horizon

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "train"
SELECTED_RUN = "2026-12-12/19-07-39"
MONTHLY_DATASET = "features_nuts3_2010-2026_h1_seed0_all.parquet"
SHAP_KEYS = (
    "nuts_id",
    "year",
    "month",
    "origin_year",
    "origin_month",
    "partition",
)
POPULATION_FEATURES = (
    "population_less_15y",
    "population_15_64y",
    "population_over_65y",
)


def read_population(frame, config, run_directory=None):
    """Recover age-bin totals from the run's exact region and feature-period rows."""
    if config is None:
        return {}
    source_name = OmegaConf.select(config, "data.input_path")
    if not isinstance(source_name, str):
        return {}
    source = Path(source_name)
    if not source.is_absolute():
        source = ROOT / source
    if run_directory is not None:
        extended = Path(run_directory) / "ui_features.parquet"
        if extended.is_file():
            source = extended
    if not source.is_file():
        return {}
    keys = [name for name in SHAP_KEYS if name != "partition" and name in frame.columns]
    try:
        features = pl.scan_parquet(source).select(*keys, *POPULATION_FEATURES)
        for column in ("year", "month"):
            if column in keys:
                features = features.filter(
                    pl.col(column).is_in(frame[column].unique().to_list())
                )
        features = features.join(
            frame.select(keys).lazy(), on=keys, how="semi"
        ).collect()
    except (OSError, ValueError, pl.exceptions.PolarsError):
        return {}
    duplicates = set(
        features.filter(features.select(keys).is_duplicated()).select(keys).iter_rows()
    )
    population = {}
    for row in features.to_dicts():
        key = tuple(row[name] for name in keys)
        values = [row[name] for name in POPULATION_FEATURES]
        if key in duplicates or any(
            value is None or not math.isfinite(value) or value < 0 for value in values
        ):
            continue
        try:
            # Preprocessing uses log1p; invert each age group before adding it.
            total = math.fsum(math.expm1(value) for value in values)
        except OverflowError:
            continue
        if math.isfinite(total):
            population[key] = total
    return population


def read_shap(path, frame, config, case_column):
    """Read explanations from this point run, verifying row keys and additivity."""
    local, summary = {}, []
    if (
        config is None
        or OmegaConf.select(config, "model.objective") != "reg:squarederror"
    ):
        return local, summary
    try:
        names = json.loads((path.parent / "feature_names.json").read_text())
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(name, str) for name in names)
            or len(names) != len(set(names))
        ):
            return local, summary
    except (OSError, ValueError, TypeError):
        return local, summary
    try:
        global_path = path.parent / "shap_importance.parquet"
        if global_path.is_file() and not global_path.is_symlink():
            importance = pl.read_parquet(global_path).filter(
                (pl.col("partition") == "test")
                & (pl.col("prediction_output") == "prediction")
            )
            records = importance.select("feature", "mean_abs_shap").to_dicts()
            if (
                len(records) == len(names)
                and {r["feature"] for r in records} == set(names)
                and all(
                    r["mean_abs_shap"] is not None
                    and math.isfinite(r["mean_abs_shap"])
                    and r["mean_abs_shap"] >= 0
                    for r in records
                )
            ):
                summary = [
                    {
                        "feature": r["feature"],
                        "absolute_value": float(r["mean_abs_shap"]),
                    }
                    for r in sorted(
                        records, key=lambda r: (-r["mean_abs_shap"], r["feature"])
                    )[:5]
                ]
    except (OSError, ValueError, TypeError, pl.exceptions.PolarsError):
        summary = []
    shap_path = path.parent / "ui_shap_values.parquet"
    if not shap_path.is_file():
        shap_path = path.parent / "shap_values.parquet"
    if not shap_path.is_file() or shap_path.is_symlink() or case_column is None:
        return local, summary
    keys = [name for name in SHAP_KEYS if name in frame.columns]
    try:
        explanations = pl.scan_parquet(shap_path).filter(
            pl.col("prediction_output") == "prediction"
        )
        for column in ("year", "month"):
            if column in frame.columns:
                explanations = explanations.filter(
                    pl.col(column).is_in(frame[column].unique().to_list())
                )
        explanations = explanations.select(
            *keys, "base_value", "contributions"
        ).collect()
        duplicate_keys = set(
            explanations.filter(explanations.select(keys).is_duplicated())
            .select(keys)
            .iter_rows()
        )
        predictions = {
            tuple(row[k] for k in keys): row.get(case_column)
            for row in frame.to_dicts()
        }
        for row in explanations.to_dicts():
            key = tuple(row[k] for k in keys)
            if key not in predictions or key in duplicate_keys:
                continue
            values = row["contributions"]
            base = row["base_value"]
            if (
                not isinstance(values, dict)
                or set(values) != set(names)
                or base is None
                or not math.isfinite(base)
                or any(
                    value is None or not math.isfinite(value)
                    for value in values.values()
                )
            ):
                local[key] = {"status": "invalid", "features": []}
                continue
            raw = predictions[key]
            if raw is None or not math.isclose(
                base + math.fsum(values.values()), raw, rel_tol=1e-5, abs_tol=1e-4
            ):
                local[key] = {"status": "mismatched", "features": []}
                continue
            local[key] = {
                "status": "available",
                "features": [
                    {
                        "feature": name,
                        "value": float(value),
                        "absolute_value": abs(float(value)),
                    }
                    for name, value in sorted(
                        values.items(), key=lambda item: (-abs(item[1]), item[0])
                    )[:5]
                ],
            }
    except (OSError, ValueError, TypeError, pl.exceptions.PolarsError):
        return {}, summary
    return local, summary


def attach_quantile_bounds(point_path, frame, point_config):
    """Join the paired quantile model using exact dates and matching run metadata."""
    if (
        point_config is None
        or not point_config.get("data")
        or not point_config.get("split")
    ):
        return frame, None
    paired = next(
        (h for h in (1, 2, 3) if configured_run(h) == point_path.parent), None
    )
    quantile_run = configured_run(paired, "quantile") if paired else None
    candidates = (
        ([quantile_run / "ui_predictions.parquet"] if quantile_run else [])
        if paired
        else sorted(RUNS.glob("*/*/predictions.parquet"), reverse=True)
    )
    for path in candidates:
        if not path.is_file():
            continue
        config_path = path.parent / ".hydra" / "config.yaml"
        if (
            path == point_path
            or path.is_symlink()
            or not path.resolve().is_relative_to(RUNS.resolve())
            or not config_path.is_file()
        ):
            continue
        config = OmegaConf.load(config_path)
        if (
            OmegaConf.select(config, "model.objective") != "reg:quantileerror"
            or (
                not paired
                and OmegaConf.select(config, "training.weighting.enabled") is not False
            )
            or (
                paired
                and OmegaConf.select(config, "training.weighting.enabled")
                != OmegaConf.select(point_config, "training.weighting.enabled")
            )
            or OmegaConf.select(config, "data") != point_config.data
            or OmegaConf.select(config, "split") != point_config.split
        ):
            continue
        quantiles = pl.scan_parquet(path)
        columns = quantiles.collect_schema().names()
        keys = [name for name in SHAP_KEYS if name in frame.columns]
        required = [*keys, "target", "prediction_q0.05", "prediction_q0.95"]
        if not set(required).issubset(columns) or not set(keys).issubset(frame.columns):
            continue
        for column in ("year", "month"):
            if column in frame.columns:
                quantiles = quantiles.filter(
                    pl.col(column).is_in(frame[column].unique().to_list())
                )
        bounds = quantiles.select(
            *keys,
            pl.col("target").alias("interval_target"),
            pl.col("prediction_q0.05").alias("prediction_lower"),
            pl.col("prediction_q0.95").alias("prediction_upper"),
        ).collect()
        if bounds.select(keys).is_duplicated().any():
            continue
        return frame.join(bounds, on=keys, how="left", validate="1:1"), {
            "level": 0.9,
            "source_run": str(path.parent.relative_to(RUNS)),
            "weighted": bool(
                OmegaConf.select(config, "training.weighting.enabled", default=False)
            ),
            "lower_quantile": 0.05,
            "upper_quantile": 0.95,
        }
    return frame, None


def available_runs():
    prepared = {}
    for horizon in (1, 2, 3):
        point = configured_run(horizon)
        quantile = configured_run(horizon, "quantile")
        if (
            point is None
            or quantile is None
            or not point.resolve().is_relative_to(RUNS.resolve())
        ):
            continue
        prediction = point / "ui_predictions.parquet"
        if prediction.is_file() and (quantile / "ui_predictions.parquet").is_file():
            prepared[str(point.relative_to(RUNS))] = prediction
    if prepared:
        return prepared
    # Prefer the newest weighted point model on the supplied monthly dataset.
    # Keep the existing point output available until that run has been trained.
    for prediction in sorted(RUNS.glob("*/*/predictions.parquet"), reverse=True):
        config_path = prediction.parent / ".hydra" / "config.yaml"
        if (
            prediction.is_symlink()
            or not prediction.resolve().is_relative_to(RUNS.resolve())
            or not config_path.is_file()
        ):
            continue
        config = OmegaConf.load(config_path)
        if (
            OmegaConf.select(config, "model._target_") == "xgboost.XGBRegressor"
            and OmegaConf.select(config, "model.objective") == "reg:squarederror"
            and OmegaConf.select(config, "training.weighting.enabled") is True
            and Path(str(OmegaConf.select(config, "data.input_path"))).name
            == MONTHLY_DATASET
        ):
            return {str(prediction.parent.relative_to(RUNS)): prediction}
    path = RUNS / SELECTED_RUN / "predictions.parquet"
    if (
        path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(RUNS.resolve())
    ):
        return {SELECTED_RUN: path}
    return {}


def read_run(path, year=None, month=None):
    frame = pl.read_parquet(path)
    if not {"nuts_id", "year"}.issubset(frame.columns):
        raise ValueError("Predictions need nuts_id and year columns")
    config_path = path.parent / ".hydra" / "config.yaml"
    model = "Unknown model"
    config = None
    if config_path.exists():
        config = OmegaConf.load(config_path)
        model = str(OmegaConf.select(config, "model._target_", default=model)).rsplit(
            ".", 1
        )[-1]
        if model == "XGBRegressor":
            model = "XGBoost"
    case_column = next(
        (c for c in ("predicted_cases", "prediction") if c in frame.columns), None
    )
    monthly = "month" in frame.columns
    time_columns = ["year", "month"] if monthly else ["year"]
    if monthly and (
        not frame.schema["month"].is_integer()
        or frame["month"].null_count()
        or not frame["month"].is_between(1, 12).all()
    ):
        raise ValueError("Prediction months must be integers between 1 and 12")
    if frame.select("nuts_id", *time_columns).is_duplicated().any():
        raise ValueError("Duplicate region/period in training output")
    period_columns = [
        *time_columns,
        *(["partition"] if "partition" in frame.columns else []),
    ]
    value_columns = [c for c in (case_column, "risk_score") if c in frame.columns]
    periods = (
        frame.group_by(period_columns)
        .agg(
            (
                pl.col("target").is_not_null().any()
                if "target" in frame.columns
                else pl.lit(False)
            ).alias("has_target"),
            (
                pl.any_horizontal(pl.col(c).is_not_null() for c in value_columns).any()
                if value_columns
                else pl.lit(False)
            ).alias("has_prediction"),
        )
        .sort(time_columns)
        .to_dicts()
    )
    if monthly and year is None:
        year, month = periods[-1]["year"], periods[-1]["month"]
    if year is not None:
        frame = frame.filter(pl.col("year") == year)
    if month is not None:
        if not monthly:
            raise ValueError("This output has no monthly predictions")
        frame = frame.filter(pl.col("month") == month)
    if frame.is_empty():
        raise ValueError("No predictions are available for this period")
    population = read_population(frame, config, path.parent)
    population_keys = [
        name for name in SHAP_KEYS if name != "partition" and name in frame.columns
    ]
    shap, shap_summary = read_shap(path, frame, config, case_column)
    shap_keys = [name for name in SHAP_KEYS if name in frame.columns]
    frame, interval = attach_quantile_bounds(path, frame, config)
    rows = []
    for row in frame.to_dicts():
        result = {
            "nuts_id": row["nuts_id"],
            "year": row["year"],
            "partition": row.get("partition"),
            "population_total": population.get(
                tuple(row[name] for name in population_keys)
            ),
        }
        if monthly:
            result["month"] = row["month"]
        for name in ("origin_year", "origin_month"):
            if name in row:
                result[name] = row[name]
        for name, column in (
            ("target", "target"),
            ("risk_score", "risk_score"),
            ("predicted_cases", case_column),
        ):
            value = row.get(column) if column else None
            if value is not None:
                value = float(value)
                if (
                    not math.isfinite(value)
                    or (name != "predicted_cases" and value < 0)
                    or (name == "risk_score" and value > 1)
                ):
                    raise ValueError(f"Invalid {name} in training output")
            if name == "predicted_cases" and value is not None:
                value = float(clip_point_predictions(np.array([value]))[0])
            result[name] = value
        lower, upper = row.get("prediction_lower"), row.get("prediction_upper")
        result["prediction_lower"] = None
        result["prediction_upper"] = None
        status = "missing"
        if lower is not None and upper is not None:
            if not math.isfinite(lower) or not math.isfinite(upper):
                status = "invalid"
            elif row.get("interval_target") != row.get("target"):
                status = "mismatched"
            else:
                status = "available"
                processed_lower, processed_upper = order_interval_bounds(
                    np.array([lower]), np.array([upper])
                )
                result["prediction_lower"] = float(processed_lower[0])
                result["prediction_upper"] = float(processed_upper[0])
        result["interval_status"] = status
        explanation = shap.get(
            tuple(row[k] for k in shap_keys), {"status": "missing", "features": []}
        )
        result["shap_status"] = explanation["status"]
        result["shap_top5"] = explanation["features"]
        rows.append(result)
    return {
        "model": model,
        "horizon": run_horizon(path.parent) if config is not None else 1,
        "weighted": bool(
            OmegaConf.select(config, "training.weighting.enabled", default=False)
        )
        if config is not None
        else False,
        "prediction_interval": interval,
        "shap_summary": {"partition": "test", "features": shap_summary},
        "rows": rows,
        "periods": periods,
        "period": {"year": year, "month": month} if year is not None else None,
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "frontend"), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, result, status=200):
        body = json.dumps(result, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        predictors = {
            "/api/predict-location": predict_location,
            "/api/predict-forecast": predict_forecast,
            "/api/predict-country": predict_country,
        }
        predictor = predictors.get(urlparse(self.path).path)
        if predictor is None:
            self.send_error(404)
            return
        status = 200
        try:
            length = int(self.headers.get("Content-Length", "0"))
            limit = 2 * 1024 * 1024 if predictor is predict_country else 32768
            if not 0 < length <= limit:
                raise ValueError("The prediction request is empty or too large")
            payload = json.loads(self.rfile.read(length))
            result = predictor(payload)
        except (
            ValueError,
            TypeError,
            UnicodeDecodeError,
            pl.exceptions.PolarsError,
        ) as error:
            status, result = 400, {"error": str(error)}
        except (OSError, RuntimeError):
            status, result = (
                503,
                {
                    "error": "The saved model or public feature dataset is unavailable. Check the local artifacts."
                },
            )
        self.send_json(result, status)

    def do_GET(self):
        url = urlparse(self.path)
        if not url.path.startswith("/api/"):
            return super().do_GET()
        try:
            runs = available_runs()
            if url.path == "/api/runs":
                configured = {h: configured_run(h) for h in (1, 2, 3)}
                result = {
                    "runs": list(runs),
                    "horizons": [
                        {
                            "horizon": h,
                            "run": next(
                                (
                                    key
                                    for key, path in runs.items()
                                    if path.parent == configured[h]
                                ),
                                None,
                            ),
                        }
                        for h in (1, 2, 3)
                    ],
                }
                if not any(row["run"] for row in result["horizons"]):
                    result["horizons"] = [{"horizon": 1, "run": next(iter(runs), None)}]
            elif url.path == "/api/run":
                run_id = parse_qs(url.query).get("id", [""])[0]
                if run_id not in runs:
                    self.send_error(404, "Training run not found")
                    return
                query = parse_qs(url.query)
                year = int(query["year"][0]) if "year" in query else None
                month = int(query["month"][0]) if "month" in query else None
                result = read_run(runs[run_id], year=year, month=month)
            elif url.path == "/api/forecast-options":
                horizon = int(parse_qs(url.query).get("horizon", ["1"])[0])
                result = forecast_options(horizon=horizon)
            elif url.path == "/api/forecast-template":
                query = parse_qs(url.query)
                country = query.get("country", [""])[0]
                month = query.get("observation_month", [""])[0]
                horizon = int(query.get("horizon", ["1"])[0])
                content = country_template(country, month, horizon=horizon)
                body = ("\ufeff" + content).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="forecast_{country}_{month}.csv"',
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            else:
                self.send_error(404)
                return
            self.send_json(result)
        except (ValueError, OSError, pl.exceptions.PolarsError) as error:
            self.send_json({"error": str(error)}, 422)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4173)
    args = parser.parse_args()
    print(f"Map: http://127.0.0.1:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
