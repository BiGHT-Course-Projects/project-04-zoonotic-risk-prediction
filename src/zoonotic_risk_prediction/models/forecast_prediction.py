"""Forecast a NUTS3 region using saved public features and user case counts."""

import csv
import io
import json
import math
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from zoonotic_risk_prediction.modeling.postprocessing import clip_point_predictions
from zoonotic_risk_prediction.modeling.training import predict_regressor
from zoonotic_risk_prediction.models.location_prediction import (
    ROOT,
    load_model,
    point_run,
    predict_cases,
    prediction_explanations,
    prediction_intervals,
    prediction_period,
)

CSV_FIELDS = (
    "country_code",
    "nuts_id",
    "nuts_name",
    "observation_month",
    "forecast_month",
    "history_month",
    "current_human_count",
    "human_count_lag_12",
)
MAX_CSV_BYTES = 1024 * 1024


@lru_cache(maxsize=1)
def country_catalog():
    """Keep every region in the full NUTS reference, including overseas regions."""
    reference = ROOT / "frontend/assets/NUTS_RG_01M_2021_4326_LEVL_3.geojson"
    countries = {}
    for feature in json.loads(reference.read_text())["features"]:
        properties = feature["properties"]
        countries.setdefault(properties["CNTR_CODE"], {})[properties["NUTS_ID"]] = (
            properties.get("NAME_LATN")
            or properties.get("NUTS_NAME")
            or properties["NUTS_ID"]
        )
    return countries


def country_roster(country):
    if not isinstance(country, str) or country not in country_catalog():
        raise ValueError("Select a country from the NUTS reference")
    return country_catalog()[country]


def validate_case_count(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value < 0
        or value > 2**53 - 1
        or not math.isfinite(value)
        or value != int(value)
    ):
        raise ValueError(f"{name} must be a non-negative whole number")
    return value


def prepared_matrix(rows, names):
    """Preserve the feature table's training transforms and missing-value rules."""
    matrix = (
        rows.select(names)
        .with_columns(pl.all().cast(pl.Float64).fill_null(float("nan")))
        .to_numpy()
    )
    if np.isinf(matrix).any():
        raise ValueError("Saved public features contain infinite values")
    return matrix


def feature_dataset(run_directory):
    """Resolve the feature table named by the trusted saved run configuration."""
    extended = Path(run_directory) / "ui_features.parquet"
    if extended.is_file():
        return extended
    config = OmegaConf.load(Path(run_directory) / ".hydra/config.yaml")
    source = Path(config.data.input_path)
    return source if source.is_absolute() else ROOT / source


def available_forecast_horizons():
    """Enable only horizons with both a matching model and its feature dataset."""
    available = []
    for horizon in (1, 2, 3):
        try:
            if feature_dataset(point_run(horizon)).is_file():
                available.append(horizon)
        except (OSError, ValueError):
            continue
    return available


def forecast_options(run_directory=None, horizon=1):
    """Expose only the observation months and regions present in local features."""
    run_directory = point_run(horizon, run_directory)
    source = feature_dataset(run_directory)
    metadata = (
        pl.scan_parquet(source)
        .select("nuts_id", "origin_year", "origin_month")
        .collect()
    )
    periods = (
        metadata.select("origin_year", "origin_month")
        .unique()
        .sort(["origin_year", "origin_month"])
    )
    return {
        "observation_months": [
            f"{year:04d}-{month:02d}" for year, month in periods.iter_rows()
        ],
        "region_ids": sorted(metadata["nuts_id"].unique().to_list()),
        "feature_source": source.name,
        "horizon": horizon,
        "horizons": available_forecast_horizons(),
        "country_regions": {
            country: sorted(regions) for country, regions in country_catalog().items()
        },
    }


def predict_forecast(payload, run_directory=None):
    """Override case history on the exact region/origin/target feature row."""
    observation, target = prediction_period(payload)
    run_directory = point_run(payload["horizon"], run_directory)
    if payload.get("scope") != "region":
        raise ValueError(
            "This model forecasts NUTS3 regions. Select a region; whole-country "
            "totals cannot be used as regional case counts."
        )
    region = payload.get("nuts_id")
    if not isinstance(region, str) or not region.strip():
        raise ValueError("Select a NUTS3 region")
    counts = {}
    for name in ("current_human_count", "human_count_lag_12"):
        counts[name] = validate_case_count(payload.get(name), name)
    model, names, weighted = load_model(str(Path(run_directory).resolve()))
    if not set(counts).issubset(names):
        raise ValueError("The saved model does not contain both case-history inputs")
    source = feature_dataset(run_directory)
    rows = (
        pl.scan_parquet(source)
        .filter(
            (pl.col("nuts_id") == region)
            & (pl.col("origin_year") == observation.year)
            & (pl.col("origin_month") == observation.month)
            & (pl.col("year") == target.year)
            & (pl.col("month") == target.month)
        )
        .select(names)  # The observed target and metadata never enter the model.
        .collect()
    )
    if rows.height == 0:
        raise ValueError(
            f"No saved public features for {region} in {payload['observation_month']}. "
            "Choose an available observation month and region."
        )
    if rows.height != 1:
        raise ValueError("Multiple feature rows match this region and forecast period")
    # These inputs already have the training units and log transforms. Preserve
    # missing values as NaN, matching the training loader, without converting twice.
    matrix = prepared_matrix(
        rows.with_columns(
            *[pl.lit(value).alias(name) for name, value in counts.items()]
        ),
        names,
    )
    prediction = predict_cases(model, matrix, weighted, target, payload["horizon"])
    return {
        **prediction,
        "prediction_interval": prediction_intervals(
            run_directory, payload["horizon"], matrix, names
        )[0],
        "shap_top5": prediction_explanations(
            model, matrix, names, [prediction["raw_prediction"]]
        )[0],
        "nuts_id": region,
        "observation_month": payload["observation_month"],
        "feature_source": source.name,
    }


def country_features(country, observation, target, run_directory, names=None):
    """Require exactly one matching feature row for every official NUTS3 region."""
    roster = country_roster(country)
    source = feature_dataset(run_directory)
    columns = list(dict.fromkeys(["nuts_id", *(names or [])]))
    rows = (
        pl.scan_parquet(source)
        .filter(
            pl.col("nuts_id").is_in(list(roster))
            & (pl.col("origin_year") == observation.year)
            & (pl.col("origin_month") == observation.month)
            & (pl.col("year") == target.year)
            & (pl.col("month") == target.month)
        )
        .select(columns)
        .collect()
    )
    if rows["nuts_id"].is_duplicated().any():
        raise ValueError(
            "Multiple feature rows match a region in this country and period"
        )
    missing = sorted(set(roster) - set(rows["nuts_id"]))
    if missing:
        raise ValueError(
            f"Saved public features are missing for {len(missing)} NUTS3 region(s): "
            f"{', '.join(missing[:8])}. A complete country forecast is unavailable."
        )
    return rows.sort("nuts_id")


def country_template(country, observation_month, run_directory=None, horizon=1):
    """Return region/date identifiers with both required case columns blank."""
    observation, target = prediction_period(
        {"observation_month": observation_month, "horizon": horizon}
    )
    run_directory = point_run(horizon, run_directory)
    country_features(country, observation, target, run_directory)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
    writer.writeheader()
    for nuts_id, name in sorted(country_roster(country).items()):
        writer.writerow(
            {
                "country_code": country,
                "nuts_id": nuts_id,
                "nuts_name": name,
                "observation_month": observation_month,
                "forecast_month": f"{target.year:04d}-{target.month:02d}",
                "history_month": f"{target.year - 1:04d}-{target.month:02d}",
                "current_human_count": "",
                "human_count_lag_12": "",
            }
        )
    return stream.getvalue()


def parse_country_csv(text, country, observation_month, target):
    """Validate a complete, period-specific roster; blanks never become zeros."""
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_CSV_BYTES:
        raise ValueError("Upload a CSV file no larger than 1 MB")
    text = text.removeprefix("\ufeff")
    try:
        delimiter = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;").delimiter
        reader = csv.DictReader(
            io.StringIO(text, newline=""), delimiter=delimiter, strict=True
        )
        if len(reader.fieldnames or []) != len(CSV_FIELDS) or set(
            reader.fieldnames or []
        ) != set(CSV_FIELDS):
            raise ValueError("CSV columns must match the downloaded template")
        roster = country_roster(country)
        entries = {}
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(
                    f"CSV row {reader.line_num} has the wrong number of columns"
                )
            row = {key: value.strip() for key, value in row.items()}
            region = row["nuts_id"]
            if region not in roster:
                raise ValueError(
                    f"CSV contains an unknown or foreign NUTS3 region: {region}"
                )
            if region in entries:
                raise ValueError(f"CSV contains a duplicate NUTS3 region: {region}")
            if (
                row["country_code"] != country
                or row["observation_month"] != observation_month
                or row["forecast_month"] != f"{target.year:04d}-{target.month:02d}"
                or row["history_month"] != f"{target.year - 1:04d}-{target.month:02d}"
            ):
                raise ValueError(
                    f"CSV country or dates do not match the selected forecast ({region})"
                )
            counts = {"nuts_id": region}
            for field in ("current_human_count", "human_count_lag_12"):
                try:
                    value = Decimal(row[field])
                    if (
                        not value.is_finite()
                        or value < 0
                        or value > 2**53 - 1
                        or value != value.to_integral_value()
                    ):
                        raise InvalidOperation
                    counts[field] = int(value)
                except (InvalidOperation, ValueError):
                    raise ValueError(
                        f"{region}: fill {field} with a non-negative whole number; use 0 for zero cases"
                    ) from None
            entries[region] = counts
        missing = sorted(set(roster) - set(entries))
        if missing:
            raise ValueError(
                f"CSV is missing {len(missing)} NUTS3 region(s): {', '.join(missing[:8])}"
            )
        return pl.DataFrame([entries[region] for region in sorted(entries)])
    except (csv.Error, IndexError) as error:
        raise ValueError(
            "The CSV could not be read. Use the downloaded comma- or semicolon-separated template"
        ) from error


def predict_country(payload, run_directory=None):
    """Evaluate all regional rows in one model call and sum displayed estimates."""
    observation, target = prediction_period(payload)
    run_directory = point_run(payload["horizon"], run_directory)
    country = payload.get("country_code")
    country_roster(country)
    counts = parse_country_csv(
        payload.get("csv"), country, payload["observation_month"], target
    )
    model, names, weighted = load_model(str(Path(run_directory).resolve()))
    rows = country_features(country, observation, target, run_directory, names)
    rows = (
        rows.drop("current_human_count", "human_count_lag_12")
        .join(counts, on="nuts_id", how="left", validate="1:1")
        .sort("nuts_id")
    )
    matrix = prepared_matrix(rows, names)
    predictions = predict_regressor(model, matrix)
    if not np.isfinite(predictions).all():
        raise ValueError("The model did not return finite regional predictions")
    processed = clip_point_predictions(predictions)
    explanations = prediction_explanations(model, matrix, names, predictions)
    intervals = prediction_intervals(run_directory, payload["horizon"], matrix, names)
    regions = [
        {
            **row,
            "nuts_name": country_roster(country)[row["nuts_id"]],
            "shap_top5": explanation,
            "prediction_interval": interval,
            "raw_prediction": float(raw),
            "predicted_cases": float(value),
            "clipped_to_zero": bool(raw < 0),
        }
        for row, raw, value, explanation, interval in zip(
            counts.sort("nuts_id").to_dicts(),
            predictions,
            processed,
            explanations,
            intervals,
            strict=True,
        )
    ]
    return {
        "model": "XGBoost",
        "weighted": weighted,
        "scope": "country",
        "country_code": country,
        "observation_month": payload["observation_month"],
        "forecast_month": f"{target.year:04d}-{target.month:02d}",
        "horizon": payload["horizon"],
        "feature_source": feature_dataset(run_directory).name,
        "predicted_cases": math.fsum(row["predicted_cases"] for row in regions),
        "region_count": len(regions),
        "regions": regions,
        "clipped_to_zero": any(row["clipped_to_zero"] for row in regions),
    }
