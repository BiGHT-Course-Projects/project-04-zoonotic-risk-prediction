"""Training-output contract for the map server."""

import importlib.util
import json
from pathlib import Path

import polars as pl
import pytest

spec = importlib.util.spec_from_file_location(
    "serve_ui", Path(__file__).resolve().parents[1] / "scripts" / "serve_ui.py"
)
assert spec and spec.loader
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


def test_expected_cases_and_model(tmp_path):
    path = tmp_path / "predictions.parquet"
    (tmp_path / ".hydra").mkdir()
    (tmp_path / ".hydra/config.yaml").write_text(
        "model:\n  _target_: example.CountModel\n"
    )
    pl.DataFrame(
        {
            "nuts_id": ["IT001"],
            "year": [2025],
            "target": [2],
            "prediction": [2.4],
            "partition": ["test"],
        }
    ).write_parquet(path)
    data = server.read_run(path)
    assert data["model"] == "CountModel"
    assert data["rows"][0]["predicted_cases"] == 2.4
    assert data["rows"][0]["risk_score"] is None
    assert data["rows"][0]["target"] == 2


def test_risk_only_and_missing_values(tmp_path):
    path = tmp_path / "predictions.parquet"
    pl.DataFrame(
        {"nuts_id": ["IT001", "IT002"], "year": [2025, 2025], "risk_score": [0.8, None]}
    ).write_parquet(path)
    rows = server.read_run(path)["rows"]
    assert rows[0]["risk_score"] == 0.8
    assert rows[0]["predicted_cases"] is None
    assert rows[1]["risk_score"] is None


def test_reject_duplicate_region_year(tmp_path):
    path = tmp_path / "predictions.parquet"
    pl.DataFrame({"nuts_id": ["IT001", "IT001"], "year": [2025, 2025]}).write_parquet(
        path
    )
    with pytest.raises(ValueError, match="Duplicate"):
        server.read_run(path)


def test_monthly_predictions_default_to_latest_and_keep_months_separate(tmp_path):
    path = tmp_path / "predictions.parquet"
    pl.DataFrame(
        {
            "nuts_id": ["IT001", "IT001"],
            "year": [2026, 2026],
            "month": [10, 11],
            "target": [2, 7],
            "prediction": [3.5, 8.5],
            "partition": ["test", "test"],
        }
    ).write_parquet(path)
    latest = server.read_run(path)
    assert latest["period"] == {"year": 2026, "month": 11}
    assert latest["rows"][0]["predicted_cases"] == 8.5
    assert len(latest["rows"]) == 1
    assert [period["month"] for period in latest["periods"]] == [10, 11]
    earlier = server.read_run(path, year=2026, month=10)
    assert earlier["rows"][0]["predicted_cases"] == 3.5
    with pytest.raises(ValueError, match="No predictions"):
        server.read_run(path, year=2026, month=12)


def test_duplicate_region_month_is_rejected(tmp_path):
    path = tmp_path / "predictions.parquet"
    pl.DataFrame(
        {"nuts_id": ["IT001", "IT001"], "year": [2026, 2026], "month": [11, 11]}
    ).write_parquet(path)
    with pytest.raises(ValueError, match="Duplicate"):
        server.read_run(path)


def test_only_the_selected_xgboost_run_is_available(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "RUNS", tmp_path)
    chosen = tmp_path / server.SELECTED_RUN / "predictions.parquet"
    chosen.parent.mkdir(parents=True)
    chosen.touch()
    other = tmp_path / "2026-12-12/19-04-32/predictions.parquet"
    other.parent.mkdir(parents=True)
    other.touch()
    assert server.available_runs() == {server.SELECTED_RUN: chosen}


def test_prefers_latest_weighted_monthly_point_run(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "RUNS", tmp_path)
    runs = [
        ("19-07-39", False, server.MONTHLY_DATASET, "reg:squarederror"),
        ("20-00-00", True, server.MONTHLY_DATASET, "reg:squarederror"),
        ("20-01-00", True, server.MONTHLY_DATASET, "reg:squarederror"),
        ("20-02-00", True, "yearly.parquet", "reg:squarederror"),
        ("20-03-00", True, server.MONTHLY_DATASET, "reg:quantileerror"),
        ("20-04-00", False, server.MONTHLY_DATASET, "reg:squarederror"),
    ]
    for time, weighted, dataset, objective in runs:
        folder = tmp_path / "2026-12-12" / time
        (folder / ".hydra").mkdir(parents=True)
        (folder / "predictions.parquet").touch()
        server.OmegaConf.save(
            server.OmegaConf.create(
                {
                    "model": {
                        "_target_": "xgboost.XGBRegressor",
                        "objective": objective,
                    },
                    "training": {"weighting": {"enabled": weighted}},
                    "data": {"input_path": f"data/preprocessed/{dataset}"},
                }
            ),
            folder / ".hydra" / "config.yaml",
        )
    assert server.available_runs() == {
        "2026-12-12/20-01-00": tmp_path / "2026-12-12/20-01-00/predictions.parquet"
    }


@pytest.mark.parametrize("column", ["prediction", "predicted_cases"])
def test_negative_predictions_are_clipped_without_changing_file(tmp_path, column):
    path = tmp_path / "predictions.parquet"
    pl.DataFrame({"nuts_id": ["IT001"], "year": [2025], column: [-2.4]}).write_parquet(
        path
    )
    original = path.read_bytes()
    assert server.read_run(path)["rows"][0]["predicted_cases"] == 0
    assert path.read_bytes() == original


@pytest.fixture
def paired_quantile_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "RUNS", tmp_path)
    data = {
        "nuts_id": ["IT001", "IT001"],
        "year": [2026, 2026],
        "month": [10, 11],
        "origin_year": [2026, 2026],
        "origin_month": [9, 10],
        "target": [3, 4],
        "partition": ["test", "test"],
    }
    paths = {}
    for name, time, weighted, objective in [
        ("point", "20-00-00", True, "reg:squarederror"),
        ("quantile", "19-00-00", False, "reg:quantileerror"),
    ]:
        folder = tmp_path / "2026-12-12" / time
        (folder / ".hydra").mkdir(parents=True)
        config = server.OmegaConf.create(
            {
                "model": {"_target_": "xgboost.XGBRegressor", "objective": objective},
                "data": {
                    "input_path": f"data/preprocessed/{server.MONTHLY_DATASET}",
                    "target_column": "target",
                    "metadata_columns": [
                        "nuts_id",
                        "year",
                        "month",
                        "origin_year",
                        "origin_month",
                    ],
                },
                "split": {"validation_year": 2025, "test_year": 2026},
                "training": {"weighting": {"enabled": weighted}},
            }
        )
        server.OmegaConf.save(config, folder / ".hydra/config.yaml")
        frame = pl.DataFrame(data)
        if name == "point":
            frame = frame.with_columns(pl.Series("prediction", [7.5, 11.5]))
        else:
            frame = frame.with_columns(
                pl.Series("prediction_q0.05", [1.0, 2.0]),
                pl.Series("prediction_q0.95", [5.0, 8.0]),
            )
        path = folder / "predictions.parquet"
        frame.write_parquet(path)
        paths[name] = path
    return paths


def test_matching_unweighted_interval_stays_separate_from_weighted_estimate(
    paired_quantile_runs,
):
    point = paired_quantile_runs["point"]
    original = point.read_bytes()
    result = server.read_run(point)
    row = result["rows"][0]
    assert result["weighted"] is True
    assert result["prediction_interval"]["level"] == 0.9
    assert result["prediction_interval"]["weighted"] is False
    assert row["predicted_cases"] == 11.5
    assert row["prediction_lower"] == 2
    assert row["prediction_upper"] == 8
    assert row["interval_status"] == "available"
    assert point.read_bytes() == original
    previous = server.read_run(point, year=2026, month=10)["rows"][0]
    assert (previous["prediction_lower"], previous["prediction_upper"]) == (1, 5)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("nan", "invalid"),
        ("target", "mismatched"),
        ("origin", "missing"),
        ("missing", "missing"),
    ],
)
def test_invalid_or_unmatched_quantiles_are_not_displayed(
    paired_quantile_runs, change, expected
):
    import json

    path = paired_quantile_runs["quantile"]
    frame = pl.read_parquet(path)
    if change == "nan":
        frame = frame.with_columns(pl.lit(float("nan")).alias("prediction_q0.05"))
    elif change == "target":
        frame = frame.with_columns(pl.lit(100).alias("target"))
    elif change == "origin":
        frame = frame.with_columns(pl.lit(1, dtype=pl.Int64).alias("origin_month"))
    else:
        frame = frame.filter(pl.col("month") == 10)
    frame.write_parquet(path)
    result = server.read_run(paired_quantile_runs["point"])
    row = result["rows"][0]
    assert row["interval_status"] == expected
    assert row["prediction_lower"] is None and row["prediction_upper"] is None
    json.dumps(result, allow_nan=False)


def test_crossed_and_negative_quantiles_are_processed(paired_quantile_runs):
    path = paired_quantile_runs["quantile"]
    frame = pl.read_parquet(path).with_columns(
        pl.lit(10.0).alias("prediction_q0.05"),
        pl.lit(-2.0).alias("prediction_q0.95"),
    )
    frame.write_parquet(path)
    original = path.read_bytes()
    row = server.read_run(paired_quantile_runs["point"])["rows"][0]
    assert row["interval_status"] == "available"
    assert (row["prediction_lower"], row["prediction_upper"]) == (0.0, 10.0)
    assert path.read_bytes() == original


@pytest.mark.parametrize("change", ["split", "dataset", "weighted"])
def test_incompatible_quantile_runs_are_not_attached(paired_quantile_runs, change):
    path = paired_quantile_runs["quantile"].parent / ".hydra/config.yaml"
    config = server.OmegaConf.load(path)
    if change == "split":
        config.split.test_year = 2027
    elif change == "dataset":
        config.data.input_path = "data/preprocessed/other.parquet"
    else:
        config.training.weighting.enabled = True
    server.OmegaConf.save(config, path)
    result = server.read_run(paired_quantile_runs["point"])
    assert result["prediction_interval"] is None
    assert result["rows"][0]["prediction_lower"] is None


@pytest.fixture
def saved_shap_run(tmp_path):
    run = tmp_path / "point"
    (run / ".hydra").mkdir(parents=True)
    names = ["a", "b", "c", "d", "e", "f"]
    (run / "feature_names.json").write_text(json.dumps(names))
    server.OmegaConf.save(
        server.OmegaConf.create({"model": {"objective": "reg:squarederror"}}),
        run / ".hydra/config.yaml",
    )
    point = run / "predictions.parquet"
    metadata = {
        "nuts_id": ["IT001", "IT001"],
        "year": [2026, 2026],
        "month": [10, 11],
        "origin_year": [2026, 2026],
        "origin_month": [9, 10],
        "partition": ["test", "test"],
    }
    pl.DataFrame({**metadata, "prediction": [12.0, 8.0]}).write_parquet(point)
    pl.DataFrame(
        {
            **metadata,
            "prediction_output": ["prediction", "prediction"],
            "base_value": [3.0, 2.0],
            "contributions": [
                dict(zip(names, [1.0, -2.0, 3.0, -4.0, 5.0, 6.0])),
                dict(zip(names, [-9.0, 5.0, 4.0, 3.0, 2.0, 1.0])),
            ],
        }
    ).write_parquet(run / "shap_values.parquet")
    pl.DataFrame(
        {
            "partition": ["test"] * 6 + ["validation"] * 6,
            "prediction_output": ["prediction"] * 12,
            "feature": names * 2,
            "mean_abs_shap": [1.0, 2.0, 3.0, 4.0, 5.0, 30.0] + [100.0] * 6,
        }
    ).write_parquet(run / "shap_importance.parquet")
    return point


def test_shap_top_five_uses_absolute_values_and_exact_period_from_same_run(
    saved_shap_run,
):
    result = server.read_run(saved_shap_run, 2026, 11)
    row = result["rows"][0]
    assert row["shap_status"] == "available"
    assert row["shap_top5"] == [
        {
            "feature": feature,
            "value": -value if feature == "a" else value,
            "absolute_value": value,
        }
        for feature, value in [
            ("a", 9.0),
            ("b", 5.0),
            ("c", 4.0),
            ("d", 3.0),
            ("e", 2.0),
        ]
    ]
    assert server.read_run(saved_shap_run, 2026, 10)["rows"][0]["shap_top5"][0] == {
        "feature": "f",
        "value": 6.0,
        "absolute_value": 6.0,
    }
    assert [r["feature"] for r in result["shap_summary"]["features"]] == [
        "f",
        "e",
        "d",
        "c",
        "b",
    ]
    assert result["shap_summary"]["features"][0]["absolute_value"] == 30


@pytest.mark.parametrize(
    "change,status",
    [
        ("origin", "missing"),
        ("partition", "missing"),
        ("duplicate", "missing"),
        ("nan", "invalid"),
        ("prediction", "mismatched"),
    ],
)
def test_unmatched_or_invalid_local_shap_is_not_presented(
    saved_shap_run, change, status
):
    path = saved_shap_run.parent / "shap_values.parquet"
    frame = pl.read_parquet(path)
    if change == "origin":
        frame = frame.with_columns(pl.lit(1).alias("origin_month"))
    elif change == "partition":
        frame = frame.with_columns(pl.lit("train").alias("partition"))
    elif change == "duplicate":
        frame = pl.concat([frame, frame.tail(1)])
    elif change == "nan":
        frame = frame.with_columns(
            pl.col("contributions").struct.with_fields(pl.lit(float("nan")).alias("a"))
        )
    else:
        pl.read_parquet(saved_shap_run).with_columns(
            pl.lit(999.0).alias("prediction")
        ).write_parquet(saved_shap_run)
    frame.write_parquet(path)
    row = server.read_run(saved_shap_run, 2026, 11)["rows"][0]
    assert row["shap_status"] == status
    assert row["shap_top5"] == []


def test_missing_shap_files_do_not_prevent_the_map_from_loading(saved_shap_run):
    (saved_shap_run.parent / "shap_values.parquet").unlink()
    result = server.read_run(saved_shap_run, 2026, 11)
    assert result["rows"][0]["predicted_cases"] == 8
    assert result["rows"][0]["shap_top5"] == []
    assert len(result["shap_summary"]["features"]) == 5
    (saved_shap_run.parent / "shap_importance.parquet").unlink()
    assert server.read_run(saved_shap_run, 2026, 11)["shap_summary"]["features"] == []


def test_invalid_global_shap_artifact_does_not_hide_valid_local_explanations(
    saved_shap_run,
):
    (saved_shap_run.parent / "shap_importance.parquet").write_bytes(b"not parquet")
    result = server.read_run(saved_shap_run, 2026, 11)
    assert result["rows"][0]["shap_status"] == "available"
    assert result["shap_summary"]["features"] == []
