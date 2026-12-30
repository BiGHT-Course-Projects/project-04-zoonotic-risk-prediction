"""Training-output contract for the map server."""

import importlib.util
import json
import math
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


def test_future_predictions_keep_null_observations_matching_intervals_and_population(
    paired_quantile_runs,
):
    for path in paired_quantile_runs.values():
        historical = pl.read_parquet(path)
        future = historical.tail(1).with_columns(
            pl.lit(2027, dtype=pl.Int64).alias("year"),
            pl.lit(1, dtype=pl.Int64).alias("month"),
            pl.lit(12, dtype=pl.Int64).alias("origin_month"),
            pl.lit(None, dtype=pl.Int64).alias("target"),
            pl.lit("forecast").alias("partition"),
        )
        pl.concat([historical, future]).write_parquet(path)
    point = paired_quantile_runs["point"]
    pl.DataFrame(
        {
            "nuts_id": ["IT001"],
            "year": [2027],
            "month": [1],
            "origin_year": [2026],
            "origin_month": [12],
            **{name: [math.log1p(100)] for name in server.POPULATION_FEATURES},
        }
    ).write_parquet(point.parent / "ui_features.parquet")
    data = server.read_run(point)
    assert data["period"] == {"year": 2027, "month": 1}
    assert data["periods"][-1]["has_target"] is False
    assert data["periods"][-1]["has_prediction"] is True
    assert data["periods"][0]["has_target"] is True
    row = data["rows"][0]
    assert row["target"] is None
    assert row["partition"] == "forecast"
    assert row["origin_year"] == 2026 and row["origin_month"] == 12
    assert row["interval_status"] == "available"
    assert row["population_total"] == pytest.approx(300)


def test_catalog_pairs_weighted_quantiles_and_requires_prepared_monthly_outputs(
    paired_quantile_runs, monkeypatch
):
    point = paired_quantile_runs["point"].parent
    quantile = paired_quantile_runs["quantile"].parent
    config_path = quantile / ".hydra/config.yaml"
    config = server.OmegaConf.load(config_path)
    config.training.weighting.enabled = True
    server.OmegaConf.save(config, config_path)
    # These runs deliberately list only nuts_id/year as metadata, like the new
    # exports. Exact restored month/origin columns must still enter the join.
    for run in (point, quantile):
        path = run / ".hydra/config.yaml"
        config = server.OmegaConf.load(path)
        config.data.metadata_columns = ["nuts_id", "year"]
        server.OmegaConf.save(config, path)
        pl.read_parquet(run / "predictions.parquet").write_parquet(
            run / "ui_predictions.parquet"
        )
    monkeypatch.setattr(
        server,
        "configured_run",
        lambda h, kind="point": (
            (point if kind == "point" else quantile) if h == 1 else None
        ),
    )
    prepared = point / "ui_predictions.parquet"
    assert server.available_runs() == {str(point.relative_to(server.RUNS)): prepared}
    data = server.read_run(prepared, year=2026, month=11)
    assert data["prediction_interval"]["weighted"] is True
    assert data["rows"][0]["prediction_lower"] == 2
    bounds = quantile / "ui_predictions.parquet"
    pl.read_parquet(bounds).with_columns(
        pl.lit(1, dtype=pl.Int64).alias("origin_month")
    ).write_parquet(bounds)
    assert server.read_run(prepared)["rows"][0]["interval_status"] == "missing"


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


@pytest.fixture
def saved_population_run(tmp_path):
    source = tmp_path / "features.parquet"
    feature_rows = []
    prediction_rows = []
    for month, counts in [(10, [10000, 30000, 10000]), (11, [20000, 60000, 20000])]:
        metadata = {
            "nuts_id": "IT001",
            "year": 2026,
            "month": month,
            "origin_year": 2026,
            "origin_month": month - 1,
        }
        feature_rows.append(
            {
                **metadata,
                **{
                    name: math.log1p(value)
                    for name, value in zip(server.POPULATION_FEATURES, counts)
                },
            }
        )
        prediction_rows.append(
            {**metadata, "prediction": 8.0, "target": 7, "partition": "test"}
        )
    # Same target period, different origin: it must not enter the denominator.
    feature_rows.append({**feature_rows[-1], "origin_month": 8})
    pl.DataFrame(feature_rows).write_parquet(source)
    point = tmp_path / "predictions.parquet"
    pl.DataFrame(prediction_rows).write_parquet(point)
    (tmp_path / ".hydra").mkdir()
    server.OmegaConf.save(
        server.OmegaConf.create({"data": {"input_path": str(source)}}),
        tmp_path / ".hydra/config.yaml",
    )
    return point, source


def test_population_inverts_each_log1p_age_group_and_matches_exact_period(
    saved_population_run,
):
    point, _ = saved_population_run
    latest = server.read_run(point)["rows"][0]
    assert latest["population_total"] == pytest.approx(100000)
    assert latest["predicted_cases"] == 8.0
    assert server.read_run(point, 2026, 10)["rows"][0][
        "population_total"
    ] == pytest.approx(50000)


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -1.0, 1000.0])
def test_incomplete_or_invalid_population_is_unavailable(saved_population_run, value):
    point, source = saved_population_run
    pl.read_parquet(source).with_columns(
        pl.lit(value, dtype=pl.Float64).alias("population_less_15y")
    ).write_parquet(source)
    row = server.read_run(point)["rows"][0]
    assert row["population_total"] is None
    assert row["predicted_cases"] == 8.0


def test_duplicate_population_rows_are_unavailable_not_summed(saved_population_run):
    point, source = saved_population_run
    frame = pl.read_parquet(source)
    pl.concat([frame, frame.filter(pl.col("month") == 11)]).write_parquet(source)
    assert server.read_run(point)["rows"][0]["population_total"] is None
    assert server.read_run(point, 2026, 10)["rows"][0][
        "population_total"
    ] == pytest.approx(50000)


def test_missing_population_file_preserves_predictions(saved_population_run):
    point, source = saved_population_run
    source.unlink()
    row = server.read_run(point)["rows"][0]
    assert row["population_total"] is None
    assert row["predicted_cases"] == 8.0


def test_zero_population_is_preserved_for_unavailable_ratio(saved_population_run):
    point, source = saved_population_run
    pl.read_parquet(source).with_columns(
        *[pl.lit(0.0).alias(name) for name in server.POPULATION_FEATURES]
    ).write_parquet(source)
    assert server.read_run(point)["rows"][0]["population_total"] == 0.0


def test_pages_boundaries_simplify_shared_edges_without_gaps(tmp_path, monkeypatch):
    import gzip

    import shapely
    from shapely.geometry import shape

    pages_spec = importlib.util.spec_from_file_location(
        "pages", Path(__file__).resolve().parents[1] / "scripts" / "pages.py"
    )
    assert pages_spec and pages_spec.loader
    pages = importlib.util.module_from_spec(pages_spec)
    pages_spec.loader.exec_module(pages)
    assets = tmp_path / "assets"
    assets.mkdir()
    geometry = [
        [[[0, 0], [1, 0], [1.000001, 0.5], [1, 1], [0, 1], [0, 0]]],
        [[[1, 0], [2, 0], [2, 1], [1, 1], [1.000001, 0.5], [1, 0]]],
    ]
    features = [
        {
            "type": "Feature",
            "properties": {
                "NUTS_ID": str(index),
                "NUTS_NAME": "Region",
                "CNTR_CODE": "XX",
            },
            "geometry": {"type": "Polygon", "coordinates": coordinates},
        }
        for index, coordinates in enumerate(geometry)
    ]
    (assets / "NUTS_RG_01M_2021_4326_LEVL_3.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features})
    )
    monkeypatch.setattr(pages, "FRONTEND", tmp_path)
    monkeypatch.setattr(pages, "DATA", assets / "pages")
    pages.export_boundaries()
    for name in ("boundaries.json.gz", "boundaries-mobile-paths.json.gz"):
        with gzip.open(assets / "pages" / name, "rt") as source:
            data = json.load(source)
        output = data["features"]
        assert [item["properties"]["NUTS_ID"] for item in output] == ["0", "1"]
        if name == "boundaries-mobile-paths.json.gz":
            assert data["projection_scale"] == pages.MAP_SCALE
            assert all(
                item["path"].startswith("M") and item["path"].endswith("Z")
                for item in output
            )
            assert all("geometry" not in item for item in output)
            continue
        simplified = [shape(item["geometry"]) for item in output]
        assert shapely.coverage_is_valid(simplified)
        assert sum(shapely.get_num_coordinates(item) for item in simplified) < sum(
            shapely.get_num_coordinates(shape(item["geometry"])) for item in features
        )


def test_pages_build_adds_project_link_only_to_static_site(tmp_path, monkeypatch):
    pages_spec = importlib.util.spec_from_file_location(
        "pages", Path(__file__).resolve().parents[1] / "scripts" / "pages.py"
    )
    assert pages_spec and pages_spec.loader
    pages = importlib.util.module_from_spec(pages_spec)
    pages_spec.loader.exec_module(pages)
    frontend = tmp_path / "frontend"
    assets = frontend / "assets/pages"
    assets.mkdir(parents=True)
    for name in (
        "runs.json.gz",
        "boundaries.json.gz",
        "boundaries-mobile-paths.json.gz",
    ):
        (assets / name).touch()
    original = "<html><head></head><body><main><p>Map</p></main></body></html>"
    (frontend / "index.html").write_text(original)
    monkeypatch.setattr(pages, "FRONTEND", frontend)
    monkeypatch.setattr(pages, "DATA", assets)
    output = tmp_path / "site"
    pages.build(output)
    html = (output / "index.html").read_text()
    assert 'class="pages-project-link"' in html
    assert (
        'href="https://github.com/BiGHT-Course-Projects/project-04-zoonotic-risk-prediction"'
        in html
    )
    assert "to run the model yourself" in html
    assert html.index('class="pages-project-link"') < html.index("</main>")
    assert (frontend / "index.html").read_text() == original
