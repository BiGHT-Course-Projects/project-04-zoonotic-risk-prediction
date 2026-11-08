"""Training-output contract for the map server."""

import importlib.util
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


@pytest.mark.parametrize("column", ["prediction", "predicted_cases"])
def test_negative_predictions_pass_through_without_changing_file(tmp_path, column):
    path = tmp_path / "predictions.parquet"
    pl.DataFrame({"nuts_id": ["IT001"], "year": [2025], column: [-2.4]}).write_parquet(
        path
    )
    original = path.read_bytes()
    assert server.read_run(path)["rows"][0]["predicted_cases"] == -2.4
    assert path.read_bytes() == original
