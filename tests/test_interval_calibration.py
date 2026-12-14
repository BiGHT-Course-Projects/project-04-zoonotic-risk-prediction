import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from zoonotic_risk_prediction.modeling.interval_calibration import calibrate_interval


def test_conformal_rank_expansion_and_crossed_endpoints() -> None:
    observed = np.array([0.0] * 8 + [4.0, 10.0])
    lower = np.array([0.0] * 9 + [2.0])
    upper = np.array([0.0] * 9 + [0.0])
    calibration = calibrate_interval(observed, lower, upper, coverage=0.8)
    assert calibration.sample_count == 10
    assert calibration.rank == 9
    assert calibration.adjustment == 4
    low, high = calibration.apply(np.array([2.0]), np.array([0.0]))
    np.testing.assert_array_equal(low, [-4.0])
    np.testing.assert_array_equal(high, [6.0])


def test_calibration_does_not_shrink_already_covered_intervals() -> None:
    result = calibrate_interval(np.ones(9), np.zeros(9), np.full(9, 2.0))
    assert result.adjustment == 0
    assert result.rank == 9


@pytest.mark.parametrize(
    ("observed", "lower", "upper", "coverage"),
    [
        ([0.0], [0.0], [1.0], 0.9),
        ([float("nan")] * 9, [0.0] * 9, [1.0] * 9, 0.9),
        ([-1.0] * 9, [0.0] * 9, [1.0] * 9, 0.9),
        ([0.0] * 9, [0.0], [1.0] * 9, 0.9),
        ([0.0] * 9, [0.0] * 9, [1.0] * 9, 1.0),
    ],
)
def test_invalid_calibration_inputs(observed, lower, upper, coverage) -> None:
    with pytest.raises(ValueError):
        calibrate_interval(
            np.array(observed), np.array(lower), np.array(upper), coverage
        )


def test_cli_calibrates_only_requested_validation_year(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.parquet"
    output = tmp_path / "calibration.json"
    pl.DataFrame(
        {
            "year": [2024] * 9 + [2024, 2023],
            "partition": ["validation"] * 9 + ["test", "validation"],
            "target": [0] * 9 + [1000, 1000],
            "prediction_q0.05": [0.0] * 11,
            "prediction_q0.95": [0.0] * 11,
        }
    ).write_parquet(predictions)
    script = (
        Path(__file__).resolve().parents[1] / "scripts/calibrate_quantile_interval.py"
    )
    subprocess.run(
        [sys.executable, str(script), str(predictions), str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    artifact = json.loads(output.read_text())
    assert artifact["calibration_rows"] == 9
    assert artifact["expansion"] == 0
    assert artifact["diagnostics_are_in_sample"] is True
