"""Calibrate saved validation quantile predictions without reading test rows."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from zoonotic_risk_prediction.modeling.interval_calibration import calibrate_interval


def main() -> None:
    """Fit and save a non-shrinking conformal adjustment for one year."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--coverage", type=float, default=0.9)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Calibration artifact already exists: {args.output}")

    # The lazy filter is applied before collection; only calibration rows are used.
    data = (
        pl.scan_parquet(args.predictions)
        .filter((pl.col("partition") == "validation") & (pl.col("year") == args.year))
        .select("target", "prediction_q0.05", "prediction_q0.95")
        .collect()
    )
    y = data["target"].to_numpy().astype(np.float64)
    lower = data["prediction_q0.05"].to_numpy().astype(np.float64)
    upper = data["prediction_q0.95"].to_numpy().astype(np.float64)
    calibration = calibrate_interval(y, lower, upper, args.coverage)
    corrected_low, corrected_high = calibration.apply(lower, upper)
    ordered_low, ordered_high = np.minimum(lower, upper), np.maximum(lower, upper)
    raw_covered = (ordered_low <= y) & (y <= ordered_high)
    adjusted_covered = (corrected_low <= y) & (y <= corrected_high)
    diagnostics = {}
    for name, mask in {
        "all": np.ones(len(y), dtype=bool),
        "0": y == 0,
        "1-4": (y >= 1) & (y <= 4),
        "5-10": (y >= 5) & (y <= 10),
        "11+": y >= 11,
    }.items():
        diagnostics[name] = {
            "rows": int(mask.sum()),
            "ordered_covered": int(raw_covered[mask].sum()),
            "calibrated_covered": int(adjusted_covered[mask].sum()),
            "calibrated_above_upper": int((y[mask] > corrected_high[mask]).sum()),
        }
    result = {
        "method": "split_conformal_nonnegative_expansion",
        "predictions_path": str(args.predictions),
        "calibration_partition": "validation",
        "calibration_year": args.year,
        "lower_column": "prediction_q0.05",
        "upper_column": "prediction_q0.95",
        "target_coverage": calibration.coverage,
        "calibration_rows": calibration.sample_count,
        "finite_sample_rank": calibration.rank,
        "expansion": calibration.adjustment,
        "crossed_endpoints_reordered": int((lower > upper).sum()),
        "diagnostics_are_in_sample": True,
        "calibration_diagnostics_by_observed_count": diagnostics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation keeps an earlier calibration artifact intact.
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
