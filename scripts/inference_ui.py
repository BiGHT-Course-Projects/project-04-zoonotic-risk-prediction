"""Predict from a JSON file using the current saved model, without a web server."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zoonotic_risk_prediction.models.location_prediction import (
    DEFAULT_RUN,
    predict_location,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        help="JSON containing observation_month, horizon=1 and features",
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    try:
        result = predict_location(json.loads(args.input.read_text()), args.run_dir)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"Prediction failed: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
