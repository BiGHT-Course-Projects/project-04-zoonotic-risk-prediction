from pathlib import Path

import pandas as pd

# paths
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

dummy_data_path = BASE_DIR / "data" / "dummy_data.csv"
output_path = OUTPUT_DIR / "dummy_predictions.csv"

# read dummy data
df = pd.read_csv(dummy_data_path)

# dummy model: predicts the reported human cases
df["predicted_human_cases"] = df["reported_human_cases"]

# save dummy predictions to outputs dir
predictions = df[
    [
        "latitude",
        "longitude",
        "predicted_human_cases",
    ]
]
predictions.to_csv(output_path, index=False)

print(f"Predictions saved to {output_path}")
