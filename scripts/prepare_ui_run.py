"""Restore monthly UI metadata only after reproducing every saved prediction.

Run with a feature Parquet and one point/quantile pair. Original exports and
trained weights remain unchanged; indexed UI copies are written beside them.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from omegaconf import OmegaConf

DATE_KEYS = ("month", "origin_year", "origin_month")


def prepare_pair(source: Path, point: Path, quantile: Path) -> None:
    """Validate source/order/model outputs, then restore exact dates in UI copies."""
    config = OmegaConf.load(point / ".hydra/config.yaml")
    other = OmegaConf.load(quantile / ".hydra/config.yaml")
    for key in ("data", "split", "training.weighting"):
        if OmegaConf.select(config, key) != OmegaConf.select(other, key):
            raise ValueError(f"Point and quantile models disagree on {key}")
    features = pl.read_parquet(source)
    split = config.split
    train_end = split.validation_year or split.test_year
    partitions = [
        ("train", features.filter(pl.col("year") < train_end)),
        ("test", features.filter(pl.col("year") >= split.test_year)),
    ]
    if split.validation_year is not None:
        partitions.append(
            (
                "validation",
                features.filter(
                    (pl.col("year") >= split.validation_year)
                    & (pl.col("year") < split.test_year)
                ),
            )
        )
    ordered = pl.concat(
        [
            rows.with_columns(pl.lit(label).alias("partition"))
            for label, rows in partitions
        ]
    )
    if ordered.select("nuts_id", "year", "month").is_duplicated().any():
        raise ValueError("Feature data has duplicate region/month rows")
    prepared = []
    for run in (point, quantile):
        saved = pl.read_parquet(run / "predictions.parquet")
        keys = ["nuts_id", "year", "target", "partition"]
        if saved.height != ordered.height or not saved.select(keys).equals(
            ordered.select(keys)
        ):
            raise ValueError(f"Feature row identities/order do not match {run.name}")
        names = json.loads((run / "feature_names.json").read_text())
        model = joblib.load(run / "model.joblib")
        columns = [
            c
            for c in saved.columns
            if c == "prediction" or c.startswith("prediction_q")
        ]
        matrix = (
            ordered.select(names)
            .with_columns(pl.all().cast(pl.Float64).fill_null(float("nan")))
            .to_numpy()
        )
        actual = np.asarray(model.predict(matrix)).reshape(saved.height, len(columns))
        if not np.isfinite(actual).all() or not np.allclose(
            actual, saved.select(columns).to_numpy(), rtol=1e-6, atol=1e-7
        ):
            raise ValueError(
                f"Feature data does not reproduce all predictions for {run.name}"
            )
        prepared.append(
            (run, saved.with_columns(*[ordered[name] for name in DATE_KEYS]))
        )
    explanations = pl.read_parquet(point / "shap_values.parquet")
    identity = ["nuts_id", "year", "partition"]
    if explanations.height != ordered.height or not explanations.select(
        identity
    ).equals(ordered.select(identity)):
        raise ValueError("Point SHAP rows do not match the verified prediction order")
    for run, frame in prepared:
        frame.write_parquet(run / "ui_predictions.parquet")
    explanations.with_columns(*[ordered[name] for name in DATE_KEYS]).write_parquet(
        point / "ui_shap_values.parquet"
    )
    print(
        f"Verified and indexed {ordered.height:,} rows for {point.name} and {quantile.name}"
    )


def main() -> None:
    """Prepare one pair from explicit local input paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("point", type=Path)
    parser.add_argument("quantile", type=Path)
    args = parser.parse_args()
    prepare_pair(args.features, args.point, args.quantile)


if __name__ == "__main__":
    main()
