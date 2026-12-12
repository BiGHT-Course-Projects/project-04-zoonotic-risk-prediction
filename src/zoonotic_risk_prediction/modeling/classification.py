"""Train and save an XGBoost classifier using configured count bins."""

from pathlib import Path

import numpy as np
import polars as pl
from xgboost import XGBClassifier

from zoonotic_risk_prediction.modeling.bins import CountBins
from zoonotic_risk_prediction.modeling.data import TabularDataset, to_model_arrays
from zoonotic_risk_prediction.modeling.persistence import (
    save_class_mapping,
    save_feature_names,
    save_model,
    save_predictions,
)
from zoonotic_risk_prediction.modeling.splitting import SplitIndices


def train_classifier(
    dataset: TabularDataset,
    split: SplitIndices,
    model: XGBClassifier,
    bins: CountBins,
    output_dir: Path,
) -> Path:
    """Fit the classifier and save counts, class labels, and probabilities."""
    columns = ["true_class", "predicted_class", "partition"] + [
        f"probability_class_{i}" for i in range(len(bins.labels))
    ]
    input_columns = {*dataset.metadata.columns, dataset.target.name}
    if overlap := input_columns.intersection(columns):
        raise ValueError(
            f"Classification output columns conflict with input: {sorted(overlap)}"
        )

    train_features, train_counts = to_model_arrays(dataset, split.train)
    train_classes = bins.transform(train_counts)
    class_counts = np.bincount(train_classes, minlength=len(bins.labels))
    missing = [
        f"{i} ({label})" for i, label in enumerate(bins.labels) if class_counts[i] == 0
    ]
    if missing:
        raise ValueError(
            f"Training partition has no observations for classes: {', '.join(missing)}; "
            f"class counts: {class_counts.tolist()}"
        )

    model.fit(train_features, train_classes)
    if not np.array_equal(model.classes_, np.arange(len(bins.labels))):
        raise ValueError("Classifier class IDs do not match the configured bins")

    partitions = [("train", split.train), ("test", split.test)]
    if split.validation is not None:
        partitions.append(("validation", split.validation))
    frames: list[pl.DataFrame] = []
    for partition, indices in partitions:
        features, counts = to_model_arrays(dataset, indices)
        probabilities = np.asarray(model.predict_proba(features), dtype=np.float64)
        if (
            probabilities.shape != (len(indices), len(bins.labels))
            or not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1.0)
        ):
            raise ValueError(
                "Classifier probabilities must align with configured classes"
            )
        predictions = np.argmax(probabilities, axis=1)
        frames.append(
            dataset.metadata.gather(indices).with_columns(
                dataset.target.gather(indices),
                pl.Series("true_class", bins.transform(counts)),
                pl.Series("predicted_class", predictions),
                *[
                    pl.Series(f"probability_class_{i}", probabilities[:, i])
                    for i in range(len(bins.labels))
                ],
                pl.lit(partition).alias("partition"),
            )
        )

    save_model(model, output_dir / "model.joblib")
    save_feature_names(dataset.feature_names, output_dir / "feature_names.json")
    save_class_mapping(bins.to_dict(), output_dir / "class_mapping.json")
    save_predictions(pl.concat(frames), output_dir / "predictions.parquet")
    return output_dir
