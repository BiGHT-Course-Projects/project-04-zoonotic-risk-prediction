"""Train and save an XGBoost classifier using configured count bins."""

from pathlib import Path

import numpy as np
import polars as pl
import wandb
from matplotlib.figure import Figure
from wandb.sdk.wandb_run import Run
from xgboost import XGBClassifier

from zoonotic_risk_prediction.modeling.bins import CountBins
from zoonotic_risk_prediction.modeling.classification_evaluation import (
    classification_confusion,
    classification_metrics,
)
from zoonotic_risk_prediction.modeling.data import TabularDataset, to_model_arrays
from zoonotic_risk_prediction.modeling.persistence import (
    save_class_mapping,
    save_feature_names,
    save_metrics,
    save_model,
    save_predictions,
)
from zoonotic_risk_prediction.modeling.splitting import SplitIndices
from zoonotic_risk_prediction.modeling.visualization import wandb_image
from zoonotic_risk_prediction.modeling.weighting import log_count_sample_weights
from zoonotic_risk_prediction.modeling.xgboost_explanations import (
    explain_xgboost,
    native_importance,
)


def train_classifier(
    dataset: TabularDataset,
    split: SplitIndices,
    model: XGBClassifier,
    bins: CountBins,
    output_dir: Path,
    *,
    weighting_method: str = "none",
    weighting_alpha: float = 1.0,
    run: Run | None = None,
) -> Path:
    """Fit, evaluate, explain and save a classifier and its predictions."""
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

    if weighting_method == "none":
        weights = None
    elif weighting_method == "balanced":
        weights = len(train_classes) / (len(bins.labels) * class_counts[train_classes])
    elif weighting_method == "count":
        weights = log_count_sample_weights(train_counts, weighting_alpha)
    else:
        raise ValueError(f"Unknown classification weighting method: {weighting_method}")
    model.fit(train_features, train_classes, sample_weight=weights)
    if not np.array_equal(model.classes_, np.arange(len(bins.labels))):
        raise ValueError("Classifier class IDs do not match the configured bins")

    partitions = [("train", split.train), ("test", split.test)]
    if split.validation is not None:
        partitions.append(("validation", split.validation))
    frames: list[pl.DataFrame] = []
    explanations: list[pl.DataFrame] = []
    metrics: dict[str, dict[str, float | int]] = {}
    confusions: list[pl.DataFrame] = []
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
        # Float32 XGBoost output can differ slightly from one after conversion.
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        predictions = np.argmax(probabilities, axis=1)
        actual = bins.transform(counts)
        metrics[partition] = classification_metrics(
            actual, predictions, probabilities, bins
        )
        confusions.append(
            classification_confusion(actual, predictions, bins).with_columns(
                pl.lit(partition).alias("partition")
            )
        )
        # Binary XGBoost has one margin for class 1; multiclass has one per class.
        outputs = (
            ["class_1"]
            if len(bins.labels) == 2
            else [f"class_{i}" for i in range(len(bins.labels))]
        )
        explanations.append(
            explain_xgboost(
                model,
                features,
                dataset.feature_names,
                dataset.metadata.gather(indices),
                partition,
                outputs,
            )
        )
        frames.append(
            dataset.metadata.gather(indices).with_columns(
                dataset.target.gather(indices),
                pl.Series("true_class", actual),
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
    save_metrics(metrics, output_dir / "metrics.json")
    save_predictions(pl.concat(confusions), output_dir / "confusion_matrices.parquet")
    save_predictions(
        native_importance(model, dataset.feature_names),
        output_dir / "feature_importance.parquet",
    )
    contributions = pl.concat(explanations)
    save_predictions(contributions, output_dir / "shap_values.parquet")
    # Aggregate each feature without expanding all observations into a huge long table.
    flat = contributions.unnest("contributions")
    summaries = []
    for feature in dataset.feature_names:
        summaries.append(
            flat.group_by("partition", "prediction_output")
            .agg(
                pl.col(feature).abs().mean().alias("mean_abs_shap"),
                pl.col(feature).mean().alias("mean_shap"),
            )
            .with_columns(pl.lit(feature).alias("feature"))
        )
    save_predictions(
        pl.concat(summaries).sort(
            "partition",
            "prediction_output",
            "mean_abs_shap",
            descending=[False, False, True],
        ),
        output_dir / "shap_importance.parquet",
    )
    if run is not None:
        plot_partition = "validation" if "validation" in metrics else "test"
        selected = next(
            frame for frame in confusions if frame["partition"][0] == plot_partition
        )
        table = wandb.Table(
            dataframe=pl.DataFrame(
                [{"partition": k, **v} for k, v in metrics.items()],
                infer_schema_length=None,
            ).to_pandas()
        )
        run.log(
            {
                "metrics": table,
                f"{plot_partition}/risk_confusion": wandb_image(
                    _confusion_figure(selected, bins)
                ),
            }
        )
    return output_dir


def _confusion_figure(confusion: pl.DataFrame, bins: CountBins) -> Figure:
    """Plot counts and row percentages for the configured classes."""
    size = len(bins.labels)
    counts = confusion["count"].to_numpy().reshape(size, size)
    fractions = confusion["row_fraction"].fill_null(0).to_numpy().reshape(size, size)
    fig = Figure(figsize=(max(6, size), max(5, size)), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(fractions * 100, cmap="Blues", vmin=0, vmax=100)
    totals = counts.sum(axis=1)
    for i in range(size):
        for j in range(size):
            text = f"{counts[i, j]}\n({fractions[i, j]:.1%})" if totals[i] else "—"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if fractions[i, j] > 0.55 else "black",
            )
    ax.set_xticks(range(size), bins.labels)
    ax.set_yticks(range(size), bins.labels)
    ax.set(
        xlabel="Predicted class", ylabel="Observed class", title="Risk classification"
    )
    fig.colorbar(image, ax=ax, label="% of observed class")
    return fig
