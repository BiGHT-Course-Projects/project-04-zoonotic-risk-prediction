"""Save model-training artifacts in portable, inspectable file formats."""

import json
from collections.abc import Collection
from pathlib import Path

import joblib
import polars as pl


def _prepare_output_path(path: Path) -> None:
    """Create a parent directory and prevent accidental artifact replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Training artifact already exists: {path}")


def save_model(model: object, path: Path) -> None:
    """Serialize a fitted model with joblib without replacing an existing artifact."""
    _prepare_output_path(path)
    joblib.dump(model, path)


def save_feature_names(feature_names: Collection[str], path: Path) -> None:
    """Save model feature names in their required input order as JSON."""
    _prepare_output_path(path)
    path.write_text(json.dumps(list(feature_names), indent=2) + "\n", encoding="utf-8")


def save_class_mapping(mapping: dict[str, list[int] | list[str]], path: Path) -> None:
    """Save classification boundaries and labels without replacing an artifact."""
    _prepare_output_path(path)
    path.write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def save_metrics(metrics: dict[str, dict[str, float | int]], path: Path) -> None:
    """Save partition-level metrics as JSON without replacing an existing file."""
    _prepare_output_path(path)
    path.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def save_predictions(predictions: pl.DataFrame, path: Path) -> None:
    """Save row-level targets, predictions, metadata, and partition labels as Parquet."""
    _prepare_output_path(path)
    predictions.write_parquet(path)
