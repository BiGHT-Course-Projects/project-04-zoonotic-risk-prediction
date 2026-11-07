import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from zoonotic_risk_prediction.modeling.data import (
    TabularDataset,
    load_tabular_dataset,
    to_model_arrays,
)
from zoonotic_risk_prediction.modeling.evaluation import prediction_frame
from zoonotic_risk_prediction.modeling.persistence import (
    save_feature_names,
    save_model,
    save_predictions,
)
from zoonotic_risk_prediction.modeling.pipeline import run_training
from zoonotic_risk_prediction.modeling.splitting import SplitIndices, split_dataset
from zoonotic_risk_prediction.modeling.training import fit_regressor, predict_regressor
from zoonotic_risk_prediction.modeling.weighting import log_count_sample_weights


class _SerializableMeanRegressor:
    fitted_target: np.ndarray | None = None
    fitted_weights: np.ndarray | None = None

    def fit(
        self,
        features: np.ndarray,
        target: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "_SerializableMeanRegressor":
        self.fitted_target = target
        self.fitted_weights = sample_weight
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        assert self.fitted_target is not None
        return np.full(features.shape[0], self.fitted_target.mean())


def test_tabular_dataset_keeps_aligned_parts_and_feature_order() -> None:
    dataset = TabularDataset(
        features=pl.DataFrame({"first": [1.0, 2.0], "second": [3.0, 4.0]}),
        target=pl.Series("target", [0, 1]),
        metadata=pl.DataFrame({"year": [2024, 2025]}),
        feature_names=("first", "second"),
    )

    assert dataset.features.height == dataset.target.len() == dataset.metadata.height


@pytest.mark.parametrize(
    ("features", "target", "metadata", "feature_names", "message"),
    [
        (
            pl.DataFrame({"feature": [1.0]}),
            pl.Series("target", [0, 1]),
            pl.DataFrame({"year": [2024]}),
            ("feature",),
            "same row count",
        ),
        (
            pl.DataFrame({"feature": [1.0]}),
            pl.Series("target", [0]),
            pl.DataFrame({"year": [2024]}),
            ("other",),
            "feature_names",
        ),
    ],
)
def test_tabular_dataset_rejects_invalid_contract(
    features: pl.DataFrame,
    target: pl.Series,
    metadata: pl.DataFrame,
    feature_names: tuple[str, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        TabularDataset(features, target, metadata, feature_names)


def test_load_tabular_dataset_separates_configured_roles(tmp_path) -> None:
    path = tmp_path / "data.parquet"
    pl.DataFrame(
        {
            "nuts_id": ["AA001", "AA002"],
            "year": [2024, 2025],
            "target": [0, 2],
            "feature_a": [1.0, float("nan")],
            "feature_b": [3, 4],
        }
    ).write_parquet(path)

    dataset = load_tabular_dataset(path, "target", ["nuts_id", "year"])

    assert dataset.feature_names == ("feature_a", "feature_b")
    assert dataset.features.columns == ["feature_a", "feature_b"]
    assert dataset.target.name == "target"
    assert dataset.metadata.columns == ["nuts_id", "year"]
    assert dataset.features["feature_a"].is_nan().sum() == 1


@pytest.mark.parametrize(
    ("data", "target_column", "metadata_columns", "message"),
    [
        (
            pl.DataFrame({"target": [1], "feature": [2.0]}),
            "missing",
            [],
            "missing configured columns",
        ),
        (
            pl.DataFrame({"target": [1], "feature": [2.0]}),
            "target",
            ["target"],
            "must not also be metadata",
        ),
        (
            pl.DataFrame({"target": [1], "feature": [2.0]}),
            "target",
            ["feature", "feature"],
            "must not contain duplicates",
        ),
        (
            pl.DataFrame({"target": [1], "label": ["text"]}),
            "target",
            [],
            "Feature columns must be numeric",
        ),
        (
            pl.DataFrame({"target": ["one"], "feature": [2.0]}),
            "target",
            [],
            "Target column must be numeric",
        ),
        (
            pl.DataFrame({"target": [1, None], "feature": [2.0, 3.0]}),
            "target",
            [],
            "must not contain null",
        ),
        (
            pl.DataFrame({"target": [1]}),
            "target",
            [],
            "at least one feature",
        ),
    ],
)
def test_load_tabular_dataset_rejects_invalid_schema(
    tmp_path,
    data: pl.DataFrame,
    target_column: str,
    metadata_columns: list[str],
    message: str,
) -> None:
    path = tmp_path / "data.parquet"
    data.write_parquet(path)

    with pytest.raises(ValueError, match=message):
        load_tabular_dataset(path, target_column, metadata_columns)


def test_load_tabular_dataset_rejects_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="must be a Parquet file"):
        load_tabular_dataset(tmp_path / "missing.parquet", "target", [])


def test_to_model_arrays_preserves_row_and_feature_order() -> None:
    dataset = TabularDataset(
        features=pl.DataFrame(
            {
                "first": [1.0, None, 3.0],
                "second": [10, 20, 30],
            }
        ),
        target=pl.Series("target", [4, 5, 6]),
        metadata=pl.DataFrame({"nuts_id": ["AA001", "AA002", "AA003"]}),
        feature_names=("first", "second"),
    )

    features, target = to_model_arrays(dataset, np.array([2, 1], dtype=np.int64))

    np.testing.assert_allclose(
        features,
        [[3.0, 30.0], [float("nan"), 20.0]],
        equal_nan=True,
    )
    np.testing.assert_array_equal(target, [6.0, 5.0])


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        (np.array([], dtype=np.int64), "non-empty one-dimensional"),
        (np.array([[0]], dtype=np.int64), "non-empty one-dimensional"),
        (np.array([-1], dtype=np.int64), "outside the dataset row range"),
        (np.array([1], dtype=np.int64), "outside the dataset row range"),
    ],
)
def test_to_model_arrays_rejects_invalid_indices(
    indices: np.ndarray, message: str
) -> None:
    dataset = TabularDataset(
        features=pl.DataFrame({"feature": [1.0]}),
        target=pl.Series("target", [0]),
        metadata=pl.DataFrame({"year": [2024]}),
        feature_names=("feature",),
    )

    with pytest.raises(ValueError, match=message):
        to_model_arrays(dataset, indices)


def test_prediction_frame_keeps_metadata_targets_and_partition_labels() -> None:
    dataset = TabularDataset(
        features=pl.DataFrame({"feature": [1.0, 2.0]}),
        target=pl.Series("case_count", [3, 4]),
        metadata=pl.DataFrame({"nuts_id": ["AA001", "AA002"]}),
        feature_names=("feature",),
    )

    result = prediction_frame(
        dataset,
        np.array([1, 0], dtype=np.int64),
        np.array([4.5, 2.5], dtype=np.float64),
        "test",
    )

    assert result.to_dicts() == [
        {"nuts_id": "AA002", "case_count": 4, "prediction": 4.5, "partition": "test"},
        {"nuts_id": "AA001", "case_count": 3, "prediction": 2.5, "partition": "test"},
    ]


@pytest.mark.parametrize(
    ("indices", "predictions", "partition", "message"),
    [
        (
            np.array([0], dtype=np.int64),
            np.array([1.0], dtype=np.float64),
            "",
            "partition name",
        ),
        (
            np.array([0], dtype=np.int64),
            np.array([1.0, 2.0], dtype=np.float64),
            "test",
            "must align",
        ),
        (
            np.array([1], dtype=np.int64),
            np.array([1.0], dtype=np.float64),
            "test",
            "outside the dataset row range",
        ),
    ],
)
def test_prediction_frame_rejects_invalid_inputs(
    indices: np.ndarray, predictions: np.ndarray, partition: str, message: str
) -> None:
    dataset = TabularDataset(
        features=pl.DataFrame({"feature": [1.0]}),
        target=pl.Series("target", [0]),
        metadata=pl.DataFrame({"year": [2024]}),
        feature_names=("feature",),
    )

    with pytest.raises(ValueError, match=message):
        prediction_frame(dataset, indices, predictions, partition)


def test_persistence_saves_model_feature_names_and_predictions(tmp_path: Path) -> None:
    model_path = tmp_path / "nested" / "model.joblib"
    feature_names_path = tmp_path / "feature_names.json"
    predictions_path = tmp_path / "predictions.parquet"
    predictions = pl.DataFrame(
        {
            "nuts_id": ["AA001"],
            "target": [2],
            "prediction": [1.5],
            "partition": ["test"],
        }
    )

    save_model({"fitted": True}, model_path)
    save_feature_names(("first", "second"), feature_names_path)
    save_predictions(predictions, predictions_path)

    assert joblib.load(model_path) == {"fitted": True}
    assert json.loads(feature_names_path.read_text(encoding="utf-8")) == [
        "first",
        "second",
    ]
    assert pl.read_parquet(predictions_path).equals(predictions)


@pytest.mark.parametrize(
    "filename", ["model.joblib", "feature_names.json", "predictions.parquet"]
)
def test_persistence_refuses_to_replace_existing_artifacts(
    tmp_path: Path, filename: str
) -> None:
    path = tmp_path / filename
    path.touch()

    with pytest.raises(FileExistsError, match="already exists"):
        if filename == "model.joblib":
            save_model({}, path)
        elif filename == "feature_names.json":
            save_feature_names([], path)
        else:
            save_predictions(pl.DataFrame({"prediction": [1.0]}), path)


def test_run_training_orchestrates_a_configured_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = tmp_path / "input.parquet"
    pl.DataFrame(
        {
            "nuts_id": ["AA001", "AA002", "AA003"],
            "year": [2023, 2024, 2025],
            "target": [0, 1, 2],
            "feature": [1.0, 2.0, 3.0],
        }
    ).write_parquet(input_path)

    class FixedSplitter:
        def split(self, dataset: TabularDataset) -> SplitIndices:
            return SplitIndices(
                train=np.array([0, 1], dtype=np.int64),
                test=np.array([2], dtype=np.int64),
            )

    splitter = FixedSplitter()
    model = _SerializableMeanRegressor()

    def instantiate(config):
        return splitter if config.kind == "split" else model

    monkeypatch.setattr(
        "zoonotic_risk_prediction.modeling.pipeline.instantiate", instantiate
    )
    output_dir = tmp_path / "outputs" / "run"
    config = OmegaConf.create(
        {
            "data": {
                "input_path": str(input_path),
                "target_column": "target",
                "metadata_columns": ["nuts_id", "year"],
            },
            "split": {"kind": "split"},
            "model": {"kind": "model"},
            "training": {"weighting": {"enabled": True, "alpha": 1.0}},
            "output_dir": str(output_dir),
        }
    )

    assert run_training(config) == output_dir
    assert model.fitted_weights is not None
    np.testing.assert_allclose(model.fitted_weights, [1.0, 1 + np.log(2)])
    restored_model = joblib.load(output_dir / "model.joblib")
    assert isinstance(restored_model, _SerializableMeanRegressor)
    np.testing.assert_array_equal(restored_model.fitted_target, [0.0, 1.0])
    assert json.loads((output_dir / "feature_names.json").read_text()) == ["feature"]
    assert pl.read_parquet(output_dir / "predictions.parquet").to_dicts() == [
        {
            "nuts_id": "AA001",
            "year": 2023,
            "target": 0,
            "prediction": 0.5,
            "partition": "train",
        },
        {
            "nuts_id": "AA002",
            "year": 2024,
            "target": 1,
            "prediction": 0.5,
            "partition": "train",
        },
        {
            "nuts_id": "AA003",
            "year": 2025,
            "target": 2,
            "prediction": 0.5,
            "partition": "test",
        },
    ]


@pytest.mark.parametrize("missing_section", ["split", "model"])
def test_run_training_requires_a_split_and_model(
    missing_section: str, tmp_path: Path
) -> None:
    config = OmegaConf.create(
        {
            "data": {},
            "training": {},
            "output_dir": str(tmp_path),
        }
    )
    if missing_section == "split":
        config.model = {}
    else:
        config.split = {}

    with pytest.raises(ValueError, match=f"A {missing_section} configuration"):
        run_training(config)


def test_split_indices_accept_required_train_and_test_partitions() -> None:
    split = SplitIndices(
        train=np.array([0, 2], dtype=np.int64),
        test=np.array([1], dtype=np.int64),
    )

    split.validate(row_count=3)


def test_split_indices_accept_optional_validation_partition() -> None:
    split = SplitIndices(
        train=np.array([0], dtype=np.int64),
        validation=np.array([1], dtype=np.int64),
        test=np.array([2], dtype=np.int64),
    )

    split.validate(row_count=3)


@pytest.mark.parametrize(
    ("split", "row_count", "message"),
    [
        (
            SplitIndices(
                train=np.array([0], dtype=np.int64),
                test=np.array([], dtype=np.int64),
            ),
            1,
            "test indices must not be empty",
        ),
        (
            SplitIndices(
                train=np.array([0], dtype=np.int64),
                test=np.array([0], dtype=np.int64),
            ),
            1,
            "must not overlap",
        ),
        (
            SplitIndices(
                train=np.array([0, 0], dtype=np.int64),
                test=np.array([1], dtype=np.int64),
            ),
            2,
            "must not overlap",
        ),
        (
            SplitIndices(
                train=np.array([0], dtype=np.int64),
                test=np.array([2], dtype=np.int64),
            ),
            2,
            "outside the dataset row range",
        ),
        (
            SplitIndices(
                train=np.array([[0]], dtype=np.int64),
                test=np.array([1], dtype=np.int64),
            ),
            2,
            "one-dimensional",
        ),
    ],
)
def test_split_indices_reject_invalid_partitions(
    split: SplitIndices, row_count: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        split.validate(row_count)


def test_split_dataset_passes_the_complete_dataset_to_the_splitter() -> None:
    dataset = TabularDataset(
        features=pl.DataFrame({"feature": [1.0, 2.0, 3.0]}),
        target=pl.Series("target", [0, 1, 2]),
        metadata=pl.DataFrame({"year": [2023, 2024, 2025]}),
        feature_names=("feature",),
    )

    class FixedSplitter:
        received: TabularDataset | None = None

        def split(self, dataset: TabularDataset) -> SplitIndices:
            self.received = dataset
            return SplitIndices(
                train=np.array([0, 1], dtype=np.int64),
                test=np.array([2], dtype=np.int64),
            )

    splitter = FixedSplitter()
    split = split_dataset(dataset, splitter)

    assert splitter.received is dataset
    assert split.train.tolist() == [0, 1]
    assert split.test.tolist() == [2]


def test_split_dataset_rejects_invalid_splitter_output() -> None:
    dataset = TabularDataset(
        features=pl.DataFrame({"feature": [1.0, 2.0]}),
        target=pl.Series("target", [0, 1]),
        metadata=pl.DataFrame({"year": [2024, 2025]}),
        feature_names=("feature",),
    )

    class OverlappingSplitter:
        def split(self, dataset: TabularDataset) -> SplitIndices:
            return SplitIndices(
                train=np.array([0], dtype=np.int64),
                test=np.array([0], dtype=np.int64),
            )

    with pytest.raises(ValueError, match="must not overlap"):
        split_dataset(dataset, OverlappingSplitter())


def test_log_count_sample_weights_increases_with_case_count() -> None:
    target = np.array([0.0, 1.0, 3.0], dtype=np.float64)

    weights = log_count_sample_weights(target, alpha=2.0)

    np.testing.assert_allclose(weights, [1.0, 1 + 2 * np.log(2), 1 + 2 * np.log(4)])


@pytest.mark.parametrize(
    ("target", "alpha", "message"),
    [
        (
            np.array([[0.0]], dtype=np.float64),
            1.0,
            "one-dimensional",
        ),
        (
            np.array([], dtype=np.float64),
            1.0,
            "must not be empty",
        ),
        (
            np.array([float("nan")], dtype=np.float64),
            1.0,
            "must be finite",
        ),
        (
            np.array([-1.0], dtype=np.float64),
            1.0,
            "must be non-negative",
        ),
        (
            np.array([1.0], dtype=np.float64),
            -1.0,
            "alpha must be finite and non-negative",
        ),
    ],
)
def test_log_count_sample_weights_rejects_invalid_inputs(
    target: np.ndarray, alpha: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        log_count_sample_weights(target, alpha)


def test_fit_regressor_supports_unweighted_and_weighted_models() -> None:
    class RecordingRegressor:
        received_weights: np.ndarray | None = None

        def fit(
            self,
            features: np.ndarray,
            target: np.ndarray,
            sample_weight: np.ndarray | None = None,
        ) -> "RecordingRegressor":
            self.received_weights = sample_weight
            return self

        def predict(self, features: np.ndarray) -> np.ndarray:
            return np.full(features.shape[0], 2.0)

    features = np.array([[1.0], [2.0]], dtype=np.float64)
    target = np.array([0.0, 1.0], dtype=np.float64)
    weights = np.array([1.0, 2.0], dtype=np.float64)

    model = RecordingRegressor()
    assert fit_regressor(model, features, target) is model
    assert model.received_weights is None
    assert fit_regressor(model, features, target, weights) is model
    np.testing.assert_array_equal(model.received_weights, weights)
    np.testing.assert_array_equal(predict_regressor(model, features), [2.0, 2.0])


def test_fit_regressor_rejects_weights_for_an_unsupported_model() -> None:
    class UnweightedRegressor:
        def fit(
            self, features: np.ndarray, target: np.ndarray
        ) -> "UnweightedRegressor":
            return self

        def predict(self, features: np.ndarray) -> np.ndarray:
            return np.zeros(features.shape[0])

    with pytest.raises(TypeError, match="sample_weight"):
        fit_regressor(
            UnweightedRegressor(),
            np.array([[1.0]], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
        )


@pytest.mark.parametrize(
    ("features", "target", "weights", "message"),
    [
        (
            np.array([1.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            None,
            "features must be two-dimensional",
        ),
        (
            np.array([[1.0]], dtype=np.float64),
            np.array([[0.0]], dtype=np.float64),
            None,
            "targets must be one-dimensional",
        ),
        (
            np.array([[1.0]], dtype=np.float64),
            np.array([0.0, 1.0], dtype=np.float64),
            None,
            "same row count",
        ),
        (
            np.array([[1.0]], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([[1.0]], dtype=np.float64),
            "Sample weights must be one-dimensional",
        ),
    ],
)
def test_fit_regressor_rejects_invalid_arrays(
    features: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray | None,
    message: str,
) -> None:
    class RegressorForValidation:
        def fit(
            self, features: np.ndarray, target: np.ndarray
        ) -> "RegressorForValidation":
            return self

        def predict(self, features: np.ndarray) -> np.ndarray:
            return np.zeros(features.shape[0])

    with pytest.raises(ValueError, match=message):
        fit_regressor(RegressorForValidation(), features, target, weights)


def test_predict_regressor_rejects_wrong_prediction_length() -> None:
    class WrongLengthRegressor:
        def fit(
            self, features: np.ndarray, target: np.ndarray
        ) -> "WrongLengthRegressor":
            return self

        def predict(self, features: np.ndarray) -> np.ndarray:
            return np.array([0.0])

    with pytest.raises(ValueError, match="same row count"):
        predict_regressor(
            WrongLengthRegressor(), np.array([[1.0], [2.0]], dtype=np.float64)
        )
