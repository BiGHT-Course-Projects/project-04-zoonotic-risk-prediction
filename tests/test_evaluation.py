import numpy as np
import pytest
import wandb

from zoonotic_risk_prediction.modeling.evaluation import (
    count_metrics,
    regression_metrics,
    risk_bins,
)
from zoonotic_risk_prediction.modeling.visualization import (
    actual_vs_predicted,
    metrics_overview,
    monthly_predictions,
    residuals_vs_actual,
    risk_confusion,
    wandb_image,
)


def test_regression_metrics() -> None:
    metrics = regression_metrics(np.array([0.0, 2.0, 4.0]), np.array([1.0, 1.0, 2.0]))
    assert metrics == pytest.approx(
        {
            "mae": 4 / 3,
            "rmse": np.sqrt(2),
            "bias": -2 / 3,
            "count": 3,
            "nonzero_count": 2,
            "nonzero_mae": 1.5,
            "r2": 0.25,
        }
    )


@pytest.mark.parametrize("actual", [np.array([0.0]), np.array([0.0, 0.0])])
def test_undefined_metrics_are_omitted(actual: np.ndarray) -> None:
    metrics = regression_metrics(actual, np.ones_like(actual))
    assert metrics["nonzero_count"] == 0
    assert "nonzero_mae" not in metrics
    assert "r2" not in metrics


def test_weighted_and_binned_metrics() -> None:
    actual = np.array([0.0, 1.0, 5.0, 10.0, 20.0])
    predicted = np.array([-1.0, 5.0, 4.9, 20.0, 20.0])
    metrics = count_metrics(actual, predicted, power=1)
    weights = 1 + actual
    errors = predicted - actual
    assert metrics["weighted_mae"] == pytest.approx(
        np.average(abs(errors), weights=weights)
    )
    assert metrics["weighted_rmse"] == pytest.approx(
        np.sqrt(np.average(errors**2, weights=weights))
    )
    assert metrics["risk_bin_accuracy"] == pytest.approx(2 / 5)
    for name in ("0_1", "1_5", "5_10", "10_20", "20_plus"):
        assert metrics[f"bin_{name}_count"] == 1
    assert metrics["bin_5_10_mae"] == pytest.approx(0.1)
    np.testing.assert_array_equal(risk_bins(predicted), [0, 2, 1, 4, 4])
    assert isinstance(wandb_image(risk_confusion(actual, predicted)), wandb.Image)


def test_empty_bin_and_invalid_weight_power() -> None:
    metrics = count_metrics(np.array([0.0]), np.array([0.0]))
    assert metrics["bin_20_plus_count"] == 0
    assert "bin_20_plus_mae" not in metrics
    with pytest.raises(ValueError, match="power"):
        count_metrics(np.array([1.0]), np.array([1.0]), power=-1)


def test_risk_confusion_contains_metric_tables() -> None:
    actual = np.array([0.0, 6.0, 16.0])
    predicted = np.array([1.0, 7.0, 20.0])
    metrics = count_metrics(actual, predicted, power=2)
    figure = risk_confusion(actual, predicted, metrics=metrics)
    assert len(figure.axes) == 4  # Heatmap, colorbar, and two tables.
    overall = figure.axes[2].tables[0].get_celld()
    bins = figure.axes[3].tables[0].get_celld()
    assert overall[1, 7].get_text().get_text() == f"{metrics['weighted_mae']:.3f}"
    assert [bins[row, -1].get_text().get_text() for row in range(1, 6)] == [
        "[0, 1)",
        "[1, 5)",
        "[5, 10)",
        "[10, 20)",
        "20+",
    ]


@pytest.mark.parametrize(
    ("actual", "predicted"),
    [
        (np.array([]), np.array([])),
        (np.array([1.0]), np.array([1.0, 2.0])),
        (np.array([[1.0]]), np.array([[1.0]])),
        (np.array([np.nan]), np.array([1.0])),
        (np.array([1.0]), np.array([np.inf])),
    ],
)
def test_invalid_metric_inputs(actual: np.ndarray, predicted: np.ndarray) -> None:
    with pytest.raises(ValueError):
        regression_metrics(actual, predicted)


def test_evaluation_plots_show_expected_values() -> None:
    actual = np.array([0.0, 2.0])
    predicted = np.array([1.0, 1.0])
    comparison = actual_vs_predicted(actual, predicted)
    residuals = residuals_vs_actual(actual, predicted)
    np.testing.assert_allclose(
        np.asarray(comparison.axes[0].collections[0].get_offsets(), dtype=float),
        [[0, 1], [2, 1]],
    )
    np.testing.assert_allclose(
        np.asarray(residuals.axes[0].collections[0].get_offsets(), dtype=float),
        [[0, 1], [2, -1]],
    )
    assert isinstance(wandb_image(comparison), wandb.Image)
    assert isinstance(wandb_image(residuals), wandb.Image)


def test_monthly_plot_sorts_dates_and_converts_to_wandb() -> None:
    fig = monthly_predictions(["2024-02", "2024-01"], [2, 1], [4, 3], "FR")
    np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), [1, 2])
    np.testing.assert_array_equal(fig.axes[0].lines[1].get_ydata(), [3, 4])
    assert isinstance(wandb_image(fig), wandb.Image)


def test_metrics_overview_contains_partitions_and_missing_values() -> None:
    fig = metrics_overview({"train": {"mae": 1.0}, "test": {"mae": 2.0}})
    cells = fig.axes[0].tables[0].get_celld()
    assert cells[0, 1].get_text().get_text() == "Train"
    assert cells[0, 2].get_text().get_text() == "Test"
    assert cells[1, 1].get_text().get_text() == "1"
    assert cells[1, 2].get_text().get_text() == "2"
    assert cells[2, 1].get_text().get_text() == "—"
    assert isinstance(wandb_image(fig), wandb.Image)
