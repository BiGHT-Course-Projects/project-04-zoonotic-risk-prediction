"""Build evaluation figures and convert them to W&B images."""

import numpy as np
import wandb
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from numpy.typing import NDArray

from zoonotic_risk_prediction.modeling.evaluation import (
    RISK_LABELS,
    RISK_NAMES,
    count_metrics,
    risk_bins,
)


def wandb_image(figure: Figure) -> wandb.Image:
    """Convert a figure to a W&B image and release its resources."""
    try:
        return wandb.Image(figure)
    finally:
        plt.close(figure)


def metrics_overview(
    partitions: dict[str, dict[str, float | int]],
) -> Figure:
    """Show final metrics side by side for each available partition."""
    labels = {
        "mae": "MAE",
        "rmse": "RMSE",
        "bias": "Bias",
        "r2": "R²",
        "nonzero_mae": "Nonzero MAE",
        "count": "Count",
        "nonzero_count": "Nonzero count",
    }
    fig = Figure(figsize=(7, 3.8), dpi=150, layout="constrained")
    ax = fig.subplots()
    ax.axis("off")
    ax.set_title("Evaluation metrics", loc="left", fontweight="bold")
    rows = []
    for key, label in labels.items():
        values = []
        for metrics in partitions.values():
            value = metrics.get(key)
            values.append("—" if value is None else f"{value:,.4g}")
        rows.append([label, *values])
    table = ax.table(
        cellText=rows,
        colLabels=["Metric", *[name.capitalize() for name in partitions]],
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    return fig


def actual_vs_predicted(
    actual: NDArray[np.float64], predicted: NDArray[np.float64]
) -> Figure:
    """Compare observed and predicted counts across country-months."""
    fig = Figure(figsize=(6, 6), dpi=150, layout="constrained")
    ax = fig.subplots()

    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.scatter(
        actual, predicted, s=16, color="#2563A6", alpha=0.35, linewidths=0, zorder=3
    )

    low = min(ax.get_xlim()[0], ax.get_ylim()[0])
    high = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot(
        [low, high],
        [low, high],
        "--",
        color="#64748B",
        linewidth=1,
        label="Observed = predicted",
    )

    ax.set(
        xlim=(low, high),
        ylim=(low, high),
        xlabel="Observed cases",
        ylabel="Predicted cases",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Observed vs. predicted cases", loc="left", fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(color="#E2E8F0", linewidth=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    return fig


def residuals_vs_actual(
    actual: NDArray[np.float64], predicted: NDArray[np.float64]
) -> Figure:
    """Plot prediction errors by observed case count."""
    fig = Figure(figsize=(7, 5), dpi=150, layout="constrained")
    ax = fig.subplots()

    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=5)
    ax.scatter(
        actual,
        predicted - actual,
        s=16,
        color="#2563A6",
        alpha=0.35,
        linewidths=0,
        zorder=3,
    )
    ax.axhline(0, color="#64748B", linestyle="--", linewidth=1)

    # Center zero so equally large errors take up equal space.
    limit = max(abs(low) for low in ax.get_ylim())
    ax.set(
        ylim=(-limit, limit),
        xlabel="Observed cases",
        ylabel="Prediction error (predicted − observed)",
    )
    ax.set_title("Prediction error by observed count", loc="left", fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(color="#E2E8F0", linewidth=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def risk_confusion(
    actual: NDArray[np.float64],
    predicted: NDArray[np.float64],
    *,
    metrics: dict[str, float | int] | None = None,
) -> Figure:
    """Plot risk confusion and overall and per-bin metrics in one figure."""
    metrics = count_metrics(actual, predicted) if metrics is None else metrics
    observed_bins, predicted_bins = risk_bins(actual), risk_bins(predicted)
    n_bins = len(RISK_LABELS)
    counts = np.zeros((n_bins, n_bins), dtype=int)
    np.add.at(counts, (observed_bins, predicted_bins), 1)
    totals = counts.sum(axis=1, keepdims=True)
    percentages = np.divide(
        counts * 100.0,
        totals,
        out=np.zeros_like(counts, dtype=float),
        where=totals != 0,
    )
    fig = Figure(figsize=(12, 12), dpi=150, layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=[3.8, 1.8, 2.8])
    ax = fig.add_subplot(grid[0])
    image = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
    for row in range(n_bins):
        for col in range(n_bins):
            text = (
                f"{counts[row, col]:,}\n({percentages[row, col]:.1f}%)"
                if totals[row, 0]
                else "—"
            )
            ax.text(
                col,
                row,
                text,
                ha="center",
                va="center",
                color="white" if percentages[row, col] > 55 else "black",
            )
    ax.set_xticks(range(n_bins), RISK_LABELS)
    ax.set_yticks(range(n_bins), RISK_LABELS)
    ax.set(
        xlabel="Predicted cases",
        ylabel="Observed cases",
        title="Risk bins: counts and row percentages",
    )
    fig.colorbar(image, ax=ax, label="% of observed bin")

    def formatted(key: str) -> str:
        value = metrics.get(key)
        return (
            "—"
            if value is None
            else f"{value:,.3f}"
            if isinstance(value, float)
            else f"{value:,}"
        )

    overall_ax = fig.add_subplot(grid[1])
    overall_ax.axis("off")
    overall_ax.set_title("Overall performance", loc="left", fontweight="bold")
    overall = [
        ("Rows", "count"),
        ("Positive rows", "nonzero_count"),
        ("MAE", "mae"),
        ("RMSE", "rmse"),
        ("Bias", "bias"),
        ("R²", "r2"),
        ("Nonzero MAE", "nonzero_mae"),
        ("Weighted MAE", "weighted_mae"),
        ("Weighted RMSE", "weighted_rmse"),
        ("Risk-bin accuracy", "risk_bin_accuracy"),
    ]
    overall_table = overall_ax.table(
        cellText=[
            [label for label, _ in overall],
            [formatted(key) for _, key in overall],
        ],
        cellLoc="center",
        rowLabels=["Metric", "Value"],
        loc="center",
    )
    overall_table.auto_set_font_size(False)
    overall_table.set_fontsize(8)
    overall_table.scale(1, 1.5)

    bins_ax = fig.add_subplot(grid[2])
    bins_ax.axis("off")
    bins_ax.set_title("Performance by observed risk bin", loc="left", fontweight="bold")
    fields = [
        ("Rows", "count"),
        ("MAE", "mae"),
        ("RMSE", "rmse"),
        ("Bias", "bias"),
        ("R²", "r2"),
        ("Positive rows", "nonzero_count"),
        ("Nonzero MAE", "nonzero_mae"),
        ("Bin accuracy", "accuracy"),
    ]
    bin_table = bins_ax.table(
        cellText=[
            [formatted(f"bin_{name}_{key}") for _, key in fields] for name in RISK_NAMES
        ],
        rowLabels=RISK_LABELS,
        colLabels=[label for label, _ in fields],
        cellLoc="center",
        loc="center",
    )
    bin_table.auto_set_font_size(False)
    bin_table.set_fontsize(9)
    bin_table.scale(1, 1.5)
    return fig


def monthly_predictions(months, actual, predicted, country: str) -> Figure:
    """Plot observed and predicted counts by target month for one country."""
    months = np.asarray(months, dtype="datetime64[M]")
    order = np.argsort(months)

    fig = Figure(figsize=(9, 4), layout="tight")
    ax = fig.subplots()
    ax.plot(months[order], np.asarray(actual)[order], "o-", label="Observed")
    ax.plot(months[order], np.asarray(predicted)[order], "o-", label="Predicted")
    ax.set(xlabel="Target month", ylabel="Case count", title=country)
    ax.legend()
    return fig
