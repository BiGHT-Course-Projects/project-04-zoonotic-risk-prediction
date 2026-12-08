"""Build evaluation figures and convert them to W&B images."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from numpy.typing import NDArray

import wandb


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
