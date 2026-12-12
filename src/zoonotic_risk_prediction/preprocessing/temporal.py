"""Shared month-key alignment for monthly feature tables."""

import polars as pl


def shift_months(frame: pl.DataFrame, months: int) -> pl.DataFrame:
    """Shift year/month keys by calendar months, including across years."""
    return (
        frame.with_columns(
            (pl.col("year") * 12 + pl.col("month") - 1 + months).alias("_month")
        )
        .with_columns(
            (pl.col("_month") // 12).alias("year"),
            (pl.col("_month") % 12 + 1).alias("month"),
        )
        .drop("_month")
    )
