from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from zoonotic_risk_prediction.geo import nuts3
from zoonotic_risk_prediction.preprocessing import targets
from zoonotic_risk_prediction.preprocessing.combine import combine_features


def test_resolve_historical_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nuts3, "_load_nuts3_ids", lambda: ("FR001", "FR002"))
    monkeypatch.setattr(
        nuts3,
        "load_matrix",
        lambda edition: pd.DataFrame(
            {f"code_v{edition}": ["OLD", "SPLIT", "AMBIGUOUS"]}
        ),
    )

    def convert(code: str, value: int, edition: int) -> list:
        if code == "SPLIT":
            return [["FR001", 0.5, None], ["FR002", 0.5, None]]
        destination = "FR002" if code == "AMBIGUOUS" and edition == 2016 else "FR001"
        return [[destination, value, None]]

    monkeypatch.setattr(nuts3, "convert_row_to_2021_nuts_version", convert)
    nuts3.resolve_nuts3_2021.cache_clear()
    try:
        assert nuts3.resolve_nuts3_2021("FR001") == "FR001"
        assert nuts3.resolve_nuts3_2021("OLD") == "FR001"
        assert nuts3.resolve_nuts3_2021("SPLIT") is None
        assert nuts3.resolve_nuts3_2021("AMBIGUOUS") is None
        assert nuts3.resolve_nuts3_2021("UNKNOWN") is None
    finally:
        nuts3.resolve_nuts3_2021.cache_clear()


def test_target_month_and_origin_lags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    source = tmp_path / "targets.csv"
    pl.DataFrame(
        {
            "ReportingCountry": ["FR", "FR", "FR", "FR", "XK"],
            "PlaceOfInfection": ["FR001", "OLD", "FR001", "UNK", "XK001"],
            "ReportYear": [2010, 2011, 2012, 2012, 2012],
            "ReportMonth": [12, 12, 1, 1, 1],
            "NumberOfCases": ["5", "<5", "7", "8", "9"],
        }
    ).write_csv(source)
    monkeypatch.setattr(targets, "_load_nuts3_ids", lambda: ("FR001", "FR002", "CH001"))
    monkeypatch.setattr(
        targets,
        "resolve_nuts3_2021",
        lambda code: {"FR001": "FR001", "OLD": "FR001"}.get(code),
    )
    result = targets.preprocess_targets(source, 2012, 3, 1, 0)
    assert result.height == 2 * 3 * 12
    row = result.filter(
        (pl.col("nuts_id") == "FR001")
        & (pl.col("year") == 2012)
        & (pl.col("month") == 1)
    ).row(0, named=True)
    assert row["target"] == 7
    assert row["current_human_count"] in (2, 3)
    assert row["human_count_lag_12"] == 0
    assert "unresolved" in caplog.text
    assert result.equals(targets.preprocess_targets(source, 2012, 3, 1, 0))
    february = result.filter(
        (pl.col("nuts_id") == "FR001")
        & (pl.col("year") == 2012)
        & (pl.col("month") == 2)
    ).row(0, named=True)
    assert february["target"] is None
    assert february["current_human_count"] == 7
    two_months = targets.preprocess_targets(source, 2012, 1, 2, 0, feature_lags=[0, 12])
    two_month_row = two_months.filter(
        (pl.col("nuts_id") == "FR001") & (pl.col("month") == 1)
    ).row(0, named=True)
    assert two_month_row["target"] == 7
    assert two_month_row["current_human_count"] == 0
    assert two_month_row["human_count_lag_12"] == 0
    safe = targets.preprocess_targets(source, 2012, 1, 2, 0, feature_lags=[1, 2])
    safe_row = safe.filter((pl.col("nuts_id") == "FR001") & (pl.col("month") == 1)).row(
        0, named=True
    )
    assert safe_row["human_count_lag_1"] is None
    assert safe_row["human_count_lag_2"] == safe_row["current_human_count"]
    first = result.filter(
        (pl.col("nuts_id") == "FR002")
        & (pl.col("year") == 2010)
        & (pl.col("month") == 1)
    ).row(0, named=True)
    assert first["target"] == 0
    assert first["current_human_count"] is None

    def feature(_: Path, end: int, years: int) -> pl.DataFrame:
        return pl.DataFrame(
            {"nuts_id": ["FR001"], "year": [2012], "month": [1], "x": [1]}
        )

    combined = combine_features(
        source,
        {"feature": source},
        2012,
        1,
        target_preprocessor=targets.preprocess_targets,
        preprocessors={"feature": feature},
        horizon_months=1,
    )
    assert combined.filter(
        (pl.col("nuts_id") == "FR001") & (pl.col("month") == 1)
    ).select("target", "origin_year", "origin_month").row(0) == (7, 2011, 12)


def test_invalid_case_counts() -> None:
    with pytest.raises(ValueError, match="Case counts"):
        targets._prepare_case_counts(pl.DataFrame({"cases": ["bad"]}), 0)
