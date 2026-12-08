from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import pytest
import xarray as xr
from shapely.geometry import box

from zoonotic_risk_prediction.preprocessing import environment, human_cases
from zoonotic_risk_prediction.preprocessing.combine import combine_features


def _write_netcdf(path: Path, times: list[str], values: np.ndarray) -> None:
    """Write a small grid with distinct values for each environmental variable."""
    dataset = xr.Dataset(
        {
            name: (("valid_time", "latitude", "longitude"), values + index)
            for index, name in enumerate(environment.VARIABLES)
        },
        coords={
            "valid_time": np.array(times, dtype="datetime64[ns]"),
            "latitude": [46.5],
            "longitude": [0.0, 6.5, 6.75],
        },
    )
    # Check that the reader handles dimensions stored in a different order.
    dataset.transpose("longitude", "valid_time", "latitude").to_netcdf(path)


def _weather_rows(
    longitudes: list[float], months: list[int], values: list[float]
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "year": [2020] * len(values),
            "month": months,
            "latitude": [46.5] * len(values),
            "longitude": longitudes,
            **{name: values for name in environment.VARIABLES},
        }
    )


def test_read_environment_preserves_dates_coordinates_and_variables(
    tmp_path: Path,
) -> None:
    """Read monthly values in the correct order despite transposed NetCDF dimensions."""
    source = tmp_path / "environment.nc"
    _write_netcdf(
        source,
        ["2020-12-01T06:00", "2021-01-01"],
        np.array([[[10.0, 20.0, 30.0]], [[40.0, 50.0, 60.0]]]),
    )

    data = environment._read_environment(source)

    assert isinstance(data, pl.DataFrame)
    assert len(data) == 6
    assert data.select("year", "month", "latitude", "longitude").rows() == [
        (2020, 12, 46.5, 0.0),
        (2020, 12, 46.5, 6.5),
        (2020, 12, 46.5, 6.75),
        (2021, 1, 46.5, 0.0),
        (2021, 1, 46.5, 6.5),
        (2021, 1, 46.5, 6.75),
    ]
    for index, name in enumerate(environment.VARIABLES):
        assert data.get_column(name).to_list() == pytest.approx(
            [10 + index, 20 + index, 30 + index, 40 + index, 50 + index, 60 + index]
        )


def test_read_environment_rejects_duplicate_months(tmp_path: Path) -> None:
    """Reject two timestamps in the same year and month."""
    source = tmp_path / "duplicate.nc"
    _write_netcdf(source, ["2020-01-01", "2020-01-15"], np.ones((2, 1, 3)))

    with pytest.raises(ValueError, match="Expected one timestamp per month"):
        environment._read_environment(source)


def test_cleaning_removes_incomplete_rows_but_keeps_zero_and_negative_values() -> None:
    """Remove nulls, NaN, infinity, and invalid coordinates without losing valid zeros."""
    data = _weather_rows([6.5] * 7, list(range(1, 8)), [280.0] * 7).with_columns(
        pl.Series("t2m", [None, np.nan, 280.0, 280.0, 280.0, 0.0, -5.0]),
        pl.Series("swvl2", [1.0, 1.0, np.inf, 1.0, 1.0, 0.0, 1.0]),
        pl.Series("longitude", [6.5, 6.5, 6.5, None, 6.5, 6.5, 6.5]),
        pl.Series("latitude", [46.5, 46.5, 46.5, 46.5, -np.inf, 46.5, 46.5]),
    )

    cleaned = environment._remove_null_rows(data)

    assert cleaned.get_column("month").to_list() == [6, 7]
    assert cleaned.get_column("t2m").to_list() == [0.0, -5.0]


def test_mapping_looks_up_each_coordinate_once_and_drops_unmatched_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse coordinate assignments across months and remove unmatched points."""
    data = _weather_rows(
        [6.5, 6.5, 0.0, 0.0], [1, 2, 1, 2], [280.0, 290.0, 999.0, 999.0]
    )
    calls = []

    def lookup(longitude: float, latitude: float) -> str | None:
        calls.append((longitude, latitude))
        return "REGION_A" if longitude == 6.5 else None

    monkeypatch.setattr(environment, "get_nuts3_id_from_coordinates", lookup)

    mapped = environment._map_to_nuts3(data).sort("month")

    assert sorted(calls) == [(0.0, 46.5), (6.5, 46.5)]
    assert mapped.select("nuts_id", "month", "t2m").to_dicts() == [
        {"nuts_id": "REGION_A", "month": 1, "t2m": 280.0},
        {"nuts_id": "REGION_A", "month": 2, "t2m": 290.0},
    ]


def test_averaging_keeps_regions_years_and_months_separate() -> None:
    """Average points within each region-month without combining different periods."""
    data = _weather_rows([6.5] * 5, [1, 1, 2, 1, 1], [10.0, 30.0, 40.0, 60.0, 80.0])
    data = data.with_columns(
        pl.Series("nuts_id", ["A", "A", "A", "B", "A"]),
        pl.Series("year", [2020, 2020, 2020, 2020, 2021]),
    )

    result = environment._average_by_nuts3(data)

    assert result.select("nuts_id", "year", "month", "t2m").rows() == [
        ("A", 2020, 1, 20.0),
        ("A", 2020, 2, 40.0),
        ("A", 2021, 1, 80.0),
        ("B", 2020, 1, 60.0),
    ]
    for name in environment.VARIABLES:
        assert result.get_column(name).to_list() == [20.0, 40.0, 80.0, 60.0]


def test_preprocessing_cleans_maps_fills_missing_regions_and_averages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test the complete pipeline with synthetic regions and a real temporary NetCDF."""
    source = tmp_path / "environment.nc"
    _write_netcdf(
        source,
        ["2019-12-01", "2020-01-01", "2020-02-01"],
        np.array(
            [[[999.0, 270.0, 274.0]], [[999.0, 280.0, 284.0]], [[999.0, np.nan, 294.0]]]
        ),
    )
    # REGION_B has no grid centres. Its closest retained point is (6.75, 46.5).
    regions = gpd.GeoDataFrame(
        {"NUTS_ID": ["REGION_A", "REGION_B", "OUTSIDE"]},
        geometry=[
            box(6.4, 46.4, 6.9, 46.6),
            box(7.0, 46.4, 7.1, 46.6),
            box(80.0, 46.0, 81.0, 47.0),
        ],
        crs=4326,
    )
    monkeypatch.setattr(environment, "_load_nuts3_regions", lambda: regions.copy())
    monkeypatch.setattr(environment, "EUROPE_BOUNDS", (-25, 34, 40, 72))
    monkeypatch.setattr(
        environment,
        "get_nuts3_id_from_coordinates",
        lambda longitude, latitude: "REGION_A" if longitude > 6 else None,
    )

    result = environment.preprocess_environment(source, end_year=2020, years=1)

    assert isinstance(result, pl.DataFrame)
    assert result.columns == ["nuts_id", "year", "month", *environment.VARIABLES]
    assert result.select("nuts_id", "year", "month").rows() == [
        ("REGION_A", 2020, 1),
        ("REGION_A", 2020, 2),
        ("REGION_A", 2020, 3),
        ("REGION_B", 2020, 1),
        ("REGION_B", 2020, 2),
        ("REGION_B", 2020, 3),
    ]
    for index, name in enumerate(environment.VARIABLES):
        assert result.get_column(name).to_list() == pytest.approx(
            [
                272 + index,
                282 + index,
                294 + index,
                274 + index,
                284 + index,
                294 + index,
            ]
        )

    mapped = environment._map_to_nuts3(
        environment._remove_null_rows(environment._read_environment(source))
    )
    filled = environment._fill_missing_nuts3(mapped)
    assert (
        filled.filter(pl.col("nuts_id") == "REGION_A").to_dicts() == mapped.to_dicts()
    )
    assert "OUTSIDE" not in filled.get_column("nuts_id").to_list()
    # Filling already-covered regions must leave every row unchanged.
    assert environment._fill_missing_nuts3(filled).to_dicts() == filled.to_dicts()


def test_country_aggregation_weights_regional_means_and_retains_periods(caplog) -> None:
    """Weight regional values by area and warn about unmatched regions."""
    areas = pl.DataFrame(
        {
            "nuts_id": ["AA1", "AA2", "AA3", "BB1", "CH1", "UK1"],
            "country_id": ["AA", "AA", "AA", "BB", "CH", "UK"],
            "area_km2": [100.0, 200.0, 100.0, 20.0, 10.0, 10.0],
        }
    )
    regional = pl.DataFrame(
        {
            "nuts_id": ["AA1", "AA2", "AA3", "AA1", "BB1", "CH1", "UK1", "UNKNOWN"],
            "year": [2020] * 8,
            "month": [1, 1, 1, 2, 1, 1, 1, 1],
            **{
                name: [10.0, 14.0, 18.0, 5.0, 20.0, 1.0, 1.0, 1.0]
                for name in environment.VARIABLES
            },
        }
    ).with_columns(pl.Series("d2m", [None, 14.0, 18.0, None, 20.0, 1.0, 1.0, 1.0]))

    result = environment._aggregate_environment_to_country(regional, areas)

    assert result.select("country_id", "year", "month").rows() == [
        ("AA", 2020, 1),
        ("AA", 2020, 2),
        ("BB", 2020, 1),
    ]
    january = result.row(0, named=True)
    assert january["t2m_area_mean"] == pytest.approx(14.0)
    assert january["t2m_region_min"] == 10.0
    assert january["t2m_region_max"] == 18.0
    assert january["tp_region_min"] == 10.0
    assert january["tp_region_max"] == 18.0
    assert january["d2m_area_mean"] == pytest.approx((14 * 200 + 18 * 100) / 300)
    assert result.row(1, named=True)["d2m_area_mean"] is None
    assert len(result.columns) == 17
    assert "no region-to-country mapping" in caplog.text


@pytest.mark.parametrize(
    "areas, message",
    [
        (
            pl.DataFrame({"nuts_id": ["A"], "country_id": ["AA"], "area_km2": [0.0]}),
            "positive finite",
        ),
        (
            pl.DataFrame({"nuts_id": ["A"], "country_id": [None], "area_km2": [1.0]}),
            "country code",
        ),
    ],
)
def test_country_aggregation_rejects_invalid_reference(
    areas: pl.DataFrame, message: str
) -> None:
    regional = _weather_rows([6.5], [1], [280.0]).with_columns(
        pl.lit("A").alias("nuts_id")
    )
    with pytest.raises(ValueError, match=message):
        environment._aggregate_environment_to_country(regional, areas)


def test_region_areas_use_reference_country_and_geodesic_area(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    regions = gpd.GeoDataFrame(
        {"NUTS_ID": ["REGION_A"], "CNTR_CODE": ["EL"]},
        geometry=[box(0, 45, 1, 46)],
        crs=4326,
    )
    from zoonotic_risk_prediction.geo import nuts3

    monkeypatch.setattr(nuts3, "_load_nuts3_regions", lambda: regions)
    result = environment._region_country_areas()
    assert result.select("nuts_id", "country_id").row(0) == ("REGION_A", "EL")
    assert 8000 < result["area_km2"].item() < 9000


def test_country_preprocessor_reuses_regional_preprocessor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    regional = _weather_rows([6.5, 6.5], [1, 2], [280.0, 284.0]).with_columns(
        pl.lit("A").alias("nuts_id")
    )
    areas = pl.DataFrame({"nuts_id": ["A"], "country_id": ["AA"], "area_km2": [10.0]})
    calls = []

    def preprocess(source: Path, end_year: int, years: int) -> pl.DataFrame:
        calls.append((source, end_year, years))
        return regional

    monkeypatch.setattr(environment, "preprocess_environment", preprocess)
    monkeypatch.setattr(environment, "_region_country_areas", lambda: areas)
    result = environment.preprocess_environment_country(Path("test.nc"), 2020, 1)
    assert calls == [(Path("test.nc"), 2020, 1)]
    assert result.select("country_id", "year", "month", "t2m_area_mean").row(0) == (
        "AA",
        2020,
        1,
        280.0,
    )
    assert result.filter(pl.col("month") == 2)["t2m_area_mean"].item() == 284.0


def test_country_preprocessor_leaves_unavailable_previous_month_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    regional = _weather_rows([6.5], [2], [280.0]).with_columns(
        pl.lit("A").alias("nuts_id")
    )
    areas = pl.DataFrame({"nuts_id": ["A"], "country_id": ["AA"], "area_km2": [10.0]})
    monkeypatch.setattr(environment, "preprocess_environment", lambda *args: regional)
    monkeypatch.setattr(environment, "_region_country_areas", lambda: areas)
    result = environment.preprocess_environment_country(Path("test.nc"), 2020, 1)
    assert result["month"].to_list() == [2]
    assert result["t2m_area_mean"].to_list() == [280.0]


def test_regional_preprocessor_leaves_missing_previous_december_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "weather.nc"
    _write_netcdf(source, ["2020-01-01"], np.array([[[0.0, 280.0, 280.0]]]))
    regions = gpd.GeoDataFrame(
        {"NUTS_ID": ["FR001"]}, geometry=[box(6.4, 46.4, 6.9, 46.6)], crs=4326
    )
    monkeypatch.setattr(environment, "_load_nuts3_regions", lambda: regions)
    monkeypatch.setattr(
        environment,
        "get_nuts3_id_from_coordinates",
        lambda lon, lat: "FR001" if lon > 6 else None,
    )
    result = environment.preprocess_environment(source, 2020, 1)
    assert result.select("year", "month", "t2m").rows() == [(2020, 2, 280.0)]


def test_unused_future_observation_does_not_change_regional_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "weather.nc"
    _write_netcdf(
        source,
        ["2020-01-01", "2020-12-01"],
        np.array([[[0.0, 10.0, np.nan]], [[0.0, 10.0, 99.0]]]),
    )
    regions = gpd.GeoDataFrame(
        {"NUTS_ID": ["A", "B"]},
        geometry=[box(6.4, 46.4, 6.6, 46.6), box(6.7, 46.4, 6.8, 46.6)],
        crs=4326,
    )
    monkeypatch.setattr(environment, "_load_nuts3_regions", lambda: regions)
    monkeypatch.setattr(
        environment,
        "get_nuts3_id_from_coordinates",
        lambda lon, lat: "A" if lon == 6.5 else "B" if lon == 6.75 else None,
    )
    result = environment.preprocess_environment(source, 2020, 1)
    assert result.filter(pl.col("nuts_id") == "B").select("month", "t2m").rows() == [
        (2, 10.0)
    ]


def test_country_preprocessor_handles_period_without_weather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        environment,
        "_read_environment",
        lambda source: _weather_rows([6.5], [1], [280.0]),
    )
    monkeypatch.setattr(
        environment,
        "_region_country_areas",
        lambda: pl.DataFrame(
            {"nuts_id": ["A"], "country_id": ["AA"], "area_km2": [10.0]}
        ),
    )
    result = environment.preprocess_environment_country(Path("unused.nc"), 2010, 1)
    assert result.is_empty()
    assert "t2m_area_mean" in result.columns


@pytest.mark.parametrize(("horizon", "expected"), [(1, 22.0), (2, 17.0)])
def test_environment_and_combiner_align_real_months(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, horizon: int, expected: float
) -> None:
    weather = tmp_path / "weather.nc"
    _write_netcdf(
        weather,
        ["2019-01-01", "2019-11-01", "2019-12-01", "2020-01-01"],
        np.array(
            [[[0, 11, 11]], [[0, 17, 17]], [[0, 22, 22]], [[0, 33, 33]]], dtype=float
        ),
    )
    targets = tmp_path / "targets.csv"
    pl.DataFrame(
        {
            "ReportingCountry": ["FR"] * 4,
            "ReportYear": [2019, 2019, 2019, 2020],
            "ReportMonth": [1, 11, 12, 1],
            "NumberOfCases": ["11", "17", "22", "33"],
        }
    ).write_csv(targets)
    regions = gpd.GeoDataFrame(
        {"NUTS_ID": ["FR001"]}, geometry=[box(6.4, 46.4, 6.9, 46.6)], crs=4326
    )
    monkeypatch.setattr(human_cases, "_load_nuts3_ids", lambda: ("FR001",))
    monkeypatch.setattr(environment, "_load_nuts3_regions", lambda: regions)
    monkeypatch.setattr(
        environment,
        "_region_country_areas",
        lambda: pl.DataFrame(
            {"nuts_id": ["FR001"], "country_id": ["FR"], "area_km2": [1.0]}
        ),
    )
    monkeypatch.setattr(
        environment,
        "get_nuts3_id_from_coordinates",
        lambda lon, lat: "FR001" if lon > 6 else None,
    )

    result = combine_features(
        targets,
        {"environment": weather},
        2020,
        1,
        target_preprocessor=human_cases.preprocess_human_cases,
        preprocessors={"environment": environment.preprocess_environment_country},
        horizon_months=horizon,
    )
    january = result.filter(pl.col("month") == 1).row(0, named=True)
    assert january["t2m_area_mean"] == expected + environment.VARIABLES.index("t2m")
    assert january["same_month_last_year_cases"] == 11
