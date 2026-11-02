import polars as pl
import pytest

from zoonotic_risk_prediction.geo.nuts3 import (
    convert_and_aggregate_to_2021,
    convert_row_to_2021_nuts_version,
    get_nuts3_id_from_coordinates,
    get_nuts3_id_within_distance,
)

# Tiny reference dataset for the 2024 NUTS-3 boundaries used by this project.
# Each row is: longitude, latitude, radius in km, expected ID, min/max distance.
DISTANCE_TEST_CASES = [
    pytest.param(6.57, 46.52, 0, "CH011", 0.0, 0.0, id="inside-ch011"),
    pytest.param(19.45025, 41.29386, 5, "AL012", 1.5, 1.7, id="al012-within-5-km"),
    pytest.param(19.45025, 41.29386, 1, None, None, None, id="al012-outside-1-km"),
    pytest.param(-1.37557, 44.93918, 10, None, None, None, id="fri12-outside-10-km"),
    pytest.param(-1.37557, 44.93918, 15, "FRI12", 12.5, 13.2, id="fri12-within-15-km"),
    pytest.param(0, 0, 15, None, None, None, id="atlantic-outside-nuts"),
]


## testing of get_nuts3_id_from_coordinates() function
def test_epfl_coordinates():
    # EPFL coordinates
    assert get_nuts3_id_from_coordinates(6.57, 46.52) == "CH011"


def test_numeric_strings():
    assert get_nuts3_id_from_coordinates("6.57", "46.52") == "CH011"


def test_outside_nuts_regions():
    # Atlantic Ocean
    assert get_nuts3_id_from_coordinates(0, 0) is None


def test_invalid_inputs():
    assert get_nuts3_id_from_coordinates(None, 48.8566) is None
    assert get_nuts3_id_from_coordinates(2.3522, None) is None
    assert get_nuts3_id_from_coordinates("invalid", 48.8566) is None
    assert get_nuts3_id_from_coordinates("hello", "world") is None


## testing the convert_row_to_2021_nuts_version() function
def test_out_of_range_coordinates():
    assert get_nuts3_id_from_coordinates(181, 0) is None
    assert get_nuts3_id_from_coordinates(0, 91) is None


def test_already_nuts2021():
    assert convert_row_to_2021_nuts_version("CH011", 20, 2021) == [["CH011", 20, None]]


def test_unchanged_region():
    # Vaud remains CH011 between these editions.
    assert convert_row_to_2021_nuts_version("CH011", 20, 2016) == [["CH011", 20, None]]


def test_region_split():
    # Actual population weights from the 2010 → 2021 matrix.
    mappings = convert_row_to_2021_nuts_version("BE326", 10, 2010)
    result = {target_code: value for target_code, value, _ in mappings}

    total_population = 61022.9 + 91724.6

    assert set(result) == {"BE329", "BE32D"}
    assert result["BE329"] == pytest.approx(10 * 61022.9 / total_population)
    assert result["BE32D"] == pytest.approx(10 * 91724.6 / total_population)
    assert result["BE329"] + result["BE32D"] == pytest.approx(10)


def test_zero_cases():
    result = convert_row_to_2021_nuts_version("BE326", 0, 2010)

    assert len(result) == 2
    assert all(value == 0 for _, value, _ in result)


def test_unknown_region():
    with pytest.raises(ValueError, match="No mapping"):
        convert_row_to_2021_nuts_version("INVALID", 20, 2016)


def test_unsupported_version():
    with pytest.raises(ValueError, match="Unsupported NUTS edition"):
        convert_row_to_2021_nuts_version("CH011", 20, 2024)


## testing of get_nuts3_id_within_distance() function
def test_distance_lookup_preserves_containing_region():
    nuts3_id, distance_km = get_nuts3_id_within_distance(6.57, 46.52)
    assert nuts3_id == "CH011"
    assert distance_km == 0.0


def test_distance_lookup_rejects_invalid_inputs():
    assert get_nuts3_id_within_distance(None, 46.52) == (None, None)
    assert get_nuts3_id_within_distance(6.57, None) == (None, None)
    assert get_nuts3_id_within_distance(6.57, 46.52, -1) == (None, None)


def test_distance_lookup_assigns_nearby_unmatched_point():
    # This point is outside the polygons but 1.6 km from Albania's AL012 border.
    nuts3_id, distance_km = get_nuts3_id_within_distance(19.45025, 41.29386)

    assert nuts3_id == "AL012"
    assert distance_km is not None
    assert 0 < distance_km <= 5


@pytest.mark.parametrize(
    ("longitude", "latitude", "radius_km", "expected_id", "minimum_km", "maximum_km"),
    DISTANCE_TEST_CASES,
)
def test_distance_lookup_against_small_reference_dataset(
    longitude,
    latitude,
    radius_km,
    expected_id,
    minimum_km,
    maximum_km,
):
    """Check exact matches, valid fallbacks, and rejected points from one small table."""
    nuts3_id, distance_km = get_nuts3_id_within_distance(
        longitude, latitude, max_distance_km=radius_km
    )

    assert nuts3_id == expected_id
    if expected_id is None:
        assert distance_km is None
    else:
        assert distance_km is not None
        assert minimum_km is not None
        assert maximum_km is not None
        assert minimum_km <= distance_km <= maximum_km


def test_population_density_uses_area_weights():
    # Densities in people/km² must be weighted by area, not population.
    period_df = pl.DataFrame(
        {
            "nuts3_id": ["BE221", "BE222"],
            "values": [100.0, 300.0],
        }
    )

    converted = convert_and_aggregate_to_2021(
        period_df,
        source_version=2016,
        is_rate=True,
        weight="areaKm",
    )
    result = dict(converted.select("target_code", "values").iter_rows())

    # Hardcoded intersection areas from the 2016 → 2021 matrix.
    expected_be225 = (100.0 * 25.2 + 300.0 * 885.6) / (25.2 + 885.6)

    assert result == pytest.approx(
        {
            "BE224": 100.0,
            "BE225": expected_be225,
        }
    )


@pytest.mark.parametrize("rate", [0.0, 25.0])
def test_rate_already_nuts2021_is_preserved(rate):
    period_df = pl.DataFrame(
        {
            "nuts3_id": ["CH011"],
            "values": [rate],
        }
    )

    converted = convert_and_aggregate_to_2021(
        period_df, source_version=2021, is_rate=True
    )
    result = dict(converted.select("target_code", "values").iter_rows())

    assert result == pytest.approx({"CH011": rate})


def test_rates_convert_larger_period():
    period_df = pl.DataFrame(
        {
            "nuts3_id": ["BE221", "BE222", "BE325", "BE326"],
            "values": [10.0, 30.0, 0.0, 40.0],
        }
    )

    converted = convert_and_aggregate_to_2021(
        period_df,
        source_version=2016,
        is_rate=True,
        weight="pop18",
    )
    result = dict(converted.select("target_code", "values").iter_rows())

    # Hardcoded pop18 intersection weights from the 2016 → 2021 matrix.
    expected = {
        "BE224": 10.0,
        "BE225": (10.0 * 10354.6 + 30.0 * 241442.8) / (10354.6 + 241442.8),
        "BE32A": 0.0,
        "BE32C": 0.0,
        "BE329": (0.0 * 80259.4 + 40.0 * 61041.5) / (80259.4 + 61041.5),
        "BE32D": 40.0,
    }

    assert converted.height == len(expected)
    assert result == pytest.approx(expected)
