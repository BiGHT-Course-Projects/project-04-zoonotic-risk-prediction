import pytest

from zoonotic_risk_prediction.geo.nuts3 import (
    convert_row_to_2021_nuts_version,
    get_nuts3_id_from_coordinates,
)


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


## testing the convert_row_to_2021_nuts_version() function
def test_out_of_range_coordinates():
    assert get_nuts3_id_from_coordinates(181, 0) is None
    assert get_nuts3_id_from_coordinates(0, 91) is None


def test_already_nuts2021():
    assert convert_row_to_2021_nuts_version("CH011", 20, 2021) == [["CH011", 20]]


def test_unchanged_region():
    # Vaud remains CH011 between these editions.
    assert convert_row_to_2021_nuts_version("CH011", 20, 2016) == [["CH011", 20]]


def test_region_split():
    # Actual population weights from the 2010 → 2021 matrix.
    result = dict(convert_row_to_2021_nuts_version("BE326", 10, 2010))

    total_population = 61022.9 + 91724.6

    assert set(result) == {"BE329", "BE32D"}
    assert result["BE329"] == pytest.approx(10 * 61022.9 / total_population)
    assert result["BE32D"] == pytest.approx(10 * 91724.6 / total_population)
    assert result["BE329"] + result["BE32D"] == pytest.approx(10)


def test_zero_cases():
    result = convert_row_to_2021_nuts_version("BE326", 0, 2010)

    assert len(result) == 2
    assert all(value == 0 for _, value in result)


def test_unknown_region():
    with pytest.raises(ValueError, match="No mapping"):
        convert_row_to_2021_nuts_version("INVALID", 20, 2016)


def test_unsupported_version():
    with pytest.raises(ValueError, match="Unsupported NUTS edition"):
        convert_row_to_2021_nuts_version("CH011", 20, 2024)
