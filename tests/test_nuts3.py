from zoonotic_risk_prediction.geo.nuts3 import get_nuts3_id_from_coordinates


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


def test_out_of_range_coordinates():
    assert get_nuts3_id_from_coordinates(181, 0) is None
    assert get_nuts3_id_from_coordinates(0, 91) is None
