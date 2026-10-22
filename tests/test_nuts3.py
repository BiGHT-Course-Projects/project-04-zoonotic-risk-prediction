from zoonotic_risk_prediction.geo.nuts3 import get_nuts3_id


def test_epfl_coordinates():
    # EPFL coordinates
    assert get_nuts3_id(6.57, 46.52) == "CH011"


def test_numeric_strings():
    assert get_nuts3_id("6.57", "46.52") == "CH011"


def test_outside_nuts_regions():
    # Atlantic Ocean
    assert get_nuts3_id(0, 0) is None


def test_invalid_inputs():
    assert get_nuts3_id(None, 48.8566) is None
    assert get_nuts3_id(2.3522, None) is None
    assert get_nuts3_id("invalid", 48.8566) is None


def test_out_of_range_coordinates():
    assert get_nuts3_id(181, 0) is None
    assert get_nuts3_id(0, 91) is None
