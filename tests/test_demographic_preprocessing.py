import json
import math
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from zoonotic_risk_prediction.preprocessing import demographics


@pytest.mark.parametrize(
    ("year", "edition"),
    [
        (2008, 2006),
        (2011, 2006),
        (2012, 2010),
        (2014, 2010),
        (2015, 2013),
        (2017, 2013),
        (2018, 2016),
        (2020, 2016),
        (2021, 2021),
        (2023, 2021),
        (2024, 2024),
        (2026, 2024),
    ],
)
def test_nuts_edition_for_year(year: int, edition: int) -> None:
    assert demographics._nuts_edition_for_year(year) == edition


@pytest.mark.parametrize("year", [2007, 2027])
def test_unsupported_source_year_fails(year: int) -> None:
    with pytest.raises(ValueError, match=f"observation year {year}"):
        demographics._nuts_edition_for_year(year)


def test_unsupported_source_year_only_fails_for_usable_values() -> None:
    data = pl.DataFrame({"geo": ["FRI12"], "2027": [":"]})
    assert demographics._prepare_dynamic_annual(
        data, [2027], "feature", 2028, 1, is_rate=True, weight="areaKm"
    ).is_empty()
    with pytest.raises(ValueError, match="observation year 2027"):
        demographics._prepare_dynamic_annual(
            data.with_columns(pl.lit("10").alias("2027")),
            [2027],
            "feature",
            2028,
            1,
            is_rate=True,
            weight="areaKm",
        )


def test_density_ignores_pre_2008_and_uses_latest_available_year(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "density.tsv"
    source.write_text(
        "freq,unit,geo\\TIME_PERIOD\t2007\t2008\t2009\t2010\t2011\n"
        "A,PER_KM2,FRI12\t999\t10\t:\t20\t30\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(demographics, "_load_nuts3_ids", lambda edition: ("FRI12",))
    monkeypatch.setattr(
        demographics,
        "_convert_annual",
        lambda annual, source_version, value_column, **kwargs: annual.select(
            "nuts_id", value_column
        ),
    )

    result = demographics.preprocess_density(source, end_year=2012, years=1)

    assert result.height == 12
    assert result["population_density"].to_list() == pytest.approx(
        [math.log1p(30)] * 12
    )


def test_pre_2008_only_source_produces_empty_features(tmp_path: Path) -> None:
    source = tmp_path / "density.tsv"
    source.write_text(
        "freq,unit,geo\\TIME_PERIOD\t2007\nA,PER_KM2,FRI12\t10\n",
        encoding="utf-8",
    )
    assert demographics.preprocess_density(source, end_year=2008, years=1).is_empty()


def test_density_searches_beyond_the_previous_five_years(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "density.tsv"
    source.write_text(
        "freq,unit,geo\\TIME_PERIOD\t2008\t2019\nA,PER_KM2,FRI12\t10\t:\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(demographics, "_load_nuts3_ids", lambda edition: ("FRI12",))
    monkeypatch.setattr(
        demographics,
        "_convert_annual",
        lambda annual, source_version, value_column, **kwargs: annual.select(
            "nuts_id", value_column
        ),
    )

    result = demographics.preprocess_density(source, end_year=2020, years=1)
    assert result["population_density"].to_list() == pytest.approx(
        [math.log1p(10)] * 12
    )


def test_load_nuts3_ids_reads_only_the_requested_edition(tmp_path: Path) -> None:
    path = tmp_path / "NUTS_RG_20M_2016_4326_LEVL_3.geojson"
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": None,
                        "properties": {"NUTS_ID": "FRI12", "LEVL_CODE": 3},
                    },
                    {
                        "type": "Feature",
                        "geometry": None,
                        "properties": {"NUTS_ID": "COUNTRY", "LEVL_CODE": 0},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    assert demographics._load_nuts3_ids(2016, reference_dir=tmp_path) == ("FRI12",)


def test_load_nuts3_ids_reports_missing_and_empty_reference(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="NUTS_RG_20M_2006"):
        demographics._load_nuts3_ids(2006, reference_dir=tmp_path)
    path = tmp_path / "NUTS_RG_20M_2006_4326_LEVL_3.geojson"
    path.write_text(
        json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="no level-3 IDs"):
        demographics._load_nuts3_ids(2006, reference_dir=tmp_path)


def _write_tsv(path: Path, dimensions: str, rows: list[tuple[str, list[str]]]) -> None:
    header = f"{dimensions}\\TIME_PERIOD\t2019 \t2020 \t2021 \t2022 \t2023\n"
    body = "".join(
        f"{metadata}\t" + "\t".join(values) + "\n" for metadata, values in rows
    )
    path.write_text(header + body)


def _mock_matrix(monkeypatch: pytest.MonkeyPatch, mapped_ids: list[str]) -> None:
    from zoonotic_risk_prediction.geo import nuts3

    monkeypatch.setattr(
        nuts3,
        "load_matrix",
        lambda edition: {
            f"code_v{edition}": SimpleNamespace(dropna=lambda: mapped_ids)
        },
    )


@pytest.mark.parametrize(
    ("feature", "unit", "column", "weight", "expected"),
    [
        ("density", "PER_KM2", "population_density", "areaKm", math.log1p(9)),
        ("gdp", "EUR_HAB", "gdp_per_capita", "pop18", 9.0),
    ],
)
def test_dynamic_feature_filters_by_year_before_conversion_and_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    feature: str,
    unit: str,
    column: str,
    weight: str,
    expected: float,
) -> None:
    from zoonotic_risk_prediction.geo import nuts3

    references = {edition: set() for edition in (2006, 2010, 2013, 2016, 2021, 2024)}
    references[2016] = {"OLD01"}
    references[2021] = {"TGT01"}
    references[2024] = {"NEW01"}
    monkeypatch.setattr(
        demographics, "_load_nuts3_ids", lambda edition: references[edition]
    )
    _mock_matrix(monkeypatch, ["OLD01"])
    calls: list[float] = []

    def convert(frame: pl.DataFrame, source_version: int, is_rate: bool, weight: str):
        assert (source_version, is_rate, weight) == (2016, True, expected_weight)
        assert frame.get_column("nuts3_id").to_list() == ["OLD01"]
        calls.extend(frame.get_column("values").to_list())
        return frame.select(pl.lit("TGT01").alias("target_code"), "values")

    expected_weight = weight
    monkeypatch.setattr(nuts3, "convert_and_aggregate_to_2021", convert)
    source = tmp_path / f"{feature}.tsv"
    _write_tsv(
        source,
        "freq,unit,geo",
        [
            (f"A,{unit},OLD01", ["1", "3", "999", "999", "999"]),
            (f"A,{unit},TGT01", ["999", "999", "5", "7", "9"]),
            (f"A,{unit},NEW01", ["999"] * 5),
        ],
    )

    preprocessor = {
        "density": demographics.preprocess_density,
        "gdp": demographics.preprocess_gdp,
    }[feature]
    result = preprocessor(source, 2024, 1)

    assert calls == [1.0, 3.0]
    assert result.get_column("nuts_id").to_list() == ["TGT01"] * 12
    assert result.get_column(column).to_list() == pytest.approx([expected] * 12)


@pytest.mark.parametrize(
    ("expected_is_rate", "expected_weight"), [(False, "pop18"), (True, "areaKm")]
)
def test_direct_target_takes_precedence_but_other_allocations_remain(
    monkeypatch: pytest.MonkeyPatch, expected_is_rate: bool, expected_weight: str
) -> None:
    from zoonotic_risk_prediction.geo import nuts3

    _mock_matrix(monkeypatch, ["OLD01"])

    def convert(frame: pl.DataFrame, source_version: int, is_rate: bool, weight: str):
        assert (source_version, is_rate, weight) == (
            2016,
            expected_is_rate,
            expected_weight,
        )
        assert frame.to_dicts() == [{"nuts3_id": "OLD01", "values": 100.0}]
        return pl.DataFrame({"target_code": ["NO060", "OTHER"], "values": [5.0, 95.0]})

    monkeypatch.setattr(nuts3, "convert_and_aggregate_to_2021", convert)
    annual = pl.DataFrame(
        {
            "nuts_id": ["OLD01", "NO060", "MISSING", "RETIRED"],
            "value": [100.0, 200.0, None, 123.0],
        }
    )
    result = demographics._convert_annual(
        annual,
        2016,
        "value",
        is_rate=expected_is_rate,
        weight=expected_weight,
        valid_2021_ids={"NO060"},
    )
    assert result.sort("nuts_id").to_dicts() == [
        {"nuts_id": "NO060", "value": 200.0},
        {"nuts_id": "OTHER", "value": 95.0},
    ]


@pytest.mark.parametrize(("weight", "expected"), [("areaKm", 28.0), ("pop18", 12.0)])
def test_rate_conversion_uses_selected_weights(
    monkeypatch: pytest.MonkeyPatch, weight: str, expected: float
) -> None:
    from zoonotic_risk_prediction.geo import nuts3

    matrix = nuts3.pd.DataFrame(
        {
            "code_v2016": ["A", "B"],
            "code_v2021": ["TARGET", "TARGET"],
            "areaKm": [1.0, 9.0],
            "pop18": [9.0, 1.0],
        }
    )
    monkeypatch.setattr(nuts3, "load_matrix", lambda edition: matrix)
    annual = pl.DataFrame({"nuts_id": ["A", "B"], "rate": [10.0, 30.0]})
    result = demographics._convert_annual(
        annual, 2016, "rate", is_rate=True, weight=weight, valid_2021_ids={"TARGET"}
    )
    assert result.to_dicts() == [{"nuts_id": "TARGET", "rate": expected}]


def test_population_count_conversion_allocates_and_sums(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zoonotic_risk_prediction.geo import nuts3

    matrix = nuts3.pd.DataFrame(
        {
            "code_v2016": ["A", "A", "B"],
            "code_v2021": ["TARGET", "OTHER", "TARGET"],
            "pop18": [3.0, 1.0, 9.0],
        }
    )
    monkeypatch.setattr(nuts3, "load_matrix", lambda edition: matrix)
    annual = pl.DataFrame({"nuts_id": ["A", "B"], "count": [100.0, 40.0]})

    result = demographics._convert_annual(
        annual,
        2016,
        "count",
        is_rate=False,
        weight="pop18",
        valid_2021_ids={"TARGET", "OTHER"},
    )

    assert result.sort("nuts_id").to_dicts() == [
        {"nuts_id": "OTHER", "count": 25.0},
        {"nuts_id": "TARGET", "count": 115.0},
    ]


def test_2024_values_remain_unchanged() -> None:
    annual = pl.DataFrame({"nuts_id": ["NEW01"], "feature": [12.0]})
    result = demographics._convert_annual(
        annual, 2024, "feature", is_rate=True, weight="areaKm", valid_2021_ids=set()
    )
    assert result.to_dicts() == [{"nuts_id": "NEW01", "feature": 12.0}]


def test_2024_source_values_are_used_without_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    references = {edition: set() for edition in (2006, 2010, 2013, 2016, 2021, 2024)}
    references[2024] = {"NEW01"}
    monkeypatch.setattr(
        demographics, "_load_nuts3_ids", lambda edition: references[edition]
    )
    source = tmp_path / "density.tsv"
    source.write_text(
        "freq,unit,geo\\TIME_PERIOD\t2023 \t2024\nA,PER_KM2,NEW01\t999\t10\n",
        encoding="utf-8",
    )

    result = demographics.preprocess_density(source, 2025, 1)

    assert result.get_column("nuts_id").to_list() == ["NEW01"] * 12
    assert result.get_column("population_density").to_list() == pytest.approx(
        [math.log1p(10)] * 12
    )


def test_density_carries_values_forward_by_region_without_mapping_2024_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "density.tsv"
    source.write_text(
        "freq,unit,geo\\TIME_PERIOD\t2021\t2023\t2024\n"
        "A,PER_KM2,OLD01\t10\t20\t:\n"
        "A,PER_KM2,NEW01\t:\t:\t30\n"
        "A,PER_KM2,NONE1\t:\t:\t:\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        demographics,
        "_load_nuts3_ids",
        lambda edition: ("NEW01", "NONE1") if edition == 2024 else ("OLD01", "NONE1"),
    )

    result = demographics.preprocess_density(source, end_year=2026, years=3)
    annual = result.filter(pl.col("month") == 1).sort("year", "nuts_id")
    assert annual.select("nuts_id", "year").rows() == [
        ("OLD01", 2024),
        ("NEW01", 2025),
        ("OLD01", 2025),
        ("NEW01", 2026),
        ("OLD01", 2026),
    ]
    assert annual["population_density"].to_list() == pytest.approx(
        [math.log1p(v) for v in (20, 30, 20, 30, 20)]
    )
    assert result.columns == ["nuts_id", "year", "population_density", "month"]


def test_latest_value_uses_only_prior_years_and_fills_long_gaps() -> None:
    annual = pl.DataFrame(
        {
            "nuts_id": ["FRI12", "FRI12", "FRI12", "OTHER"],
            "source_year": [2010, 2018, 2020, 2020],
            "feature": [10.0, 20.0, 999.0, 100.0],
        }
    )
    result = demographics._latest_previous_value(annual, "feature", 2020, 4)
    assert result.sort("year", "nuts_id").to_dicts() == [
        {"nuts_id": "FRI12", "year": 2017, "feature": 10.0},
        {"nuts_id": "FRI12", "year": 2018, "feature": 10.0},
        {"nuts_id": "FRI12", "year": 2019, "feature": 20.0},
        {"nuts_id": "FRI12", "year": 2020, "feature": 20.0},
    ]


def test_population_zeros_are_excluded_before_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    references = {
        edition: {"FRI12"} for edition in (2006, 2010, 2013, 2016, 2021, 2024)
    }
    monkeypatch.setattr(
        demographics, "_load_nuts3_ids", lambda edition: references[edition]
    )
    _mock_matrix(monkeypatch, [])
    source = tmp_path / "population.tsv"
    _write_tsv(
        source,
        "freq,unit,sex,age,geo",
        [
            ("A,NR,T,Y_LT15,FRI12", ["0", "10 b", ":", "30", "40"]),
            ("A,NR,T,Y15-64,FRI12", ["100", "110", "120", "130", "140"]),
            ("A,NR,T,Y_GE65,FRI12", ["50", "60", "70", "80", "90"]),
            ("A,NR,T,UNK,FRI12", ["999"] * 5),
        ],
    )
    result = demographics.preprocess_population(source, 2024, 1)
    assert result.get_column("population_less_15y").to_list() == pytest.approx(
        [math.log1p(40)] * 12
    )
    assert result.get_column("population_15_64y").to_list() == pytest.approx(
        [math.log1p(140)] * 12
    )
    assert result.get_column("population_over_65y").to_list() == pytest.approx(
        [math.log1p(90)] * 12
    )


def test_urban_rural_reader_ignores_duplicate_blank_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        ["NUTS_ID", "URBAN-RURAL CATEGORY ", None, None],
        ["FRI12", 2.0, None, None],
    ]
    table = SimpleNamespace(rows=lambda *, values_only: rows)
    document = SimpleNamespace(
        sheets=[SimpleNamespace(name="Urban-rural", tables=[table])]
    )
    monkeypatch.setattr(demographics, "Document", lambda source: document)
    assert demographics._read_urban_rural(tmp_path / "test.numbers").to_dicts() == [
        {"NUTS_ID": "FRI12", "URBAN-RURAL CATEGORY": 2.0}
    ]


def test_urban_rural_expands_all_target_months(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        demographics,
        "_read_urban_rural",
        lambda source: pl.DataFrame(
            {"NUTS_ID": ["FRI12"], "URBAN-RURAL CATEGORY": [2]}
        ),
    )
    result = demographics.preprocess_urban_rural(tmp_path / "test.numbers", 2024, 2)
    assert len(result) == 24
    assert result.get_column("urban_rural_classification").to_list() == [2.0] * 24
