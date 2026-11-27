"""GBIF client and occurrence filters. All HTTP is mocked: these tests never touch the network."""
import gzip
import json

import numpy as np
import pandas as pd
import pytest

from mosquitovision.environmental import filters as F
from mosquitovision.environmental import gbif

CK = "7ddf754f-d193-4cc9-b351-99906754a03b"


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def json(self):
        return self.payload

    def raise_for_status(self):
        raise RuntimeError(f"HTTP {self.status_code}")


def _record(i, genus="Aedes", **extra):
    rec = {"key": i, "gbifID": str(i), "decimalLatitude": 33.0 + i * 0.01, "decimalLongitude": -7.0,
           "eventDate": "2020-05-01", "year": 2020, "month": 5, "basisOfRecord": "HUMAN_OBSERVATION",
           "datasetKey": "ds1", "license": "http://creativecommons.org/licenses/by/4.0/legalcode",
           "occurrenceStatus": "PRESENT", "issues": ["COORDINATE_ROUNDED"], "countryCode": "MA", "genus": genus}
    rec.update(extra)
    return rec


@pytest.fixture
def fake_api(monkeypatch):
    """Replace requests.get with a fake that serves `total` records in pages and logs every call."""
    calls = []
    state = {"total": 650, "responses": []}

    def fake_get(url, params=None, headers=None, timeout=None):
        calls.append((url, list(params)))
        if state["responses"]:
            return state["responses"].pop(0)
        p = dict(params)
        offset, limit = int(p.get("offset", 0)), int(p.get("limit", 20))
        n = max(0, min(limit, state["total"] - offset))
        return FakeResponse({"count": state["total"], "offset": offset, "limit": limit,
                             "endOfRecords": offset + n >= state["total"],
                             "results": [_record(offset + k) for k in range(n)]})

    monkeypatch.setattr(gbif.requests, "get", fake_get)
    monkeypatch.setattr(gbif.time, "sleep", lambda s: None)   # no real waiting in tests
    return calls, state


# ----------------------------------------------------------------------------------------------- params / cache
def test_params_are_normalised_with_lowercase_booleans_and_repeated_countries():
    pairs = gbif.normalise_params({"hasCoordinate": True, "country": ["MA", "ES"], "taxonKey": "BXWKF"})
    assert pairs == [("country", "ES"), ("country", "MA"), ("hasCoordinate", "true"), ("taxonKey", "BXWKF")]
    # parameter order must not change the cache key
    assert gbif.cache_key("u", {"a": 1, "b": 2}) == gbif.cache_key("u", [("b", 2), ("a", 1)])
    assert gbif.cache_key("u", {"a": 1}) != gbif.cache_key("u", {"a": 2})


def test_build_occurrence_params_uses_config_filters():
    p = gbif.build_occurrence_params("BXWKF", ["MA", "ES"], CK, year_max=2026)
    assert p["country"] == ["MA", "ES"] and p["checklistKey"] == CK
    assert p["hasCoordinate"] is True and p["hasGeospatialIssue"] is False
    assert p["occurrenceStatus"] == "PRESENT" and p["year"] == "1981,2026"


def test_paging_fetches_300_per_page_and_stops(fake_api, tmp_path):
    calls, _ = fake_api
    recs = list(gbif.search_occurrences({"taxonKey": "X"}, cache_dir=tmp_path))
    assert len(recs) == 650 and len({r["key"] for r in recs}) == 650
    offsets = [dict(c[1])["offset"] for c in calls]
    assert offsets == ["0", "300", "600"]
    assert all(dict(c[1])["limit"] == "300" for c in calls)


def test_second_run_is_served_from_cache(fake_api, tmp_path):
    calls, _ = fake_api
    list(gbif.search_occurrences({"taxonKey": "X"}, cache_dir=tmp_path))
    n_live = len(calls)
    again = list(gbif.search_occurrences({"taxonKey": "X"}, cache_dir=tmp_path))
    assert len(calls) == n_live and len(again) == 650
    stored = list(tmp_path.glob("*.json.gz"))
    assert len(stored) == 3
    with gzip.open(stored[0], "rt") as f:
        assert {"url", "params", "fetched_utc", "response"} <= set(json.load(f))


def test_offset_cap_is_refused_before_paging(fake_api, tmp_path):
    calls, state = fake_api
    state["total"] = gbif.OFFSET_CAP + 1
    with pytest.raises(gbif.OffsetCapError) as err:
        list(gbif.search_occurrences({"taxonKey": "X"}, cache_dir=tmp_path))
    assert err.value.count == gbif.OFFSET_CAP + 1 and len(calls) == 1


def test_retry_on_429_then_success(fake_api, tmp_path):
    calls, state = fake_api
    state["responses"] = [FakeResponse({}, 429), FakeResponse({}, 503)]
    assert gbif.count_occurrences({"taxonKey": "X"}, cache_dir=tmp_path) == 650
    assert len(calls) == 3


def test_client_error_is_not_retried(fake_api, tmp_path):
    calls, state = fake_api
    state["responses"] = [FakeResponse({}, 400)]
    with pytest.raises(RuntimeError, match="HTTP 400"):
        gbif.count_occurrences({"taxonKey": "X"}, cache_dir=tmp_path)
    assert len(calls) == 1


def test_facet_counts_request_and_parse(fake_api, tmp_path):
    calls, state = fake_api
    state["responses"] = [FakeResponse({"count": 5, "results": [], "facets": [
        {"field": "MONTH", "counts": [{"name": "5", "count": 3}, {"name": "6", "count": 2}]}]})]
    assert gbif.facet_counts({"taxonKey": "X", "limit": 300}, "month", cache_dir=tmp_path) == {"5": 3, "6": 2}
    p = dict(calls[0][1])
    assert p["limit"] == "0" and p["facet"] == "month"


def test_match_taxon_reads_v2_shape_and_rejects_no_match(fake_api, tmp_path):
    calls, state = fake_api
    state["responses"] = [
        FakeResponse({"usage": {"key": "BXWKF", "name": "Aedes Meigen, 1818", "rank": "GENUS", "status": "ACCEPTED"},
                      "diagnostics": {"matchType": "EXACT", "confidence": 92}}),
        FakeResponse({"diagnostics": {"matchType": "NONE"}})]
    m = gbif.match_taxon("Aedes", CK, cache_dir=tmp_path)
    assert m["key"] == "BXWKF" and m["rank"] == "GENUS" and m["matchType"] == "EXACT"
    assert calls[0][0].endswith("/v2/species/match") and ("checklistKey", CK) in calls[0][1]
    with pytest.raises(LookupError):
        gbif.match_taxon("Nonexistus", CK, cache_dir=tmp_path)


def test_record_to_row_prefers_pinned_checklist_taxonomy():
    rec = _record(1, genus="BackboneGenus", issues=["A", "B"], classifications={CK: {
        "usage": {"name": "Aedes caspius (Pallas, 1771)"},
        "classification": [{"rank": "FAMILY", "name": "Culicidae"}, {"rank": "GENUS", "name": "Aedes"},
                           {"rank": "SPECIES", "name": "Aedes caspius"}]}})
    row = gbif.record_to_row(rec, CK)
    assert row["genus"] == "Aedes" and row["species"] == "Aedes caspius" and row["issues"] == "A;B"
    assert gbif.record_to_row(rec, None)["genus"] == "BackboneGenus"


def test_fetch_records_returns_expected_columns(fake_api, tmp_path):
    _, state = fake_api
    state["total"] = 10
    df = gbif.fetch_records("X", ["MA"], CK, cache_dir=tmp_path)
    assert list(df.columns) == gbif.RECORD_COLUMNS and len(df) == 10
    assert str(df["month"].dtype) == "Int64"


# ----------------------------------------------------------------------------------------------------- filters
def _frame(rows):
    df = gbif.records_to_frame(rows)
    return df


def test_drop_missing_and_zero_coords():
    df = _frame([_record(1), _record(2, decimalLatitude=None), _record(3, decimalLatitude=0, decimalLongitude=0),
                 _record(4, decimalLatitude=0.0, decimalLongitude=5.0)])
    kept, n = F.drop_missing_coords(df)
    assert n == 2 and set(kept["gbifID"]) == {"1", "4"}       # lat 0 alone is a real place (equator)


def test_uncertainty_removes_known_large_keeps_unknown_flagged():
    df = _frame([_record(1, coordinateUncertaintyInMeters=50), _record(2, coordinateUncertaintyInMeters=20000),
                 _record(3), _record(4, coordinateUncertaintyInMeters=10000)])
    kept, n = F.filter_uncertainty(df, 10000)
    assert n == 1 and set(kept["gbifID"]) == {"1", "3", "4"}
    assert kept.set_index("gbifID")["uncertainty_unknown"].to_dict() == {"1": False, "3": True, "4": False}


def test_missing_month_is_flagged_not_dropped():
    kept, n = F.flag_missing_month(_frame([_record(1), _record(2, month=None)]))
    assert n == 0 and len(kept) == 2 and kept["month_missing"].tolist() == [False, True]


def test_duplicates_same_place_date_dataset_genus():
    a = _record(1, decimalLatitude=33.123449)
    b = _record(2, decimalLatitude=33.12344)          # equal after rounding to 4 dp -> duplicate
    c = _record(3, decimalLatitude=33.12344, datasetKey="ds2")   # other dataset -> kept
    d = _record(4, decimalLatitude=33.12344, genus="Culex")      # other genus -> kept
    e = _record(5, decimalLatitude=33.12344, eventDate="2020-05-02")
    kept, n = F.drop_duplicates(_frame([a, b, c, d, e]))
    assert n == 1 and set(kept["gbifID"]) == {"1", "3", "4", "5"}


def test_areal_status_is_separated_not_lost():
    df = _frame([_record(1), _record(2, datasetKey="areal"), _record(3, datasetKey="areal")])
    kept, n = F.remove_areal_status(df, ["areal"])
    points, areal = F.split_areal_status(df, ["areal"])
    assert n == 2 and kept["gbifID"].tolist() == ["1"]
    assert len(points) + len(areal) == len(df) and set(areal["gbifID"]) == {"2", "3"}


def test_drop_before_year_and_missing_year():
    df = _frame([_record(1, year=1980), _record(2, year=1981), _record(3, year=None)])
    kept, n = F.drop_before_year(df, 1981)
    assert n == 2 and kept["gbifID"].tolist() == ["2"]


def test_apply_quality_filters_logs_every_step():
    cfg = {"areal_status_datasets": ["areal"], "max_coordinate_uncertainty_m": 10000, "filters": {"year_min": 1981}}
    df = _frame([_record(1), _record(2, datasetKey="areal"), _record(3, decimalLatitude=None),
                 _record(4, coordinateUncertaintyInMeters=1e6), _record(5, year=1970), _record(6, decimalLatitude=33.01)])
    out, steps = F.apply_quality_filters(df, cfg)
    assert dict(steps) == {"areal_status_datasets": 1, "missing_or_zero_coords": 1, "coordinate_uncertainty": 1,
                           "year_min": 1, "duplicates": 1, "missing_month_flag": 0}
    assert out["gbifID"].tolist() == ["1"]
    assert {"uncertainty_unknown", "month_missing"} <= set(out.columns)


# -------------------------------------------------------------------------------------------------------- cells
def test_assign_cell_basic_edges_and_bounds():
    assert F.assign_cell(33.6, -7.4, 0.5) == "0.5:247:345"
    assert F.assign_cell(33.5, -7.0, 0.5) == "0.5:247:346"         # exactly on an edge -> cell to the north/east
    assert F.assign_cell(33.4999, -7.0001, 0.5) == "0.5:246:345"
    assert F.assign_cell(90, 180, 0.5) == "0.5:359:719"           # outer edge clipped into the last cell
    assert F.assign_cell(33.6, -7.4, 0.25) != F.assign_cell(33.6, -7.4, 0.5)
    lat0, lat1, lon0, lon1 = F.cell_bounds(F.assign_cell(33.6, -7.4, 0.5))
    assert (lat0, lat1, lon0, lon1) == (33.5, 34.0, -7.5, -7.0) and lat0 <= 33.6 < lat1 and lon0 <= -7.4 < lon1
    with pytest.raises(ValueError):
        F.assign_cell(91, 0, 0.5)


def test_assign_cells_matches_scalar_version():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"decimalLatitude": rng.uniform(-89, 89, 200), "decimalLongitude": rng.uniform(-179, 179, 200)})
    out = F.assign_cells(df, 0.25)
    expected = [F.assign_cell(a, b, 0.25) for a, b in zip(df.decimalLatitude, df.decimalLongitude)]
    assert out["cell_0.25"].tolist() == expected
