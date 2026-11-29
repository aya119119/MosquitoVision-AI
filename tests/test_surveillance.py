"""Surveillance coverage, priority and evaluation: the scientific guarantees of Phase 1."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mosquitovision.surveillance import coverage as C
from mosquitovision.surveillance import evaluate as EV
from mosquitovision.surveillance import evidence as E
from mosquitovision.surveillance import priority as P
from mosquitovision.utils.config import load_config

SET = load_config()["surveillance"]


def grid(n=10):
    rows = [{"index": k, "lat": 40.25 + 0.5 * i, "lon": 0.25 + 0.5 * j} for k, (i, j) in
            enumerate((i, j) for i in range(n) for j in range(n))]
    cells = pd.DataFrame(rows)
    rc = [C.cell_index(a, b) for a, b in zip(cells.lat, cells.lon)]
    cells["row"], cells["col"] = [r for r, _ in rc], [c for _, c in rc]
    cells["cell"] = [f"0.5:{r}:{c}" for r, c in rc]
    return cells


def unit(cells, k, year, aedes=1, culex=0):
    c = cells.iloc[k]
    return {"cell": c.cell, "lat": c.lat, "lon": c.lon, "year": year, "month": 6, "n_records": 1, "has_Aedes": aedes,
            "has_Anopheles": 0, "has_Culex": culex, "row": c.row, "col": c.col, "source": "gbif"}


def test_coverage_categories_never_say_absent():
    cells = grid(3)
    units = pd.DataFrame([unit(cells, 0, 2024), unit(cells, 1, 2010), unit(cells, 2, 2024, aedes=0, culex=1)])
    cov = C.coverage_table(cells, units, "Aedes", 2025, 5).set_index("cell")
    assert list(cov.coverage.iloc[:4]) == ["recent_records", "older_records_only", "genus_not_recorded", "no_records"]
    assert all("absent" not in C.describe(k, "Aedes") or "not" in C.describe(k, "Aedes") for k in C.CATEGORIES)
    added = pd.concat([units, pd.DataFrame([unit(cells, 3, 2025)])])
    assert C.coverage_table(cells, added, "Aedes", 2025, 5).set_index("cell").coverage.iloc[3] == "recent_records"


def test_records_after_as_of_year_never_reach_the_score():
    cells = grid()
    base = pd.DataFrame([unit(cells, 44, 2019), unit(cells, 45, 2019)])
    later = pd.concat([base, pd.DataFrame([unit(cells, 54, 2022), unit(cells, 55, 2022)])])
    a = P.prioritise(cells, base, "Aedes", 2020, SET)
    b = P.prioritise(cells, later, "Aedes", 2020, SET)
    pd.testing.assert_series_equal(a["score"], b["score"])


def test_unverified_ai_flags_but_never_scores_while_confirmed_counts():
    cells = grid()
    units = pd.DataFrame([unit(cells, 44, 2024)])
    c = cells.iloc[46]
    unverified = [{"lat": c.lat, "lon": c.lon, "year": 2025, "month": 5, "escalation": ["x"]}] * 3
    plain = P.prioritise(cells, units, "Aedes", 2025, SET)
    flagged = P.prioritise(cells, units, "Aedes", 2025, SET, unverified=unverified)
    pd.testing.assert_series_equal(plain["score"], flagged["score"])
    assert flagged.set_index("cell").loc[c.cell, "verification_needed"] == 3
    confirmed = C.add_platform_records(units, [{"lat": c.lat, "lon": c.lon, "year": 2025, "month": 5, "genus": "Aedes"}])
    after = P.prioritise(cells, confirmed, "Aedes", 2025, SET).set_index("cell")
    assert after.loc[c.cell, "category"] == "known_recent_presence" and after.loc[c.cell, "verified_platform_records"] == 1


def test_platform_split_and_escalation():
    base = {"prediction_id": "p", "latitude": 41.0, "longitude": 1.0, "created_at": "2026-05-01T10:00:00+00:00",
            "predicted_label": "Anopheles",
            "model_output": {"detection": {"boxes": []}, "classifier_v2": {"status": "ok", "label": "Aedes",
                             "review_recommended": True, "top_probability": 0.6, "review_threshold": 0.737}}}
    confirmed, unverified = E.split_platform([{**base, "decision": None},
                                              {**base, "decision": "corrected", "verified_label": "Culex"},
                                              {**base, "decision": "rejected"},
                                              {**base, "decision": None, "latitude": None}])
    assert [c["genus"] for c in confirmed] == ["Culex"] and len(unverified) == 1
    reasons = " | ".join(unverified[0]["escalation"])
    assert "no mosquito" in reasons and "below the operational review threshold" in reasons and "disagree" in reasons


def test_suitability_only_for_allowed_genera_and_not_where_extrapolating():
    cells = grid(3)
    units = pd.DataFrame([unit(cells, 4, 2024, culex=1)])
    suit = pd.DataFrame({"cell": cells.cell, "suit_score": np.linspace(0, 1, 9), "suit_extrapolated": [0.0] * 8 + [0.9]})
    settings = {**SET, "weights": {**SET["weights"], "suitability": 1.0}}
    a = P.prioritise(cells, units, "Aedes", 2025, settings, suitability=suit)
    assert a["suitability"].notna().sum() == 8 and np.isnan(a["suitability"].iloc[8])
    c = P.prioritise(cells, units, "Culex", 2025, settings, suitability=suit)
    assert c["suitability"].isna().all() and "No reliable suitability" in c["suitability_note"].iloc[0]


def test_score_is_reproducible():
    cells = grid()
    units = pd.DataFrame([unit(cells, k, 2015 + k % 8) for k in range(0, 100, 7)])
    a, b = (P.prioritise(cells, units, "Aedes", 2025, SET) for _ in range(2))
    pd.testing.assert_frame_equal(a.drop(columns=[]), b)
    assert P.inputs_hash(units, SET) == P.inputs_hash(units.copy(), SET)


def test_evaluation_recovers_spread_to_neighbours_and_refuses_too_few():
    cells = grid(12)
    rng = np.random.default_rng(0)
    rows = [unit(cells, k, 2015) for k in (65, 66, 77, 78)]
    near = [k for k in range(len(cells)) if abs(k // 12 - 6) <= 1 and abs(k % 12 - 6) <= 1 and k not in (65, 66, 77, 78)]
    rows += [unit(cells, k, 2022) for k in near] + [unit(cells, int(k), 2022) for k in rng.choice(144, 4)]
    units = pd.DataFrame(rows)
    settings = {**SET, "evaluation": {**SET["evaluation"], "min_positives": 5, "bootstrap": 50, "sensitivity_draws": 5}}
    r = EV.evaluate_genus(cells, units, "Aedes", settings)
    m = r["universes"]["all_candidates"]["metrics"]
    assert r["status"] == "evaluated" and m["engine"]["ap"] > 3 * m["random"]["ap"]
    few = EV.evaluate_genus(cells, units, "Aedes", {**settings, "evaluation": {**settings["evaluation"], "min_positives": 500}})
    assert few["status"] == "not_evaluated"


def test_found_in_top_handles_ties_fairly():
    y = np.array([1, 0, 0, 0]); s = np.zeros(4)
    assert EV.found_in_top(y, s, 2) == pytest.approx(0.5)


def test_api_priorities_cells_and_withheld_maps(tmp_path, monkeypatch):
    monkeypatch.setenv("MV_DATABASE_PATH", str(tmp_path / "db.sqlite3"))
    monkeypatch.setenv("MV_UPLOAD_DIR", str(tmp_path / "up"))
    from app.backend.main import app

    with TestClient(app) as client:
        body = client.get("/api/surveillance/priorities", params={"genus": "Culex"}).json()
        assert body["suitability_used"] is False and "Not presence" in body["meaning"]
        assert {c["category"] for c in body["cells"]} <= {"high", "moderate", "low", "known_recent_presence",
                                                          "insufficient_information"}
        top = next(c for c in body["cells"] if c["category"] == "high")
        detail = client.get(f"/api/surveillance/cells/{top['cell']}", params={"genus": "Culex"}).json()
        assert detail["reasons"] and detail["inputs_hash"] == body["inputs_hash"]
        assert client.get("/api/surveillance/cells/0.5:1:1").status_code == 404
        assert client.get("/api/surveillance/priorities", params={"genus": "Bad"}).status_code == 422
        genera = client.get("/api/suitability").json()["genera"]
        assert "months" in genera["Aedes"] and "months" not in genera["Culex"] and genera["Culex"]["maps_withheld"]
