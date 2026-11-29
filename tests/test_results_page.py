"""The results endpoint reports only what result files contain, and says 'waiting' otherwise."""
import json

from fastapi.testclient import TestClient

from app.backend.main import app


def test_waiting_until_files_exist_then_measured(tmp_path, monkeypatch):
    monkeypatch.setenv("MV_RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("MV_DATABASE_PATH", str(tmp_path / "db.sqlite3"))
    monkeypatch.setenv("MV_UPLOAD_DIR", str(tmp_path / "up"))
    with TestClient(app) as client:
        sections = {s["id"]: s for s in client.get("/api/results").json()["sections"]}
        assert sections["classifier"]["status"] == "waiting" and not sections["classifier"]["numbers"]
        assert sections["experts"]["status"] == "measured"

        folder = tmp_path / "reports/visual_evaluation/classifier_v2"
        folder.mkdir(parents=True)
        (folder / "summary.csv").write_text("trained_on,tested_on,n,accuracy,balanced_accuracy,macro_f1\n"
                                            "ma,ma_val,10,0.9,0.9,0.9\nma,ma_test,20,0.8,0.75,0.7\n")
        (folder / "README.txt").write_text("Quick baseline: ...")
        folder = tmp_path / "reports/environmental_evaluation/suitability_v1"
        folder.mkdir(parents=True)
        (folder / "suitability.json").write_text(json.dumps({"info": {"records_after_quality_filters": 5,
            "study_cells": 9}, "genera": {"Culex": {"validation": [{"beats_both_baselines": False}],
            "background_sensitivity_rank_correlation": -0.7}}}))
        sections = {s["id"]: s for s in client.get("/api/results").json()["sections"]}
    c = sections["classifier"]
    assert c["status"] == "measured" and len(c["numbers"]) == 1 and "75.0%" in c["numbers"][0]["value"]
    assert "Quick baseline" in c["caveats"][0]
    assert {"label": "Culex map", "value": "Not reliable"} in sections["suitability"]["numbers"]
    assert sections["classifier"]["figures"] == []                      # no figure file, nothing offered
    with TestClient(app) as client:
        assert client.get("/api/results/figure/classifier_ma").status_code == 404
        assert client.get("/api/results/figure/..%2F..%2Fsecret").status_code == 404
