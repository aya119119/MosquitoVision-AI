"""Explore endpoints: GBIF records per cell, model drivers, and the weather reading (NASA POWER is mocked)."""
import pytest
from fastapi.testclient import TestClient

from app.backend import explore
from app.backend.main import app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MV_RESULTS_ROOT", str(tmp_path))
    monkeypatch.setenv("MV_WEATHER_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("MV_DATABASE_PATH", str(tmp_path / "db.sqlite3"))
    monkeypatch.setenv("MV_UPLOAD_DIR", str(tmp_path / "up"))
    with TestClient(app) as c:
        yield c


def test_context_counts_records_per_cell(client, tmp_path):
    assert client.get("/api/explore/context").status_code == 404
    folder = tmp_path / "reports/environmental_evaluation/suitability_v1"
    folder.mkdir(parents=True)
    (folder / "units.csv").write_text(
        "cell,lat,lon,date,year,month,n_records,has_Aedes,has_Anopheles,has_Culex\n"
        "a,33.75,-7.25,2016-02-03,2016,2,3,1,0,1\na,33.75,-7.25,2020-07-01,2020,7,1,1,0,0\n"
        "b,40.25,3.25,2021-07-01,2021,7,2,0,1,0\n")
    (folder / "importance.csv").write_text("genus,variable,pr_auc_drop_mean,pr_auc_drop_std\n"
                                           "Aedes,T2M_MIN,0.08,0.03\nAedes,season,0.02,0.01\n")
    body = client.get("/api/explore/context").json()
    a = next(r for r in body["records"] if r["lat"] == 33.75)
    assert a == {"lat": 33.75, "lon": -7.25, "cell_months": 2, "records": 4, "Aedes": 2, "Anopheles": 0,
                 "Culex": 1, "first_year": 2016, "last_year": 2020}
    assert body["drivers"]["Aedes"][0]["name"] == "Night-time (minimum) temperature"


def test_weather_summary_skips_missing_days_and_compares_with_normal(client, monkeypatch):
    days = {f"202611{d:02d}": (20.0 if d <= 25 else -999.0) for d in range(1, 29)}
    rain = {k: (2.0 if v > -998 else -999.0) for k, v in days.items()}
    daily = {"properties": {"parameter": {"T2M": days, "T2M_MIN": days, "T2M_MAX": days, "PRECTOTCORR": rain,
                                          "RH2M": {k: 70.0 for k in days}, "WS2M": {k: 3.0 for k in days}}}}
    month = {m: 0.0 for m in explore.MONTHS}
    clim = {"header": {"range": "2001-2025"},
            "properties": {"parameter": {"T2M": {**month, "NOV": 15.0}, "RH2M": {**month, "NOV": 72.0},
                                         "WS2M": month, "PRECTOTCORR": {**month, "NOV": 1.0}}}}
    monkeypatch.setattr(explore, "_get", lambda url, params, cache: daily if "daily" in url else clim)
    body = client.get("/api/explore/weather", params={"lat": 33.6, "lon": -7.6}).json()
    w = body["observed"]["windows"]["30"]
    assert body["observed"]["last_date"] == "20261125" and w["days"] == 25 and w["PRECTOTCORR"] == 50.0
    assert body["normal"]["PRECTOTCORR_month"] == 30.0 and body["forecast"] is None
    text = " ".join(e["text"] for e in body["explanations"])
    assert "warmer than the usual 15.0 °C for November (+5.0 °C)" in text and "wetter than" in text
