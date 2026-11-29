"""Field investigations: full workflow, permissions, audit trail, persistence, effect on priorities."""
import json
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from app.backend.main import app

COORD = {"Authorization": "Bearer coordinator-token-123456"}
EXPERT = {"Authorization": "Bearer expert-token-1234567890"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MV_DATABASE_PATH", str(tmp_path / "db.sqlite3"))
    monkeypatch.setenv("MV_UPLOAD_DIR", str(tmp_path / "up"))
    monkeypatch.setenv("MV_COORDINATOR_TOKENS", json.dumps({"team-a": "coordinator-token-123456"}))
    monkeypatch.setenv("MV_EXPERT_TOKENS", json.dumps({"dr-x": "expert-token-1234567890"}))
    with TestClient(app) as c:
        yield c


def high_cell(client, genus="Culex"):
    body = client.get("/api/surveillance/priorities", params={"genus": genus}).json()
    return next(c for c in body["cells"] if c["category"] == "high")


def test_full_workflow_is_auditable_and_feeds_the_priorities(client):
    cell = high_cell(client)
    assert client.post("/api/investigations", json={"cell_id": cell["cell"], "genus": "Culex"}).status_code == 401
    inv = client.post("/api/investigations", json={"cell_id": cell["cell"], "genus": "Culex"}, headers=COORD).json()
    assert inv["status"] == "planned" and inv["priority_category"] == "high" and "rank" in inv["reason"]
    url = f"/api/investigations/{inv['investigation_id']}"

    finding = {"visit_date": (date.today() - timedelta(days=1)).isoformat(), "outcome": "mosquitoes_found",
               "genus_reported": "Culex", "sites_inspected": 6, "method": "larval dipping"}
    assert client.post(f"{url}/findings", json=finding, headers=COORD).status_code == 409   # not started yet
    client.post(f"{url}/events", json={"status": "in_progress"}, headers=COORD)
    assert client.post(f"{url}/events", json={"status": "completed"}, headers=COORD).status_code == 400  # no finding
    assert client.post(f"{url}/findings", json={**finding, "genus_reported": None}, headers=COORD).status_code == 400
    future = {**finding, "visit_date": (date.today() + timedelta(days=3)).isoformat()}
    assert client.post(f"{url}/findings", json=future, headers=COORD).status_code == 400
    assert client.post(f"{url}/findings", json=finding, headers=COORD).status_code == 201
    client.post(f"{url}/events", json={"status": "completed"}, headers=COORD)
    client.post(f"{url}/events", json={"status": "awaiting_verification"}, headers=COORD)

    # before an expert decides, the finding is not evidence
    before = client.get(f"/api/surveillance/cells/{cell['cell']}", params={"genus": "Culex"}).json()
    assert before["category"] == "high" and before["field_visits"][0]["status"] == "awaiting_verification"
    assert client.post(f"{url}/events", json={"status": "verified", "note": "ok"}, headers=COORD).status_code == 403
    assert client.post(f"{url}/events", json={"status": "verified"}, headers=EXPERT).status_code == 400   # needs a note
    done = client.post(f"{url}/events", json={"status": "verified", "note": "Larvae identified as Culex."},
                       headers=EXPERT).json()
    assert done["status"] == "verified" and done["next_statuses"] == []
    assert [e["status"] for e in done["events"]] == ["planned", "in_progress", "completed", "awaiting_verification",
                                                     "verified"]
    assert done["events"][-1]["actor"] == "dr-x" and done["events"][0]["actor"] == "team-a"
    assert client.post(f"{url}/events", json={"status": "in_progress"}, headers=EXPERT).status_code == 409

    after = client.get(f"/api/surveillance/cells/{cell['cell']}", params={"genus": "Culex"}).json()
    assert after["category"] == "known_recent_presence"                 # verified field evidence now counts
    s = client.get("/api/investigations/summary").json()
    assert s["by_status"]["verified"] == 1 and s["verified_found"] == 1 and s["planned_from_high_priority"] == 1


def test_none_found_never_becomes_absence_and_records_persist(client, tmp_path):
    cell = high_cell(client, "Aedes")
    inv = client.post("/api/investigations", json={"cell_id": cell["cell"], "genus": "Aedes"}, headers=COORD).json()
    url = f"/api/investigations/{inv['investigation_id']}"
    client.post(f"{url}/events", json={"status": "in_progress"}, headers=COORD)
    client.post(f"{url}/findings", json={"visit_date": date.today().isoformat(), "outcome": "none_found",
                                         "sites_inspected": 4}, headers=COORD)
    for status in ("completed", "awaiting_verification"):
        client.post(f"{url}/events", json={"status": status}, headers=COORD)
    client.post(f"{url}/events", json={"status": "verified", "note": "Visit confirmed."}, headers=EXPERT)
    after = client.get(f"/api/surveillance/cells/{cell['cell']}", params={"genus": "Aedes"}).json()
    assert after["category"] == "high"                                   # nothing found is not absence
    with TestClient(app) as again:                                        # a restarted API still has the record
        assert again.get(url).json()["status"] == "verified"


def test_insufficient_evidence_goes_back_to_the_field_and_cancel(client):
    cell = high_cell(client)
    inv = client.post("/api/investigations", json={"cell_id": cell["cell"], "genus": "Culex"}, headers=EXPERT).json()
    url = f"/api/investigations/{inv['investigation_id']}"
    client.post(f"{url}/events", json={"status": "in_progress"}, headers=EXPERT)
    client.post(f"{url}/findings", json={"visit_date": date.today().isoformat(), "outcome": "mosquitoes_found",
                                         "genus_reported": "unknown", "sites_inspected": 1}, headers=EXPERT)
    for status in ("completed", "awaiting_verification"):
        client.post(f"{url}/events", json={"status": status}, headers=EXPERT)
    back = client.post(f"{url}/events", json={"status": "insufficient_evidence", "note": "No photo; genus unclear."},
                       headers=EXPERT).json()
    assert back["next_statuses"] == ["in_progress"]
    other = client.post("/api/investigations", json={"cell_id": cell["cell"], "genus": "Culex"}, headers=COORD).json()
    cancelled = client.post(f"/api/investigations/{other['investigation_id']}/events",
                            json={"status": "cancelled", "note": "No access"}, headers=COORD).json()
    assert cancelled["status"] == "cancelled"
    assert client.post("/api/investigations", json={"cell_id": "0.5:1:1", "genus": "Culex"},
                       headers=COORD).status_code == 404
