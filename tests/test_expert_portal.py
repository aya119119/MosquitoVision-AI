"""Tests for local image inference persistence and expert verification boundaries."""
import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.backend import store
from app.backend.main import app, get_classifier, get_detector, get_second_stage


class FakeClassifier:
    def predict(self, image):
        return {
            "label": "Aedes",
            "confidence": 0.81,
            "certain": True,
            "probabilities": {"Aedes": 0.81, "Anopheles": 0.12, "Culex": 0.07},
            "threshold": 0.4,
            "message": "Predicted group: Aedes",
            "disclaimer": "AI prediction only.",
        }


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MV_DATABASE_PATH", str(tmp_path / "portal.sqlite3"))
    monkeypatch.setenv("MV_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("MV_EXPERT_TOKENS", json.dumps({"reviewer-1": "test-token-not-a-secret"}))
    app.dependency_overrides[get_classifier] = lambda: FakeClassifier()
    app.dependency_overrides[get_detector] = lambda: None      # unit tests never load real model weights
    app.dependency_overrides[get_second_stage] = lambda: None
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), color=(60, 120, 80)).save(buffer, format="PNG")
    return buffer.getvalue()


def _upload(client, **data):
    response = client.post(
        "/api/observations",
        files={"file": ("sample.png", _png(), "image/png")},
        data=data,
    )
    assert response.status_code == 201
    return response.json()


def _expert_headers():
    return {"Authorization": "Bearer test-token-not-a-secret"}


def test_upload_stores_ai_prediction_separately_and_omits_location_by_default(client):
    response = _upload(client)

    assert response["verification"] is None
    assert response["prediction"]["label"] == "Aedes"
    saved = store.list_predictions()[0]
    assert saved["predicted_label"] == "Aedes"
    assert saved["decision"] is None
    assert saved["location_consent"] is False
    assert saved["latitude"] is None and saved["longitude"] is None
    assert store.summary() == {
        "observations": 1,
        "ai_predictions": 1,
        "expert_verifications": 0,
        "pending_expert_review": 1,
    }


def test_location_is_stored_only_with_consent_and_rounded(client):
    _upload(
        client,
        location_consent="true",
        latitude="12.345",
        longitude="-6.789",
    )

    saved = store.list_predictions()[0]
    assert saved["location_consent"] is True
    assert saved["latitude"] == 12.35
    assert saved["longitude"] == -6.79


def test_coordinates_without_consent_are_rejected(client):
    response = client.post(
        "/api/observations",
        files={"file": ("sample.png", _png(), "image/png")},
        data={"latitude": "12.3", "longitude": "-6.7"},
    )

    assert response.status_code == 400
    assert "consent" in response.json()["detail"].lower()
    assert store.summary()["observations"] == 0


def test_upload_rejects_non_image_payload(client):
    response = client.post(
        "/api/observations",
        files={"file": ("sample.png", b"not an image", "image/png")},
    )

    assert response.status_code == 400
    assert store.summary()["observations"] == 0


def test_review_queue_requires_authentication(client):
    response = client.get("/api/review-queue")

    assert response.status_code == 401


def test_expert_correction_is_separate_and_preserves_ai_prediction(client):
    uploaded = _upload(client)
    prediction_id = uploaded["prediction_id"]
    response = client.post(
        f"/api/predictions/{prediction_id}/verifications",
        headers=_expert_headers(),
        json={
            "decision": "corrected",
            "label": "Anopheles",
            "comment": "Correction by a configured reviewer.",
        },
    )

    assert response.status_code == 201
    assert response.json()["verification"]["verified_label"] == "Anopheles"
    saved = store.get_prediction(prediction_id)
    assert saved["predicted_label"] == "Aedes"
    assert saved["decision"] == "corrected"
    assert saved["verified_label"] == "Anopheles"
    assert len(store.list_verifications(prediction_id)) == 1
    assert client.get("/api/review-queue", headers=_expert_headers()).json()["items"] == []


def test_approval_must_match_prediction_and_rejection_has_no_label(client):
    uploaded = _upload(client)
    prediction_id = uploaded["prediction_id"]
    url = f"/api/predictions/{prediction_id}/verifications"
    wrong_approval = client.post(
        url,
        headers=_expert_headers(),
        json={"decision": "approved", "label": "Culex"},
    )
    assert wrong_approval.status_code == 422

    rejection = client.post(
        url,
        headers=_expert_headers(),
        json={"decision": "rejected", "comment": "Image cannot be identified."},
    )
    assert rejection.status_code == 201
    assert rejection.json()["verification"]["verified_label"] is None
    assert store.get_prediction(prediction_id)["predicted_label"] == "Aedes"


def test_upload_size_limit_is_enforced(client):
    response = client.post(
        "/api/observations",
        files={"file": ("sample.png", b"x" * (5 * 1024 * 1024 + 1), "image/png")},
    )

    assert response.status_code == 413
    assert store.summary()["observations"] == 0


class FakeDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, image):
        return {"model_version": "fake", "confidence_threshold": 0.25, "boxes": self.boxes}


@pytest.mark.parametrize("boxes", [[], [{"x0": 0.1, "y0": 0.2, "x1": 0.5, "y1": 0.6, "confidence": 0.9}]])
def test_detection_is_returned_and_stored_without_changing_the_genus_prediction(client, boxes):
    app.dependency_overrides[get_detector] = lambda: FakeDetector(boxes)

    response = _upload(client)

    assert response["prediction"]["label"] == "Aedes"
    assert response["prediction"]["detection"]["boxes"] == boxes
    stored = client.get("/api/observations").json()["items"][0]
    assert stored["model_output"]["detection"]["boxes"] == boxes


def test_missing_detector_is_reported_as_null(client):
    assert _upload(client)["prediction"]["detection"] is None


def test_suitability_is_404_until_results_exist_then_served(client, tmp_path, monkeypatch):
    path = tmp_path / "suitability.json"
    monkeypatch.setenv("MV_SUITABILITY_PATH", str(path))
    assert client.get("/api/suitability").status_code == 404
    genus = {"validation": [{"beats_both_baselines": False}], "background_sensitivity_rank_correlation": -0.7}
    path.write_text(json.dumps({"schema": 1, "genera": {"Culex": genus}}), encoding="utf-8")
    answer = client.get("/api/suitability")
    assert answer.status_code == 200 and answer.json()["schema"] == 1
    assert answer.json()["genera"]["Culex"]["reliability"]["level"] == "not_reliable"


def test_public_mode_hides_the_list_and_refuses_locations(client, monkeypatch):
    _upload(client)
    monkeypatch.setenv("MV_PUBLIC_MODE", "1")
    assert client.get("/api/health").json()["public_mode"] is True
    assert client.get("/api/observations").json()["items"] == []
    expert = {"Authorization": "Bearer test-token-not-a-secret"}
    assert len(client.get("/api/observations", headers=expert).json()["items"]) == 1
    answer = client.post("/api/observations", files={"file": ("a.png", _png(), "image/png")},
                         data={"location_consent": "true", "latitude": "33.5", "longitude": "-7.6"})
    assert answer.status_code == 400 and "switched off" in answer.json()["detail"]
