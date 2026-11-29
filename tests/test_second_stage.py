"""Second analysis stage (crop -> U-Net mask, Classifier V2, Grad-CAM) with fake models: wiring, storage, honesty."""
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.backend.main import app, get_classifier, get_detector, get_second_stage
from app.backend.vision import SecondStage
from mosquitovision.classification.v2_quick import square_crop


class FakeClassifier:
    def predict(self, image):
        return {"label": "Culex", "confidence": 0.9, "certain": True, "threshold": 0.4, "message": "",
                "probabilities": {"Aedes": 0.05, "Anopheles": 0.05, "Culex": 0.9}, "disclaimer": "AI only."}


class FakeDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, image):
        return {"model_version": "fake", "confidence_threshold": 0.25, "boxes": self.boxes}


class FakeV2:
    def predict(self, crop):
        return {"model_version": "v2", "label": "Aedes", "probabilities": {"Aedes": 0.6, "Anopheles": 0.3, "Culex": 0.1},
                "top_probability": 0.6, "review_recommended": True, "review_threshold": 0.737}, np.ones((224, 224))


class FakeUNet:
    def segment(self, crop):
        mask = np.zeros((crop.height, crop.width), bool)
        mask[: crop.height // 2] = True
        return mask


def stage(with_models=True):
    s = SecondStage.__new__(SecondStage)
    s.classifier, s.segmenter = (FakeV2(), FakeUNet()) if with_models else (None, None)
    s.classifier_error = s.segmenter_error = None if with_models else "not installed"
    return s


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MV_DATABASE_PATH", str(tmp_path / "db.sqlite3"))
    monkeypatch.setenv("MV_UPLOAD_DIR", str(tmp_path / "uploads"))
    app.dependency_overrides[get_classifier] = lambda: FakeClassifier()
    yield
    app.dependency_overrides.clear()


def upload(boxes, second):
    app.dependency_overrides[get_detector] = lambda: FakeDetector(boxes)
    app.dependency_overrides[get_second_stage] = lambda: second
    buffer = io.BytesIO()
    Image.new("RGB", (200, 100), (90, 120, 80)).save(buffer, format="PNG")
    with TestClient(app) as c:
        r = c.post("/api/observations", files={"file": ("a.png", buffer.getvalue(), "image/png")},
                   data={"location_consent": "false"})
        assert r.status_code == 201, r.text
        body = r.json()
        visuals = {k: c.get(f"/api/observations/{body['observation_id']}/visual/{k}").status_code for k in ("crop", "mask", "cam")}
        stored = c.get("/api/observations").json()["items"][0]["model_output"]
    return body["prediction"], visuals, stored


def test_crop_mask_classifier_and_gradcam_are_produced_and_stored(client):
    box = [{"x0": 0.2, "y0": 0.2, "x1": 0.4, "y1": 0.8, "confidence": 0.9}]
    p, visuals, stored = upload(box, stage())
    assert p["label"] == "Culex"                                   # V1 output untouched
    assert p["classifier_v2"]["label"] == "Aedes" and p["classifier_v2"]["review_recommended"] is True
    assert 0.4 < p["segmentation"]["area_share"] < 0.6 and "not a measured accuracy" in p["segmentation"]["note"]
    assert p["morphology"]["status"] == "not_available"
    assert visuals == {"crop": 200, "mask": 200, "cam": 200}
    assert stored["classifier_v2"]["label"] == "Aedes"


def test_no_box_or_no_models_gives_reasons_not_results(client):
    p, visuals, _ = upload([], stage())
    assert p["segmentation"]["status"] == "not_run" and "no mosquito" in p["segmentation"]["reason"]
    assert visuals == {"crop": 404, "mask": 404, "cam": 404}
    p, visuals, _ = upload([{"x0": 0.1, "y0": 0.1, "x1": 0.5, "y1": 0.5, "confidence": 0.8}], stage(False))
    assert p["classifier_v2"] == {"status": "not_run", "reason": "not installed"}
    assert visuals["crop"] == 200 and visuals["mask"] == 404


def test_square_crop_matches_the_training_rule():
    image = Image.new("RGB", (1000, 500))
    crop = square_crop(image, (0.4, 0.4, 0.5, 0.6))          # box 100 x 100 px -> side 110
    assert crop.size == (110, 110)
    edge = square_crop(image, (0.0, 0.0, 0.05, 0.1))          # shifted inside the image
    assert edge.size == (55, 55)
