"""Mask correction API: drafts are served, saved masks are checked and recorded, nothing saves without the token."""
import csv
import io
import json
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.backend.main import app, get_classifier, get_detector, get_second_stage

TOKEN = "annotator-test-token-not-a-secret"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    base = tmp_path / "mask_proposals_v1"
    for sub in ("images", "proposals"):
        (base / sub).mkdir(parents=True)
    rows = []
    for k in range(3):
        mid = f"ma_train_{k:05d}"
        Image.new("RGB", (40, 30), (200, 190, 180)).save(base / "images" / f"{mid}.jpg")
        draft = np.zeros((30, 40), np.uint8)
        draft[10:20, 10:30] = 255
        Image.fromarray(draft).save(base / "proposals" / f"{mid}.png")
        rows.append({"order": 3 - k, "mask_id": mid, "class_label": "culex", "check_first": "", "area_share": "0.3"})
    with (base / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setenv("MV_MASK_DIR", str(base))
    monkeypatch.setenv("MV_ANNOTATOR_TOKEN", TOKEN)
    monkeypatch.setenv("MV_DATABASE_PATH", str(tmp_path / "db.sqlite3"))
    monkeypatch.setenv("MV_UPLOAD_DIR", str(tmp_path / "uploads"))
    return base


@pytest.fixture
def client(folder):
    app.dependency_overrides[get_classifier] = lambda: None
    app.dependency_overrides[get_detector] = lambda: None
    app.dependency_overrides[get_second_stage] = lambda: None
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def png(mask: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, format="PNG")
    return buf.getvalue()


def save(client, mid, status="accepted", mask=None, token=TOKEN):
    files = {"mask": ("m.png", png(mask), "image/png")} if mask is not None else None
    return client.put(f"/api/masks/{mid}", data={"status": status, "notes": "", "seconds_spent": "12"}, files=files,
                      headers={"Authorization": f"Bearer {token}"} if token else {})


def test_list_is_in_annotation_order_and_serves_drafts(client):
    body = client.get("/api/masks").json()
    assert body["available"] and [i["order"] for i in body["items"]] == [1, 2, 3]
    assert body["counts"]["todo"] == 3
    mid = body["items"][0]["mask_id"]
    assert client.get(f"/api/masks/{mid}/image").headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/masks/{mid}/mask").headers["content-type"] == "image/png"
    assert client.get("/api/masks/..%2Fsecret/image").status_code in (400, 404)


def test_saving_requires_the_token(client, monkeypatch):
    mask = np.zeros((30, 40), np.uint8)
    mask[5:25, 5:35] = 255
    assert save(client, "ma_train_00000", mask=mask, token=None).status_code == 401
    assert save(client, "ma_train_00000", mask=mask, token="wrong").status_code == 401
    monkeypatch.setenv("MV_ANNOTATOR_TOKEN", "")
    assert save(client, "ma_train_00000", mask=mask).status_code == 503


def test_saved_mask_is_recorded_with_its_corrections(client, folder):
    mask = np.zeros((30, 40), np.uint8)
    mask[10:20, 10:35] = 255                 # 5 columns added to the draft ...
    mask[10:12, 10:30] = 0                   # ... and 2 rows removed
    r = save(client, "ma_train_00000", mask=mask)
    assert r.status_code == 200, r.text
    rec = r.json()
    assert (rec["added_pixels"], rec["removed_pixels"]) == (50, 40)
    saved = np.asarray(Image.open(folder / "corrected" / "ma_train_00000.png"))
    assert set(np.unique(saved)) <= {0, 255} and (saved > 0).sum() == rec["mask_pixels"]
    current = np.asarray(Image.open(io.BytesIO(client.get("/api/masks/ma_train_00000/mask").content)))
    assert (current > 0).sum() == rec["mask_pixels"]                        # 'current' now returns the saved mask
    assert client.get("/api/masks").json()["counts"]["accepted"] == 1


def test_bad_masks_are_refused(client):
    assert save(client, "ma_train_00000", mask=np.zeros((30, 40), np.uint8)).status_code == 400   # empty
    assert save(client, "ma_train_00000", mask=np.full((10, 10), 255, np.uint8)).status_code == 400  # wrong size
    assert save(client, "ma_train_00000").status_code == 400                                  # no mask
    assert save(client, "nope_00001", mask=np.full((30, 40), 255, np.uint8)).status_code == 404


def test_unusable_needs_no_mask_and_export_contains_finished_items(client):
    assert save(client, "ma_train_00001", status="unusable").status_code == 200
    assert client.get("/api/masks/export.zip").status_code == 200
    mask = np.zeros((30, 40), np.uint8)
    mask[10:20, 10:30] = 255
    save(client, "ma_train_00002", mask=mask)
    z = zipfile.ZipFile(io.BytesIO(client.get("/api/masks/export.zip").content))
    names = set(z.namelist())
    assert {"gold_manifest.csv", "images/ma_train_00001.jpg", "images/ma_train_00002.jpg",
            "masks/ma_train_00002.png"} <= names and "masks/ma_train_00001.png" not in names
    rows = list(csv.DictReader(io.StringIO(z.read("gold_manifest.csv").decode())))
    assert {r["status"] for r in rows} == {"unusable", "accepted"} and json.dumps(rows)


def test_export_without_saved_masks_is_404(client):
    assert client.get("/api/masks/export.zip").status_code == 404


def test_opaque_and_transparent_png_styles_both_work(client):
    rgba = np.zeros((30, 40, 4), np.uint8)
    rgba[..., 3] = 255                       # opaque black background
    rgba[10:20, 10:30, :3] = 255             # opaque white mosquito
    r = client.put("/api/masks/ma_train_00000", data={"status": "accepted"},
                   files={"mask": ("m.png", png(rgba), "image/png")}, headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.json()["mask_pixels"] == 200
    rgba[..., 3] = 0
    rgba[10:20, 10:30, 3] = 255              # transparent background, white mosquito
    r = client.put("/api/masks/ma_train_00000", data={"status": "accepted"},
                   files={"mask": ("m.png", png(rgba), "image/png")}, headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.json()["mask_pixels"] == 200
