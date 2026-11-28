"""Mask correction API: serve SAM 2 drafts, save a person's corrected masks, export the finished gold set.

Folder (unzip notebook 04's mask_proposals_v1.zip here; git-ignored because the photos are CC BY-NC-SA data):
    data/processed/segmentation/mask_proposals_v1/
        manifest.csv            one row per photo (mask_id, order, class_label, check_first, ...)
        images/<mask_id>.jpg    the crop to annotate
        proposals/<mask_id>.png SAM 2 draft (white = mosquito)
        corrected/<mask_id>.png the saved mask, written by this API
        corrected/<mask_id>.json status, annotator, times, pixels added/removed compared with the draft

Saving needs MV_ANNOTATOR_TOKEN (a secret you choose) so that nothing else on the network can overwrite masks.
"""
from __future__ import annotations

import csv
import hmac
import io
import json
import os
import re
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, UnidentifiedImageError

router = APIRouter(prefix="/api/masks", tags=["mask annotation"])
ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
STATUSES = ("accepted", "needs_second_review", "unusable")
MAX_MASK_BYTES = 8 * 1024 * 1024


def mask_dir() -> Path:
    configured = os.environ.get("MV_MASK_DIR")
    if configured:
        return Path(configured)
    from mosquitovision.utils.config import repo_path

    return repo_path("data/processed/segmentation/mask_proposals_v1")


def _manifest() -> List[Dict[str, str]]:
    path = mask_dir() / "manifest.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return sorted(rows, key=lambda r: int(r.get("order") or 0))


def _row(mask_id: str) -> Dict[str, str]:
    if not ID_PATTERN.match(mask_id):
        raise HTTPException(status_code=400, detail="Invalid mask id.")
    for row in _manifest():
        if row["mask_id"] == mask_id:
            return row
    raise HTTPException(status_code=404, detail="Unknown mask id.")


def _record(mask_id: str) -> Optional[Dict[str, Any]]:
    path = mask_dir() / "corrected" / f"{mask_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def require_annotator(authorization: Optional[str] = Header(default=None)) -> str:
    expected = os.environ.get("MV_ANNOTATOR_TOKEN", "")
    if not expected:
        raise HTTPException(status_code=503, detail="Saving is switched off: set MV_ANNOTATOR_TOKEN before starting "
                                                    "the API (see docs/MASK_ANNOTATION_WORKFLOW.md).")
    supplied = authorization[7:] if authorization and authorization.startswith("Bearer ") else ""
    if not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Wrong or missing annotator token.",
                            headers={"WWW-Authenticate": "Bearer"})
    return os.environ.get("MV_ANNOTATOR_ID", "annotator-1")


@router.get("")
def list_masks() -> Dict[str, Any]:
    rows = _manifest()
    items, counts = [], {"total": len(rows), "todo": 0, **{s: 0 for s in STATUSES}}
    for row in rows:
        rec = _record(row["mask_id"])
        status = rec["status"] if rec else "todo"
        counts[status] += 1
        items.append({"mask_id": row["mask_id"], "order": int(row["order"]), "class_label": row.get("class_label"),
                      "check_first": row.get("check_first", ""), "area_share": row.get("area_share"),
                      "status": status, "edited_pixels": (rec or {}).get("edited_pixels")})
    return {"available": bool(rows), "folder": str(mask_dir()), "counts": counts, "items": items}


@router.get("/export.zip")
def export() -> Response:
    """Photos + saved masks + manifest of every finished item, for notebook 05 (U-Net training)."""
    base, buffer = mask_dir(), io.BytesIO()
    finished = []
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for row in _manifest():
            rec = _record(row["mask_id"])
            if not rec:
                continue
            finished.append({**row, **{k: rec.get(k) for k in ("status", "annotator", "edited_pixels",
                                                                "added_pixels", "removed_pixels", "seconds_spent",
                                                                "notes", "saved_at")}})
            z.write(base / "images" / f"{row['mask_id']}.jpg", f"images/{row['mask_id']}.jpg")
            if rec["status"] != "unusable":
                z.write(base / "corrected" / f"{row['mask_id']}.png", f"masks/{row['mask_id']}.png")
        if not finished:
            raise HTTPException(status_code=404, detail="No saved masks yet.")
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=list(finished[0]))
        writer.writeheader()
        writer.writerows(finished)
        z.writestr("gold_manifest.csv", text.getvalue())
        notice = base / "LICENSE_AND_ATTRIBUTION.txt"
        if notice.is_file():
            z.write(notice, "LICENSE_AND_ATTRIBUTION.txt")
    return Response(buffer.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="mask_gold_set.zip"'})


@router.get("/{mask_id}")
def get_mask(mask_id: str) -> Dict[str, Any]:
    row = _row(mask_id)
    return {**row, "record": _record(mask_id)}


@router.get("/{mask_id}/image")
def get_image(mask_id: str) -> FileResponse:
    _row(mask_id)
    return FileResponse(mask_dir() / "images" / f"{mask_id}.jpg", media_type="image/jpeg")


@router.get("/{mask_id}/mask")
def get_mask_png(mask_id: str, source: Literal["current", "proposal"] = "current") -> FileResponse:
    _row(mask_id)
    saved = mask_dir() / "corrected" / f"{mask_id}.png"
    path = saved if source == "current" and saved.is_file() else mask_dir() / "proposals" / f"{mask_id}.png"
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})


def _binary(data: bytes, size) -> np.ndarray:
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The mask is not a readable PNG.")
    if im.format != "PNG" or im.size != size:
        raise HTTPException(status_code=400, detail=f"The mask must be a PNG of {size[0]}x{size[1]} pixels.")
    # white = mosquito. A transparent pixel is background whatever its colour (browsers may export either style).
    values = np.asarray(im.convert("L"))
    if im.mode in ("RGBA", "LA", "PA"):
        values = np.where(np.asarray(im.getchannel("A")) < 128, 0, values)
    return values > 127


@router.put("/{mask_id}")
async def save_mask(mask_id: str, status: Literal["accepted", "needs_second_review", "unusable"] = Form(...),
                    notes: str = Form(default="", max_length=2000), seconds_spent: float = Form(default=0, ge=0),
                    mask: Optional[UploadFile] = File(default=None),
                    authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    annotator = require_annotator(authorization)
    _row(mask_id)
    base = mask_dir()
    with Image.open(base / "images" / f"{mask_id}.jpg") as photo:
        size = photo.size
    record: Dict[str, Any] = {"mask_id": mask_id, "status": status, "annotator": annotator, "notes": notes.strip(),
                              "seconds_spent": round(seconds_spent, 1), "proposal_method": "SAM 2 (box prompt)",
                              "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out = base / "corrected"
    out.mkdir(parents=True, exist_ok=True)
    if status != "unusable":
        if mask is None:
            raise HTTPException(status_code=400, detail="A mask is required unless the photo is marked unusable.")
        data = await mask.read(MAX_MASK_BYTES + 1)
        if len(data) > MAX_MASK_BYTES:
            raise HTTPException(status_code=413, detail="Mask file too large.")
        new = _binary(data, size)
        if not new.any():
            raise HTTPException(status_code=400, detail="The mask is empty. Mark the photo unusable instead.")
        with Image.open(base / "proposals" / f"{mask_id}.png") as draft:
            old = np.asarray(draft.convert("L")) > 127
        record.update(mask_pixels=int(new.sum()), added_pixels=int((new & ~old).sum()),
                      removed_pixels=int((old & ~new).sum()))
        record["edited_pixels"] = record["added_pixels"] + record["removed_pixels"]
        part = out / f"{mask_id}.png.part"
        Image.fromarray(new.astype(np.uint8) * 255).save(part, format="PNG")
        part.replace(out / f"{mask_id}.png")
    else:
        (out / f"{mask_id}.png").unlink(missing_ok=True)
    previous = _record(mask_id)
    record["first_saved_at"] = (previous or {}).get("first_saved_at", record["saved_at"])
    (out / f"{mask_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record
