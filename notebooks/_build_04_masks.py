"""Builds notebooks/04_sam2_mask_proposals.ipynb (run: python notebooks/_build_04_masks.py).

All logic is in core/mosquitovision (segmentation/selection.py, segmentation/proposals.py, datasets/remote_zip.py).
The notebook clones the repository, so push the latest code first. Environment variables starting with MV_ let the
smoke test (tests/notebook_smoke/run_04.py) run it on a laptop with a few images.
"""
import json
from pathlib import Path

CELLS = [
    ("markdown", """# 04 · SAM 2 draft masks for the segmentation gold set

**What it does**
1. Takes the 300 photos chosen in `data/splits/mask_annotation_selection_v1.csv` (balanced over the six classes,
   sharpness and mosquito size; any first part of the list is balanced too).
2. Downloads **only those photos** from the 10.4 GB Mosquito Alert zip on Zenodo (it reads the zip's table of
   contents, then fetches each photo separately; about 0.5 GB instead of 10 GB).
3. Crops around each mosquito and asks **SAM 2** for a draft mask, using the dataset's bounding box as the prompt.
4. Flags doubtful drafts (`check_first`) so you can look at them first.

**Where to run it**
- **Kaggle:** Code → New Notebook → File → Import Notebook → this file. Settings: Accelerator **GPU T4 x2**,
  Internet **On**. Then **Save Version → Save & Run All**. Download the zip from the version's **Output** tab.
- **Colab:** Runtime → **T4 GPU** → Run all. Photos and drafts are saved in Drive; after a disconnect, Run all again.
- **No GPU left:** it also works on a CPU runtime (Colab CPU is fine), only slower: expect a few hours.

**At the end** `mask_proposals_v1.zip` is downloaded. Unzip it into
`data/processed/segmentation/mask_proposals_v1/` in the project, then open the dashboard page **Masks**.

The drafts are **not** ground truth. They become gold-set masks only after you have checked and saved each one."""),
    ("code", """# 1. Settings
import os
REPO_URL   = "https://github.com/aya119119/MosquitoVision-AI.git"
ENV = "kaggle" if os.path.isdir("/kaggle/working") else ("colab" if os.path.isdir("/content") else "local")
BASE = {"kaggle": "/kaggle/working", "colab": "/content", "local": os.getcwd()}[ENV]
REPO_DIR   = os.environ.get("MV_REPO_DIR", f"{BASE}/MosquitoVision-AI")
DRIVE_WORK = os.environ.get("MV_DRIVE_WORK",
    "/content/drive/MyDrive/MosquitoVision/segmentation/mask_proposals_v1" if ENV == "colab" else f"{BASE}/mask_proposals_work")
ZIP_URL    = "https://zenodo.org/api/records/15063886/files/mosquito_dataset_ai_v1.zip/content"
SAM_WEIGHTS = os.environ.get("MV_SAM_WEIGHTS", "sam2.1_b.pt")   # SAM 2.1 base, downloaded by Ultralytics
LIMIT      = int(os.environ.get("MV_LIMIT", "0"))                # 0 = all selected photos
WORKERS    = 8                                                   # parallel photo downloads"""),
    ("code", """# 2. Google Drive
if ENV == "colab":
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except ImportError:
        pass
import shutil
from pathlib import Path
if ENV == "kaggle":                       # continue an earlier run if its output was attached with "Add Input"
    for old in Path("/kaggle/input").rglob("rows"):
        if (old.parent / "images").is_dir():
            shutil.copytree(old.parent, DRIVE_WORK, dirs_exist_ok=True); print("reusing earlier drafts from", old.parent)
            break
os.makedirs(DRIVE_WORK, exist_ok=True)"""),
    ("code", """# 3. Code: clone the repository, install it and Ultralytics (SAM 2)
import subprocess, sys
if not os.environ.get("MV_REPO_DIR"):
    if not os.path.isdir(REPO_DIR):
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
    else:
        subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", REPO_DIR], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.210"], check=True)
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
sys.path.insert(0, os.path.join(REPO_DIR, "core"))
import torch
DEVICE = 0 if torch.cuda.is_available() else "cpu"
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (slow, smoke test only)")"""),
    ("code", """# 4. Which photos
import pandas as pd
from pathlib import Path
selection = pd.read_csv(Path(REPO_DIR) / "data/splits/mask_annotation_selection_v1.csv").sort_values("order")
if LIMIT:
    selection = selection.head(LIMIT)
print(len(selection), "photos"); print(selection.class_label.value_counts().to_string())"""),
    ("code", """# 5. Download only those photos from the Zenodo zip (already downloaded ones are skipped)
from mosquitovision.datasets.remote_zip import fetch_members
photo_dir = Path(DRIVE_WORK) / "photos"
fetched = fetch_members(ZIP_URL, ["images/" + f for f in selection.img_fName], photo_dir, workers=WORKERS)
failed = {k: v for k, v in fetched.items() if v.startswith("ERROR")}
print(len(fetched) - len(failed), "photos ready;", len(failed), "failed")
if failed:
    print(list(failed.items())[:5]); print("Run this cell again to retry the failed downloads.")"""),
    ("code", """# 6. SAM 2 drafts (photos whose draft already exists are skipped)
import json
import numpy as np
from PIL import Image
from ultralytics import SAM
from mosquitovision.segmentation import proposals as P
sam = SAM(SAM_WEIGHTS)
out = Path(DRIVE_WORK)
for sub in ("images", "proposals", "rows"):
    (out / sub).mkdir(parents=True, exist_ok=True)
done = 0
for r in selection.itertuples():
    photo_path = photo_dir / r.img_fName
    row_path = out / "rows" / f"{r.mask_id}.json"
    if row_path.exists() or not photo_path.exists():
        continue
    photo = P.open_photo(photo_path)
    if photo.size != (r.w, r.h):
        print("size differs from the dataset table, skipped:", r.img_fName, photo.size); continue
    crop = P.make_crop(photo, (r.x0, r.y0, r.x1, r.y1))
    result = sam(np.asarray(crop.image)[:, :, ::-1], bboxes=[list(crop.box)], device=DEVICE, verbose=False)[0]
    if result.masks is None or len(result.masks.data) == 0:
        mask, score = np.zeros((crop.image.height, crop.image.width), np.uint8), 0.0
    else:
        mask = (result.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
        score = float(result.boxes.conf[0]) if result.boxes is not None and len(result.boxes.conf) else float("nan")
    crop.image.save(out / "images" / f"{r.mask_id}.jpg", quality=95)
    Image.fromarray(mask).save(out / "proposals" / f"{r.mask_id}.png")
    stats = P.mask_stats(mask, crop.box)
    row = {"order": int(r.order), "mask_id": r.mask_id, "img_fName": r.img_fName, "class_label": r.class_label,
           "genus": r.genus if isinstance(r.genus, str) else "", "crop_x0": crop.origin[0], "crop_y0": crop.origin[1],
           "crop_x1": crop.origin[2], "crop_y1": crop.origin[3], "scale": round(crop.scale, 6),
           "box_x0": round(crop.box[0], 1), "box_y0": round(crop.box[1], 1), "box_x1": round(crop.box[2], 1),
           "box_y1": round(crop.box[3], 1), "sam_model": SAM_WEIGHTS, "sam_score": round(score, 4), **stats}
    row_path.write_text(json.dumps(row))
    done += 1
    if done % 25 == 0:
        print(done, "drafts made")
print("new drafts:", done)"""),
    ("code", """# 7. Manifest, contact sheet and zip
import json, shutil, zipfile
rows = pd.DataFrame([json.loads(p.read_text()) for p in sorted((out / "rows").glob("*.json"))]).sort_values("order")
rows.to_csv(out / "manifest.csv", index=False)
print(len(rows), "drafts;", (rows.check_first.fillna("") != "").sum(), "flagged to check first")
print(rows.check_first.fillna("").str.split(";").explode().value_counts().drop("", errors="ignore").to_string())
tiles = []
for r in rows.head(24).itertuples():
    im = P.overlay(Image.open(out / "images" / f"{r.mask_id}.jpg"), np.asarray(Image.open(out / "proposals" / f"{r.mask_id}.png")))
    im.thumbnail((256, 256)); tile = Image.new("RGB", (256, 256), "white"); tile.paste(im); tiles.append(tile)
sheet = Image.new("RGB", (256 * 6, 256 * ((len(tiles) + 5) // 6)), "white")
for k, t in enumerate(tiles):
    sheet.paste(t, (256 * (k % 6), 256 * (k // 6)))
sheet.save(out / "contact_sheet_first24.jpg", quality=88)
(out / "LICENSE_AND_ATTRIBUTION.txt").write_text(
    "Photos: AI Mosquito Alert Challenge Dataset 2023, Mosquito Alert Community, doi:10.5281/zenodo.15063886, "
    "CC BY-NC-SA 4.0. Crops and masks derived from them are non-commercial and share-alike.\\n"
    "Draft masks: SAM 2 (Meta, Apache-2.0) run through Ultralytics 8.4.210 (AGPL-3.0). Drafts are not ground truth.\\n")
archive = Path(f"{BASE}/mask_proposals_v1.zip") if ENV != "local" else out.parent / "mask_proposals_v1.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:          # JPEG/PNG are already compressed
    for name in ("manifest.csv", "contact_sheet_first24.jpg", "LICENSE_AND_ATTRIBUTION.txt"):
        z.write(out / name, name)
    for sub in ("images", "proposals"):
        for p in sorted((out / sub).iterdir()):
            z.write(p, f"{sub}/{p.name}")
print(archive, round(archive.stat().st_size / 1e6, 1), "MB")
try:
    from IPython.display import Image as Show, display
    display(Show(str(out / "contact_sheet_first24.jpg")))
    from google.colab import files
    files.download(str(archive))
except ImportError:
    pass"""),
]


def main() -> None:
    cells = []
    for kind, text in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"display_name": "Python 3",
          "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4,
          "nbformat_minor": 5}
    out = Path(__file__).with_name("04_sam2_mask_proposals.ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
