"""Builds notebooks/05_unet_segmentation.ipynb (run: python notebooks/_build_05_unet.py).

All logic is in core/mosquitovision/segmentation. The notebook clones the repository, so push the latest code first.
Environment variables starting with MV_ let the smoke test (tests/notebook_smoke/run_05.py) run it on a laptop.
"""
import json
from pathlib import Path

CELLS = [
    ("markdown", """# 05 · U-Net mosquito segmentation

**Read this first.** Most of the saved masks are SAM 2 drafts accepted without changes. Every score this notebook
reports is therefore **agreement with mostly unchecked SAM 2 masks**, not segmentation accuracy.

**What it does**
1. Reads `segmentation_data_v1.zip` (photos, saved masks, SAM 2 drafts, fixed train / validation / test split).
2. Removes training photos that are verified copies of a validation or test photo.
3. Trains a U-Net (ResNet-34 encoder) three times with different random seeds.
4. Scores the test photos and zips the report, the numbers, example pictures and the best model.

**Run it on Kaggle**
1. Datasets → New Dataset → upload `segmentation_data_v1.zip` → keep it **Private** (the photos are CC BY-NC-SA).
2. Code → New Notebook → File → Import Notebook → this file. **Add Input** → your dataset.
3. Settings: Accelerator **GPU T4 x2**, Internet **On**. Then **Save Version → Save & Run All**.
4. Download `segmentation_results.zip` from the **Output** tab and unzip it into
   `reports/visual_evaluation/segmentation_v1/`.

If the run is cut off, attach its output with **Add Input** and run again: it continues.
**Colab:** put the zip in Drive `MosquitoVision/segmentation/`, choose a T4 GPU, Run all."""),
    ("code", """# 1. Settings
import os
from pathlib import Path
REPO_URL = "https://github.com/aya119119/MosquitoVision-AI.git"
ENV = "kaggle" if os.path.isdir("/kaggle/working") else ("colab" if os.path.isdir("/content") else "local")
BASE = {"kaggle": "/kaggle/working", "colab": "/content", "local": os.getcwd()}[ENV]
REPO_DIR = os.environ.get("MV_REPO_DIR", f"{BASE}/MosquitoVision-AI")
INPUTS = os.environ.get("MV_INPUT_DIR", {"kaggle": "/kaggle/input", "colab": "/content/drive/MyDrive/MosquitoVision",
                                         "local": os.getcwd()}[ENV])
RUNS = os.environ.get("MV_RUNS", "/content/drive/MyDrive/MosquitoVision/segmentation/runs_v1" if ENV == "colab"
                      else f"{BASE}/segmentation_runs")
OUT = os.environ.get("MV_OUT", f"{BASE}/segmentation_results")
SEEDS = [int(s) for s in os.environ.get("MV_SEEDS", "42,43,44").split(",")]
SIZE = int(os.environ.get("MV_SIZE", "512"))
EPOCHS = int(os.environ.get("MV_EPOCHS", "60"))
BATCH = int(os.environ.get("MV_BATCH", "8"))
PRETRAINED = os.environ.get("MV_PRETRAINED", "1") == "1"
REQUIRE_GPU = os.environ.get("MV_REQUIRE_GPU", "1") == "1\""""),
    ("code", """# 2. Code and GPU
import subprocess, sys, shutil
if ENV == "colab":
    from google.colab import drive
    drive.mount("/content/drive")
if not os.environ.get("MV_REPO_DIR"):
    if not os.path.isdir(REPO_DIR):
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
    else:
        subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=True)
sys.path.insert(0, os.path.join(REPO_DIR, "core"))
assert os.path.isfile(os.path.join(REPO_DIR, "core/mosquitovision/segmentation/train.py")), \\
    "The code on GitHub is too old: commit and push the segmentation files, then run again."
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    try:
        torch.nn.Conv2d(3, 8, 3).cuda()(torch.zeros(1, 3, 32, 32).cuda()).sum().item()
        print("GPU:", torch.cuda.get_device_name(0))
    except Exception as exc:
        raise SystemExit(f"This GPU does not work with this PyTorch ({exc}). On Kaggle choose 'GPU T4 x2'.")
elif REQUIRE_GPU:
    raise SystemExit("STOP (not an error in the code): no GPU. Switch on a GPU accelerator and run again.")"""),
    ("code", """# 3. Data (a folder, because Kaggle unpacks zips by itself, or the zip)
import zipfile
found = sorted(Path(INPUTS).rglob("segmentation_split.csv"))
if found:
    DATA = found[0].parent
else:
    zips = sorted(Path(INPUTS).rglob("segmentation_data_v1.zip"))
    if not zips:
        raise SystemExit(f"segmentation_data_v1.zip was not found under {INPUTS}. Add it as described at the top.")
    DATA = Path(BASE) / "segmentation_data"
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(DATA)
import pandas as pd
split = pd.read_csv(DATA / "segmentation_split.csv")
for r in split.itertuples():
    for sub, ext in (("images", "jpg"), ("masks", "png"), ("drafts", "png")):
        assert (DATA / sub / f"{r.mask_id}.{ext}").is_file(), f"missing {sub}/{r.mask_id}.{ext}"
print(DATA)
print(split.assign(edited=split.edited_pixels > 0).groupby("split").agg(photos=("mask_id", "size"),
      hand_edited=("edited", "sum"), median_seconds=("seconds_spent", "median")))
if ENV == "kaggle":                                  # continue an earlier run attached with "Add Input"
    for old in sorted(Path(INPUTS).rglob("segmentation_runs")):
        shutil.copytree(old, RUNS, dirs_exist_ok=True); print("reusing earlier runs from", old)"""),
    ("code", """# 4. No copy of a validation or test photo may be in the training photos
from PIL import Image
from mosquitovision.datasets import verify as V
held = split[split.split != "train"].mask_id.tolist()
pool = split[split.split == "train"].mask_id.tolist()
features = {m: V.features_pair(Image.open(DATA / "images" / f"{m}.jpg")) for m in held + pool}
copies = []
for h in held:
    for t in pool:
        match = V.compare(features[h], features[t][0])
        if match.score >= V.COPY_SCORE:
            copies.append({"held_out": h, "train": t, "score": round(match.score, 3)})
copies = pd.DataFrame(copies, columns=["held_out", "train", "score"])
train_ids = [t for t in pool if t not in set(copies.train)]
val_ids = split[split.split == "val"].mask_id.tolist()
dropped = len(pool) - len(train_ids)
print(f"{len(held) * len(pool)} pairs compared; {dropped} training photos removed")
print("train", len(train_ids), "| val", len(val_ids), "| test", int((split.split == "test").sum()))"""),
    ("code", """# 5. Train (progress is saved after every epoch)
from mosquitovision.segmentation import train as T
checkpoints = {}
for seed in SEEDS:
    checkpoints[seed] = T.train_one(DATA, train_ids, val_ids, Path(RUNS) / f"seed{seed}", seed, size=SIZE,
                                    epochs=EPOCHS, batch=BATCH, device=DEVICE, pretrained=PRETRAINED,
                                    workers=2 if DEVICE == "cuda" else 0)"""),
    ("code", """# 6. Test scores and report
from mosquitovision.segmentation import report as R
out = Path(OUT); (out / "history").mkdir(parents=True, exist_ok=True)
per_image = R.evaluate(DATA, split, checkpoints, DEVICE)
per_image.to_csv(out / "per_image.csv", index=False)
summary = R.write_report(out / "REPORT.md", split, per_image, dropped)
summary.to_csv(out / "summary.csv", index=False)
split.to_csv(out / "split_used.csv", index=False)
copies.to_csv(out / "removed_copies.csv", index=False)
for seed in SEEDS:
    shutil.copy(Path(RUNS) / f"seed{seed}" / "history.csv", out / "history" / f"seed{seed}.csv")
print(R.WARNING); print(summary.to_string(index=False))"""),
    ("code", """# 7. Example pictures: photo | saved mask | U-Net (worst, middle and best agreement)
import numpy as np, json
from mosquitovision.segmentation.unet import UNet
first = SEEDS[0]
ranked = per_image[(per_image.method == "U-Net") & (per_image.seed == first)].sort_values("iou").mask_id.tolist()
mid = len(ranked) // 2
chosen = list(dict.fromkeys(ranked[:3] + ranked[max(0, mid - 1):mid + 2] + ranked[-3:]))
state = torch.load(checkpoints[first], map_location=DEVICE, weights_only=True)
model = UNet(pretrained=False).to(DEVICE).eval(); model.load_state_dict(state["model"])
def paint(image, mask):
    a = np.asarray(image, float).copy(); a[mask] = a[mask] * 0.5 + np.array([255, 40, 190]) * 0.5
    return Image.fromarray(a.astype(np.uint8))
sheet = Image.new("RGB", (900, 300 * len(chosen)), "white")
for row, mask_id in enumerate(chosen):
    image = Image.open(DATA / "images" / f"{mask_id}.jpg").convert("RGB")
    tiles = [image, paint(image, T.read_mask(DATA / "masks" / f"{mask_id}.png")),
             paint(image, T.predict(model, image, state["size"], DEVICE) > 0.5)]
    for col, tile in enumerate(tiles):
        tile = tile.copy(); tile.thumbnail((300, 300)); sheet.paste(tile, (300 * col, 300 * row))
sheet.save(out / "examples_photo_savedmask_unet.jpg", quality=88)
best_seed = max(SEEDS, key=lambda s: json.loads((Path(RUNS) / f"seed{s}" / "done.json").read_text())["best_val_dice"])
shutil.copy(checkpoints[best_seed], out / "unet_best.pt")
commit = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
(out / "run_info.json").write_text(json.dumps({"seeds": SEEDS, "best_seed_by_validation": best_seed, "size": SIZE,
    "epochs": EPOCHS, "batch": BATCH, "pretrained_encoder": PRETRAINED, "device": DEVICE, "torch": torch.__version__,
    "commit": commit, "scores_are": "agreement with mostly unchecked SAM 2 masks"}, indent=2))
(out / "LICENSE_NOTE.txt").write_text("Pictures and weights derive from Mosquito Alert 2023 photos "
    "(doi:10.5281/zenodo.15063886), CC BY-NC-SA 4.0: non-commercial, share-alike.\\n")"""),
    ("code", """# 8. Zip and download
archive = shutil.make_archive(f"{BASE}/segmentation_results", "zip", out)
print(archive, round(os.path.getsize(archive) / 1e6, 1), "MB")
from IPython.display import Markdown, Image as Show, display
display(Markdown((out / "REPORT.md").read_text(encoding="utf-8")))
display(Show(str(out / "examples_photo_savedmask_unet.jpg")))
try:
    from google.colab import files
    files.download(archive)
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
    out = Path(__file__).with_name("05_unet_segmentation.ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
