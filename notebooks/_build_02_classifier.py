"""Builds notebooks/02_convnext_classifier.ipynb (Phase 4 and the core of Phase 5).

    python notebooks/_build_02_classifier.py                   -> writes the .ipynb next to this file
    python notebooks/_build_02_classifier.py some/path/nb.py   -> writes all code cells as one script (smoke test)

Tested package code (duplicate verification, grouped split, calibration metrics, the V1 network) is pasted VERBATIM into the notebook with `ast`, so Colab runs exactly what the tests check. The frozen V1 weights are
embedded (base64) so V1 can be evaluated on the same test images without any manual upload.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PKG = ROOT / "core" / "mosquitovision"
NOTEBOOK_PATH = HERE / "02_convnext_classifier.ipynb"
V1_WEIGHTS = ROOT / "models" / "vision" / "v1_baseline" / "best_mosquito_cnn_weights.pth"

CELLS: List[Tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


def verbatim(path: Path, names: Sequence[str]) -> str:
    """Exact source text of top-level functions, classes and constants `names` of `path`, in the given order."""
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    nodes = {}
    for n in ast.parse(src).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            first = min([n.lineno] + [d.lineno for d in n.decorator_list])
            nodes[n.name] = (first, n.end_lineno)
        elif isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            nodes[n.targets[0].id] = (n.lineno, n.end_lineno)
    missing = [n for n in names if n not in nodes]
    if missing:
        raise KeyError(f"{missing} not found in {path}")
    return "\n\n\n".join("\n".join(lines[nodes[n][0] - 1:nodes[n][1]]) for n in names)


md(r'''
# MosquitoVision AI - Notebook 02: genus classifier V2 (ConvNeXt-Tiny), fusion ablation, reliability

**What it does, in order**
1. Builds a 224 px mosquito crop for every Mosquito Alert photo (cached on your Drive as one zip, so this happens once).
2. Finds true duplicate photos with **geometric verification** (the perceptual hash of notebook 01 failed on plain
   backgrounds and linked different mosquitoes) and checks which images are shared with your 3,000-image dataset.
3. Makes a leakage-safe split from those verified groups.
4. Trains **ConvNeXt-Tiny** (E1) and **ConvNeXt-Tiny + multi-scale feature fusion** (E4), 3 seeds each; plus ConvNeXt
   trained on your 3,000-image dataset only (reverse direction of the cross-dataset test).
5. Evaluates every model, **and the frozen V1 baseline**, on the same test images: your dataset is an external test set for
   models trained on Mosquito Alert, and the other way round.
6. Reliability: temperature scaling, ECE, Brier, risk-coverage, "unknown mosquito" and non-mosquito inputs, Grad-CAM.
7. Zips the results (`classifier_results.zip`) and downloads it.

**Run it on Kaggle (free GPU, about 30 hours per week)**
1. Download `mosquito_alert_2023_allcrops224.zip` from your Google Drive (`MosquitoVision/data/processed/`).
2. kaggle.com -> Datasets -> New Dataset -> upload that zip -> keep it **Private** -> Create.
3. kaggle.com -> Code -> New Notebook -> File -> Import Notebook -> upload this file.
4. Right panel: **Add Input** -> your dataset. Settings: **Accelerator = GPU T4 x2**, **Internet = On**
   (both need a phone-verified account).
5. Click **Save Version -> Save & Run All (Commit)**. It runs in the background; you can close the browser.
6. When it finishes, open the version -> **Output** -> download `classifier_results.zip`.
If a run is cut off, add the previous version's output as an extra input and run again: finished parts are reused.

**Or on Colab:** Runtime -> T4 GPU -> **Run all** (always Run all after a reconnect: finished steps are reused from
Drive, nothing large is downloaded again). Without a GPU, Run all still does the preparation and saves it.

**Runtime:** not measured on real data; expect a few hours.

**Licence:** the crops and the models trained on Mosquito Alert are derived from data under **CC BY-NC-SA 4.0** (credit:
Mosquito Alert Community, doi:10.5281/zenodo.15063886): non-commercial, share-alike. ImageNet-pretrained weights are
used for research and education.

**Limits to remember when reading results:** only 84 Anopheles photos exist in Mosquito Alert; the source has no
photographer or specimen ID, so different photos of one specimen can still cross the split; your dataset's images are
near-copies of each other (count unique photos).
''')

code(r'''
# ===== 1. CONFIG - the only cell you may need to edit =====
import os

# Where is this running? Kaggle, Google Colab, or an ordinary Jupyter.
ENV = "kaggle" if os.path.isdir("/kaggle/working") else ("colab" if os.path.isdir("/content") else "local")
_ROOT = {"kaggle": "/kaggle/working/MosquitoVision", "colab": "/content/drive/MyDrive/MosquitoVision",
         "local": os.path.abspath("MosquitoVision_work")}[ENV]
_LOCAL = {"kaggle": "/kaggle/temp", "colab": "/content", "local": os.path.abspath("nb02_local")}[ENV]
# Folders searched for data you attached (Kaggle puts attached datasets under /kaggle/input)
INPUT_ROOTS = [r for r in os.environ.get("MV_INPUT_DIRS", "/kaggle/input" if ENV == "kaggle" else "").split(os.pathsep) if r]
ALLOW_FULL_DOWNLOAD = False  # True ONLY if you do not have the crop cache zip: downloads 10.4 GB (about 1 hour)

DRIVE_ROOT     = os.environ.get("MV_DRIVE_ROOT", _ROOT)    # results and checkpoints are kept here
MOSQVISION_DIR = os.environ.get("MV_MOSQVISION_DIR", f"{DRIVE_ROOT}/data/extracted/Mosquito_dataset")
CROP_CACHE     = f"{DRIVE_ROOT}/data/processed/mosquito_alert_2023_allcrops224.zip"
RUNS_DIR       = f"{DRIVE_ROOT}/models/classification/v2"
DRIVE_REPORTS  = f"{DRIVE_ROOT}/reports/visual_evaluation/classifier_v2"
LOCAL_ROOT     = os.environ.get("MA_LOCAL_ROOT", _LOCAL)
ZENODO_API     = os.environ.get("MA_ZENODO_API", "https://zenodo.org/api/records/15063886")
ZIP_KEY        = "mosquito_dataset_ai_v1.zip"
USER_AGENT     = "research-notebook/1.0 (generic research client)"

SEED = 42
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
TAXONOMY_TO_GENUS = {"albopictus": "Aedes", "aegypti": "Aedes", "japonicus-koreicus": "Aedes",
                     "culex": "Culex", "anopheles": "Anopheles", "culiseta": None}
CLASSES = ["Aedes", "Anopheles", "Culex"]
CROP_SIZE, CROP_MARGIN = 224, 0.10

DEDUP_KEYPOINTS = 200        # SIFT keypoints per image (memory: about 2 GB for 10k images)
DEDUP_TOP_K = 10             # candidates verified per image

SEEDS = [0, 1, 2]
RUNS = ([{"name": f"convnext_ma_s{s}", "arch": "convnext", "train": "ma", "seed": s} for s in SEEDS]
        + [{"name": f"fusion_ma_s{s}", "arch": "fusion", "train": "ma", "seed": s} for s in SEEDS]
        + [{"name": "convnext_mv_s0", "arch": "convnext", "train": "mv", "seed": 0}])
EPOCHS = 12
BATCH = 64
LR_BACKBONE, LR_HEAD, WEIGHT_DECAY = 5e-5, 5e-4, 0.05
PRETRAINED = os.environ.get("MV_PRETRAINED", "1") == "1"
NUM_WORKERS = 2
print("running on:", ENV, "| working folder:", DRIVE_ROOT)
REQUIRE_GPU = True           # without a GPU the notebook still prepares the data (cells up to the splits), then stops
''')

code(r'''
# ===== 2. SETUP =====
IN_COLAB = False
if ENV == "colab":
    try:
        from google.colab import drive, files
        IN_COLAB = True
        drive.mount("/content/drive")
    except ImportError:
        pass

import base64, copy, hashlib, io, json, logging, math, platform, random, shutil, time, zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import requests
import PIL
from PIL import Image
import matplotlib
if not IN_COLAB:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torchvision
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", force=True)
log = logging.getLogger("nb02")
Image.MAX_IMAGE_PIXELS = 200_000_000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    try:                                                   # some cards (e.g. P100) are listed but cannot run this PyTorch
        torch.nn.functional.conv2d(torch.ones(1, 1, 8, 8, device="cuda"), torch.ones(1, 1, 3, 3, device="cuda")).sum().item()
    except RuntimeError as e:
        raise RuntimeError(f"This GPU does not work with the installed PyTorch ({e}). On Kaggle choose Settings -> "
                           "Accelerator -> GPU T4 x2.") from None
CAN_TRAIN = DEVICE == "cuda" or not REQUIRE_GPU
if not CAN_TRAIN:
    print("No GPU: the data preparation below will run and be saved; the notebook stops before training.")
WORK = Path(LOCAL_ROOT) / "nb02_work"; REPORTS = Path(LOCAL_ROOT) / "classifier_reports"; FIG = REPORTS / "figures"
for d in [WORK, FIG, Path(RUNS_DIR), Path(DRIVE_REPORTS), Path(CROP_CACHE).parent]:
    d.mkdir(parents=True, exist_ok=True)

# Continue earlier work: if an attached dataset (or an earlier notebook's output) holds finished runs or the duplicate
# search, copy them into the working folder so they are not computed again.
for root in INPUT_ROOTS:
    for old in Path(root).rglob("verified_*_k*_top*.csv"):
        if not (Path(DRIVE_REPORTS) / old.name).exists():
            shutil.copyfile(old, Path(DRIVE_REPORTS) / old.name); print("reusing", old.name)
    for marker in list(Path(root).rglob("done.json")) + list(Path(root).rglob("last.pt")):
        target = Path(RUNS_DIR) / marker.parent.name
        if marker.parent.parent.name == "v2" and not target.exists():
            shutil.copytree(marker.parent, target); print("reusing training run", marker.parent.name)
SUMMARY: Dict = {"notebook": "02_convnext_classifier",
                 "environment": {"python": platform.python_version(), "torch": torch.__version__,
                                 "torchvision": torchvision.__version__, "numpy": np.__version__, "opencv": cv2.__version__,
                                 "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"}}
print(SUMMARY["environment"])
''')

code("# ===== 3a. TESTED CODE copied VERBATIM from the project package (do not edit here) =====\n"
     "PathLike = Union[str, Path]\n\n\n"
     "# --- core/mosquitovision/datasets/verify.py\n"
     + verbatim(PKG / "datasets" / "verify.py",
                ["WORK_SIZE", "RATIO_TEST", "MIN_INLIERS", "MIN_OVERLAP", "DETAIL_SIGMA", "COPY_SCORE", "Features", "Match",
                 "to_grey", "extract_features", "features_pair", "_detail", "_aligned_correlation", "_match_oriented",
                 "compare", "candidate_pairs"])
     + "\n\n\n# --- core/mosquitovision/datasets/splits.py\n"
     + verbatim(PKG / "datasets" / "splits.py", ["group_stratified_split", "assert_no_group_leakage"])
     + "\n\n\n# --- core/mosquitovision/uncertainty/calibration.py\n"
     + verbatim(PKG / "uncertainty" / "calibration.py",
                ["softmax", "expected_calibration_error", "brier_score", "negative_log_likelihood", "fit_temperature",
                 "risk_coverage"])
     + "\n\n\n# --- core/mosquitovision/classification/v1_model.py\n"
     + verbatim(PKG / "classification" / "v1_model.py", ["MosquitoCNN"]))

code(r'''
# ===== 3b. DOWNLOAD HELPERS =====
def file_md5(path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download_with_resume(url: str, dest: Path, expected_size: int, max_attempts: int = 10) -> None:
    """Stream `url` to `dest`, resuming (HTTP Range) after a network error."""
    part = dest.with_name(dest.name + ".part")
    for attempt in range(max_attempts):
        done = part.stat().st_size if part.exists() else 0
        if done == expected_size:
            break
        if done > expected_size:
            part.unlink(); done = 0
        try:
            headers = {"User-Agent": USER_AGENT, "Range": f"bytes={done}-"}
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code not in (200, 206):
                    r.raise_for_status()
                mode = "ab" if r.status_code == 206 else "wb"
                got = done if mode == "ab" else 0
                next_log = got + 1e9
                with open(part, mode) as f:
                    for chunk in r.iter_content(8 << 20):
                        f.write(chunk); got += len(chunk)
                        if got >= next_log:
                            log.info(f"  downloaded {got / 1e9:.1f} / {expected_size / 1e9:.1f} GB"); next_log += 1e9
        except requests.RequestException as e:
            log.warning(f"download interrupted ({e}); retrying"); time.sleep(min(60, 2 ** attempt))
    if not part.exists() or part.stat().st_size != expected_size:
        raise RuntimeError("Download incomplete. Run this cell again: it resumes.")
    part.rename(dest)
''')

code(r'''
# ===== 4. MOSQUITO ALERT CROPS (square crop around the annotated box, 224 px) - built once, cached on Drive =====
CROPS = WORK / "ma_crops"
TABLE = CROPS / "ma_table.csv"


def square_box(x0, y0, x1, y1, w, h, margin):
    """Square around the box centre, side = longest box side * (1 + margin), shifted inside the image when it fits."""
    side = max(x1 - x0, y1 - y0) * (1 + margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sx = min(max(cx - side / 2, 0), max(w - side, 0))
    sy = min(max(cy - side / 2, 0), max(h - side, 0))
    return int(round(sx)), int(round(sy)), int(round(sx + side)), int(round(sy + side))


if not TABLE.exists():
    # 1) an already unpacked cache among the attached data (Kaggle unpacks uploaded zips by itself)
    unpacked = [t.parent for root in INPUT_ROOTS for t in sorted(Path(root).rglob("ma_table.csv"))]
    # 2) otherwise the cache zip: on Drive, or among the attached data
    zips = ([Path(CROP_CACHE)] if Path(CROP_CACHE).exists() else
            [z for root in INPUT_ROOTS for z in sorted(Path(root).rglob("*allcrops224*.zip"))])
    if unpacked:
        CROPS = unpacked[0]; TABLE = CROPS / "ma_table.csv"
        print("Using the unpacked crop cache in", CROPS)
    elif zips:
        print("Unpacking the crop cache", zips[0], "...")
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(CROPS)

if not TABLE.exists() and not ALLOW_FULL_DOWNLOAD:
    raise RuntimeError(
        "The crop cache was not found, so nothing was downloaded.\n"
        f"  Colab: it should be at {CROP_CACHE} (is Google Drive mounted with the same account?)\n"
        "  Kaggle: upload mosquito_alert_2023_allcrops224.zip as a Dataset and attach it (Add Input).\n"
        "  No cache at all? Set ALLOW_FULL_DOWNLOAD = True in the config cell (10.4 GB).")

if not TABLE.exists():
    r = requests.get(ZENODO_API, headers={"User-Agent": USER_AGENT}, timeout=60).json() if ZENODO_API.startswith("http") \
        else json.loads(Path(ZENODO_API).read_text())
    if r.get("id") != 15063886:
        raise RuntimeError(f"Unexpected Zenodo record: {r.get('id')!r}")
    entry = {f["key"]: f for f in r["files"]}[ZIP_KEY]
    expected_md5, expected_size = entry["checksum"].split(":", 1)[1], int(entry["size"])
    zp = Path(LOCAL_ROOT) / ZIP_KEY
    if not zp.exists():
        if shutil.disk_usage(LOCAL_ROOT).free < 1.3 * expected_size:
            raise RuntimeError("Not enough free disk space on this machine.")
        print(f"Downloading {expected_size / 1e9:.1f} GB ...")
        download_with_resume(entry["links"]["self"], zp, expected_size)
    if file_md5(zp) != expected_md5:
        zp.unlink(); raise RuntimeError("md5 mismatch; run this cell again to re-download.")
    CROPS.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        names = {Path(n).name: n for n in z.namelist() if not n.endswith("/")}
        ann = pd.read_csv(io.BytesIO(z.read(names["annotations.csv"])))
        (CROPS / "license.txt").write_bytes(z.read(names["license.txt"]))
        rows = []
        for k, a in enumerate(ann.itertuples(index=False)):   # one image at a time: no 20 GB extraction needed
            row = {"img_fName": a.img_fName, "class_label": a.class_label, "ok": False}
            try:
                im = Image.open(io.BytesIO(z.read(names[a.img_fName]))).convert("RGB")
                x0, y0 = max(0, int(a.bbx_xtl)), max(0, int(a.bbx_ytl))
                x1, y1 = min(im.width, int(a.bbx_xbr)), min(im.height, int(a.bbx_ybr))
                if x1 > x0 and y1 > y0:
                    crop = im.crop(square_box(x0, y0, x1, y1, im.width, im.height, CROP_MARGIN))
                    crop.resize((CROP_SIZE, CROP_SIZE), Image.LANCZOS).save(CROPS / (Path(a.img_fName).stem + ".jpg"), quality=92)
                    row["ok"] = True
            except (KeyError, OSError) as e:
                log.warning(f"{a.img_fName}: {e}")
            rows.append(row)
            if (k + 1) % 1000 == 0:
                log.info(f"  cropped {k + 1}/{len(ann)}")
    pd.DataFrame(rows).to_csv(TABLE, index=False)
    zp.unlink()
    shutil.make_archive(str(WORK / "crop_cache"), "zip", root_dir=CROPS)
    shutil.copyfile(WORK / "crop_cache.zip", CROP_CACHE)
    print("Crops cached on Drive:", CROP_CACHE)

ma = pd.read_csv(TABLE)
ma = ma[ma.ok].reset_index(drop=True)
ma["path"] = [str(CROPS / (Path(n).stem + ".jpg")) for n in ma.img_fName]
ma["genus"] = ma.class_label.map(TAXONOMY_TO_GENUS)
missing = [p for p in ma.path if not os.path.exists(p)]
if missing:
    raise RuntimeError(f"{len(missing)} crop files listed in the table are missing, e.g. {missing[:3]}: the cache is incomplete.")
print(len(ma), "crops |", ma.class_label.value_counts().to_dict())
''')

code(r'''
# ===== 5. VERIFIED DUPLICATE GROUPS (inside Mosquito Alert, inside your dataset, and between them) =====
FOLDER_TO_GENUS = {"AEDES": "Aedes", "ANOPHELES": "Anopheles", "CULEX": "Culex"}
MV_URL = "https://zenodo.org/api/records/14238701/files/mosquito-dataset-for-classification-cnn.zip/content"
MV_MD5, MV_BYTES = "9e0a5362214732132368f0fb5cfc26ac", 56823727


def genus_images(root: Path) -> list:
    return [p for p in sorted(root.rglob("*.jpg")) if p.parent.name in FOLDER_TO_GENUS] if root.is_dir() else []


mv_root = Path(MOSQVISION_DIR)
for candidate in [mv_root] + [Path(r) for r in INPUT_ROOTS]:
    found = genus_images(candidate)
    if found:
        mv_root = found[0].parent.parent
        break
if not genus_images(mv_root):                       # not on this machine: get the public copy from Zenodo (57 MB, CC BY 4.0)
    mv_zip = Path(LOCAL_ROOT) / "mosqvision.zip"
    if not mv_zip.exists():
        print("Downloading your 3,000-image dataset from Zenodo (57 MB) ...")
        download_with_resume(MV_URL, mv_zip, MV_BYTES)
    if file_md5(mv_zip) != MV_MD5:
        mv_zip.unlink(); raise RuntimeError("md5 mismatch for the 3,000-image dataset; run this cell again.")
    with zipfile.ZipFile(mv_zip) as z:
        z.extractall(Path(LOCAL_ROOT) / "mosqvision")
    mv_root = genus_images(Path(LOCAL_ROOT) / "mosqvision")[0].parent.parent
mv_files = genus_images(mv_root)
print("3,000-image dataset:", mv_root)
mv = pd.DataFrame({"path": [str(p) for p in mv_files], "genus": [FOLDER_TO_GENUS[p.parent.name] for p in mv_files],
                   "md5": [file_md5(p) for p in mv_files]})
mv_all = len(mv)
mv = mv.drop_duplicates("md5").reset_index(drop=True)
print(f"Your dataset: {mv_all} files, {len(mv)} unique files")

GROUPS = Path(DRIVE_REPORTS) / f"verified_groups_k{DEDUP_KEYPOINTS}_top{DEDUP_TOP_K}.csv"
PAIRS = Path(DRIVE_REPORTS) / f"verified_copy_pairs_k{DEDUP_KEYPOINTS}_top{DEDUP_TOP_K}.csv"
everything = pd.concat([ma[["path"]].assign(source="ma", key=ma.img_fName),
                        mv[["path"]].assign(source="mv", key=mv.md5)], ignore_index=True)
cached = GROUPS.exists() and PAIRS.exists() and set(pd.read_csv(GROUPS).key) == set(everything.key)
if not cached:
    t0 = time.time(); cv2.setNumThreads(1)

    def load_features(path):
        grey = to_grey(Image.open(path).convert("RGB"))
        return (extract_features(grey, DEDUP_KEYPOINTS),
                extract_features(np.ascontiguousarray(grey[:, ::-1]), DEDUP_KEYPOINTS))

    with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
        feats = list(ex.map(load_features, everything.path))
    log.info(f"features for {len(feats)} images ({time.time() - t0:.0f} s)")
    cands = sorted(candidate_pairs(feats, top_k=DEDUP_TOP_K))
    log.info(f"{len(cands)} candidate pairs ({time.time() - t0:.0f} s)")

    def check(pair):
        i, j = pair
        m = compare(feats[i], feats[j][0])
        return (i, j, m.score, m.inliers)

    hits = []
    with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
        for k, (i, j, score, inl) in enumerate(ex.map(check, cands)):
            if score >= COPY_SCORE:
                hits.append((i, j, round(score, 4), inl))
            if (k + 1) % 10000 == 0:
                log.info(f"  verified {k + 1}/{len(cands)} ({time.time() - t0:.0f} s), copies so far {len(hits)}")
    parent = list(range(len(everything)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    for i, j, _, _ in hits:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    everything["group"] = [f"g{find(i):05d}" for i in range(len(everything))]
    everything[["key", "source", "group"]].to_csv(GROUPS, index=False)
    pd.DataFrame([{"a": everything.key[i], "a_source": everything.source[i], "b": everything.key[j],
                   "b_source": everything.source[j], "score": s, "inliers": n} for i, j, s, n in hits],
                 columns=["a", "a_source", "b", "b_source", "score", "inliers"]).to_csv(PAIRS, index=False)
    del feats
    log.info(f"duplicate search finished in {time.time() - t0:.0f} s")

groups = pd.read_csv(GROUPS).set_index("key").group
pairs = pd.read_csv(PAIRS)
ma["group"] = groups.loc[ma.img_fName].values
mv["group"] = groups.loc[mv.md5].values
shutil.copy(GROUPS, REPORTS / "verified_groups.csv"); shutil.copy(PAIRS, REPORTS / "verified_copy_pairs.csv")
shared = set(ma.group) & set(mv.group)
SUMMARY["duplicates"] = {
    "method": "SIFT + RANSAC alignment + fine-detail correlation >= %.2f" % COPY_SCORE,
    "ma_images": len(ma), "ma_groups": int(ma.group.nunique()), "ma_largest_group": int(ma.group.value_counts().max()),
    "mv_unique_files": len(mv), "mv_groups": int(mv.group.nunique()),
    "groups_shared_between_datasets": len(shared), "mv_images_sharing_a_group_with_ma": int(mv.group.isin(shared).sum()),
    "ma_images_sharing_a_group_with_mv": int(ma.group.isin(shared).sum())}
print(json.dumps(SUMMARY["duplicates"], indent=1))

# gallery of verified pairs: LOOK AT IT (every pair should be the same photograph)
path_of = dict(zip(everything.key, everything.path))
show = pd.concat([pairs.nsmallest(8, "score"), pairs.sample(min(8, len(pairs)), random_state=SEED)]) if len(pairs) else pairs
if len(show):
    fig, axs = plt.subplots(len(show), 2, figsize=(4.4, 2.2 * len(show)), squeeze=False)
    for row, r in zip(axs, show.itertuples()):
        for ax, key, src in ((row[0], r.a, r.a_source), (row[1], r.b, r.b_source)):
            ax.imshow(Image.open(path_of[key])); ax.axis("off"); ax.set_title(f"{src} score={r.score:.2f}", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "verified_pairs_gallery.png", dpi=110); plt.close(fig)
''')

code(r'''
# ===== 6. LEAKAGE-SAFE SPLITS from the verified groups =====
ma["split"] = group_stratified_split(ma.group.values, ma.class_label.values, SPLIT_FRACTIONS, seed=SEED)
mv["split"] = group_stratified_split(mv.group.values, mv.genus.values, SPLIT_FRACTIONS, seed=SEED)
assert_no_group_leakage(ma.group.values, ma.split.values)
assert_no_group_leakage(mv.group.values, mv.split.values)
ma["shared_with_other"] = ma.group.isin(shared)
mv["shared_with_other"] = mv.group.isin(shared)
for name, d, col in (("Mosquito Alert", ma, "class_label"), ("your dataset (unique files)", mv, "genus")):
    t = pd.crosstab(d[col], d.split, margins=True); print(name); print(t, "\n")
    t.to_csv(REPORTS / f"split_counts_{'ma' if d is ma else 'mv'}.csv")
ma.drop(columns=["path"]).to_csv(REPORTS / "split_ma.csv", index=False)
mv.drop(columns=["path"]).assign(relpath=[Path(p).relative_to(mv_root).as_posix() for p in mv.path]).to_csv(
    REPORTS / "split_mv.csv", index=False)
assert all(((ma.split == s) & (ma.genus == g)).sum() > 0 for s in ("train", "val", "test") for g in CLASSES), \
    "a split has no image of some genus: check the split table above"
''')

code(r'''
# ===== 7. DATA, MODELS, TRAINING FUNCTIONS =====
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = T.Compose([T.ToImage(), T.RandomResizedCrop(224, scale=(0.6, 1.0), antialias=True), T.RandomHorizontalFlip(),
                      T.RandomVerticalFlip(), T.RandomRotation(30, fill=128), T.ColorJitter(0.3, 0.3, 0.3, 0.02),
                      T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),
                      T.ToDtype(torch.float32, scale=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
eval_tf = T.Compose([T.ToImage(), T.Resize((224, 224), antialias=True), T.ToDtype(torch.float32, scale=True),
                     T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class Images(Dataset):
    """Images are read once into memory (about 10k small pictures), so training does not wait for the disk."""

    def __init__(self, frame: pd.DataFrame, tf):
        with ThreadPoolExecutor(8) as ex:
            self.images = list(ex.map(lambda p: Image.open(p).convert("RGB").resize((224, 224), Image.LANCZOS), frame.path))
        self.labels = [CLASSES.index(g) if isinstance(g, str) else -1 for g in frame.genus]
        self.tf = tf

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.tf(self.images[i]), self.labels[i]


class ConvNeXtGenus(nn.Module):
    """E1: ConvNeXt-Tiny; the last stage is pooled and classified."""

    def __init__(self, pretrained: bool):
        super().__init__()
        base = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features, self.pool = base.features, base.avgpool
        self.head = nn.Sequential(base.classifier[0], nn.Flatten(1), nn.Dropout(0.2), nn.Linear(768, len(CLASSES)))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


class ConvNeXtFusion(nn.Module):
    """E4 hypothesis: use all four stages (fine to coarse). Each stage is pooled, normalised and projected to the same
    size, the four vectors are concatenated and classified."""
    STAGES = {1: 96, 3: 192, 5: 384, 7: 768}      # index in torchvision's `features` -> channels

    def __init__(self, pretrained: bool, width: int = 192):
        super().__init__()
        base = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = base.features
        self.project = nn.ModuleDict({str(i): nn.Sequential(nn.LayerNorm(c), nn.Linear(c, width), nn.GELU())
                                      for i, c in self.STAGES.items()})
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(width * len(self.STAGES), len(CLASSES)))

    def forward(self, x):
        parts = []
        for i, block in enumerate(self.features):
            x = block(x)
            if i in self.STAGES:
                parts.append(self.project[str(i)](x.mean(dim=(2, 3))))
        return self.head(torch.cat(parts, dim=1))


def build_model(arch: str, pretrained: bool) -> nn.Module:
    return (ConvNeXtFusion if arch == "fusion" else ConvNeXtGenus)(pretrained)


@torch.no_grad()
def logits_of(model: nn.Module, data: Dataset) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    zs, ys = [], []
    for x, y in DataLoader(data, batch_size=BATCH, num_workers=NUM_WORKERS):
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            zs.append(model(x.to(DEVICE)).float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(zs), np.concatenate(ys)


def per_class(pred: np.ndarray, y: np.ndarray) -> Dict:
    """Per-genus recall with Wilson 95% interval, balanced accuracy and macro-F1."""
    out, recalls, f1s = {}, [], []
    for k, name in enumerate(CLASSES):
        n = int((y == k).sum()); tp = int(((y == k) & (pred == k)).sum()); fp = int(((y != k) & (pred == k)).sum())
        if n == 0:
            out[name] = {"n": 0}; continue
        p, z = tp / n, 1.96
        d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        out[name] = {"n": n, "recall": round(p, 4), "wilson95": [round(max(0, c - h), 4), round(min(1, c + h), 4)],
                     "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0}
        recalls.append(p); f1s.append(2 * tp / (2 * tp + fp + (n - tp)) if tp else 0.0)
    return {"accuracy": round(float((pred == y).mean()), 4), "balanced_accuracy": round(float(np.mean(recalls)), 4),
            "macro_f1": round(float(np.mean(f1s)), 4), "per_class": out}


three = lambda d: d[d.genus.notna()]                      # the 3-genus task (Culiseta excluded)
data_sets = {
    "ma_train": Images(three(ma[ma.split == "train"]), train_tf), "ma_val": Images(three(ma[ma.split == "val"]), eval_tf),
    "ma_test": Images(three(ma[ma.split == "test"]), eval_tf),
    "mv_train": Images(mv[mv.split == "train"], train_tf), "mv_val": Images(mv[mv.split == "val"], eval_tf),
    "mv_test": Images(mv[mv.split == "test"], eval_tf),
    # external test sets: the whole other dataset, minus anything that shares a photograph with the training dataset
    "mv_all_external": Images(mv[~mv.shared_with_other], eval_tf),
    "ma_all_external": Images(three(ma[~ma.shared_with_other]), eval_tf),
}
print({k: len(v) for k, v in data_sets.items()})
''')

code(r'''
# ===== 8. TRAINING (checkpoint after every epoch on Drive; finished runs are skipped) =====
def train_run(run: Dict) -> None:
    out = Path(RUNS_DIR) / run["name"]; out.mkdir(parents=True, exist_ok=True)
    config = {**run, "epochs": EPOCHS, "batch": BATCH, "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD,
              "weight_decay": WEIGHT_DECAY, "pretrained": PRETRAINED,
              "split_signature": hashlib.md5((ma[["img_fName", "split"]].to_csv(index=False)
                                              + mv[["md5", "split"]].to_csv(index=False)).encode()).hexdigest()}
    if (out / "done.json").exists():
        if json.loads((out / "done.json").read_text())["config"] != config:
            raise RuntimeError(f"{out} was trained with other settings or another split. Rename RUNS_DIR to start fresh.")
        print(run["name"], "already finished - skipped"); return
    random.seed(run["seed"]); np.random.seed(run["seed"]); torch.manual_seed(run["seed"])
    train, val = data_sets[f"{run['train']}_train"], data_sets[f"{run['train']}_val"]
    counts = np.bincount(train.labels, minlength=len(CLASSES)).astype(float)
    weights = torch.tensor(np.sqrt(counts.sum() / np.maximum(counts, 1)), dtype=torch.float32)  # softened class weights
    weights = (weights / weights.mean()).to(DEVICE)
    model = build_model(run["arch"], PRETRAINED).to(DEVICE)
    backbone = list(model.features.parameters())
    ids = {id(p) for p in backbone}
    opt = torch.optim.AdamW([{"params": backbone, "lr": LR_BACKBONE},
                             {"params": [p for p in model.parameters() if id(p) not in ids], "lr": LR_HEAD}],
                            weight_decay=WEIGHT_DECAY)
    loader = DataLoader(train, batch_size=BATCH, shuffle=True, num_workers=NUM_WORKERS, drop_last=len(train) > BATCH,
                        generator=torch.Generator().manual_seed(run["seed"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR_BACKBONE, LR_HEAD], total_steps=EPOCHS * len(loader),
                                                pct_start=0.15)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    start, best, history = 0, -1.0, []
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=DEVICE, weights_only=False)
        if ck["config"] == config:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"]); start, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
            print(run["name"], f"resuming at epoch {start + 1}")
    for epoch in range(start, EPOCHS):
        model.train(); total = 0.0; t0 = time.time()
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = F.cross_entropy(model(x.to(DEVICE)), y.to(DEVICE), weight=weights, label_smoothing=0.05)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); total += loss.item() * len(y)
        z, y = logits_of(model, val)
        m = per_class(z.argmax(1), y)
        history.append({"epoch": epoch + 1, "train_loss": total / max(1, len(loader) * loader.batch_size),
                        "val_macro_f1": m["macro_f1"], "val_balanced_accuracy": m["balanced_accuracy"],
                        "seconds": round(time.time() - t0, 1)})
        log.info(f"{run['name']} {history[-1]}")
        if m["macro_f1"] > best:                       # the model is chosen on VALIDATION only
            best = m["macro_f1"]
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, out / "best.pt")
        torch.save({"config": config, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "history": history}, out / "last.pt.tmp")
        os.replace(out / "last.pt.tmp", out / "last.pt")
    (out / "done.json").write_text(json.dumps({"config": config, "best_val_macro_f1": best, "history": history}, indent=2))
    (out / "last.pt").unlink(missing_ok=True)          # frees about 300 MB of Drive space per run
    del model; torch.cuda.empty_cache()


if not CAN_TRAIN:
    raise RuntimeError("STOP (not an error in the code): the preparation is finished and saved in " + DRIVE_ROOT +
                       ". Training needs a GPU: run this notebook on Kaggle (GPU T4 x2) or Colab with a GPU.")
for run in RUNS:
    train_run(run)
''')

code(r'''
# ===== 9. EVALUATION of every run (calibration fitted on that run's validation set only) =====
def load_best(run: Dict) -> nn.Module:
    model = build_model(run["arch"], False)
    state = torch.load(Path(RUNS_DIR) / run["name"] / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return model.to(DEVICE).eval()


results, predictions = [], []
for run in RUNS:
    model = load_best(run)
    own = run["train"]; other = "mv_all_external" if own == "ma" else "ma_all_external"
    zv, yv = logits_of(model, data_sets[f"{own}_val"])
    T_fit = fit_temperature(zv, yv)
    for test_name in (f"{own}_test", other):
        z, y = logits_of(model, data_sets[test_name])
        p1, pT = softmax(z), softmax(z, T_fit)
        m = per_class(z.argmax(1), y)
        results.append({"run": run["name"], "arch": run["arch"], "trained_on": own, "seed": run["seed"], "test_set": test_name,
                        "external": test_name == other, "n": len(y), **{k: m[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")},
                        **{f"recall_{c}": m["per_class"][c].get("recall") for c in CLASSES},
                        "temperature": round(T_fit, 4), "ece": expected_calibration_error(p1, y), "ece_T": expected_calibration_error(pT, y),
                        "brier": brier_score(p1, y), "brier_T": brier_score(pT, y), "per_class": json.dumps(m["per_class"])})
        predictions.append(pd.DataFrame({"run": run["name"], "test_set": test_name, "y": y, "pred": z.argmax(1),
                                         **{f"logit_{c}": z[:, k] for k, c in enumerate(CLASSES)}}))
    del model

# frozen V1 on exactly the same test images (its own preprocessing: 128 px, /255)
V1_B64 = """__V1_WEIGHTS__"""
v1_bytes = base64.b64decode(V1_B64)
assert hashlib.md5(v1_bytes).hexdigest() == "__V1_MD5__"
v1 = MosquitoCNN(num_classes=3, channels=(32, 64, 128, 256), dropout=0.5, use_bn=True)
v1.load_state_dict(torch.load(io.BytesIO(v1_bytes), map_location="cpu", weights_only=True)); v1.eval()


@torch.no_grad()
def v1_logits(data) -> np.ndarray:
    out = []
    for s in range(0, len(data.images), 64):
        x = torch.stack([torch.from_numpy(np.array(im.resize((128, 128), Image.LANCZOS))).permute(2, 0, 1).float() / 255
                         for im in data.images[s:s + 64]])
        out.append(v1(x).numpy())
    return np.concatenate(out)


for test_name in ("ma_test", "mv_all_external", "ma_all_external"):
    z, y = v1_logits(data_sets[test_name]), np.array(data_sets[test_name].labels)
    m = per_class(z.argmax(1), y); p = softmax(z)
    results.append({"run": "v1_baseline", "arch": "v1_small_cnn", "trained_on": "mv(original split)", "seed": None,
                    "test_set": test_name, "external": test_name.startswith("ma"), "n": len(y),
                    **{k: m[k] for k in ("accuracy", "balanced_accuracy", "macro_f1")},
                    **{f"recall_{c}": m["per_class"][c].get("recall") for c in CLASSES},
                    "temperature": 1.0, "ece": expected_calibration_error(p, y), "brier": brier_score(p, y),
                    "per_class": json.dumps(m["per_class"])})
# NOTE: V1 was trained on part of your dataset (old split), so its score on mv_all_external is NOT external for V1.
res = pd.DataFrame(results)
res.to_csv(REPORTS / "results_all_runs.csv", index=False)
pd.concat(predictions).to_csv(REPORTS / "predictions.csv", index=False)
agg = (res[res.run != "v1_baseline"].groupby(["arch", "trained_on", "test_set"])[
       ["accuracy", "balanced_accuracy", "macro_f1", "ece", "ece_T"]].agg(["mean", "std", "count"]).round(4))
agg.to_csv(REPORTS / "ablation_mean_std.csv")
print(res.drop(columns=["per_class"]).to_string(index=False)); print("\n", agg.to_string())
''')

code(r'''
# ===== 10. RELIABILITY of the selected model: risk-coverage, unknown inputs, background tests, Grad-CAM =====
val_scores = {r["name"]: json.loads((Path(RUNS_DIR) / r["name"] / "done.json").read_text())["best_val_macro_f1"]
              for r in RUNS if r["train"] == "ma"}
selected_name = max(val_scores, key=val_scores.get)             # chosen on validation, never on test
selected = next(r for r in RUNS if r["name"] == selected_name)
model = load_best(selected)
T_sel = float(res[res.run == selected_name].temperature.iloc[0])
print("Selected on validation:", selected_name, val_scores[selected_name])

fig, ax = plt.subplots(figsize=(5.5, 4))
rc_rows = []
for test_name in ("ma_test", "mv_all_external"):
    z, y = logits_of(model, data_sets[test_name]); cov, risk = risk_coverage(softmax(z, T_sel), y)
    ax.plot(cov, risk, label=test_name)
    for target in (0.5, 0.8, 0.9, 0.95, 1.0):
        i = max(0, int(round(target * len(y))) - 1); rc_rows.append({"test_set": test_name, "coverage": target, "error_rate": float(risk[i])})
ax.set(xlabel="share of images the model answers (most confident first)", ylabel="error rate among answered"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "risk_coverage.png", dpi=130); plt.close(fig)
pd.DataFrame(rc_rows).to_csv(REPORTS / "risk_coverage.csv", index=False)

# Inputs the 3-genus model should NOT be sure about: another mosquito genus (Culiseta) and pictures with no mosquito
rng = np.random.default_rng(SEED)
unknown = {"culiseta": [Image.open(p).convert("RGB") for p in ma[(ma.class_label == "culiseta") & (ma.split == "test")].path],
           "noise": [Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)) for _ in range(100)],
           "plain": [Image.new("RGB", (224, 224), tuple(int(v) for v in rng.integers(20, 236, 3))) for _ in range(100)],
           "corner_patches": [Image.open(p).crop((0, 0, 56, 56)).resize((224, 224)) for p in three(ma[ma.split == "test"]).path.iloc[:200]]}


@torch.no_grad()
def max_prob(images) -> np.ndarray:
    out = []
    for s in range(0, len(images), BATCH):
        x = torch.stack([eval_tf(im) for im in images[s:s + BATCH]]).to(DEVICE)
        out.append(softmax(model(x).float().cpu().numpy(), T_sel).max(1))
    return np.concatenate(out) if out else np.zeros(0)


known = max_prob(data_sets["ma_test"].images)
review_threshold = float(np.quantile(max_prob(data_sets["ma_val"].images), 0.05))   # 95% of validation images pass
ood_rows = []
for name, images in unknown.items():
    s = max_prob(images)
    if len(s) == 0:
        continue
    auroc = float((known[:, None] > s[None, :]).mean() + 0.5 * (known[:, None] == s[None, :]).mean())
    ood_rows.append({"input": name, "n": len(s), "auroc_known_vs_this": round(auroc, 4),
                     "share_flagged_for_review": round(float((s < review_threshold).mean()), 4), "median_confidence": round(float(np.median(s)), 4)})
ood = pd.DataFrame(ood_rows); ood.to_csv(REPORTS / "unknown_inputs.csv", index=False); print(ood.to_string(index=False))
known_flagged = float((known < review_threshold).mean())


def grad_cam(image: Image.Image) -> Tuple[np.ndarray, int]:
    """Where the evidence for the predicted genus comes from (last ConvNeXt stage). An explanation aid, not proof."""
    x = eval_tf(image).unsqueeze(0).to(DEVICE)
    feats = {}
    hook = model.features[7].register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    logits = model(x); hook.remove()
    k = int(logits.argmax())
    grad = torch.autograd.grad(logits[0, k], feats["a"])[0]
    cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * feats["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    return cam / (cam.max() + 1e-8), k


shares, samples = [], []
for test_name in ("ma_test", "mv_all_external"):
    d = data_sets[test_name]
    for k in range(len(CLASSES)):
        idx = [i for i, y in enumerate(d.labels) if y == k][:4]
        samples += [(test_name, d.images[i], k) for i in idx]
    for i in rng.choice(len(d), size=min(100, len(d)), replace=False):
        cam, _ = grad_cam(d.images[int(i)])
        border = np.ones((224, 224), bool); border[28:-28, 28:-28] = False
        shares.append({"test_set": test_name, "border_energy_share": float(cam[border].sum() / (cam.sum() + 1e-8)),
                       "border_area_share": float(border.mean())})
cam_stats = pd.DataFrame(shares).groupby("test_set").mean(); cam_stats.to_csv(REPORTS / "gradcam_border_share.csv")
print(cam_stats)
cols = 6; rows = math.ceil(len(samples) / cols)
fig, axs = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.5 * rows), squeeze=False)
for a in axs.ravel():
    a.axis("off")
for ax, (tn, im, y) in zip(axs.ravel(), samples):
    cam, k = grad_cam(im)
    ax.imshow(im); ax.imshow(cam, alpha=0.45, cmap="jet"); ax.set_title(f"{tn}\ntrue {CLASSES[y]} / pred {CLASSES[k]}", fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "gradcam.png", dpi=110); plt.close(fig)
''')

code(r'''
# ===== 11. MODEL CARD, SUMMARY, ZIP AND DOWNLOAD =====
shutil.copy(Path(RUNS_DIR) / selected_name / "best.pt", REPORTS / "classifier_v2.pt")
history = pd.DataFrame([{"run": r["name"], **h} for r in RUNS
                        for h in json.loads((Path(RUNS_DIR) / r["name"] / "done.json").read_text())["history"]])
history.to_csv(REPORTS / "training_history.csv", index=False)
card = {"model": selected_name, "arch": selected["arch"], "classes": CLASSES,
        "input": "square crop around the mosquito, RGB, 224x224, ImageNet mean/std",
        "selected_on": "validation macro-F1 (Mosquito Alert verified split)", "temperature": T_sel,
        "review_threshold_on_calibrated_confidence": review_threshold, "share_of_known_test_images_flagged": round(known_flagged, 4),
        "weights_md5": file_md5(REPORTS / "classifier_v2.pt"), "weights_dtype": "float16",
        "data_license": "CC BY-NC-SA 4.0 (Mosquito Alert Community, doi:10.5281/zenodo.15063886): non-commercial, share-alike",
        "pretrained": "torchvision ConvNeXt_Tiny IMAGENET1K_V1" if PRETRAINED else "none",
        "results": json.loads(res[res.run == selected_name].to_json(orient="records")),
        "limitations": ["genus level only", "very few Anopheles photos in Mosquito Alert", "no photographer/specimen ID in source",
                        "not tested on Moroccan field photos", "Grad-CAM is an explanation aid, not proof"]}
(REPORTS / "model_card.json").write_text(json.dumps(card, indent=2))
SUMMARY["config"] = {"runs": RUNS, "epochs": EPOCHS, "batch": BATCH, "seed": SEED, "split_fractions": SPLIT_FRACTIONS,
                     "dedup_keypoints": DEDUP_KEYPOINTS, "dedup_top_k": DEDUP_TOP_K, "pretrained": PRETRAINED}
SUMMARY["selected"] = card
(REPORTS / "SUMMARY.json").write_text(json.dumps(SUMMARY, indent=2, default=float))
(REPORTS / "LICENSE_AND_ATTRIBUTION.txt").write_text(card["data_license"] + "\n")
shutil.copytree(REPORTS, DRIVE_REPORTS, dirs_exist_ok=True)
zip_path = shutil.make_archive(str(Path(LOCAL_ROOT) / "classifier_results"), "zip", root_dir=REPORTS)
shutil.copy2(zip_path, Path(DRIVE_REPORTS) / Path(zip_path).name)
print("Created", zip_path, f"({Path(zip_path).stat().st_size / 1e6:.0f} MB). Also saved on Drive in", DRIVE_REPORTS)
print("Put classifier_results.zip in the project folder reports/visual_evaluation/classifier_v2/ and tell Claude.")
if ENV == "kaggle":
    shutil.copy2(zip_path, "/kaggle/working/classifier_results.zip")
    print("Kaggle: download classifier_results.zip from the Output tab of this notebook.")
if IN_COLAB:
    files.download(zip_path)
''')


def build_notebook() -> dict:
    raw = V1_WEIGHTS.read_bytes()
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                       "colab": {"provenance": [], "gpuType": "T4"}, "accelerator": "GPU"},
          "cells": []}
    for i, (kind, src) in enumerate(CELLS):
        src = src.replace("__V1_WEIGHTS__", base64.b64encode(raw).decode()).replace("__V1_MD5__", hashlib.md5(raw).hexdigest())
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True), "id": f"c{i:02d}"}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        nb["cells"].append(cell)
    return nb


def main(argv: Sequence[str]) -> None:
    out = Path(argv[1]) if len(argv) > 1 else NOTEBOOK_PATH
    nb = build_notebook()
    if out.suffix == ".py":
        out.write_text("\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code") + "\n",
                       encoding="utf-8")
    else:
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv)
