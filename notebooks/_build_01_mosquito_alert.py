"""Builds notebooks/01_dataset_audit_mosquito_alert.ipynb (Dataset B: AI Mosquito Alert Challenge Dataset 2023).

Cells are kept as plain strings so the same code can be smoke-tested as a script:
    python notebooks/_build_01_mosquito_alert.py                      -> writes the .ipynb next to this file
    python notebooks/_build_01_mosquito_alert.py some/path/nb.py      -> writes all code cells as one Python script

The tested helper functions (dedup.py, splits.py) are NOT retyped: their exact source text is pasted from the package
with `ast`, so the notebook always runs the same code that tests/test_dedup.py and tests/test_splits.py check.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "core" / "mosquitovision" / "datasets"
NOTEBOOK_PATH = HERE / "01_dataset_audit_mosquito_alert.ipynb"
VERBATIM = {  # source file -> names copied verbatim, in this order
    PKG / "dedup.py": ["file_md5", "phash_bits", "dihedral_variants", "dihedral_phashes", "min_dihedral_distance",
                       "_UnionFind", "near_duplicate_groups", "compute_hashes"],
    PKG / "splits.py": ["group_stratified_split", "assert_no_group_leakage"],
}

CELLS: List[Tuple[str, str]] = []


def md(s: str) -> None:
    """Append a markdown cell."""
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    """Append a code cell."""
    CELLS.append(("code", s.strip("\n")))


def verbatim_source(path: Path, names: Sequence[str]) -> str:
    """Exact source text of the top-level functions/classes `names` in `path` (raises if one is missing)."""
    src = path.read_text(encoding="utf-8")
    nodes = {n.name: n for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    missing = [n for n in names if n not in nodes]
    if missing:
        raise KeyError(f"{missing} not found in {path}")
    lines = src.splitlines()
    # whole source lines (not ast.get_source_segment, which drops a trailing comment on the last line)
    return "\n\n\n".join("\n".join(lines[nodes[n].lineno - 1:nodes[n].end_lineno]) for n in names)


# =====================================================================================================================
md(r'''
# MosquitoVision AI - Dataset B audit: AI Mosquito Alert Challenge Dataset 2023

**Purpose.** Download the AI Mosquito Alert Challenge Dataset 2023 once, check it the same way MosqVision-3K was checked,
and answer one question: **can it be an independent external test set for MosqVision?** (MosqVision-3K is said to contain
1,234 Mosquito Alert images. That number is not verified yet, and step 4 measures it.) The notebook also saves a resized
detection copy and genus crops to Drive, so later notebooks do not have to download 10 GB again.

| Step | What it does |
|---|---|
| 1-2 | Config, Drive mount, the tested helper functions (copied verbatim from the project package) |
| 3 | Downloads the zip (10.36 GB) to the **Colab VM disk**, checks its md5 against the Zenodo API, extracts it, deletes the zip |
| 4-5 | Loads `labels/annotations.csv`, then reads every image once: real size, md5, box checks, perceptual hashes, 640 px copy, 224 px crop |
| 6 | Audit: class counts, image sizes, box validity, box share of image, missing files, md5 duplicates, near-duplicate groups |
| 7 | Overlap with MosqVision-3K: dihedral pHash (full image, tight box crop, square box crop) + ResNet18 embedding similarity |
| 8 | Taxonomy table (species -> genus) |
| 9 | Leakage-safe group-stratified 70/15/15 split (seed 42) |
| 10 | YOLO export (single class `mosquito`, 640 px) + 224 px genus crops on Drive |
| 11 | Figures |
| 12 | `AUDIT_SUMMARY.json`, then a zip of the **reports only** (CSV + JSON + PNG, no dataset images), which is downloaded |

**Source.** Zenodo record 15063886, DOI [10.5281/zenodo.15063886](https://doi.org/10.5281/zenodo.15063886), file
`mosquito_dataset_ai_v1.zip`. The zip contains `images/` (10,357 `.jpeg`), `labels/annotations.csv`, `license.txt` and
`dataset_description.pdf`.

**Licence: CC BY-NC-SA 4.0** (stated in `license.txt` and `dataset_description.pdf`; the Zenodo metadata field says
CC BY-NC 4.0, so we follow the stricter file). That means:
* **non-commercial use only**
* **share-alike**: the resized copy and the crops this notebook writes are derived data under the same licence
* **attribution**: credit the *Mosquito Alert Community* (www.mosquitoalert.com), e.g. "Mosquito Alert dataset, downloaded from
  https://doi.org/10.5281/zenodo.15063886, CC BY-NC-SA 4.0"

**Runtime (estimate, not measured on Colab):** about 1-2 h on a free CPU runtime. Most of it is the download (speed depends on
Zenodo), one pass over 10,357 full-resolution photos, and writing about 21,000 small files to Drive. A GPU is not needed; it
only speeds up the optional embedding step. The real time per step is written to `AUDIT_SUMMARY.json` (`timings_s`).
Keep the tab open. If the runtime restarts, use *Run all* again: finished steps are skipped (the Drive outputs survive a restart,
but the local download does not).

**Disk.** The zip and the extracted images (~21 GB at peak) stay on the Colab VM disk (`/content`), not on Drive (the free tier
has 15 GB). Drive receives only about 1 GB (the 640 px copy and the crops).

**What to send back:** the downloaded file `mosquito_alert_audit_results.zip`. Unzip it into the project as
`audit_results/mosquito_alert_2023/`.

*Scientific honesty: every number here is measured by this notebook. Results are **preliminary** until a person has looked at
the duplicate and overlap galleries.*
''')

code(r'''
# ===== 1. CONFIG - edit only if your Drive layout is different =====
# The environment variables exist only so the same code can be smoke-tested on a laptop; in Colab the defaults apply.
import os

DRIVE_ROOT      = os.environ.get("MV_DRIVE_ROOT", "/content/drive/MyDrive/MosquitoVision")
MOSQVISION_DIR  = os.environ.get("MV_MOSQVISION_DIR", f"{DRIVE_ROOT}/data/extracted/Mosquito_dataset")  # AEDES/ ANOPHELES/ CULEX/
PROCESSED_DIR   = f"{DRIVE_ROOT}/data/processed"
YOLO_OUT        = f"{PROCESSED_DIR}/mosquito_alert_2023_640"
CROPS_OUT       = f"{PROCESSED_DIR}/mosquito_alert_2023_crops224"
CROPS_OTHER_OUT = f"{PROCESSED_DIR}/mosquito_alert_2023_crops224_other"   # Culiseta: a mosquito, but not one of the 3 target genera
DRIVE_REPORTS   = f"{DRIVE_ROOT}/reports/dataset_audit/mosquito_alert_2023"  # backup copy of the small report files

# The 10 GB zip and the extracted images live on the Colab VM disk: the free Drive quota (15 GB) cannot hold both.
LOCAL_ROOT  = os.environ.get("MA_LOCAL_ROOT", "/content")
ZIP_PATH    = f"{LOCAL_ROOT}/mosquito_dataset_ai_v1.zip"
EXTRACT_DIR = f"{LOCAL_ROOT}/mosquito_dataset_ai_v1"
WORK        = f"{LOCAL_ROOT}/ma_work"            # caches (hashes, 640 px copies, crops), so re-running a cell is fast
REPORTS     = f"{LOCAL_ROOT}/ma_audit_reports"   # ONLY small files (CSV, JSON, PNG figures): this folder is zipped and sent back

# Zenodo record 15063886. The md5 and size are read from the API at run time, never typed by hand.
ZENODO_API = os.environ.get("MA_ZENODO_API", "https://zenodo.org/api/records/15063886")  # smoke test: a local JSON file
ZIP_KEY    = "mosquito_dataset_ai_v1.zip"
USER_AGENT = "research-notebook/1.0 (generic research client)"
ALLOW_DOWNLOAD_OUTSIDE_COLAB = os.environ.get("MA_ALLOW_DOWNLOAD", "0") == "1"

# Values mirrored from the project's config.yaml (Colab has no copy of the repo). Change them there AND here.
SEED = 42                                      # project.seed
NEAR_DUP_MAX_HAMMING = 4                       # audit.near_duplicate_max_hamming (heuristic)
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)           # audit.split_fractions (train, val, test)
TAXONOMY_TO_GENUS = {"albopictus": "Aedes", "aegypti": "Aedes", "japonicus-koreicus": "Aedes",
                     "culex": "Culex", "anopheles": "Anopheles", "culiseta": None}   # taxonomy.mosquito_alert_2023_to_genus
GENUS_COLOURS = {"Aedes": "#E67E22", "Anopheles": "#2E8B57", "Culex": "#7D3C98", "excluded": "#7F8C8D"}  # project.genus_colours

# Facts from dataset_description.pdf in the Zenodo record. Used only for comparison, never in place of a measurement.
EXPECTED_COLUMNS = ["img_fName", "img_w", "img_h", "bbx_xtl", "bbx_ytl", "bbx_xbr", "bbx_ybr", "class_label"]
DESCRIBED_CLASS_COUNTS = {"albopictus": 4612, "culex": 4563, "culiseta": 622, "japonicus-koreicus": 429,
                          "anopheles": 84, "aegypti": 47}
MOSQVISION_CLAIMED_FROM_MA = 1234              # claim from earlier research, NOT verified; step 7 measures the overlap

# Processing choices (heuristics; all of them are copied into AUDIT_SUMMARY.json)
YOLO_LONG_SIDE = 640
JPEG_QUALITY = 90
CROP_SIZE = 224                                # same size as the MosqVision-3K images
CROP_MARGIN = 0.10                             # square crop side = longest box side * (1 + margin): keeps a little context
HASH_WORK_SIDE = 256                           # images are shrunk to this before hashing (pHash looks at 32x32 anyway)
OVERLAP_HAMMING_THRESHOLDS = (0, 2, 4, 6, 8, 10)
COSINE_THRESHOLDS = (0.80, 0.90, 0.95, 0.98)   # embedding similarity: NOT calibrated, only used to rank pairs for inspection
EMBEDDING_CANDIDATE_COSINE = 0.95              # heuristic: pairs above it are listed for human review, never auto-removed
RUN_EMBEDDINGS = os.environ.get("MA_RUN_EMBEDDINGS", "1") == "1"
GALLERY_PAIRS = 16
N_THREADS = min(8, 2 * (os.cpu_count() or 1))  # JPEG decoding releases Python's GIL, so threads give a real speed-up
''')

code(r'''
# ===== 2a. SETUP: Drive, imports, folders =====
try:
    from google.colab import drive, files
    IN_COLAB = True
    drive.mount("/content/drive")
except ImportError:                     # local smoke test: no Drive, no browser download
    IN_COLAB = False

import hashlib, io, json, logging, platform, shutil, time, zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import requests
import PIL
from PIL import Image
from scipy.fft import dctn
import matplotlib
if not IN_COLAB:
    matplotlib.use("Agg")               # no screen in the smoke test
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# force=True because Colab installs its own logging handler, which would otherwise swallow our messages
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", force=True)
log = logging.getLogger("ma_audit")
np.random.seed(SEED)
# The largest image listed in annotations.csv is 9280 x 12000 = 111 Mpx, above Pillow's default "decompression bomb" guard (89 Mpx).
Image.MAX_IMAGE_PIXELS = 200_000_000

WORK, REPORTS = Path(WORK), Path(REPORTS)
FIG = REPORTS / "figures"
for d in [WORK / "img640", WORK / "crop224", FIG]:
    d.mkdir(parents=True, exist_ok=True)

SUMMARY: Dict = {"notebook": "01_dataset_audit_mosquito_alert",
                 "status": "PRELIMINARY - automated audit; the duplicate and overlap galleries still need a human check",
                 "dataset": {"name": "AI Mosquito Alert Challenge Dataset 2023", "zenodo_record": 15063886,
                             "doi": "10.5281/zenodo.15063886", "licence_file": "CC BY-NC-SA 4.0",
                             "attribution": "Mosquito Alert Community (www.mosquitoalert.com)"},
                 "timings_s": {}}
T0 = time.time()


def tick(step: str, t_start: float) -> None:
    """Record how long a step took (measured, so the runtime estimate can be corrected later)."""
    SUMMARY["timings_s"][step] = round(time.time() - t_start, 1)


def show(fig, name: str) -> None:
    """Save a figure into the reports folder and display it in Colab."""
    fig.savefig(FIG / name, dpi=130, bbox_inches="tight")
    if IN_COLAB:
        plt.show()
    plt.close(fig)
    print("figure saved:", FIG / name)


def save_csv(df: pd.DataFrame, name: str) -> None:
    """Write a report table (small CSV) into the reports folder."""
    df.to_csv(REPORTS / name, index=False)
    print(f"saved {name} ({len(df)} rows)")


print("Colab:", IN_COLAB, "| threads:", N_THREADS, "| local work dir:", WORK, "| reports:", REPORTS)
''')

code("# ===== 2b. TESTED HELPERS - copied VERBATIM from the project package (do not edit them here) =====\n"
     "# Source: core/mosquitovision/datasets/dedup.py and splits.py, checked by tests/test_dedup.py and tests/test_splits.py.\n"
     "# _build_01_mosquito_alert.py pastes their exact source text, so this notebook cannot drift from the tested code.\n"
     "PathLike = Union[str, Path]\n\n\n"
     + "\n\n\n".join(verbatim_source(p, names) for p, names in VERBATIM.items()))

code(r'''
# ===== 2c. FAST EQUIVALENTS for 10,357 images (step 6 checks that they give the same numbers as the verbatim functions) =====
# min_dihedral_distance builds an N x N x 8 x 64 boolean array. For N = 10,357 that is about 55 GB, far more than Colab's RAM.
# The functions below compute the SAME numbers block by block, using one fact: if two 64-bit hashes are written as +1/-1
# vectors a and b, then Hamming(a, b) = (64 - a.b) / 2, because every differing bit lowers the dot product by 2.

def cross_min_dihedral_distance(query: np.ndarray, ref: np.ndarray, block: int = 256) -> np.ndarray:
    """D[i, j] = min over the 8 variants k of ref image j of Hamming(query_i original, ref_j variant k), as uint8.

    query has shape (Nq, 8, 64) and ref has shape (Nr, 8, 64). With query == ref this is min_dihedral_distance.
    """
    if len(query) == 0 or len(ref) == 0:
        return np.zeros((len(query), len(ref)), dtype=np.uint8)
    q = query[:, 0, :].astype(np.float32) * 2 - 1           # (Nq, 64): originals only
    r = ref.reshape(-1, 64).astype(np.float32) * 2 - 1      # (Nr*8, 64): every variant
    out = np.empty((len(query), len(ref)), dtype=np.uint8)
    for s in range(0, len(q), block):
        ham = (64 - q[s:s + block] @ r.T) / 2                # float32 holds a sum of 64 values of +-1 exactly
        out[s:s + block] = np.rint(ham).reshape(-1, len(ref), 8).min(-1)
    return out


def groups_from_distance(md5s: Sequence[str], dist: np.ndarray, max_hamming: int,
                         labels: Optional[Sequence[str]] = None, link_across_labels: bool = True) -> np.ndarray:
    """Same as near_duplicate_groups (same union-find, same link rule) but takes a precomputed distance matrix."""
    n = len(md5s)
    uf = _UnionFind(n)
    first_seen = {}
    for i, h in enumerate(md5s):
        if h in first_seen:
            uf.union(first_seen[h], i)
        else:
            first_seen[h] = i
    ii, jj = np.where(np.triu(dist <= max_hamming, k=1))
    for i, j in zip(ii.tolist(), jj.tolist()):
        if not link_across_labels and labels is not None and labels[i] != labels[j]:
            continue
        uf.union(i, j)
    return np.array([uf.find(i) for i in range(n)])


def shrink(im: Image.Image, side: int = HASH_WORK_SIDE) -> Image.Image:
    """Copy of `im` whose longest side is at most `side`. Hashing 8 rotations of a 12 Mpx photo would take seconds,
    and pHash resizes to 32x32 anyway, so a 256 px intermediate changes almost nothing."""
    im = im.copy()
    im.thumbnail((side, side), Image.LANCZOS)                # thumbnail never enlarges
    return im


def square_box(x0: float, y0: float, x1: float, y1: float, w: int, h: int, margin: float) -> Tuple[int, int, int, int]:
    """Square around the box centre with side = longest box side * (1 + margin).

    The square keeps the mosquito's aspect ratio, unlike squashing the box. It is shifted to stay inside the image when it
    fits; when it is bigger than the image, Pillow fills the part outside the image with black.
    """
    side = max(x1 - x0, y1 - y0) * (1 + margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sx = min(max(cx - side / 2, 0), max(w - side, 0))
    sy = min(max(cy - side / 2, 0), max(h - side, 0))
    return int(round(sx)), int(round(sy)), int(round(sx + side)), int(round(sy + side))


def jsonable(o):
    """json.dumps fallback for numpy numbers and paths."""
    return o.item() if hasattr(o, "item") else str(o)
''')

code(r'''
# ===== 3. DOWNLOAD -> VERIFY md5 -> EXTRACT -> DELETE ZIP (all skipped when the data is already extracted) =====
t_step = time.time()


def load_zenodo_record(source: str, cache: Path) -> dict:
    """Zenodo record metadata (file names, sizes, md5). Cached on disk, so a re-run does not call the API again."""
    if cache.exists():
        return json.loads(cache.read_text())
    if source.startswith("http"):
        for attempt in range(5):
            try:
                r = requests.get(source, headers={"User-Agent": USER_AGENT}, timeout=60)
                r.raise_for_status()
                rec = r.json()
                break
            except requests.RequestException as e:
                log.warning(f"Zenodo API attempt {attempt + 1} failed: {e}")
                time.sleep(2 ** attempt)                          # back off: 1, 2, 4, 8, 16 s
        else:
            raise RuntimeError("The Zenodo API is unreachable. Re-run this cell later.")
    else:
        rec = json.loads(Path(source).read_text())                # smoke test only
    cache.write_text(json.dumps(rec, indent=1))
    return rec


def download_with_resume(url: str, dest: Path, expected_size: int, max_attempts: int = 10) -> None:
    """Stream `url` to `dest`. After a network error it resumes where it stopped (HTTP Range) instead of restarting at 0 GB."""
    part = dest.with_name(dest.name + ".part")          # the real name appears only when the file is complete
    for attempt in range(max_attempts):
        done = part.stat().st_size if part.exists() else 0
        if done == expected_size:
            break
        if done > expected_size:                       # impossible for a good partial file: start again
            part.unlink()
            done = 0
        try:
            headers = {"User-Agent": USER_AGENT, "Range": f"bytes={done}-"}
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code not in (200, 206):
                    r.raise_for_status()
                mode = "ab" if r.status_code == 206 else "wb"   # 206 = resumed at `done`; 200 = whole file sent again
                got = done if mode == "ab" else 0
                next_log = got + 5e8
                with open(part, mode) as f:
                    for chunk in r.iter_content(8 << 20):
                        f.write(chunk)
                        got += len(chunk)
                        if got >= next_log:
                            log.info(f"  downloaded {got / 1e9:.2f} / {expected_size / 1e9:.2f} GB")
                            next_log += 5e8
        except requests.RequestException as e:
            wait = min(60, 2 ** attempt)
            log.warning(f"download interrupted ({e}); resuming in {wait} s")
            time.sleep(wait)
    if not part.exists() or part.stat().st_size != expected_size:
        raise RuntimeError("The download did not complete. Re-run this cell: it resumes from the partial file.")
    part.rename(dest)


rec = load_zenodo_record(ZENODO_API, WORK / "zenodo_record.json")
shutil.copyfile(WORK / "zenodo_record.json", REPORTS / "zenodo_record.json")
files_by_key = {f["key"]: f for f in rec["files"]}
print("Zenodo:", rec.get("doi"), "|", rec["metadata"].get("title"), "| metadata licence id:", rec["metadata"].get("license"))
for f in rec["files"]:
    print(f"   {f['key']:32s} {int(f['size']) / 1e9:8.3f} GB   {f['checksum']}")
entry = files_by_key[ZIP_KEY]
EXPECTED_MD5 = entry["checksum"].split(":", 1)[1]
EXPECTED_SIZE = int(entry["size"])

marker = Path(EXTRACT_DIR) / ".extracted_ok"     # written only after a complete, md5-verified extraction
if marker.exists():
    print("Already extracted and verified -> skipping download and extraction.")
else:
    zp = Path(ZIP_PATH)
    if not zp.exists():
        if not (IN_COLAB or ALLOW_DOWNLOAD_OUTSIDE_COLAB):
            raise RuntimeError(f"{zp} not found. Outside Colab the 10 GB download only runs when MA_ALLOW_DOWNLOAD=1.")
        free = shutil.disk_usage(LOCAL_ROOT).free
        # zip + extracted copy (JPEG files hardly compress, so they are about the same size) + 10 % margin
        if free < 2.2 * EXPECTED_SIZE:
            raise RuntimeError(f"Only {free / 1e9:.1f} GB free on {LOCAL_ROOT}; need ~{2.2 * EXPECTED_SIZE / 1e9:.1f} GB.")
        print(f"Downloading {EXPECTED_SIZE / 1e9:.2f} GB to {zp} (VM disk, not Drive) ...")
        download_with_resume(entry["links"]["self"], zp, EXPECTED_SIZE)
    if shutil.disk_usage(LOCAL_ROOT).free < 1.1 * zp.stat().st_size:
        raise RuntimeError("Not enough free disk to extract the zip.")
    print("Checking md5 (about a minute for 10 GB) ...")
    zip_md5 = file_md5(zp)
    if zip_md5 != EXPECTED_MD5:
        zp.unlink()                                     # a corrupt download is useless; deleting it makes the re-run download again
        raise RuntimeError(f"md5 mismatch: got {zip_md5}, Zenodo says {EXPECTED_MD5}. The file was deleted; re-run this cell.")
    print("md5 OK:", zip_md5)
    with zipfile.ZipFile(zp) as z:
        z.extractall(EXTRACT_DIR)                       # zipfile drops '..' and absolute parts of member names
    marker.write_text(json.dumps({"zip_md5": zip_md5, "expected_md5": EXPECTED_MD5, "size": zp.stat().st_size}))
    zp.unlink()                                         # free 10 GB of VM disk: the extracted files are all we need
    print("Extracted to", EXTRACT_DIR, "and deleted the zip.")

mk = json.loads(marker.read_text())
SUMMARY["download"] = {"zip": ZIP_KEY, "zenodo_md5": EXPECTED_MD5, "zenodo_size_bytes": EXPECTED_SIZE,
                       "measured_md5": mk["zip_md5"], "md5_ok": mk["zip_md5"] == EXPECTED_MD5,
                       "zenodo_metadata_licence": rec["metadata"].get("license")}


def print_tree(root: Path, examples: int = 3) -> None:
    """Every folder with its number of files and a few example names."""
    for d in sorted([root, *[p for p in root.rglob("*") if p.is_dir()]]):
        names = sorted(p.name for p in d.iterdir() if p.is_file())
        print(f"  {d.relative_to(root.parent)}/  {len(names)} files  e.g. {names[:examples]}")


print("\nFolder tree:")
print_tree(Path(EXTRACT_DIR))
lic = sorted(Path(EXTRACT_DIR).rglob("license.txt"))
if lic:
    print("\nlicense.txt:\n" + lic[0].read_text(encoding="utf-8-sig"))
    shutil.copyfile(lic[0], REPORTS / "license.txt")
else:
    print("WARNING: license.txt not found in the archive")
SUMMARY["download"]["license_txt_found"] = bool(lic)
tick("download_extract", t_step)
''')

code(r'''
# ===== 4. LOAD ANNOTATIONS (stops with a clear message if the format is not the one documented) =====
csvs = sorted(Path(EXTRACT_DIR).rglob("annotations.csv"))
if len(csvs) != 1:
    raise RuntimeError(f"STOP: expected exactly one annotations.csv under {EXTRACT_DIR}, found {csvs}")
ann_raw = pd.read_csv(csvs[0])
missing_cols = [c for c in EXPECTED_COLUMNS if c not in ann_raw.columns]
if missing_cols:
    raise RuntimeError(f"STOP: annotations.csv has columns {list(ann_raw.columns)}; the dataset description lists "
                       f"{EXPECTED_COLUMNS}. Missing: {missing_cols}. Adapt EXPECTED_COLUMNS before continuing.")
print("columns:", list(ann_raw.columns), "| rows:", len(ann_raw))

# The description promises one box per image. If that is not true, keep the first row and report how many were dropped.
n_dup_rows = int(ann_raw.duplicated("img_fName").sum())
if n_dup_rows:
    log.warning(f"{n_dup_rows} images have more than one row; keeping the first box of each")
ann = ann_raw.drop_duplicates("img_fName", keep="first").reset_index(drop=True)

IMAGES_DIR = csvs[0].parent.parent / "images"          # documented layout: images/ next to labels/
if not IMAGES_DIR.is_dir():
    hits = sorted(Path(EXTRACT_DIR).rglob(ann.img_fName.iloc[0]))
    if not hits:
        raise RuntimeError(f"STOP: cannot find the images folder (looked for {IMAGES_DIR})")
    IMAGES_DIR = hits[0].parent
on_disk = {p.name for p in IMAGES_DIR.iterdir() if p.is_file()}
not_in_csv = sorted(on_disk - set(ann.img_fName))
print(f"images folder: {IMAGES_DIR} | files: {len(on_disk)} | listed in CSV but missing: "
      f"{len(set(ann.img_fName) - on_disk)} | on disk but not in CSV: {len(not_in_csv)}")

# Box checks against the size WRITTEN IN THE CSV. Step 5 repeats them against the real pixel size.
ann["box_inside_csv_dims"] = ((ann.bbx_xtl >= 0) & (ann.bbx_ytl >= 0) &
                              (ann.bbx_xbr <= ann.img_w) & (ann.bbx_ybr <= ann.img_h))
ann["box_positive_area"] = (ann.bbx_xbr > ann.bbx_xtl) & (ann.bbx_ybr > ann.bbx_ytl)
print("boxes outside the CSV image size:", int((~ann.box_inside_csv_dims).sum()),
      "| boxes with zero/negative area:", int((~ann.box_positive_area).sum()))
SUMMARY["annotations"] = {"columns": list(ann_raw.columns), "rows": len(ann_raw), "duplicate_filename_rows": n_dup_rows,
                          "images_on_disk": len(on_disk), "listed_but_missing": len(set(ann.img_fName) - on_disk),
                          "on_disk_not_in_csv": len(not_in_csv), "not_in_csv_examples": not_in_csv[:20]}
''')

code(r'''
# ===== 5. ONE PASS OVER EVERY IMAGE (the slow part, ~10k photos; cached in WORK so it only runs once) =====
# Each photo is decoded ONCE and everything is taken from that decode: md5, real size, box checks, the 640 px copy for
# detection, the 224 px square crop for classification, and three dihedral pHashes (full image, tight box, square crop).
t_step = time.time()
MODES = ["full", "tight", "square"]                  # index 0, 1, 2 of the hash array


def process_one(r) -> Tuple[dict, Optional[np.ndarray]]:
    """Measure one annotation row. Returns (record, hashes of shape (3, 8, 64)), or (record, None) if unreadable."""
    p = IMAGES_DIR / r.img_fName
    rec = {"img_fName": r.img_fName, "file_exists": p.exists(), "decode_ok": False, "error": ""}
    if not rec["file_exists"]:
        return rec, None
    try:
        rec["md5"] = file_md5(p)
        rec["file_bytes"] = p.stat().st_size
        with Image.open(p) as im0:
            rec["mode"] = im0.mode
            im = im0.convert("RGB")
        w, h = im.size
        # the box clipped to the REAL pixel grid (the CSV size can be wrong, e.g. width and height swapped)
        x0, y0 = max(0, int(r.bbx_xtl)), max(0, int(r.bbx_ytl))
        x1, y1 = min(w, int(r.bbx_xbr)), min(h, int(r.bbx_ybr))
        inside = r.bbx_xtl >= 0 and r.bbx_ytl >= 0 and r.bbx_xbr <= w and r.bbx_ybr <= h
        has_box = x1 > x0 and y1 > y0
        rec.update(w=w, h=h, box_inside_actual=bool(inside), x0=x0, y0=y0, x1=x1, y1=y1,
                   box_status="ok" if inside and has_box else ("clipped" if has_box else "invalid"))
        # 640 px copy: never enlarged (enlarging adds no information; YOLO pads small images itself)
        s = min(1.0, YOLO_LONG_SIDE / max(w, h))
        small = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS, reducing_gap=3.0) if s < 1 else im
        small.save(WORK / "img640" / f"{Path(r.img_fName).stem}.jpg", quality=JPEG_QUALITY)
        rec.update(w640=small.size[0], h640=small.size[1])
        hashes = [dihedral_phashes(shrink(small))]
        if has_box:
            hashes.append(dihedral_phashes(shrink(im.crop((x0, y0, x1, y1)))))
            sq = im.crop(square_box(x0, y0, x1, y1, w, h, CROP_MARGIN)).resize((CROP_SIZE, CROP_SIZE), Image.LANCZOS)
            sq.save(WORK / "crop224" / f"{Path(r.img_fName).stem}.jpg", quality=JPEG_QUALITY)
            hashes.append(dihedral_phashes(sq))
        else:                                        # no usable box: placeholder rows, masked out of every crop comparison
            hashes += [np.zeros((8, 64), bool)] * 2
        rec["decode_ok"] = True
        return rec, np.stack(hashes)
    except Exception as e:                           # a broken file must not stop 10k others; it is reported instead
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec, None


CACHE_TABLE, CACHE_HASH = WORK / "per_image.csv", WORK / "hashes.npz"
cached = CACHE_TABLE.exists() and CACHE_HASH.exists()
if cached:
    img = pd.read_csv(CACHE_TABLE, keep_default_na=False, na_values=[""])
    cached = img.img_fName.tolist() == ann.img_fName.tolist()   # cache is valid only for exactly the same rows
if cached:
    H = np.unpackbits(np.load(CACHE_HASH)["packed"], axis=-1).astype(bool)
    print(f"Loaded the cached per-image table and hashes for {len(img)} images (delete {WORK} to recompute).")
else:
    H = np.zeros((len(ann), 3, 8, 64), dtype=bool)
    recs = []
    with ThreadPoolExecutor(N_THREADS) as ex:        # map() keeps the input order, so row k of H belongs to ann row k
        for k, (r, hs) in enumerate(ex.map(process_one, ann.itertuples(index=False))):
            recs.append(r)
            if hs is not None:
                H[k] = hs
            if (k + 1) % 500 == 0 or k + 1 == len(ann):
                log.info(f"  processed {k + 1}/{len(ann)} images ({time.time() - t_step:.0f} s)")
    img = pd.DataFrame(recs)
    img.to_csv(CACHE_TABLE, index=False)
    np.savez_compressed(CACHE_HASH, packed=np.packbits(H, axis=-1))   # 8x smaller than booleans

df = ann.merge(img, on="img_fName", how="left", validate="one_to_one")
df["decode_ok"] = df.decode_ok.astype(bool)
df["genus"] = df.class_label.map(TAXONOMY_TO_GENUS)
# Does the real pixel size agree with the size written in the CSV?
df["size_check"] = np.select([(df.w == df.img_w) & (df.h == df.img_h), (df.w == df.img_h) & (df.h == df.img_w)],
                             ["match", "swapped_w_h"], default="different")
df.loc[~df.decode_ok, "size_check"] = "unreadable"
df["box_area_share"] = (df.x1 - df.x0) * (df.y1 - df.y0) / (df.w * df.h)
df["box_long_side_px"] = np.maximum(df.x1 - df.x0, df.y1 - df.y0)
HAS_BOX = (df.decode_ok & (df.box_status != "invalid")).to_numpy()
print(f"decoded: {int(df.decode_ok.sum())}/{len(df)} | unreadable or missing: {int((~df.decode_ok).sum())}")
tick("image_pass", t_step)
''')

code(r'''
# ===== 6. AUDIT TABLES: classes, sizes, boxes, missing files, md5 duplicates, near-duplicate groups =====
t_step = time.time()
ok = df[df.decode_ok]

# --- classes
cls = (df.groupby("class_label").agg(rows=("img_fName", "size"), files_found=("file_exists", "sum"),
                                     decoded=("decode_ok", "sum")).reset_index())
cls["described_in_pdf"] = cls.class_label.map(DESCRIBED_CLASS_COUNTS)
cls["rows_match_description"] = cls.rows == cls.described_in_pdf
cls = cls.sort_values("rows", ascending=False)
save_csv(cls, "class_counts.csv"); print(cls.to_string(index=False))

# --- image sizes (real pixels)
size_stats = ok.assign(megapixels=ok.w * ok.h / 1e6).groupby("class_label")[["w", "h", "megapixels"]].describe().round(1)
size_stats.columns = ["_".join(c) for c in size_stats.columns]
save_csv(size_stats.reset_index(), "image_size_stats.csv")
size_check = df.size_check.value_counts().rename_axis("size_check").reset_index(name="images")
save_csv(size_check, "size_check_counts.csv"); print(size_check.to_string(index=False))

# --- boxes: checked against the CSV size (step 4) and the real size (step 5)
box_counts = (df.groupby(["box_inside_csv_dims", "box_status"], dropna=False).size().reset_index(name="images"))
save_csv(box_counts, "box_validity_counts.csv"); print(box_counts.to_string(index=False))
box_problems = df[(~df.box_inside_csv_dims) | (df.box_status != "ok") | (df.size_check != "match")]
save_csv(box_problems[["img_fName", "class_label", "img_w", "img_h", "w", "h", "size_check", "bbx_xtl", "bbx_ytl",
                       "bbx_xbr", "bbx_ybr", "box_inside_csv_dims", "box_status", "error"]], "box_or_size_problems.csv")
share = ok[ok.box_status != "invalid"].groupby("class_label").box_area_share.describe(percentiles=[.05, .5, .95]).round(4)
save_csv(share.reset_index(), "box_area_share_stats.csv"); print(share.to_string())

# --- missing / unreadable files
problems = df[~df.decode_ok][["img_fName", "class_label", "file_exists", "error"]]
save_csv(problems, "missing_or_unreadable.csv")

# --- exact duplicates (identical bytes)
md5_groups = ok.groupby("md5").agg(n=("img_fName", "size"), files=("img_fName", lambda s: ";".join(s)),
                                   classes=("class_label", lambda s: ";".join(sorted(set(s))))).reset_index()
md5_dups = md5_groups[md5_groups.n > 1].sort_values("n", ascending=False)
save_csv(md5_dups, "md5_duplicate_groups.csv")
print(f"md5: {ok.md5.nunique()} unique of {len(ok)} files | duplicate groups: {len(md5_dups)} "
      f"| groups with two different labels: {int(md5_dups.classes.str.contains(';').sum())}")

# --- near-duplicates (mirrored / rotated / re-encoded copies). First prove the fast code equals the verbatim one.
V = np.flatnonzero(df.decode_ok.to_numpy())          # rows that have hashes
Hfull = H[V, 0]
m = min(300, len(V))
assert np.array_equal(cross_min_dihedral_distance(Hfull[:m], Hfull[:m]), min_dihedral_distance(Hfull[:m])), "fast != verbatim"
labs, md5s = df.class_label.to_numpy()[V], df.md5.to_numpy()[V]
assert np.array_equal(groups_from_distance(md5s[:m], min_dihedral_distance(Hfull[:m]), NEAR_DUP_MAX_HAMMING, labs[:m], False),
                      near_duplicate_groups(list(md5s[:m]), Hfull[:m], NEAR_DUP_MAX_HAMMING, list(labs[:m]), False))
print(f"self-check passed on {m} images: the fast distance and grouping equal the verbatim tested functions")

D = cross_min_dihedral_distance(Hfull, Hfull)
same_label = labs[:, None] == labs[None, :]
linking = pd.DataFrame([{"max_hamming": t,
                         "links_same_label": int(np.triu((D <= t) & same_label, 1).sum()),
                         "links_cross_label": int(np.triu((D <= t) & ~same_label, 1).sum())} for t in (2, 4, 6, 8)])
save_csv(linking, "linking_threshold.csv"); print(linking.to_string(index=False))
# Same rule as Dataset A (existing_3000.py): links between two different labels are treated as false matches, never merged.
G = groups_from_distance(md5s, D, NEAR_DUP_MAX_HAMMING, labels=labs, link_across_labels=False)
df["group"] = None
df.loc[df.index[V], "group"] = [f"ma{g:05d}" for g in G]

ii, jj = np.where(np.triu(D <= NEAR_DUP_MAX_HAMMING, 1))
pairs = pd.DataFrame({"a": df.img_fName.to_numpy()[V][ii], "b": df.img_fName.to_numpy()[V][jj], "hamming": D[ii, jj],
                      "class_a": labs[ii], "class_b": labs[jj], "same_md5": md5s[ii] == md5s[jj]})
save_csv(pairs, "near_duplicate_pairs.csv")
gsize = pd.Series(G).value_counts()
print(f"near-duplicate groups (md5 + pHash <= {NEAR_DUP_MAX_HAMMING}): {len(gsize)} groups for {len(V)} images | "
      f"groups with >1 image: {int((gsize > 1).sum())} | images in them: {int(gsize[gsize > 1].sum())} | "
      f"largest: {int(gsize.max()) if len(gsize) else 0}")

# --- extra information: pairs linked by the TIGHT BOX crop only (same specimen photo, different framing?). Not used for groups.
Vb = np.flatnonzero(HAS_BOX)
pos = {v: k for k, v in enumerate(V)}
Dt = cross_min_dihedral_distance(H[Vb, 1], H[Vb, 1])
Db = D[np.ix_([pos[v] for v in Vb], [pos[v] for v in Vb])]
lb = df.class_label.to_numpy()[Vb]
ci, cj = np.where(np.triu((Dt <= NEAR_DUP_MAX_HAMMING) & (Db > NEAR_DUP_MAX_HAMMING) & (lb[:, None] == lb[None, :]), 1))
crop_only = pd.DataFrame({"a": df.img_fName.to_numpy()[Vb][ci], "b": df.img_fName.to_numpy()[Vb][cj],
                          "hamming_tight_crop": Dt[ci, cj], "hamming_full": Db[ci, cj], "class": lb[ci]})
save_csv(crop_only, "crop_only_links_for_review.csv")

SUMMARY["audit"] = {
    "class_counts": dict(zip(cls.class_label, cls.rows.astype(int))),
    "class_counts_match_description": bool(cls.rows_match_description.all()),
    "decoded_images": int(df.decode_ok.sum()), "missing_or_unreadable": int((~df.decode_ok).sum()),
    "size_check": dict(zip(size_check.size_check, size_check.images.astype(int))),
    "boxes_outside_csv_dims": int((~df.box_inside_csv_dims).sum()),
    "box_status_vs_real_size": {k: int(v) for k, v in df.box_status.value_counts().items()},
    "box_area_share_median": float(ok.box_area_share.median()), "box_long_side_px_median": float(ok.box_long_side_px.median()),
    "image_width_px": {"min": int(ok.w.min()), "median": float(ok.w.median()), "max": int(ok.w.max())},
    "image_height_px": {"min": int(ok.h.min()), "median": float(ok.h.median()), "max": int(ok.h.max())},
    "unique_md5": int(ok.md5.nunique()), "md5_duplicate_groups": len(md5_dups),
    "md5_duplicate_groups_with_two_labels": int(md5_dups.classes.str.contains(";").sum()),
    "near_duplicate_max_hamming": NEAR_DUP_MAX_HAMMING, "near_duplicate_pairs": len(pairs),
    "near_duplicate_pairs_cross_label": int((pairs.class_a != pairs.class_b).sum()),
    "groups": int(len(gsize)), "groups_with_more_than_one_image": int((gsize > 1).sum()),
    "images_in_multi_image_groups": int(gsize[gsize > 1].sum()), "largest_group": int(gsize.max()) if len(gsize) else 0,
    "linking_threshold": linking.to_dict("records"), "tight_crop_only_links_same_label": len(crop_only),
    "self_check_fast_equals_verbatim_on_n_images": m}
tick("audit", t_step)
''')

code(r'''
# ===== 7. OVERLAP WITH MosqVision-3K: can Mosquito Alert be an INDEPENDENT external test set? =====
# MosqVision images are 224x224, probably resized or cropped from the original photos. So each MosqVision image is compared
# with three views of every MA photo: the full image, the tight box crop and the square box crop (dihedral pHash), and with
# ImageNet ResNet18 embeddings of the square crops (catches re-cropped or re-coloured copies that pHash misses).
t_step = time.time()
FOLDER_TO_GENUS = {"AEDES": "Aedes", "ANOPHELES": "Anopheles", "CULEX": "Culex"}   # same as existing_3000.py
mv_root = Path(MOSQVISION_DIR)
mv_files = [p for p in sorted(mv_root.rglob("*")) if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and p.parent.name in FOLDER_TO_GENUS] if mv_root.is_dir() else []
MV_OK = len(mv_files) > 0
ov_summary: Dict = {"mosqvision_dir": str(mv_root), "available": MV_OK}
df["overlap_phash"] = False
df["overlap_group"] = False
df["overlap_embedding_candidate"] = False
if not MV_OK:
    print(f"WARNING: no MosqVision images found in {mv_root}. Step 7 is SKIPPED; fix MOSQVISION_DIR and re-run from here.")
else:
    mv = pd.DataFrame({"relpath": [p.relative_to(mv_root).as_posix() for p in mv_files],
                       "genus": [FOLDER_TO_GENUS[p.parent.name] for p in mv_files],
                       "md5": [file_md5(p) for p in mv_files]})
    copies = mv.groupby("md5").size()
    mvu = mv.drop_duplicates("md5").reset_index(drop=True)
    mvu["n_copies"] = mvu.md5.map(copies)
    mv_sizes = [Image.open(mv_root / r).size for r in mvu.relpath]
    Hmv = compute_hashes(mv_root / r for r in mvu.relpath)          # verbatim tested function; 224 px images need no shrinking
    print(f"MosqVision: {len(mv)} files, {len(mvu)} unique by md5, "
          f"{sum(s == (224, 224) for s in mv_sizes)} of the unique ones are 224x224")

    # Distance from every unique MosqVision image to every MA image, for each of the three MA views
    ref_rows = {"full": V, "tight": Vb, "square": Vb}
    best = np.full((len(mvu), 3), 255, dtype=np.int32)
    best_row = np.zeros((len(mvu), 3), dtype=np.int64)
    ma_min = np.full(len(df), 255, dtype=np.int32)                    # for every MA row: distance to its closest MV image
    for k, mode in enumerate(MODES):
        rows = ref_rows[mode]
        Dm = cross_min_dihedral_distance(Hmv, H[rows, k])
        if Dm.shape[1]:
            best[:, k] = Dm.min(1)
            best_row[:, k] = rows[Dm.argmin(1)]
            ma_min[rows] = np.minimum(ma_min[rows], Dm.min(0))
    kbest = best.argmin(1)
    mvu["best_hamming"] = best[np.arange(len(mvu)), kbest]
    mvu["best_mode"] = [MODES[k] for k in kbest]
    mvu["best_ma_row"] = best_row[np.arange(len(mvu)), kbest]
    for k, mode in enumerate(MODES):
        mvu[f"hamming_{mode}"] = best[:, k]
    mvu["best_ma_img"] = df.img_fName.to_numpy()[mvu.best_ma_row]
    mvu["best_ma_class"] = df.class_label.to_numpy()[mvu.best_ma_row]
    mvu["genus_agrees"] = mvu.genus == df.genus.to_numpy()[mvu.best_ma_row]

    thr_rows = []
    for t in OVERLAP_HAMMING_THRESHOLDS:
        row = {"max_hamming": t}
        for k, mode in enumerate(MODES):
            row[f"unique_mv_matched_{mode}"] = int((best[:, k] <= t).sum())
        hit = mvu.best_hamming <= t
        row.update(unique_mv_matched_any=int(hit.sum()), mv_files_matched_any=int(mvu.n_copies[hit].sum()),
                   ma_images_matched=int((ma_min <= t).sum()),
                   matched_with_same_genus=int((hit & mvu.genus_agrees).sum()))
        thr_rows.append(row)
    thr = pd.DataFrame(thr_rows)
    save_csv(thr, "overlap_phash_thresholds.csv"); print(thr.to_string(index=False))

    # Flag MA images within the project threshold, then their whole near-duplicate group (a copy of a flagged photo is flagged too)
    df["overlap_phash"] = ma_min <= NEAR_DUP_MAX_HAMMING
    flagged_groups = set(df.loc[df.overlap_phash, "group"].dropna())
    df["overlap_group"] = df.group.isin(flagged_groups)

    # --- embeddings (optional): ImageNet ResNet18 without its last layer -> 512 numbers per image, compared by cosine
    emb_status = "not run (RUN_EMBEDDINGS=False)"
    if RUN_EMBEDDINGS:
        try:
            import torch
            from torchvision.models import resnet18, ResNet18_Weights
            device = "cuda" if torch.cuda.is_available() else "cpu"
            weights = ResNet18_Weights.IMAGENET1K_V1
            net = resnet18(weights=weights)
            net.fc = torch.nn.Identity()
            net = net.eval().to(device)
            tf = weights.transforms()

            def embed(paths: Sequence[Path], batch: int = 64) -> np.ndarray:
                """L2-normalised ResNet18 features (so a dot product is the cosine similarity)."""
                out = []
                with torch.no_grad():
                    for s in range(0, len(paths), batch):
                        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[s:s + batch]]).to(device)
                        out.append(torch.nn.functional.normalize(net(x), dim=1).cpu().numpy())
                return np.concatenate(out) if out else np.zeros((0, 512), np.float32)

            crop_paths = [WORK / "crop224" / f"{Path(n).stem}.jpg" for n in df.img_fName.to_numpy()[Vb]]
            cache = WORK / "embeddings.npz"
            if cache.exists() and np.load(cache)["n_ma"] == len(Vb) and np.load(cache)["n_mv"] == len(mvu):
                E_ma, E_mv = np.load(cache)["ma"], np.load(cache)["mv"]
            else:
                E_ma, E_mv = embed(crop_paths), embed([mv_root / r for r in mvu.relpath])
                np.savez(cache, ma=E_ma, mv=E_mv, n_ma=len(Vb), n_mv=len(mvu))
            S = E_mv @ E_ma.T                                           # (unique MV, MA crops) cosine similarities
            mvu["best_cosine"] = S.max(1)
            mvu["best_cosine_ma_img"] = df.img_fName.to_numpy()[Vb][S.argmax(1)]
            # cosine of the pair that pHash picked (if that MA photo has a crop): shows how the two methods agree
            vb_pos = {v: k for k, v in enumerate(Vb)}
            mvu["cosine_of_phash_pair"] = [S[i, vb_pos[r]] if r in vb_pos else np.nan for i, r in enumerate(mvu.best_ma_row)]
            df.loc[df.index[Vb], "overlap_embedding_candidate"] = S.max(0) >= EMBEDDING_CANDIDATE_COSINE
            cos_thr = pd.DataFrame([{"min_cosine": c, "unique_mv_with_ma_crop_above": int((mvu.best_cosine >= c).sum()),
                                     "ma_crops_above": int((S.max(0) >= c).sum())} for c in COSINE_THRESHOLDS])
            save_csv(cos_thr, "overlap_embedding_thresholds.csv"); print(cos_thr.to_string(index=False))
            close = mvu.best_hamming <= NEAR_DUP_MAX_HAMMING
            far = mvu.best_hamming > 10
            ov_summary["embedding"] = {
                "model": "torchvision resnet18 IMAGENET1K_V1, fc removed, square 224 px box crops", "device": device,
                "thresholds": cos_thr.to_dict("records"),
                "median_cosine_of_phash_matched_pairs": float(np.nanmedian(mvu.cosine_of_phash_pair[close])) if close.any() else None,
                "median_best_cosine_of_mv_without_phash_match_gt10": float(mvu.best_cosine[far].median()) if far.any() else None}
            emb_status = "ok"
        except Exception as e:                     # e.g. the weights cannot be downloaded: pHash results are still valid
            emb_status = f"skipped: {type(e).__name__}: {e}"
            print("Embedding step", emb_status)
    ov_summary["embedding_status"] = emb_status
    save_csv(mvu.drop(columns=["best_ma_row"]), "mosqvision_overlap_per_image.csv")

    n_flag, n_group = int(df.overlap_phash.sum()), int(df.overlap_group.sum())
    n_mv_hit = int((mvu.best_hamming <= NEAR_DUP_MAX_HAMMING).sum())
    ov_summary.update({
        "mosqvision_files": len(mv), "mosqvision_unique_md5": len(mvu),
        "mosqvision_unique_224x224": int(sum(s == (224, 224) for s in mv_sizes)),
        "claimed_mosqvision_images_from_mosquito_alert": MOSQVISION_CLAIMED_FROM_MA,
        "phash_thresholds": thr.to_dict("records"), "decision_threshold_hamming": NEAR_DUP_MAX_HAMMING,
        "unique_mv_matched_at_threshold": n_mv_hit,
        "mv_files_matched_at_threshold": int(mvu.n_copies[mvu.best_hamming <= NEAR_DUP_MAX_HAMMING].sum()),
        "ma_images_flagged_phash": n_flag, "ma_images_flagged_incl_near_duplicate_group": n_group,
        "ma_images_embedding_candidates": int(df.overlap_embedding_candidate.sum()),
        "ma_images_not_flagged": int((df.decode_ok & ~df.overlap_group).sum())})
    print(f"\nPRELIMINARY: {n_mv_hit} of {len(mvu)} unique MosqVision images have a Mosquito Alert copy at pHash <= "
          f"{NEAR_DUP_MAX_HAMMING} (any view). {n_group} MA images (incl. their near-duplicate groups) are flagged.")
    print("Mosquito Alert is an independent external test set ONLY after removing the flagged images (split CSV column "
          "'overlap_group'). Look at the overlap galleries and the embedding candidates before deciding.")
SUMMARY["overlap_mosqvision"] = ov_summary
tick("overlap", t_step)
''')

code(r'''
# ===== 8. TAXONOMY HARMONISATION (species labels map UP to genus, never the other way) =====
tax = (df[df.decode_ok].groupby("class_label").agg(images=("img_fName", "size"),
                                                  usable_boxes=("box_status", lambda s: int((s != "invalid").sum())))
       .reset_index())
tax["genus"] = tax.class_label.map(TAXONOMY_TO_GENUS).fillna("excluded (other mosquito)")
tax["rank_in_source"] = tax.class_label.map({"albopictus": "species", "aegypti": "species",
                                             "japonicus-koreicus": "species complex", "culex": "genus",
                                             "anopheles": "genus", "culiseta": "genus"})
tax["in_3_genus_task"] = tax.class_label.map(TAXONOMY_TO_GENUS).notna()
tax = tax[["class_label", "rank_in_source", "genus", "in_3_genus_task", "images", "usable_boxes"]].sort_values(["genus", "images"])
save_csv(tax, "taxonomy_harmonisation.csv"); print(tax.to_string(index=False))
genus_tot = tax.groupby("genus").images.sum()
print("\nimages per genus:", genus_tot.to_dict())
SUMMARY["taxonomy"] = {"mapping": TAXONOMY_TO_GENUS, "images_per_genus": {k: int(v) for k, v in genus_tot.items()}}
''')

code(r'''
# ===== 9. LEAKAGE-SAFE SPLIT: whole near-duplicate groups go to ONE partition, stratified by class, seed 42 =====
df["split"] = "excluded_unreadable"
lab_v = df.class_label.to_numpy()[V]
grp_v = df.group.to_numpy()[V]
part = group_stratified_split(grp_v, lab_v, SPLIT_FRACTIONS, seed=SEED)      # verbatim tested function
assert_no_group_leakage(grp_v, part)                                         # raises if any group straddles two partitions
df.loc[df.index[V], "split"] = part
split_table = pd.crosstab(df.class_label, df.split, margins=True)
print(split_table.to_string())
split_cols = ["img_fName", "class_label", "genus", "split", "group", "md5", "w", "h", "size_check", "box_status",
              "x0", "y0", "x1", "y1", "overlap_phash", "overlap_group", "overlap_embedding_candidate"]
save_csv(df[split_cols], "mosquito_alert_2023_split.csv")
SUMMARY["split"] = {"seed": SEED, "fractions": SPLIT_FRACTIONS, "group_rule": f"md5 + dihedral pHash <= {NEAR_DUP_MAX_HAMMING}, same label",
                    "counts": {c: {k: int(v) for k, v in split_table[c].items()} for c in split_table.columns},
                    "leakage_check": "passed (assert_no_group_leakage)"}
''')

code(r'''
# ===== 10. EXPORT TO DRIVE: YOLO detection copy (640 px, class 'mosquito') + 224 px genus crops =====
# Writing to Drive is slow per file, so files that already exist are skipped (a re-run only writes what is missing).
t_step = time.time()
import yaml

exp = df[(df.split != "excluded_unreadable") & (df.box_status != "invalid")].copy()
# YOLO labels are normalised (0-1) by the image size, so they are the same for the original and the 640 px copy.
exp["cx"] = (exp.x0 + exp.x1) / 2 / exp.w
exp["cy"] = (exp.y0 + exp.y1) / 2 / exp.h
exp["bw"] = (exp.x1 - exp.x0) / exp.w
exp["bh"] = (exp.y1 - exp.y0) / exp.h
for c, size in [("x0", "w640"), ("x1", "w640"), ("y0", "h640"), ("y1", "h640")]:    # the box rescaled to 640 px pixels
    orig = "w" if size == "w640" else "h"
    exp[f"{c}_640"] = (exp[c] * exp[size] / exp[orig]).round(1)
assert ((exp[["cx", "cy", "bw", "bh"]] >= 0) & (exp[["cx", "cy", "bw", "bh"]] <= 1)).all().all(), "label outside 0-1"


def copy_if_missing(src: Path, dst: Path) -> int:
    """Copy src to dst unless dst already has the same size. Returns 1 if a file was written."""
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return 1


def write_yolo(r) -> int:
    """Image + label file for one exported row."""
    stem = Path(r.img_fName).stem
    lab = Path(YOLO_OUT) / "labels" / r.split / f"{stem}.txt"
    text = f"0 {r.cx:.6f} {r.cy:.6f} {r.bw:.6f} {r.bh:.6f}\n"
    if not (lab.exists() and lab.read_text() == text):
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text(text)
    return copy_if_missing(WORK / "img640" / f"{stem}.jpg", Path(YOLO_OUT) / "images" / r.split / f"{stem}.jpg")


def write_crop(r) -> int:
    """224 px square crop into <root>/<split>/<Genus>/ (an ImageFolder layout). Culiseta goes to a separate root."""
    stem = Path(r.img_fName).stem
    root, folder = (CROPS_OUT, r.genus) if isinstance(r.genus, str) else (CROPS_OTHER_OUT, "Culiseta")
    return copy_if_missing(WORK / "crop224" / f"{stem}.jpg", Path(root) / r.split / folder / f"{stem}.jpg")


with ThreadPoolExecutor(N_THREADS) as ex:              # Drive writes wait on the network, so threads help here too
    n_yolo = sum(ex.map(write_yolo, exp.itertuples(index=False)))
    n_crop = sum(ex.map(write_crop, exp.itertuples(index=False)))
print(f"newly written: {n_yolo} YOLO images, {n_crop} crops (the others already existed)")

data_yaml = {"path": YOLO_OUT, "train": "images/train", "val": "images/val", "test": "images/test",
             "nc": 1, "names": {0: "mosquito"}}
Path(YOLO_OUT, "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
note = ("Derived from the AI Mosquito Alert Challenge Dataset 2023 (https://doi.org/10.5281/zenodo.15063886), "
        "Mosquito Alert Community, CC BY-NC-SA 4.0. Resized/cropped by MosquitoVision notebook 01. Non-commercial use only; "
        "derived data must keep the same licence. Split column 'overlap_group' marks images that also appear in MosqVision-3K.\n")
boxes640_cols = ["img_fName", "split", "class_label", "genus", "w640", "h640", "x0_640", "y0_640", "x1_640", "y1_640",
                 "cx", "cy", "bw", "bh", "overlap_group"]
for root in [YOLO_OUT, CROPS_OUT, CROPS_OTHER_OUT]:
    Path(root).mkdir(parents=True, exist_ok=True)
    Path(root, "LICENSE_NOTE.txt").write_text(note)
    if (REPORTS / "license.txt").exists():
        shutil.copyfile(REPORTS / "license.txt", Path(root) / "license.txt")
    df[split_cols].to_csv(Path(root) / "mosquito_alert_2023_split.csv", index=False)
exp[boxes640_cols].to_csv(Path(YOLO_OUT) / "boxes_640.csv", index=False)
save_csv(exp[boxes640_cols], "yolo_boxes_640.csv")

# Check a few label files: back to pixels of the 640 px copy they must give the stored 640 px box (within rounding)
for r in exp.sample(min(5, len(exp)), random_state=SEED).itertuples():
    vals = [float(v) for v in (Path(YOLO_OUT) / "labels" / r.split / f"{Path(r.img_fName).stem}.txt").read_text().split()[1:]]
    with Image.open(Path(YOLO_OUT) / "images" / r.split / f"{Path(r.img_fName).stem}.jpg") as im:
        W, Hh = im.size
    assert abs((vals[0] - vals[2] / 2) * W - r.x0_640) < 1.0 and abs((vals[1] + vals[3] / 2) * Hh - r.y1_640) < 1.0


def folder_size(root: str) -> Tuple[int, float]:
    """(number of files, MB) under a folder."""
    fs = [p for p in Path(root).rglob("*") if p.is_file()]
    return len(fs), sum(p.stat().st_size for p in fs) / 1e6


written = pd.DataFrame([{"folder": Path(r).relative_to(DRIVE_ROOT).as_posix(), "files": folder_size(r)[0], "MB": round(folder_size(r)[1], 1)}
                        for r in [YOLO_OUT, CROPS_OUT, CROPS_OTHER_OUT]])
save_csv(written, "written_sizes.csv"); print(written.to_string(index=False))
# Stale files (e.g. from a run with different settings) would show up as extra images: warn instead of silently mixing them
per_split = {s: len(list((Path(YOLO_OUT) / "images" / s).glob("*.jpg"))) for s in ["train", "val", "test"]}
expected = exp.split.value_counts().to_dict()
if any(per_split.get(s, 0) != expected.get(s, 0) for s in ["train", "val", "test"]):
    log.warning(f"YOLO folder counts {per_split} differ from this run {expected}: delete {YOLO_OUT} and re-run step 10")
SUMMARY["export"] = {"yolo_dir": YOLO_OUT, "crops_dir": CROPS_OUT, "crops_other_dir": CROPS_OTHER_OUT,
                     "exported_images": len(exp), "excluded_invalid_box": int((df.box_status == "invalid").sum()),
                     "yolo_images_per_split": per_split, "long_side_px": YOLO_LONG_SIDE, "jpeg_quality": JPEG_QUALITY,
                     "crop": f"square, side = longest box side x {1 + CROP_MARGIN}, resized to {CROP_SIZE} px",
                     "written": written.to_dict("records")}
tick("export", t_step)
''')

code(r'''
# ===== 11. FIGURES =====
TEXT = "#333333"


def genus_colour(label: str) -> str:
    g = TAXONOMY_TO_GENUS.get(label)
    return GENUS_COLOURS[g] if g else GENUS_COLOURS["excluded"]


# (a) images per class, coloured by the genus they map to. Each bar is labelled with its count, so colour is not the only cue.
c = cls.sort_values("rows")
fig, ax = plt.subplots(figsize=(7, 3.6))
bars = ax.barh(c.class_label, c.rows, color=[genus_colour(x) for x in c.class_label], height=0.6)
for b, lab in zip(bars, c.class_label):
    if TAXONOMY_TO_GENUS.get(lab) is None:
        b.set_hatch("//")                                   # texture marks the excluded class for colour-blind readers
for b, v in zip(bars, c.rows):
    ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {v:,}", va="center", color=TEXT, fontsize=9)
ax.set_xlabel("images"); ax.set_title("Mosquito Alert 2023: images per class label")
ax.legend(handles=[mpatches.Patch(facecolor=v, label=k, hatch="//" if k == "excluded" else None)
                   for k, v in GENUS_COLOURS.items()], title="maps to genus",
          frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", alpha=0.3)
show(fig, "class_counts.png")

# (b) box size: share of the image and longest side in pixels (two separate panels, not two y-axes)
bx = df[df.decode_ok & (df.box_status != "invalid")]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
axs[0].hist(bx.box_area_share * 100, bins=40, color="#5B7DB1")
axs[0].set_xlabel("box area, % of image"); axs[0].set_ylabel("images")
axs[1].hist(bx.box_long_side_px, bins=40, color="#5B7DB1")
axs[1].set_xlabel("longest box side, px (original image)")
for a in axs:
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Bounding-box size (one box per image)")
show(fig, "box_size_hist.png")


def load640(name: str) -> Image.Image:
    return Image.open(WORK / "img640" / f"{Path(name).stem}.jpg").convert("RGB")


# (c) sample grid: 4 random images per class with the annotated box
classes = list(cls.class_label)
ncol = 4
fig, axs = plt.subplots(len(classes), ncol, figsize=(2.4 * ncol, 2.4 * len(classes)), squeeze=False,
                        layout="constrained")
rng = np.random.default_rng(SEED)
for i, cl in enumerate(classes):
    sel = bx[bx.class_label == cl]
    pick = sel.iloc[rng.permutation(len(sel))[:ncol]] if len(sel) else sel
    for j in range(ncol):
        a = axs[i, j]; a.axis("off")
        if j < len(pick):
            r = pick.iloc[j]
            s = r.w640 / r.w
            a.imshow(load640(r.img_fName))
            a.add_patch(mpatches.Rectangle((r.x0 * s, r.y0 * s), (r.x1 - r.x0) * s, (r.y1 - r.y0) * s,
                                           fill=False, lw=2, ec=genus_colour(cl)))
            a.set_title(f"{cl}\n{r.img_fName}", fontsize=7)
show(fig, "sample_grid_per_class.png")


def pair_gallery(pairs_list: List[Tuple[Image.Image, Image.Image, str, str]], title: str, name: str) -> None:
    """Two pairs per row: left image | right image, with a caption on each."""
    if not pairs_list:
        print(f"{name}: nothing to show"); return
    rows = (len(pairs_list) + 1) // 2
    fig, axs = plt.subplots(rows, 4, figsize=(10, 2.6 * rows), squeeze=False, layout="constrained")
    for a in axs.ravel():
        a.axis("off")
    for k, (im_a, im_b, cap_a, cap_b) in enumerate(pairs_list):
        r, c0 = divmod(k, 2)
        axs[r, 2 * c0].imshow(im_a); axs[r, 2 * c0].set_title(cap_a, fontsize=7)
        axs[r, 2 * c0 + 1].imshow(im_b); axs[r, 2 * c0 + 1].set_title(cap_b, fontsize=7)
    fig.suptitle(title)
    show(fig, name)


# (d) near-duplicate gallery inside Mosquito Alert: visual-only links first (md5 copies are certain anyway)
gal = pairs.sort_values(["same_md5", "hamming"]).head(GALLERY_PAIRS)
pair_gallery([(load640(r.a), load640(r.b), f"{r.a}\n{r.class_a}", f"{r.b}  d={r.hamming}{' md5' if r.same_md5 else ''}\n{r.class_b}")
              for r in gal.itertuples()], f"Mosquito Alert near-duplicates (pHash <= {NEAR_DUP_MAX_HAMMING}) - check by eye",
             "near_duplicate_gallery.png")


def ma_view(name: str, mode: str) -> Image.Image:
    """The MA view a MosqVision image was matched against."""
    if mode == "square":
        return Image.open(WORK / "crop224" / f"{Path(name).stem}.jpg").convert("RGB")
    im = load640(name)
    if mode == "tight":
        r = df.loc[df.img_fName == name].iloc[0]
        s = r.w640 / r.w
        im = im.crop((int(r.x0 * s), int(r.y0 * s), max(int(r.x1 * s), int(r.x0 * s) + 1), max(int(r.y1 * s), int(r.y0 * s) + 1)))
    return im


# (e) overlap galleries: the closest MosqVision <-> Mosquito Alert pairs, by pHash and by embedding
if MV_OK:
    top = mvu.sort_values("best_hamming").head(GALLERY_PAIRS)
    pair_gallery([(Image.open(mv_root / r.relpath).convert("RGB"), ma_view(r.best_ma_img, r.best_mode),
                   f"MosqVision {r.genus}\n{Path(r.relpath).name}",
                   f"MA {r.best_ma_class} ({r.best_mode}) d={r.best_hamming}\n{r.best_ma_img}") for r in top.itertuples()],
                 "Closest MosqVision-3K / Mosquito Alert pairs by dihedral pHash", "overlap_gallery_phash.png")
    if "best_cosine" in mvu:
        top = mvu.sort_values("best_cosine", ascending=False).head(GALLERY_PAIRS)
        pair_gallery([(Image.open(mv_root / r.relpath).convert("RGB"), ma_view(r.best_cosine_ma_img, "square"),
                       f"MosqVision {r.genus}\n{Path(r.relpath).name}", f"MA crop cos={r.best_cosine:.3f}\n{r.best_cosine_ma_img}")
                      for r in top.itertuples()], "Closest pairs by ResNet18 embedding (cosine) - candidates only",
                     "overlap_gallery_embedding.png")
''')

code(r'''
# ===== 12. AUDIT_SUMMARY.json + environment, zip the REPORTS folder only (no dataset images), download =====
import sklearn, scipy
SUMMARY["settings"] = {"near_dup_max_hamming": NEAR_DUP_MAX_HAMMING, "split_fractions": SPLIT_FRACTIONS, "seed": SEED,
                       "hash_work_side": HASH_WORK_SIDE, "crop_margin": CROP_MARGIN, "crop_size": CROP_SIZE,
                       "yolo_long_side": YOLO_LONG_SIDE, "jpeg_quality": JPEG_QUALITY,
                       "embedding_candidate_cosine": EMBEDDING_CANDIDATE_COSINE, "threads": N_THREADS}
SUMMARY["environment"] = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                          "pillow": PIL.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                          "in_colab": IN_COLAB}
try:
    import torch, torchvision
    SUMMARY["environment"].update(torch=torch.__version__, torchvision=torchvision.__version__)
except ImportError:
    pass
SUMMARY["timings_s"]["total"] = round(time.time() - T0, 1)
(REPORTS / "AUDIT_SUMMARY.json").write_text(json.dumps(SUMMARY, indent=2, default=jsonable))
print(json.dumps({k: SUMMARY[k] for k in ["download", "annotations"]}, indent=1, default=jsonable)[:3000])

# The zip must contain no dataset images (licence + size): only CSV, JSON, TXT and the PNG figures we drew.
bad = [p for p in REPORTS.rglob("*") if p.is_file() and p.suffix.lower() not in {".csv", ".json", ".png", ".txt"}]
assert not bad, f"unexpected files in the reports folder: {bad[:5]}"
shutil.copytree(REPORTS, DRIVE_REPORTS, dirs_exist_ok=True)       # backup on Drive (small)
zip_path = shutil.make_archive(str(Path(LOCAL_ROOT) / "mosquito_alert_audit_results"), "zip", root_dir=REPORTS)
with zipfile.ZipFile(zip_path) as z:
    n_members = len(z.namelist())
print(f"Created {zip_path} ({Path(zip_path).stat().st_size / 1e6:.2f} MB, {n_members} files). "
      "Unzip it into the project as audit_results/mosquito_alert_2023/ and send it back.")
if IN_COLAB:
    files.download(zip_path)
''')

# =====================================================================================================================
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                   "colab": {"provenance": []}},
      "cells": []}
for i, (kind, src) in enumerate(CELLS):
    cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True), "id": f"c{i:02d}"}
    if kind == "code":
        cell.update({"execution_count": None, "outputs": []})
    nb["cells"].append(cell)


def main(argv: Sequence[str]) -> None:
    """Write the notebook (default) or, if the output path ends in .py, all code cells as one script."""
    out = Path(argv[1]) if len(argv) > 1 else NOTEBOOK_PATH
    if out.suffix == ".py":
        out.write_text("\n\n".join(s for k, s in CELLS if k == "code") + "\n", encoding="utf-8")
    else:
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv)
