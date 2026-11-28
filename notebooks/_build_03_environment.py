"""Builds notebooks/03_environmental_suitability.ipynb (run: python notebooks/_build_03_environment.py).

The notebook is thin on purpose: all logic lives in core/mosquitovision (tested by tests/test_environment_pipeline.py).
It clones the repository from GitHub, so the latest code must be pushed before it is run.
"""
import json
from pathlib import Path

CELLS = [
    ("markdown", """# 03 · Environmental suitability (GBIF + NASA POWER → Random Forest / XGBoost)

**What it does**
1. Downloads mosquito (Culicidae) occurrence records for MA, DZ, TN, ES, PT, FR, IT from the GBIF search API (no login needed).
2. Downloads daily NASA POWER climate for every 0.5° land cell of those countries (2000–2025).
3. Builds weather features for the 7, 14, 30 and 90 days **before** each record.
4. Trains Random Forest and XGBoost per genus (presence vs target-group background), validated on held-out regions and on later years, and compares them with "month only" and "location only" baselines.
5. Makes monthly maps of **relative suitability** (not presence, not abundance) and zips everything.

**How to run:** Colab: Runtime → Run all. Kaggle: import the notebook, set Internet **On**, Save & Run All, then take the zip from the Output tab. **No GPU needed** (a CPU runtime is fine, so your GPU limit does not matter). Expect roughly 1–3 hours, mostly downloads (the exact time depends on how many GBIF records there are).
Downloads are cached in your Google Drive, so if Colab disconnects, just **Run all** again: it continues where it stopped.

**At the end** a file `environmental_results.zip` is downloaded. Unzip it into
`reports/environmental_evaluation/suitability_v1/` in the project folder."""),
    ("code", """# 1. Settings
REPO_URL = "https://github.com/aya119119/MosquitoVision-AI.git"
import os
ENV = "kaggle" if os.path.isdir("/kaggle/working") else ("colab" if os.path.isdir("/content") else "local")
BASE = {"kaggle": "/kaggle/working", "colab": "/content", "local": os.getcwd()}[ENV]
REPO_DIR = f"{BASE}/MosquitoVision-AI"
DRIVE_CACHE = ("/content/drive/MyDrive/MosquitoVision/environment_cache" if ENV == "colab"
               else f"{BASE}/environment_cache")              # downloads are reused from here
OUT = f"{BASE}/suitability_v1"
WORKERS = 3          # parallel NASA POWER downloads; keep it small to be polite to the service"""),
    ("code", """# 2. Google Drive (for the download cache)
if ENV == "colab":
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except ImportError:
        DRIVE_CACHE = f"{BASE}/environment_cache"
os.makedirs(DRIVE_CACHE, exist_ok=True)
print("cache:", DRIVE_CACHE)"""),
    ("code", """# 3. Code: clone the repository and install it with XGBoost
import subprocess, sys
if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", REPO_DIR], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xgboost==3.0.5"], check=True)
import yaml
cfg = yaml.safe_load(open(f"{REPO_DIR}/config.yaml"))
assert "prediction" in cfg, "config.yaml has no 'prediction' section: push the latest code to GitHub, then run again"
print(subprocess.run(["git", "-C", REPO_DIR, "log", "-1", "--oneline"], capture_output=True, text=True).stdout)"""),
    ("code", """# 4. Run the whole pipeline (progress is printed; safe to re-run)
os.chdir(REPO_DIR)
sys.path.insert(0, f"{REPO_DIR}/core")
!python -m mosquitovision.prediction.pipeline --out "$OUT" --cache "$DRIVE_CACHE" --workers $WORKERS"""),
    ("code", """# 5. Look at the results
from IPython.display import Markdown, Image, display
import glob
display(Markdown(open(f"{OUT}/REPORT.md", encoding="utf-8").read()))
for path in sorted(glob.glob(f"{OUT}/figures/*.png")):
    display(Image(path))"""),
    ("code", """# 6. Zip and download
import shutil, json
shutil.copy(f"{REPO_DIR}/config.yaml", f"{OUT}/config_used.yaml")
json.dump({"commit": subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()},
          open(f"{OUT}/code_version.json", "w"))
archive = shutil.make_archive(f"{BASE}/environmental_results", "zip", OUT)
print(archive, round(os.path.getsize(archive) / 1e6, 1), "MB")
try:
    from google.colab import files
    files.download(archive)
except ImportError:
    pass"""),
]


def main() -> None:
    cells = []
    for kind, text in CELLS:
        lines = text.splitlines(keepends=True)
        cell = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = Path(__file__).with_name("03_environmental_suitability.ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
