"""Builds notebooks/06_suitability_eval_2020.ipynb (run: python notebooks/_build_06_suitability_eval_2020.py).

The notebook is thin: the logic is in core/mosquitovision/prediction/eval_2020.py and
core/mosquitovision/surveillance/evaluate.py (both tested). It clones the repository, so push the code first.
"""
import json
from pathlib import Path

CELLS = [
    ("markdown", """# 06 · suitability_eval_2020: a separate Aedes model for evaluating surveillance priorities

**Why:** the surveillance priorities are tested on where Aedes was first reported in 2021-2023. Their suitability
part may only come from a model that never saw 2021+ records. `suitability_v1` did, so this notebook trains a
**separate** model on records up to 2020. `suitability_v1` is not touched.

**What it does**
1. Trains `suitability_eval_2020` (Random Forest, fixed in advance) on GBIF records up to 2020 and NASA POWER weather.
2. Checks it with the same rules as `suitability_v1` (baselines and background sensitivity).
3. Re-runs the surveillance-priority evaluation with this model as the suitability part.
4. Zips everything.

**Where to run:** Colab (CPU is enough): it reuses the climate cache that notebook 03 saved in your Drive
(`MosquitoVision/environment_cache`), so it takes about 20-40 minutes. On Kaggle (Internet On) the climate is
downloaded again: about 1-3 hours.

**At the end** `suitability_eval_2020_results.zip` is downloaded. Unzip it into the project root folder: it holds
`reports/...` and `models/...` folders that land in the right places."""),
    ("code", """# 1. Settings
import os
REPO_URL = "https://github.com/aya119119/MosquitoVision-AI.git"
ENV = "kaggle" if os.path.isdir("/kaggle/working") else ("colab" if os.path.isdir("/content") else "local")
BASE = {"kaggle": "/kaggle/working", "colab": "/content", "local": os.getcwd()}[ENV]
REPO_DIR = f"{BASE}/MosquitoVision-AI"
CACHE = ("/content/drive/MyDrive/MosquitoVision/environment_cache" if ENV == "colab" else f"{BASE}/environment_cache")
OUT = f"{BASE}/results"
WORKERS = 3"""),
    ("code", """# 2. Google Drive (climate cache of notebook 03)
if ENV == "colab":
    from google.colab import drive
    drive.mount("/content/drive")
os.makedirs(CACHE, exist_ok=True)
print("cache:", CACHE, "| files:", sum(len(f) for _, _, f in os.walk(CACHE)))"""),
    ("code", """# 3. Code
import subprocess, sys
if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", REPO_DIR], check=True)
assert os.path.isfile(f"{REPO_DIR}/core/mosquitovision/prediction/eval_2020.py"), "push the latest code first"
sys.path.insert(0, f"{REPO_DIR}/core")
os.chdir(REPO_DIR)
print(subprocess.run(["git", "log", "-1", "--oneline"], capture_output=True, text=True).stdout)"""),
    ("code", """# 4. Train suitability_eval_2020 (progress is printed; downloads are cached, safe to re-run)
SUIT = f"{OUT}/reports/environmental_evaluation/suitability_eval_2020"
MODELS = f"{OUT}/models/environmental/suitability_eval_2020"
!python -m mosquitovision.prediction.eval_2020 --out "$SUIT" --models "$MODELS" --cache "$CACHE" --workers $WORKERS"""),
    ("code", """# 5. Surveillance-priority evaluation, now with the 2020 suitability model
PRIO = f"{OUT}/reports/surveillance_evaluation/priority_v1"
!python -m mosquitovision.surveillance.evaluate --out "$PRIO" --suitability-eval "$SUIT/suitability_eval.json" """),
    ("code", """# 6. Look, zip and download
from IPython.display import Markdown, display
for path in (f"{SUIT}/REPORT.md", f"{PRIO}/REPORT.md"):
    display(Markdown(open(path, encoding="utf-8").read()))
import shutil, json
json.dump({"commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()},
          open(f"{SUIT}/code_version.json", "w"))
archive = shutil.make_archive(f"{BASE}/suitability_eval_2020_results", "zip", OUT)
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
        cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
          "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = Path(__file__).with_name("06_suitability_eval_2020.ipynb")
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
