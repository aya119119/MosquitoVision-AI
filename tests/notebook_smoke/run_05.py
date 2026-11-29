"""Run every code cell of notebook 05 on a laptop CPU with tiny settings and random initial weights.

usage: python tests/notebook_smoke/run_05.py <repo> <work_dir> <segmentation_data_v1.zip> [photos_per_split]
It keeps only a few photos of each split. The numbers it produces are NOT results.
"""
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import pandas as pd

repo, work, source = (Path(a).resolve() for a in sys.argv[1:4])
keep = int(sys.argv[4]) if len(sys.argv) > 4 else 4
inputs = work / "input"
inputs.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(source) as z, zipfile.ZipFile(inputs / "segmentation_data_v1.zip", "w") as small:
    split = pd.read_csv(io.BytesIO(z.read("segmentation_split.csv"))).groupby("split").head(keep)
    for mask_id in split.mask_id:
        for name in (f"images/{mask_id}.jpg", f"masks/{mask_id}.png", f"drafts/{mask_id}.png"):
            small.writestr(name, z.read(name))
    small.writestr("segmentation_split.csv", split.to_csv(index=False))
os.environ.update(MV_REPO_DIR=str(repo), MV_INPUT_DIR=str(inputs), MV_RUNS=str(work / "runs"),
                  MV_OUT=str(work / "results"), MV_SEEDS="42,43", MV_SIZE="128", MV_EPOCHS="2", MV_BATCH="2",
                  MV_PRETRAINED="0", MV_REQUIRE_GPU="0")
os.chdir(work)
nb = json.loads((repo / "notebooks" / "05_unet_segmentation.ipynb").read_text(encoding="utf-8"))
scope = {"__name__": "__main__"}
for k, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
    print(f"--- cell {k + 1}", flush=True)
    exec(compile("".join(cell["source"]), f"cell{k + 1}", "exec"), scope)
print("SMOKE OK")
