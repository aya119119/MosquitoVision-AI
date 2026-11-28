"""Run every code cell of notebook 04 on a laptop: a few real photos from Zenodo, SAM 2 on CPU.

usage: python tests/notebook_smoke/run_04.py <repo> <work_dir> <sam_weights.pt> [limit]
Needs network access and an environment with ultralytics==8.4.210. Numbers produced are not results.
"""
import json
import os
import sys
from pathlib import Path

repo, work, weights = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
os.environ.update(MV_REPO_DIR=str(repo), MV_DRIVE_WORK=str(work / "drive"), MV_SAM_WEIGHTS=str(weights),
                  MV_LIMIT=sys.argv[4] if len(sys.argv) > 4 else "4")
nb = json.loads((repo / "notebooks" / "04_sam2_mask_proposals.ipynb").read_text(encoding="utf-8"))
scope = {"__name__": "__main__"}
for k, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
    print(f"--- cell {k + 1}", flush=True)
    exec(compile("".join(cell["source"]), f"cell{k + 1}", "exec"), scope)
print("SMOKE OK")
