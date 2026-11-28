"""Choose which Mosquito Alert photos get a hand-corrected mask (the segmentation "gold set").

Masks are expensive (minutes each), so the photos are chosen on purpose:
* every class is represented, rare ones over-represented (a mask does not depend on the species, but appearance does);
* within a class, photos are spread over sharpness and over mosquito size in the frame (small far-away mosquitoes
  and close-ups need different skills from the model);
* the list is ORDERED so that any prefix is itself balanced: if annotation stops after 150 photos, those 150 are
  as varied as possible.
Only photos with one valid box, no exact duplicate and a readable file are eligible.

    python -m mosquitovision.segmentation.selection      -> data/splits/mask_annotation_selection_v1.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from ..utils.config import repo_path

QUOTA: Dict[str, int] = {"albopictus": 80, "culex": 80, "culiseta": 40, "japonicus-koreicus": 40, "anopheles": 35,
                         "aegypti": 25}           # 300 in total
SEED = 42


def eligible(split_csv: Path, quality_csv: Path) -> pd.DataFrame:
    s = pd.read_csv(split_csv)
    q = pd.read_csv(quality_csv)[["img_fName", "brightness_mean", "contrast_std", "sharpness_laplacian_variance"]]
    s = s[(s.box_status == "ok") & (s.size_check == "match")].drop_duplicates("md5")
    s = s.merge(q, on="img_fName", how="inner")
    s["box_share"] = ((s.x1 - s.x0) * (s.y1 - s.y0)) / (s.w * s.h)
    return s.reset_index(drop=True)


def select(table: pd.DataFrame, quota: Dict[str, int] = QUOTA, seed: int = SEED) -> pd.DataFrame:
    """Stratified, ordered selection. Within a class: 3 sharpness bands x 3 size bands, drawn in turn."""
    rng = np.random.default_rng(seed)
    per_class = []
    for label, n in quota.items():
        c = table[table.class_label == label].copy()
        if c.empty:
            continue
        c["sharp_band"] = pd.qcut(c.sharpness_laplacian_variance.rank(method="first"), 3, labels=False)
        c["size_band"] = pd.qcut(c.box_share.rank(method="first"), 3, labels=False)
        cells = [g.sample(frac=1, random_state=int(rng.integers(1 << 31))).index.tolist()
                 for _, g in c.groupby(["sharp_band", "size_band"])]
        picked = []
        while len(picked) < min(n, len(c)):                      # round robin over the 9 cells
            for cell in cells:
                if cell and len(picked) < n:
                    picked.append(cell.pop(0))
        part = c.loc[picked].copy()
        part["rank_in_class"] = np.arange(len(part)) / max(1, len(part))   # 0 = first, spread over 0..1
        per_class.append(part)
    out = pd.concat(per_class)
    # interleave classes: the overall order follows each class's own relative position
    out = out.sort_values(["rank_in_class", "class_label"], kind="stable").reset_index(drop=True)
    out.insert(0, "order", np.arange(1, len(out) + 1))
    out.insert(1, "mask_id", [f"ma_{Path(f).stem}" for f in out.img_fName])
    keep = ["order", "mask_id", "img_fName", "class_label", "genus", "w", "h", "x0", "y0", "x1", "y1", "box_share",
            "sharp_band", "size_band", "sharpness_laplacian_variance", "brightness_mean", "md5"]
    return out[keep]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    report = repo_path("reports/dataset_audit/mosquito_alert_2023")
    ap.add_argument("--split-csv", default=report / "mosquito_alert_2023_split.csv")
    ap.add_argument("--quality-csv", default=report / "per_image_quality_diagnostics.csv")
    ap.add_argument("--out", default=repo_path("data/splits/mask_annotation_selection_v1.csv"))
    a = ap.parse_args(argv)
    sel = select(eligible(Path(a.split_csv), Path(a.quality_csv)))
    sel.to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(sel)} photos")
    print(sel.groupby("class_label").size().to_string())
    print("first 150 by class:\n" + sel.head(150).groupby("class_label").size().to_string())


if __name__ == "__main__":
    main()
