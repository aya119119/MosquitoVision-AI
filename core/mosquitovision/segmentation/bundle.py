"""Split the saved masks into train / validation / test and zip them for notebook 05.

IMPORTANT about what these masks are: in the annotation pass most SAM 2 drafts were accepted unchanged, many within
a few seconds. They have NOT been carefully checked. Every score measured against them is therefore AGREEMENT WITH
MOSTLY UNCHECKED SAM 2 MASKS, not segmentation accuracy. The split table records, per photo, whether the mask was
edited and how long it was looked at, so that this can be reported next to every number.

Run from the repository root:
    python -m mosquitovision.segmentation.bundle
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Dict

import pandas as pd

from ..utils.config import repo_path

MASKS = "data/processed/segmentation/mask_proposals_v1"
SPLIT = "data/splits/segmentation_split_v1.csv"
BUNDLE = "data/processed/segmentation/segmentation_data_v1.zip"
TEST_PER_CLASS, VAL_PER_CLASS, SEED = 8, 4, 42
BOX = ["box_x0", "box_y0", "box_x1", "box_y1"]


def records(folder: Path) -> Dict[str, dict]:
    """mask_id -> saved record of every photo checked on the Masks page."""
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((Path(folder) / "corrected").glob("*.json"))}


def make_split(manifest: pd.DataFrame, saved: Dict[str, dict], test_per_class: int = TEST_PER_CLASS,
               val_per_class: int = VAL_PER_CLASS, seed: int = SEED) -> pd.DataFrame:
    """Random split by class over the ACCEPTED masks. The choice never looks at the masks themselves."""
    rows = []
    for r in manifest.to_dict("records"):
        rec = saved.get(r["mask_id"])
        if rec and rec["status"] == "accepted":
            rows.append({"mask_id": r["mask_id"], "class_label": r["class_label"], **{k: r[k] for k in BOX},
                         "edited_pixels": rec["edited_pixels"], "seconds_spent": rec["seconds_spent"]})
    table = pd.DataFrame(rows).sort_values("mask_id").sample(frac=1, random_state=seed)
    rank = table.groupby("class_label").cumcount()
    table["split"] = "train"
    table.loc[rank < test_per_class + val_per_class, "split"] = "val"
    table.loc[rank < test_per_class, "split"] = "test"
    return table.sort_values("mask_id").reset_index(drop=True)


def bundle(folder: Path, split: pd.DataFrame, out: Path) -> None:
    """images/, masks/ (as saved), drafts/ (SAM 2) and segmentation_split.csv in one zip."""
    folder, out = Path(folder), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:                # JPEG/PNG are already compressed
        for mask_id in split.mask_id:
            z.write(folder / "images" / f"{mask_id}.jpg", f"images/{mask_id}.jpg")
            z.write(folder / "corrected" / f"{mask_id}.png", f"masks/{mask_id}.png")
            z.write(folder / "proposals" / f"{mask_id}.png", f"drafts/{mask_id}.png")
        text = io.StringIO()
        split.to_csv(text, index=False)
        z.writestr("segmentation_split.csv", text.getvalue())
        notice = folder / "LICENSE_AND_ATTRIBUTION.txt"
        if notice.is_file():
            z.write(notice, notice.name)


def main() -> None:
    folder, split_path, out = repo_path(MASKS), repo_path(SPLIT), repo_path(BUNDLE)
    if split_path.is_file():                                  # never reshuffle a split that already exists
        split = pd.read_csv(split_path)
    else:
        split = make_split(pd.read_csv(folder / "manifest.csv"), records(folder))
        split.to_csv(split_path, index=False)
    bundle(folder, split, out)
    split["unchanged"] = split.edited_pixels == 0
    print(split.groupby("split").agg(photos=("mask_id", "size"), unchanged=("unchanged", "sum"),
                                     median_seconds=("seconds_spent", "median")).to_string())
    print("wrote", out, round(out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
