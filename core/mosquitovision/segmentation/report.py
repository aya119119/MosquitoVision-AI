"""Test-set evaluation and report of the segmentation experiment.

Every number is agreement with the saved masks, most of which are unchecked SAM 2 drafts (see bundle.py). The
heading, the table and the caveats say so, and results are shown separately for edited and unchanged masks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from PIL import Image

from . import train as T
from .unet import UNet

METRICS = ["iou", "dice", "boundary_f"]
WARNING = ("These scores are AGREEMENT WITH MOSTLY UNCHECKED SAM 2 MASKS. They are not segmentation accuracy: a model "
           "that copies SAM 2's mistakes scores high.")


def evaluate(folder: Path, split: pd.DataFrame, checkpoints: Dict[int, Path], device: str) -> pd.DataFrame:
    """One row per test photo, method and seed."""
    folder = Path(folder)
    test = split[split.split == "test"]
    rows = []
    for seed, path in checkpoints.items():
        state = torch.load(path, map_location=device, weights_only=True)
        model = UNet(pretrained=False).to(device).eval()
        model.load_state_dict(state["model"])
        for r in test.itertuples():
            reference = T.read_mask(folder / "masks" / f"{r.mask_id}.png")
            probability = T.predict(model, Image.open(folder / "images" / f"{r.mask_id}.jpg"), state["size"], device)
            rows.append({"mask_id": r.mask_id, "method": "U-Net", "seed": seed,
                         **T.scores(probability > 0.5, reference)})
    for r in test.itertuples():
        reference = T.read_mask(folder / "masks" / f"{r.mask_id}.png")
        box = T.box_mask(reference.shape, (r.box_x0, r.box_y0, r.box_x1, r.box_y1))
        rows.append({"mask_id": r.mask_id, "method": "Filled bounding box", "seed": 0, **T.scores(box, reference)})
        draft = T.read_mask(folder / "drafts" / f"{r.mask_id}.png")
        rows.append({"mask_id": r.mask_id, "method": "SAM 2 draft", "seed": 0, **T.scores(draft, reference)})
    info = test[["mask_id", "class_label", "edited_pixels", "seconds_spent"]]
    return pd.DataFrame(rows).merge(info, on="mask_id")


def summarise(per_image: pd.DataFrame) -> pd.DataFrame:
    """Mean over photos (U-Net seeds averaged per photo first) with a 95 % bootstrap interval, for all test photos
    and separately for hand-edited and unchanged masks. The SAM 2 draft is left out of "unchanged", where it equals
    the mask by definition."""
    one = per_image.groupby(["method", "mask_id"], as_index=False)[METRICS + ["edited_pixels"]].mean()
    rows = []
    for subset, keep in (("all", one.edited_pixels >= 0), ("hand-edited", one.edited_pixels > 0),
                         ("unchanged", one.edited_pixels == 0)):
        for method, block in one[keep].groupby("method"):
            if method == "SAM 2 draft" and subset != "hand-edited":
                continue
            row = {"masks": subset, "method": method, "photos": len(block)}
            for m in METRICS:
                mean, low, high = T.mean_interval(block[m])
                row[m] = f"{mean:.3f} ({low:.3f}-{high:.3f})"
            rows.append(row)
    return pd.DataFrame(rows)


def table(frame: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    return "\n".join(lines + ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
                              for row in frame.itertuples(index=False)])


def write_report(path: Path, split: pd.DataFrame, per_image: pd.DataFrame, dropped: int) -> pd.DataFrame:
    summary = summarise(per_image)
    counts = (split.assign(edited=split.edited_pixels > 0).groupby("split")
              .agg(photos=("mask_id", "size"), hand_edited=("edited", "sum"), median_seconds=("seconds_spent", "median"))
              .reset_index())
    unet = per_image[per_image.method == "U-Net"]
    by_class = unet.groupby("class_label")[METRICS].mean().reset_index()
    by_seed = unet.groupby("seed")[METRICS].mean().reset_index()
    parts = ["# U-Net segmentation: agreement with mostly unchecked SAM 2 masks", f"**{WARNING}**",
             "## The masks", table(counts),
             f"Training photos removed because they are verified copies of a validation or test photo: {dropped}.",
             "## Test set (mean over photos, 95 % bootstrap interval)", table(summary),
             "## U-Net by class (very few photos per class)", table(by_class),
             "## U-Net by seed", table(by_seed),
             "## Limitations",
             "\n".join(f"- {x}" for x in [
                 WARNING,
                 "'Hand-edited' masks also started from the SAM 2 draft, and the group is small and not random.",
                 "The SAM 2 draft row only shows how far the edits moved the mask. It is not a fair comparison, and U-Net "
                 "must not be called better or worse than SAM 2 from this report.",
                 "SAM 2 received the dataset's bounding box; U-Net sees a crop made around that box.",
                 "One annotator, no expert check. Photos: Mosquito Alert 2023, CC BY-NC-SA 4.0; weights and masks "
                 "derived from them are non-commercial."])]
    Path(path).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return summary
