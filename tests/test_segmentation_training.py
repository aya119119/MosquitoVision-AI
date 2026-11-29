"""Split, bundle, metrics, augmentation and reporting of the segmentation experiment (no training here)."""
import io
import json
import random
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

from mosquitovision.segmentation import bundle as B
from mosquitovision.segmentation import report as R
from mosquitovision.segmentation import train as T


def folder_with_masks(tmp_path, per_class=15):
    base = tmp_path / "masks"
    for sub in ("images", "proposals", "corrected"):
        (base / sub).mkdir(parents=True)
    rows = []
    for k in range(2 * per_class + 1):
        mask_id = f"m{k:03d}"
        status = "unusable" if k == 2 * per_class else "accepted"
        rows.append({"mask_id": mask_id, "class_label": "culex" if k % 2 else "aegypti", "box_x0": 2, "box_y0": 2,
                     "box_x1": 20, "box_y1": 20})
        (base / "corrected" / f"{mask_id}.json").write_text(
            json.dumps({"status": status, "edited_pixels": k % 3, "seconds_spent": 3.0}))
        Image.new("RGB", (24, 24)).save(base / "images" / f"{mask_id}.jpg")
        for sub in ("corrected", "proposals"):
            Image.new("L", (24, 24), 255).save(base / sub / f"{mask_id}.png")
    return base, pd.DataFrame(rows)


def test_split_is_balanced_repeatable_and_leaves_out_unaccepted(tmp_path):
    base, manifest = folder_with_masks(tmp_path)
    split = B.make_split(manifest, B.records(base), test_per_class=4, val_per_class=2)
    assert len(split) == 30 and "m030" not in set(split.mask_id) and split.mask_id.is_unique
    assert split[split.split == "test"].class_label.value_counts().tolist() == [4, 4]
    assert split[split.split == "val"].class_label.value_counts().tolist() == [2, 2]
    assert split.equals(B.make_split(manifest, B.records(base), test_per_class=4, val_per_class=2))

    out = tmp_path / "data.zip"
    B.bundle(base, split, out)
    with zipfile.ZipFile(out) as z:
        assert len(z.namelist()) == 30 * 3 + 1
        assert len(pd.read_csv(io.BytesIO(z.read("segmentation_split.csv")))) == 30


def test_scores_on_known_shapes():
    a = np.zeros((40, 40), bool)
    a[10:30, 10:30] = True
    assert T.scores(a, a) == {"iou": 1.0, "dice": 1.0, "boundary_f": 1.0}
    half = a.copy()
    half[:, 20:] = False
    s = T.scores(half, a)
    assert s["iou"] == 0.5 and abs(s["dice"] - 2 / 3) < 1e-9 and 0 < s["boundary_f"] < 1
    assert T.scores(np.zeros_like(a), a)["boundary_f"] == 0.0
    assert T.box_mask((40, 40), (10, 10, 30, 30)).sum() == 400


def test_augmentation_moves_photo_and_mask_together():
    image = Image.new("RGB", (64, 64), (0, 0, 0))
    image.paste((200, 200, 200), (8, 20, 28, 34))
    mask = Image.new("L", (64, 64), 0)
    mask.paste(255, (8, 20, 28, 34))
    for seed in range(12):
        i, m = T.augment(image, mask, random.Random(seed))
        bright = np.asarray(i.convert("L")) > 70
        marked = np.asarray(m) > 127
        assert (bright & marked).sum() / max(1, (bright | marked).sum()) > 0.85


def test_report_labels_scores_and_hides_the_circular_sam_row(tmp_path):
    rows = [{"mask_id": f"m{i}", "method": method, "seed": 0, "iou": 0.5, "dice": 0.6, "boundary_f": 0.4,
             "class_label": "culex", "edited_pixels": i % 2, "seconds_spent": 2.0}
            for i in range(6) for method in ("U-Net", "SAM 2 draft", "Filled bounding box")]
    split = pd.DataFrame({"mask_id": [f"m{i}" for i in range(6)], "split": "test", "edited_pixels": [0, 1] * 3,
                          "seconds_spent": 2.0})
    summary = R.write_report(tmp_path / "REPORT.md", split, pd.DataFrame(rows), 0)
    sam = summary[summary.method == "SAM 2 draft"]
    assert sam.masks.tolist() == ["hand-edited"]
    text = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "agreement with mostly unchecked SAM 2 masks" in text.splitlines()[0]
    assert R.WARNING in text
