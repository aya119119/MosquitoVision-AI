"""External check of the detector on MosqVision-3K (Dataset A), which it was never trained on.

Dataset A has no boxes, but every photo shows one mosquito, so we can measure how often the detector finds at least
one box (and how often exactly one). It also measures false alarms on pictures that show no whole mosquito.
This does NOT measure box accuracy. Run:
    python -m mosquitovision.detection.external_check --data-dir <...>/Mosquito_dataset
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..datasets.existing_3000 import build_manifest
from ..utils.config import repo_path
from .yolo import DEFAULT_CONFIDENCE, MosquitoDetector

log = logging.getLogger(__name__)
THRESHOLDS = (0.25, 0.4, 0.5, 0.6)


def negatives(paths, seed: int = 0):
    """(kind, image) pictures without a whole mosquito: noise, plain colours and corner patches of real photos.

    Corner patches may still contain the tip of a leg or antenna, so their false-alarm rate is an upper estimate.
    """
    rng = np.random.default_rng(seed)
    for _ in range(50):
        yield "random_noise", Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))
    for _ in range(50):
        yield "plain_colour", Image.new("RGB", (224, 224), tuple(int(v) for v in rng.integers(20, 236, 3)))
    for k in rng.choice(len(paths), size=200, replace=False):
        im = Image.open(paths[k]).convert("RGB")
        x, y = [(0, 0), (168, 0), (0, 168), (168, 168)][int(rng.integers(4))]
        yield "corner_patch", im.crop((x, y, x + 56, y + 56)).resize((224, 224), Image.LANCZOS)


def items_to_check(paths, labels):
    """Yield (kind, genus, image) lazily: the real photos first, then the pictures without a whole mosquito."""
    for label, path in zip(labels, paths):
        with Image.open(path) as image:
            yield "mosquito_photo", label, image.convert("RGB")
    for kind, image in negatives(paths):
        yield kind, "", image


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", required=True)
    args = ap.parse_args(argv)
    data = Path(args.data_dir)
    uniq = build_manifest(data).drop_duplicates("md5").reset_index(drop=True)
    paths = [data / r for r in uniq.relpath]
    import torch

    torch.set_num_threads(2)                 # more threads only fight for memory on a small laptop
    detector = MosquitoDetector(confidence=min(THRESHOLDS))
    assert min(THRESHOLDS) == DEFAULT_CONFIDENCE

    rows = []
    for k, (kind, label, image) in enumerate(items_to_check(paths, uniq.label)):   # one image in memory at a time
        scores = [b["confidence"] for b in detector.detect(image)["boxes"]]
        rows.append({"kind": kind, "genus": label,
                     **{f"boxes_at_{t}": sum(s >= t for s in scores) for t in THRESHOLDS}})
        if (k + 1) % 100 == 0:
            log.info(f"{k + 1} images checked")
    df = pd.DataFrame(rows)
    out = repo_path("reports/visual_evaluation/detector_ma_v1_external")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_image.csv", index=False)

    summary = {"model": "yolov8n_ma_v1", "external_dataset": "MosqVision-3K unique images (never used for detection training)",
               "note": "No ground-truth boxes: 'found' means at least one box, not a correct box.", "thresholds": {}}
    photo = df[df.kind == "mosquito_photo"]
    for t in THRESHOLDS:
        c = f"boxes_at_{t}"
        summary["thresholds"][str(t)] = {
            "mosquito_photos_with_a_box": f"{int((photo[c] > 0).sum())}/{len(photo)}",
            "mosquito_photos_with_exactly_one_box": f"{int((photo[c] == 1).sum())}/{len(photo)}",
            "found_by_genus": {g: f"{int((s[c] > 0).sum())}/{len(s)}" for g, s in photo.groupby("genus")},
            "false_alarms": {kind: f"{int((s[c] > 0).sum())}/{len(s)}"
                             for kind, s in df[df.kind != "mosquito_photo"].groupby("kind")}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
