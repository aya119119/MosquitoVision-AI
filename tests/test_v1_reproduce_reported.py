"""Slow end-to-end check: V1 + package preprocessing reproduce the reported 98.15% test accuracy.

Needs the MosqVision-3K images (Zenodo 10.5281/zenodo.14238701) extracted so that
$MV_EXISTING_3000_DIR/AEDES/transformed_0001.jpg exists. Skipped otherwise.
"""
import csv
import os
from pathlib import Path

import pytest

from mosquitovision import MosquitoClassifier
from mosquitovision.utils.config import load_config, repo_path

DATA = os.environ.get("MV_EXISTING_3000_DIR")
MANIFEST = repo_path("reports/visual_evaluation/v1_training/split_manifest.csv")


@pytest.mark.slow
@pytest.mark.skipif(not DATA, reason="set MV_EXISTING_3000_DIR to run")
def test_reported_test_accuracy_is_reproduced():
    rows = [r for r in csv.DictReader(open(MANIFEST)) if r["split"] == "test"]
    paths = [str(Path(DATA) / r["path"].split("Mosquito_dataset/", 1)[1]) for r in rows]
    clf = MosquitoClassifier(device="cpu")
    preds = [r["label"] for r in clf.predict_batch(paths)]
    acc = sum(p == r["label"] for p, r in zip(preds, rows)) / len(rows)
    assert acc == pytest.approx(load_config()["vision_v1"]["reported_test_accuracy_with_duplicates"], abs=1e-3)
