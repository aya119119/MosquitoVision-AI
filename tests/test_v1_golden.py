"""Baseline V1 is FROZEN: its predictions on the golden samples must not move (tolerance from config.yaml).

The golden file was produced by notebooks/00_v1_baseline_audit.ipynb with an independent copy of the
preprocessing; the same notebook run reproduced the originally reported 98.15% test accuracy, which shows the
package preprocessing matches training. If this test fails, preprocessing or weights changed: stop and investigate.
"""
import json
from pathlib import Path

import pytest

from mosquitovision import MosquitoClassifier
from mosquitovision.datasets.dedup import file_md5
from mosquitovision.utils.config import load_config

GOLDEN_DIR = Path(__file__).parent / "assets" / "v1_golden"
GOLDEN = json.loads((GOLDEN_DIR / "golden_predictions.json").read_text())


@pytest.fixture(scope="module")
def clf():
    return MosquitoClassifier(device="cpu")


def test_weights_are_the_audited_file(clf):
    assert file_md5(clf.weights_dir / clf.cfg["weights_file"]) == GOLDEN["weights_md5"]


@pytest.mark.parametrize("sample", GOLDEN["samples"], ids=lambda s: s["file"])
def test_golden_prediction(clf, sample):
    tol = load_config()["vision_v1"]["golden_tolerance"]
    result = clf.predict(str(GOLDEN_DIR / sample["file"]))
    assert result["label"] == sample["label"]
    for name, p in sample["probabilities"].items():
        assert result["probabilities"][name] == pytest.approx(p, abs=tol)
