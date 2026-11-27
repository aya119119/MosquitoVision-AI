"""The V1 output contract used by the rest of the platform."""
import numpy as np
import pytest
from PIL import Image

from mosquitovision import MosquitoClassifier

KEYS = {"label", "confidence", "certain", "probabilities", "threshold", "message", "context", "disclaimer"}


@pytest.fixture(scope="module")
def clf():
    return MosquitoClassifier(device="cpu")


def test_output_keys_and_types(clf):
    r = clf.predict(Image.new("RGB", (300, 200), (120, 120, 120)))
    assert set(r) == KEYS
    assert r["label"] in clf.class_names
    assert sum(r["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert r["threshold"] == clf.cfg["confidence_threshold"]


def test_preprocessing_shape_and_range(clf):
    x = clf._preprocess(np.full((50, 80, 3), 255, np.uint8))
    assert tuple(x.shape) == (3, clf.img_size, clf.img_size)
    assert float(x.max()) == pytest.approx(1.0) and float(x.min()) >= 0.0


def test_known_limitation_noise_is_not_rejected(clf):
    """Documents a MEASURED V1 failure (not desired behaviour): V1 cannot say 'not a mosquito'.
    When V2 adds detection/OOD checks, the V2 pipeline - not V1 - must reject this input."""
    noise = np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8)
    assert clf.predict(noise)["certain"] is True
