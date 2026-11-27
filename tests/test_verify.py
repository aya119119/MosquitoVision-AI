"""Geometric verification must accept transformed copies and reject different photos on the same plain background."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

cv2 = pytest.importorskip("cv2")

from mosquitovision.datasets.dedup import dihedral_phashes, min_dihedral_distance  # noqa: E402
from mosquitovision.datasets.verify import COPY_SCORE, candidate_pairs, compare, features_pair  # noqa: E402


def _specimen(seed: int, plain: bool = False) -> Image.Image:
    """A small many-legged object on a nearly uniform background."""
    rng = np.random.default_rng(seed)
    base = np.linspace(190, 215, 224)[None, :, None] + rng.normal(0, 0 if plain else 1.5, (224, 224, 3))
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    cx, cy = 112 + int(rng.integers(-8, 9)), 112 + int(rng.integers(-8, 9))
    for _ in range(14):
        x, y = cx + int(rng.integers(-45, 46)), cy + int(rng.integers(-45, 46))
        d.line([cx, cy, x, y], fill=(40, 30, 20), width=int(rng.integers(1, 4)))
        d.ellipse([x - 3, y - 2, x + int(rng.integers(2, 7)), y + int(rng.integers(2, 5))], fill=(20, 15, 10))
    return im


@pytest.mark.parametrize("transform", [
    lambda im: im.transpose(Image.FLIP_LEFT_RIGHT),
    lambda im: im.rotate(90, expand=True),
    lambda im: im.rotate(25, resample=Image.BILINEAR, fillcolor=(200, 200, 200)),
    lambda im: im.crop((25, 20, 205, 200)).resize((224, 224), Image.BILINEAR),
], ids=["mirror", "rotate90", "rotate25", "crop-zoom"])
def test_transformed_copy_is_recognised(transform):
    original = _specimen(1)
    assert compare(features_pair(original), features_pair(transform(original))[0]).score >= COPY_SCORE


def test_different_specimens_on_the_same_background_are_rejected_even_when_phash_collides():
    """The failure found on Mosquito Alert: perceptual hashes of different photos on plain backgrounds coincide."""
    images = [_specimen(s) for s in range(2, 8)]
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            assert compare(features_pair(images[i]), features_pair(images[j])[0]).score < COPY_SCORE
    # documents WHY the hash is not enough: for some of these different pictures the dihedral pHash is very close
    d = min_dihedral_distance(np.stack([dihedral_phashes(im) for im in images]))
    assert d[np.triu_indices(len(images), 1)].min() <= 16


def test_candidate_retrieval_finds_the_planted_copy():
    images = [_specimen(s) for s in range(10, 40)]
    images.append(images[7].transpose(Image.FLIP_LEFT_RIGHT))
    images.append(images[3].rotate(90, expand=True))
    pairs = candidate_pairs([features_pair(im) for im in images], top_k=5)
    assert (7, 30) in pairs and (3, 31) in pairs
