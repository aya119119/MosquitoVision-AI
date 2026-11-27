"""Near-duplicate detection must catch mirrored/rotated copies (the leakage found in MosqVision-3K)."""
import numpy as np
from PIL import Image, ImageDraw

from mosquitovision.datasets.dedup import dihedral_phashes, min_dihedral_distance, near_duplicate_groups, phash_bits


def _picture(seed):
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(150, 210, (224, 224, 3), dtype=np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(6):
        x, y = rng.integers(10, 180, 2)
        d.ellipse([x, y, x + rng.integers(15, 60), y + rng.integers(5, 30)], fill=tuple(int(v) for v in rng.integers(0, 90, 3)))
    return im


def test_phash_is_64_bits_and_stable():
    im = _picture(1)
    assert phash_bits(im).shape == (64,)
    assert (phash_bits(im) == phash_bits(im.copy())).all()


def test_mirror_and_rotation_are_linked_unrelated_images_are_not():
    a = _picture(1)
    variants = [a, a.transpose(Image.FLIP_LEFT_RIGHT), a.rotate(90, expand=True), _picture(2)]
    H = np.stack([dihedral_phashes(v) for v in variants])
    D = min_dihedral_distance(H)
    assert D[0, 1] <= 2 and D[0, 2] <= 2          # mirrored / rotated copy of the same picture
    assert D[0, 3] > 10                           # a different picture


def test_groups_merge_md5_and_visual_links_transitively():
    a = _picture(3)
    imgs = [a, a, a.transpose(Image.FLIP_TOP_BOTTOM), _picture(4)]
    md5s = ["x", "x", "y", "z"]
    g = near_duplicate_groups(md5s, np.stack([dihedral_phashes(i) for i in imgs]), max_hamming=4)
    assert g[0] == g[1] == g[2] and g[3] != g[0]
