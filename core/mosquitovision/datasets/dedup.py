"""Duplicate and near-duplicate detection for image datasets.

Why this exists: the V1 audit found that MosqVision-3K contains byte-identical copies (md5) AND mirrored /
rotated copies of the same photograph. Exact hashing only catches the first kind. Perceptual hashing over the
8 "dihedral" transforms (4 rotations x mirror) catches the second kind. Images that are linked by either rule
must stay in the same train/val/test partition, otherwise the test set contains training images.

Main functions
- file_md5(path)                        exact duplicate key
- phash_bits(image)                     64-bit perceptual hash (DCT of a 32x32 grey image)
- dihedral_phashes(image)               the 8 hashes of all rotations/mirrors
- near_duplicate_groups(paths, ...)     group id per image (union of md5 + dihedral pHash links)
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

import numpy as np
from PIL import Image
from scipy.fft import dctn

log = logging.getLogger(__name__)
PathLike = Union[str, Path]


def file_md5(path: PathLike, chunk: int = 1 << 20) -> str:
    """Return the md5 hex digest of a file (identical bytes <=> identical digest)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def phash_bits(image: Image.Image) -> np.ndarray:
    """Perceptual hash: 32x32 grey -> 2D DCT -> 8x8 lowest frequencies -> above median? (64 booleans).

    Small changes (JPEG re-encoding, resizing, slight colour change) keep the hash almost identical, so the
    Hamming distance between two hashes measures visual similarity (0 = same picture, ~32 = unrelated).
    """
    grey = np.asarray(image.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float32)
    low = dctn(grey, norm="ortho")[:8, :8].flatten()
    return low > np.median(low[1:])          # skip the DC term when taking the median


def dihedral_variants(image: Image.Image) -> List[Image.Image]:
    """The 8 rotations/mirrors of an image (the symmetry group of a square)."""
    out = []
    for base in (image, image.transpose(Image.FLIP_LEFT_RIGHT)):
        for k in range(4):
            out.append(base.rotate(90 * k, expand=True))
    return out


def dihedral_phashes(image: Image.Image) -> np.ndarray:
    """Array of shape (8, 64): the pHash of each rotation/mirror. Row 0 is the original image."""
    return np.stack([phash_bits(v) for v in dihedral_variants(image)])


def min_dihedral_distance(hashes: np.ndarray, block: int = 32) -> np.ndarray:
    """Pairwise distance matrix D[i, j] = min over the 8 variants of j of Hamming(original_i, variant_j).

    `hashes` has shape (N, 8, 64). Rows are computed `block` at a time so that only block*N*8*64 booleans are in
    memory at once (about 17 MB for 1,000 images); the result itself is a small N x N table of int16.
    """
    original = hashes[:, 0, :]
    out = np.empty((len(hashes), len(hashes)), dtype=np.int16)
    for start in range(0, len(hashes), block):
        rows = original[start:start + block, None, None, :]
        out[start:start + block] = (hashes[None, :, :, :] != rows).sum(-1, dtype=np.int16).min(-1)
    return out


class _UnionFind:
    """Tiny union-find used to merge images that are linked directly or through a chain of near-duplicates."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[max(ri, rj)] = min(ri, rj)


def near_duplicate_groups(md5s: Sequence[str], hashes: Optional[np.ndarray] = None,
                          max_hamming: int = 4, labels: Optional[Sequence[str]] = None,
                          link_across_labels: bool = True) -> np.ndarray:
    """Assign a group id to every image so that all copies of the same photo share one id.

    Two images are linked if they have the same md5, or (when `hashes` is given) if the minimum dihedral pHash
    distance is <= `max_hamming`. Links are transitive (A~B and B~C puts A, B, C in one group).
    `link_across_labels=False` refuses links between different labels - use it only to measure how many
    cross-label links exist (a high number means the threshold is too loose or the labels are inconsistent).
    Returns an int array of group ids (the smallest member index of each group).
    """
    n = len(md5s)
    uf = _UnionFind(n)
    first_seen = {}
    for i, h in enumerate(md5s):
        if h in first_seen:
            uf.union(first_seen[h], i)
        else:
            first_seen[h] = i
    if hashes is not None:
        dist = min_dihedral_distance(hashes)
        ii, jj = np.where(np.triu(dist <= max_hamming, k=1))
        for i, j in zip(ii.tolist(), jj.tolist()):
            if not link_across_labels and labels is not None and labels[i] != labels[j]:
                continue
            uf.union(i, j)
    return np.array([uf.find(i) for i in range(n)])


def compute_hashes(paths: Iterable[PathLike]) -> np.ndarray:
    """Dihedral pHashes for a list of image files, shape (N, 8, 64)."""
    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(dihedral_phashes(im.convert("RGB")))
    return np.stack(out) if out else np.zeros((0, 8, 64), dtype=bool)
