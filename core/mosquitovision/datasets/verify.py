"""Geometric verification of near-duplicate photos.

Why this exists: a perceptual hash (dedup.py) compares only the coarse light/dark layout of a picture. When a small
mosquito sits on a plain background, that layout is mostly the background, so DIFFERENT photos get identical hashes
(measured on Mosquito Alert 2023: distance-0 pairs of different mosquitoes, groups of 704 unrelated images).

This module asks a much stricter question: can one picture be turned into the other by mirroring, rotating,
shifting and zooming, so that the fine detail then matches pixel by pixel?
  1. SIFT keypoints (local patterns that survive rotation and zoom) are matched between the two pictures.
  2. RANSAC finds one similarity transform (rotation + zoom + shift) that explains many of the matches.
  3. Picture A is warped with that transform and compared with picture B using the correlation of the fine detail
     (image minus its blurred version). Copies of one photo score near 1; two different photos score near 0.
Mirrored copies are handled by repeating the test with A flipped left-right.

Comparing every pair of thousands of images is too slow, so candidate_pairs() first retrieves, for each image, the
few images that share most local patterns with it (nearest-neighbour search over all descriptors); only those
candidates are verified.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from PIL import Image

WORK_SIZE = 448          # images are resized so the longest side has this many pixels (small photos are enlarged)
RATIO_TEST = 0.8         # Lowe's ratio test: keep a match only if clearly better than the second-best one
MIN_INLIERS = 8          # matches that must agree on one transform before the pixel comparison is attempted
MIN_OVERLAP = 0.35       # share of picture B that the warped picture A must cover
DETAIL_SIGMA = 3.0       # blur radius removed to keep only fine detail (ignores lighting and plain background)
COPY_SCORE = 0.60        # fine-detail correlation above which two images are treated as copies of one photograph


@dataclass(frozen=True)
class Features:
    """Everything needed to compare one image with others, computed once per image."""
    grey: np.ndarray
    points: np.ndarray                 # (n, 2) keypoint coordinates
    descriptors: Optional[np.ndarray]  # (n, 128) SIFT descriptors as uint8, None when no keypoint was found


@dataclass(frozen=True)
class Match:
    """Result of comparing two images. `score` is the fine-detail correlation after alignment (0 if not aligned)."""
    score: float
    inliers: int
    mirrored: bool


def to_grey(image: Image.Image, size: int = WORK_SIZE) -> np.ndarray:
    """Grey copy whose longest side is `size` pixels."""
    scale = size / max(image.size)
    resized = image.convert("L").resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                                        Image.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def extract_features(grey: np.ndarray, max_keypoints: int = 400) -> Features:
    """SIFT keypoints and descriptors of a grey image."""
    sift = cv2.SIFT_create(nfeatures=max_keypoints, contrastThreshold=0.02)
    keypoints, descriptors = sift.detectAndCompute(grey, None)
    points = np.array([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2)
    if descriptors is not None:      # OpenCV's SIFT values are whole numbers 0-255: uint8 uses 4x less memory
        descriptors = descriptors.astype(np.uint8)
    return Features(grey, points, descriptors)


def features_pair(image: Image.Image) -> Tuple[Features, Features]:
    """Features of an image and of its mirror image (needed to catch flipped copies)."""
    grey = to_grey(image)
    return extract_features(grey), extract_features(np.ascontiguousarray(grey[:, ::-1]))


def _detail(grey: np.ndarray) -> np.ndarray:
    g = grey.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), DETAIL_SIGMA)


def _aligned_correlation(a: np.ndarray, b: np.ndarray, matrix: np.ndarray) -> float:
    """Warp `a` into the frame of `b` and correlate the fine detail over the area both pictures cover."""
    h, w = b.shape
    warped = cv2.warpAffine(a, matrix, (w, h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpAffine(np.ones_like(a), matrix, (w, h), flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8)).astype(bool)     # ignore the warped border
    if valid.mean() < MIN_OVERLAP:
        return 0.0
    x, y = _detail(warped)[valid], _detail(b)[valid]
    x, y = x - x.mean(), y - y.mean()
    denom = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / denom) if denom > 1e-6 else 0.0


def _match_oriented(a: Features, b: Features) -> Tuple[float, int]:
    if a.descriptors is None or b.descriptors is None or len(a.points) < 2 or len(b.points) < 2:
        return 0.0, 0
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a.descriptors, b.descriptors, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO_TEST * p[1].distance]
    if len(good) < MIN_INLIERS:
        return 0.0, len(good)
    src = np.float32([a.points[m.queryIdx] for m in good])
    dst = np.float32([b.points[m.trainIdx] for m in good])
    cv2.setRNGSeed(0)                                                       # RANSAC is random: fix it
    matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    inliers = int(mask.sum()) if mask is not None else 0
    if matrix is None or inliers < MIN_INLIERS:
        return 0.0, inliers
    return _aligned_correlation(a.grey, b.grey, matrix), inliers


def compare(a: Tuple[Features, Features], b: Features) -> Match:
    """Compare image A (as returned by features_pair) with image B, trying A both as is and mirrored."""
    best = Match(0.0, 0, False)
    for mirrored, variant in enumerate(a):
        score, inliers = _match_oriented(variant, b)
        if score > best.score or (best.score == 0.0 and inliers > best.inliers):
            best = Match(score, inliers, bool(mirrored))
    return best


def candidate_pairs(features: Sequence[Tuple[Features, Features]], top_k: int = 20,
                    neighbours: int = 8) -> Set[Tuple[int, int]]:
    """Pairs (i, j), i < j, worth verifying: for each image (and its mirror), the `top_k` other images that
    receive the most votes when each of its descriptors looks up its nearest neighbours among all images."""
    owners = [np.full(len(f[0].descriptors), i) for i, f in enumerate(features) if f[0].descriptors is not None]
    if not owners:
        return set()
    owner = np.concatenate(owners)
    bank = np.concatenate([f[0].descriptors for f in features if f[0].descriptors is not None]).astype(np.float32)
    cv2.setRNGSeed(0)
    index = cv2.flann_Index(bank, {"algorithm": 1, "trees": 4})          # randomised KD-trees
    pairs: Set[Tuple[int, int]] = set()
    for i, both in enumerate(features):
        for variant in both:
            if variant.descriptors is None:
                continue
            found, _ = index.knnSearch(variant.descriptors.astype(np.float32), neighbours, params={"checks": 64})
            hits = owner[found]
            # one vote per (query descriptor, image), so a repeated texture inside one image cannot stuff the ballot
            votes = np.zeros(len(features), dtype=np.int32)
            for row in hits:
                votes[np.unique(row)] += 1
            votes[i] = 0
            for j in np.argsort(-votes, kind="stable")[:top_k]:
                if votes[j] > 0:
                    pairs.add((min(i, int(j)), max(i, int(j))))
    return pairs
