"""Draft masks (proposals) from SAM 2, prompted with the dataset's bounding box. A person then corrects them.

For each selected photo:
1. Cut a crop around the box with a margin, so SAM 2 sees the mosquito large (legs and antennae are thin) and
   some background for context. The crop is at most CROP_MAX pixels on its longest side.
2. Ask SAM 2 for the object inside the box (the box is given in crop coordinates).
3. Measure simple warning signs, so the doubtful drafts can be checked first:
   - area_share: mask pixels / box pixels. A whole mosquito usually covers a modest part of its box, because legs
     are thin and much of the box is background. Very small or very large shares are suspicious.
   - components: separate blobs in the mask. Several large blobs often mean background was included.
   - touches_crop_edge: the mask reaches the crop border, so it probably spilled into the background.

SAM 2 is an annotation aid. Its drafts are NOT ground truth until a person has checked each one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from PIL import Image

CROP_MARGIN = 0.25       # extra space around the box, as a share of the box size on each side
CROP_MAX = 1024          # longest side of the saved crop (photos are 3000-4600 px)
MIN_AREA_SHARE, MAX_AREA_SHARE = 0.03, 0.65   # heuristic: outside this range, the draft is checked first
MAX_COMPONENTS = 3                            # heuristic, blobs larger than 0.5% of the mask


@dataclass(frozen=True)
class Crop:
    image: Image.Image
    origin: Tuple[int, int, int, int]        # crop rectangle in the original photo
    scale: float                             # crop pixels per original pixel
    box: Tuple[float, float, float, float]   # the dataset box in crop coordinates


def make_crop(photo: Image.Image, box: Tuple[float, float, float, float], margin: float = CROP_MARGIN,
              max_side: int = CROP_MAX) -> Crop:
    """Crop around `box` (x0, y0, x1, y1 in original pixels). EXIF rotation is NOT applied: the dataset's boxes
    refer to the stored pixel grid."""
    x0, y0, x1, y1 = box
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    cx0, cy0 = max(0, int(x0 - mx)), max(0, int(y0 - my))
    cx1, cy1 = min(photo.width, int(np.ceil(x1 + mx))), min(photo.height, int(np.ceil(y1 + my)))
    crop = photo.convert("RGB").crop((cx0, cy0, cx1, cy1))
    scale = min(1.0, max_side / max(crop.size))
    if scale < 1.0:
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)
    inner = ((x0 - cx0) * scale, (y0 - cy0) * scale, (x1 - cx0) * scale, (y1 - cy0) * scale)
    return Crop(crop, (cx0, cy0, cx1, cy1), scale, inner)


def mask_stats(mask: np.ndarray, box: Tuple[float, float, float, float]) -> Dict[str, object]:
    """Warning signs of one binary mask (see module docstring)."""
    import cv2

    m = (mask > 0).astype(np.uint8)
    x0, y0, x1, y1 = box
    box_area = max(1.0, (x1 - x0) * (y1 - y0))
    area = int(m.sum())
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    big = int((stats[1:, cv2.CC_STAT_AREA] >= max(20, 0.005 * area)).sum()) if n > 1 else 0
    edge = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())
    share = area / box_area
    reasons = []
    if area == 0:
        reasons.append("empty")
    elif share < MIN_AREA_SHARE:
        reasons.append("very_small")
    elif share > MAX_AREA_SHARE:
        reasons.append("very_large")
    if big > MAX_COMPONENTS:
        reasons.append("many_blobs")
    if edge:
        reasons.append("touches_crop_edge")
    return {"mask_pixels": area, "area_share": round(float(share), 4), "components": big, "touches_crop_edge": edge,
            "check_first": ";".join(reasons)}


def sam_mask(model, crop: Crop) -> Tuple[np.ndarray, float]:
    """Binary mask (uint8 0/255, crop size) and SAM's own confidence, for the box prompt."""
    result = model(np.asarray(crop.image)[:, :, ::-1], bboxes=[list(crop.box)], verbose=False)[0]   # BGR input
    if result.masks is None or len(result.masks.data) == 0:
        return np.zeros((crop.image.height, crop.image.width), np.uint8), 0.0
    mask = result.masks.data[0].cpu().numpy()
    if mask.shape != (crop.image.height, crop.image.width):            # safety: always return the crop's size
        mask = np.asarray(Image.fromarray((mask > 0.5).astype(np.uint8) * 255).resize(crop.image.size, Image.NEAREST))
    score = float(result.boxes.conf[0]) if result.boxes is not None and len(result.boxes.conf) else float("nan")
    return ((mask > 0.5).astype(np.uint8) * 255), score


def open_photo(path) -> Image.Image:
    """Open a photo WITHOUT applying its EXIF rotation (boxes are in stored pixel coordinates)."""
    im = Image.open(path)
    im.load()
    return im


def overlay(crop: Image.Image, mask: np.ndarray, colour=(255, 60, 200), alpha: float = 0.45) -> Image.Image:
    """Preview: the mask tinted over the crop (for the contact sheet)."""
    base = np.asarray(crop.convert("RGB"), dtype=np.float32)
    m = (mask > 0)[..., None]
    out = np.where(m, base * (1 - alpha) + np.array(colour, np.float32) * alpha, base)
    return Image.fromarray(out.astype(np.uint8))


__all__ = ["make_crop", "mask_stats", "sam_mask", "open_photo", "overlay", "Crop"]
