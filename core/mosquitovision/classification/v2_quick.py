"""Classifier V2 (quick baseline): frozen ImageNet ConvNeXt-Tiny + a linear layer trained on Mosquito Alert crops.

It sees the same kind of input it was trained on: a square crop around the DETECTOR's box (side = longest box side
x 1.10), resized to 224 px. The linear layer's numbers live in models/vision/v2_quick/linear_head.json (written by
scripts/install_trained_models.py). The ConvNeXt weights come from torchvision (downloaded once, about 110 MB).

Measured (notebook 02, quick baseline): about 96 % accuracy on Mosquito Alert test crops but about 46 % on the other
dataset, and Anopheles recall 38 % (13 test crops). Probabilities are not calibrated; the review flag uses the 5 %
quantile of validation confidences. Grad-CAM shows where the evidence comes from; it is an aid, not proof.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageOps

from ..utils.config import REPO_ROOT

DEFAULT_DIR = REPO_ROOT / "models" / "vision" / "v2_quick"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MODEL_VERSION = "classifier_v2_quick"


def find_dir(folder: Optional[Union[str, Path]] = None) -> Path:
    return Path(folder or os.environ.get("MOSQUITOVISION_V2_DIR") or DEFAULT_DIR)


def is_available(folder: Optional[Union[str, Path]] = None) -> bool:
    return (find_dir(folder) / "linear_head.json").is_file()


def square_crop(image: Image.Image, box: Sequence[float], margin: float = 0.10) -> Image.Image:
    """Square crop around a box given as fractions (x0, y0, x1, y1) of the upright image, the same rule as the
    training crops: centred on the box, side = longest side x (1 + margin), shifted inside the image when it fits."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    side = max(x1 - x0, y1 - y0) * (1 + margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sx = min(max(cx - side / 2, 0), max(w - side, 0))
    sy = min(max(cy - side / 2, 0), max(h - side, 0))
    return image.crop((int(round(sx)), int(round(sy)), int(round(sx + side)), int(round(sy + side))))


class QuickGenusClassifier:
    def __init__(self, folder: Optional[Union[str, Path]] = None, device: str = "cpu"):
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        self.card: Dict[str, Any] = json.loads((find_dir(folder) / "linear_head.json").read_text(encoding="utf-8"))
        base = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        self.features, self.pool, self.norm = base.features.eval(), base.avgpool, base.classifier[0].eval()
        for p in base.parameters():
            p.requires_grad_(False)
        self.weight = torch.tensor(self.card["coef"], dtype=torch.float32)        # (3, 768)
        self.bias = torch.tensor(self.card["intercept"], dtype=torch.float32)
        self.classes = self.card["classes"]
        self.threshold = float(self.card["review_threshold"])
        self.device = device

    def _tensor(self, crop: Image.Image) -> torch.Tensor:
        x = np.asarray(crop.convert("RGB").resize((224, 224), Image.LANCZOS), np.float32) / 255
        x = (x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
        return torch.from_numpy(x.transpose(2, 0, 1).copy())[None]

    def predict(self, crop: Image.Image) -> Tuple[Dict[str, Any], np.ndarray]:
        """(result, Grad-CAM map of 224 x 224 in 0..1) for one crop."""
        x = self._tensor(crop)
        with torch.enable_grad():
            activation = self.features(x).detach().requires_grad_(True)     # last ConvNeXt stage, (1, 768, 7, 7)
            features = self.norm(self.pool(activation)).flatten(1)
            logits = features @ self.weight.T + self.bias
            probs = torch.softmax(logits, 1)[0]
            k = int(probs.argmax())
            logits[0, k].backward()
        cam = torch.relu((activation.grad.mean(dim=(2, 3), keepdim=True) * activation).sum(1))[0]
        cam = torch.nn.functional.interpolate(cam[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        cam = (cam / (cam.max() + 1e-8)).detach().numpy()
        probs = probs.detach()
        top = float(probs[k])
        return {"model_version": MODEL_VERSION, "label": self.classes[k],
                "probabilities": {c: round(float(p), 4) for c, p in zip(self.classes, probs)},
                "top_probability": round(top, 4), "review_recommended": top < self.threshold,
                "review_threshold": self.threshold, "input": "detector crop"}, cam
