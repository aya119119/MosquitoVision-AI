"""Mosquito detector (vision Module 1): YOLOv8n trained on Mosquito Alert 2023, single class "mosquito".

Licences: the weights are derived from CC BY-NC-SA 4.0 data (credit: Mosquito Alert Community), so they are for
non-commercial use only; Ultralytics is AGPL-3.0. Ultralytics is an optional dependency (pip install -e ".[detection]").
Measured performance and known problems: models/detection/yolov8n_ma_v1/model_card.json.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from PIL import Image, ImageOps

from ..utils.config import REPO_ROOT

DEFAULT_WEIGHTS = REPO_ROOT / "models" / "detection" / "yolov8n_ma_v1" / "best.pt"
DEFAULT_CONFIDENCE = 0.25      # the threshold used for the held-out error analysis
MODEL_VERSION = "yolov8n_ma_v1"


def find_weights(weights: Optional[Union[str, Path]] = None) -> Path:
    """Weights path: argument -> env MOSQUITOVISION_DETECTOR_WEIGHTS -> models/detection/yolov8n_ma_v1/best.pt."""
    return Path(weights or os.environ.get("MOSQUITOVISION_DETECTOR_WEIGHTS") or DEFAULT_WEIGHTS)


def is_available(weights: Optional[Union[str, Path]] = None) -> bool:
    """True when the weights file exists and Ultralytics is installed (nothing heavy is imported)."""
    return find_weights(weights).is_file() and importlib.util.find_spec("ultralytics") is not None


class MosquitoDetector:
    """Load the detector once, then call detect() for each image."""

    def __init__(self, weights: Optional[Union[str, Path]] = None, confidence: float = DEFAULT_CONFIDENCE,
                 device: str = "cpu"):
        path = find_weights(weights)
        if not path.is_file():
            raise FileNotFoundError(f"Detector weights not found: {path}")
        # Ultralytics otherwise pip-installs missing packages by itself while the app is running.
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO              # imported here: optional and slow to load

        self.model = YOLO(str(path))
        self.confidence = confidence
        self.device = device

    def detect(self, image: Image.Image) -> Dict[str, Any]:
        """Boxes found in an image.

        Coordinates are fractions (0-1) of the upright image (the phone's EXIF rotation is applied), ordered from the
        most to the least confident. No box means "no mosquito found", not proof that there is none.
        """
        upright = ImageOps.exif_transpose(image).convert("RGB")
        result = self.model.predict(source=upright, conf=self.confidence, imgsz=640, device=self.device,
                                    verbose=False)[0]
        boxes: List[Dict[str, float]] = []
        if result.boxes is not None:
            for (x0, y0, x1, y1), score in zip(result.boxes.xyxyn.tolist(), result.boxes.conf.tolist()):
                boxes.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "confidence": float(score)})
        boxes.sort(key=lambda b: -b["confidence"])
        return {"model_version": MODEL_VERSION, "confidence_threshold": self.confidence, "boxes": boxes}
