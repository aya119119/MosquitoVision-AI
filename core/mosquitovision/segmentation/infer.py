"""Run the trained U-Net (notebook 05) on a detector crop. Weights: models/segmentation/unet_v1/unet_best.pt.

Its test scores are agreement with mostly unchecked SAM 2 masks, not measured accuracy (see the model card).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from PIL import Image

from ..utils.config import REPO_ROOT
from .train import predict
from .unet import UNet

DEFAULT_WEIGHTS = REPO_ROOT / "models" / "segmentation" / "unet_v1" / "unet_best.pt"
MODEL_VERSION = "unet_v1"


def find_weights(weights: Optional[Union[str, Path]] = None) -> Path:
    return Path(weights or os.environ.get("MOSQUITOVISION_UNET_WEIGHTS") or DEFAULT_WEIGHTS)


def is_available(weights: Optional[Union[str, Path]] = None) -> bool:
    return find_weights(weights).is_file()


class MosquitoSegmenter:
    def __init__(self, weights: Optional[Union[str, Path]] = None, device: str = "cpu"):
        state = torch.load(find_weights(weights), map_location=device, weights_only=True)
        self.model = UNet(pretrained=False).to(device).eval()
        self.model.load_state_dict(state["model"])
        self.size, self.device = int(state["size"]), device

    def segment(self, crop: Image.Image) -> np.ndarray:
        """Boolean mask (True = mosquito) at the crop's own size."""
        return predict(self.model, crop.convert("RGB"), self.size, self.device) > 0.5
