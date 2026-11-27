"""Visual AI - Baseline V1 (FROZEN).

This is the original small CNN (experiment `exp2_improved`). It is kept unchanged as the comparison
point for the V2 visual models. Do NOT change its preprocessing or its weights: the golden test in
tests/test_v1_golden.py fails if predictions move by more than 1e-3.

Known limitations (measured, see reports/dataset_audit/v1_baseline/V1_BASELINE_AUDIT.md):
- trained/tested on MosqVision-3K, which contains mirrored/rotated copies across train/val/test;
- the image background alone predicts the label well (background shortcut);
- `certain` (confidence >= 0.40) is NOT a calibrated uncertainty: it flagged 0 of the model's errors.
"""
import io
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image

from .v1_model import MosquitoCNN

PKG_DIR = Path(__file__).resolve().parents[1]                 # core/mosquitovision
REPO_ROOT = PKG_DIR.parents[1]                                # project root (editable install)
WEIGHTS_CANDIDATES = [
    PKG_DIR / "weights",                                      # weights shipped inside the package (optional)
    REPO_ROOT / "models" / "vision" / "v1_baseline",          # default location in this repository
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

CONTEXT = {
    "Aedes": "Some Aedes species (e.g. Aedes aegypti, Aedes albopictus) can transmit dengue, Zika, chikungunya and yellow fever.",
    "Anopheles": "Female Anopheles mosquitoes are the vectors of the parasites that cause human malaria.",
    "Culex": "Some Culex species can transmit West Nile virus and Japanese encephalitis virus.",
}
DISCLAIMER = (
    "Genus identification alone cannot show whether a mosquito is infected, and this prototype does not "
    "identify exact species. Expert verification is recommended for any surveillance decision."
)

ImageLike = Union[str, Path, bytes, np.ndarray, Image.Image]


def find_weights_dir(weights_dir: Optional[Union[str, Path]] = None) -> Path:
    """Return the folder holding inference_config.json.

    Order: explicit argument -> env var MOSQUITOVISION_V1_WEIGHTS -> package weights/ -> models/vision/v1_baseline/.
    """
    if weights_dir:
        return Path(weights_dir)
    if os.environ.get("MOSQUITOVISION_V1_WEIGHTS"):
        return Path(os.environ["MOSQUITOVISION_V1_WEIGHTS"])
    for cand in WEIGHTS_CANDIDATES:
        if (cand / "inference_config.json").exists():
            return cand
    return WEIGHTS_CANDIDATES[-1]


class MosquitoClassifier:
    """Load the trained CNN once, then call .predict() as many times as you like.

    >>> clf = MosquitoClassifier()
    >>> clf.predict("mosquito.jpg")["label"]
    """

    def __init__(self, weights_dir: Optional[Union[str, Path]] = None,
                 device: Optional[str] = None, threshold: Optional[float] = None):
        wdir = find_weights_dir(weights_dir)
        cfg_path = wdir / "inference_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"Could not find {cfg_path}. The V1 baseline files (inference_config.json + "
                f"best_mosquito_cnn_weights.pth) belong in models/vision/v1_baseline/."
            )
        self.weights_dir = wdir
        self.cfg = json.loads(cfg_path.read_text())
        self.class_names: List[str] = list(self.cfg["class_names"])
        self.img_size: int = int(self.cfg["img_size"])
        self.threshold: float = float(threshold if threshold is not None else self.cfg["confidence_threshold"])

        kwargs = dict(self.cfg["model_kwargs"])
        kwargs["channels"] = tuple(kwargs["channels"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model = MosquitoCNN(**kwargs)
        weights_path = wdir / self.cfg["weights_file"]
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")
        state = torch.load(weights_path, map_location="cpu")
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    # ---------- preprocessing (IDENTICAL to training: RGB -> resize -> /255) ----------
    @staticmethod
    def _to_pil(image: ImageLike) -> Image.Image:
        if isinstance(image, Image.Image):
            return image
        if isinstance(image, (str, Path)):
            return Image.open(image)
        if isinstance(image, (bytes, bytearray)):
            return Image.open(io.BytesIO(image))
        if isinstance(image, np.ndarray):
            return Image.fromarray(image)
        if hasattr(image, "read"):
            return Image.open(image)
        raise TypeError(f"Unsupported image type: {type(image)}")

    def _preprocess(self, image: ImageLike) -> torch.Tensor:
        img = self._to_pil(image).convert("RGB").resize((self.img_size, self.img_size), Image.LANCZOS)
        arr = np.asarray(img, dtype=np.uint8)
        return torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0)

    # ---------- prediction ----------
    def _result(self, probs: np.ndarray) -> Dict:
        k = int(probs.argmax())
        label, conf = self.class_names[k], float(probs[k])
        certain = conf >= self.threshold
        return {
            "label": label,
            "confidence": conf,
            "certain": certain,
            "probabilities": {n: float(p) for n, p in zip(self.class_names, probs)},
            "threshold": self.threshold,
            "message": (f"Predicted group: {label}" if certain
                        else "Uncertain prediction - expert verification recommended."),
            "context": CONTEXT.get(label, ""),
            "disclaimer": DISCLAIMER,
        }

    @torch.no_grad()
    def predict_batch(self, images: List[ImageLike], batch_size: int = 32) -> List[Dict]:
        results: List[Dict] = []
        for i in range(0, len(images), batch_size):
            x = torch.stack([self._preprocess(im) for im in images[i:i + batch_size]]).to(self.device)
            probs = torch.softmax(self.model(x), dim=1).cpu().numpy()
            results.extend(self._result(p) for p in probs)
        return results

    def predict(self, image: ImageLike) -> Dict:
        return self.predict_batch([image])[0]

    def predict_folder(self, folder: Union[str, Path]) -> List[Dict]:
        files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        results = self.predict_batch([str(p) for p in files])
        for p, r in zip(files, results):
            r["file"] = str(p)
        return results
