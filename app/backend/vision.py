"""Second stage of photo analysis, run on the detector's crop: U-Net mask, Classifier V2 and its Grad-CAM.

Each model is optional: when its weights are not installed (scripts/install_trained_models.py) or it fails to load,
the analysis still returns, with a plain reason instead of a result. Nothing is ever filled in by guesswork.
Pictures are written next to the uploaded photo: <observation_id>_crop.jpg, _mask.png, _cam.jpg.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

MORPHOLOGY = {"status": "not_available",
              "reason": "No expert-labelled morphological traits (scales, wing spots, leg bands) exist yet to train "
                        "or test such outputs, so none are shown."}
SEG_NOTE = ("Test agreement with mostly unchecked SAM 2 masks: Dice 0.89 on 48 photos. This is not a measured "
            "accuracy.")


class SecondStage:
    def __init__(self) -> None:
        self.classifier = self.segmenter = None
        self.classifier_error = self.segmenter_error = None
        try:
            from mosquitovision.classification import v2_quick
            if v2_quick.is_available():
                self.classifier = v2_quick.QuickGenusClassifier()
            else:
                self.classifier_error = "Classifier V2 is not installed (run scripts/install_trained_models.py)."
        except Exception as exc:  # noqa: BLE001 - reported to the user, never hidden
            self.classifier_error = f"Classifier V2 could not be loaded: {exc}"
        try:
            from mosquitovision.segmentation import infer
            if infer.is_available():
                self.segmenter = infer.MosquitoSegmenter()
            else:
                self.segmenter_error = "U-Net is not installed (run scripts/install_trained_models.py)."
        except Exception as exc:  # noqa: BLE001
            self.segmenter_error = f"U-Net could not be loaded: {exc}"

    def run(self, image: Image.Image, detection: Optional[Dict[str, Any]], folder: Path,
            observation_id: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {"morphology": MORPHOLOGY}
        boxes = (detection or {}).get("boxes") or []
        if not boxes:
            reason = ("The detector found no mosquito, so there is no crop to analyse." if detection
                      else "The detector is not installed, so there is no crop to analyse.")
            out["segmentation"] = {"status": "not_run", "reason": reason}
            out["classifier_v2"] = {"status": "not_run", "reason": reason}
            return out
        from mosquitovision.classification.v2_quick import square_crop

        b = boxes[0]
        crop = square_crop(image, (b["x0"], b["y0"], b["x1"], b["y1"]))
        crop.thumbnail((640, 640))
        crop.save(folder / f"{observation_id}_crop.jpg", quality=90)
        base = np.asarray(crop, np.float32)

        if self.segmenter is None:
            out["segmentation"] = {"status": "not_run", "reason": self.segmenter_error}
        else:
            mask = self.segmenter.segment(crop)
            tint = base.copy()
            tint[mask] = tint[mask] * 0.45 + np.array([200, 121, 88]) * 0.55
            Image.fromarray(tint.astype(np.uint8)).save(folder / f"{observation_id}_mask.png")
            out["segmentation"] = {"status": "ok", "model_version": "unet_v1", "area_share": round(float(mask.mean()), 4),
                                   "image": "mask", "note": SEG_NOTE}

        if self.classifier is None:
            out["classifier_v2"] = {"status": "not_run", "reason": self.classifier_error}
        else:
            result, cam = self.classifier.predict(crop)
            heat = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(crop.size, Image.BILINEAR), np.float32) / 255
            colour = np.stack([255 * heat, 200 * heat ** 2, 60 * (1 - heat)], -1)
            blend = base * (1 - 0.5 * heat[..., None]) + colour * 0.5 * heat[..., None]
            Image.fromarray(blend.clip(0, 255).astype(np.uint8)).save(folder / f"{observation_id}_cam.jpg", quality=90)
            out["classifier_v2"] = {"status": "ok", **result, "gradcam_image": "cam"}
        out["crop_image"] = "crop"
        return out
