"""Install the models trained in notebooks 02 (quick baseline) and 05 so the dashboard can use them.

    python scripts/install_trained_models.py

Reads   reports/visual_evaluation/classifier_v2/linear_head_ma.joblib, predictions.csv
        reports/visual_evaluation/segmentation_v1/unet_best.pt, run_info.json
Writes  models/vision/v2_quick/linear_head.json  (plain numbers: no scikit-learn needed at run time)
        models/segmentation/unet_v1/unet_best.pt and model_card.json
Weights are derived from Mosquito Alert 2023 photos (CC BY-NC-SA 4.0): non-commercial; *.pt files are git-ignored.
"""
import json
import shutil
import warnings
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CLS = REPO / "reports/visual_evaluation/classifier_v2"
SEG = REPO / "reports/visual_evaluation/segmentation_v1"


def classifier() -> None:
    import joblib
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                       # trained with scikit-learn 1.6.1; only numbers are read
        head = joblib.load(CLS / "linear_head_ma.joblib")
    pred = pd.read_csv(CLS / "predictions.csv")
    val = pred[(pred.trained_on == "ma") & (pred.tested_on == "ma_val")]
    threshold = float(val.confidence.quantile(0.05))         # 95 % of validation crops are at or above it
    summary = pd.read_csv(CLS / "summary.csv")
    out = REPO / "models/vision/v2_quick"
    out.mkdir(parents=True, exist_ok=True)
    (out / "linear_head.json").write_text(json.dumps({
        "name": "classifier_v2_quick",
        "description": "Frozen ImageNet ConvNeXt-Tiny (torchvision IMAGENET1K_V1) features + multinomial logistic "
                       "regression trained on Mosquito Alert 2023 crops (notebook 02, quick baseline).",
        "classes": ["Aedes", "Anopheles", "Culex"],
        "coef": head.coef_.round(7).tolist(), "intercept": head.intercept_.round(7).tolist(), "C": float(head.C),
        "input": "square crop around the detector box, side = longest box side x 1.10, resized to 224 px",
        "review_threshold": round(threshold, 4),
        "review_threshold_rule": "5 % quantile of the top probability on the Mosquito Alert validation crops",
        "test_metrics": summary[summary.trained_on == "ma"].to_dict("records"),
        "licence": "derived from CC BY-NC-SA 4.0 data: non-commercial, share-alike"}, indent=1), encoding="utf-8")
    print("classifier head installed; review threshold", round(threshold, 4))


def segmentation() -> None:
    out = REPO / "models/segmentation/unet_v1"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SEG / "unet_best.pt", out / "unet_best.pt")
    info = json.loads((SEG / "run_info.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(SEG / "summary.csv")
    (out / "model_card.json").write_text(json.dumps({
        "name": "unet_v1", "architecture": "U-Net with ResNet-34 encoder (core/mosquitovision/segmentation/unet.py)",
        "run": info, "test_agreement": summary.to_dict("records"),
        "warning": "Scores are agreement with mostly unchecked SAM 2 masks, not accuracy.",
        "licence": "derived from CC BY-NC-SA 4.0 data: non-commercial, share-alike"}, indent=1), encoding="utf-8")
    print("U-Net installed:", out / "unet_best.pt")


if __name__ == "__main__":
    classifier()
    segmentation()
