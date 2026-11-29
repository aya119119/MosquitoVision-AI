"""Build the folder for the Hugging Face Space that runs the API, and optionally upload it.

    python scripts/prepare_hf_space.py                      # writes build/hf_space/ (git-ignored)
    python scripts/prepare_hf_space.py --upload USER/SPACE  # same, then creates/updates the Space

The upload needs `pip install huggingface_hub` and a token saved once with `huggingface-cli login` (write access).
The token stays on your computer; it is never written into any file here.

Only what the API needs is copied: the code, config.yaml, the five models and the result files that the Explore and
Results pages read. Run scripts/install_trained_models.py first.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "build" / "hf_space"
FOLDERS = ["app/backend", "core/mosquitovision", "models/vision/v1_baseline", "models/vision/v2_quick",
           "models/detection/yolov8n_ma_v1", "models/segmentation/unet_v1",
           "reports/environmental_evaluation/suitability_v1", "reports/surveillance_evaluation/priority_v1"]
FILES = ["config.yaml", "LICENSE", "app/__init__.py", "frontend/public/geo/countries.json",
         "reports/dataset_audit/existing_3000/verified_summary.json",
         "reports/dataset_audit/existing_3000/verified_gallery.png",
         "reports/dataset_audit/v1_baseline/V1_BASELINE_AUDIT.md",
         "reports/dataset_audit/mosquito_alert_2023/training/training_and_test_metrics.json",
         "reports/dataset_audit/mosquito_alert_2023/training/held_out_error_gallery.png",
         "reports/visual_evaluation/detector_ma_v1_external/summary.json",
         "reports/visual_evaluation/classifier_v2/summary.csv",
         "reports/visual_evaluation/classifier_v2/per_genus.csv",
         "reports/visual_evaluation/classifier_v2/README.txt",
         "reports/visual_evaluation/classifier_v2/confusion_ma.png",
         "reports/visual_evaluation/classifier_v2/confusion_mv.png",
         "reports/visual_evaluation/segmentation_v1/summary.csv",
         "reports/visual_evaluation/segmentation_v1/examples_photo_savedmask_unet.jpg"]
NEEDED = ["models/vision/v1_baseline/best_mosquito_cnn_weights.pth", "models/detection/yolov8n_ma_v1/best.pt",
          "models/segmentation/unet_v1/unet_best.pt", "models/vision/v2_quick/linear_head.json"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "experiments", "map_scores.csv", "metrics.csv")


def build() -> Path:
    missing = [p for p in NEEDED if not (REPO / p).is_file()]
    if missing:
        sys.exit(f"Missing model files: {missing}. Run python scripts/install_trained_models.py first.")
    if OUT.exists():
        shutil.rmtree(OUT)
    for folder in FOLDERS:
        shutil.copytree(REPO / folder, OUT / folder, ignore=SKIP)
    for rel in FILES:
        if (REPO / rel).is_file():
            (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, OUT / rel)
    (OUT / "app" / "__init__.py").touch()
    for name in ("Dockerfile", "requirements.txt", "README.md"):
        shutil.copy2(REPO / "deploy" / "huggingface" / name, OUT / name)
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"wrote {OUT} ({size:.0f} MB)")
    return OUT


def upload(folder: Path, space: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=space, repo_type="space",
                      commit_message="Update MosquitoVision API")
    print(f"uploaded. Build log: https://huggingface.co/spaces/{space}")
    print(f"API address for Vercel: https://{space.replace('/', '-').replace('_', '-').lower()}.hf.space")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--upload", metavar="USER/SPACE", help="create or update this Space after building")
    args = ap.parse_args()
    built = build()
    if args.upload:
        upload(built, args.upload)
