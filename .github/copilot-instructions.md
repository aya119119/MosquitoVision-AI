# Instructions for coding assistants: MosquitoVision AI

## What this project is
**MosquitoVision AI** is an integrated visual and environmental intelligence platform for mosquito surveillance. It is a research prototype with four engines:
- **Visual:** detection → segmentation → ConvNeXt-Tiny multi-task identification → calibrated uncertainty → Grad-CAM.
- **Environmental:** GBIF + NASA POWER.
- **Predictive:** relative suitability models.
- **Geospatial decision support:** Streamlit app.

It does **not** predict disease, outbreaks, infection, confirmed presence or mosquito density.

Read first: `docs/PROJECT_VISION.md` (the vision), `docs/SPEC.md` (what exists and what is next), `docs/DATASETS.md` (verified dataset and licence facts), `config.yaml`.
The full working agreement is in `docs/archive/COPILOT_MASTER_PROMPT.md`.

## Hard rules
1. **Visual AI Baseline V1 is frozen.** `core/mosquitovision/classification/v1_baseline.py` and `v1_model.py`, plus the weights in `models/vision/v1_baseline/`: never change the preprocessing (RGB → resize 128×128 Lanczos → /255, no mean/std) or the weights. `tests/test_v1_golden.py` must pass. New visual models are separate modules; V1 is their baseline.
2. **V1's numbers are not generalisation numbers.** Its 98.15% comes from a test set full of mirrored/rotated copies of training photos, and the background predicts the label (see `reports/dataset_audit/v1_baseline/V1_BASELINE_AUDIT.md`). Never quote it without that caveat. Its `certain` flag is not an uncertainty measure.
3. **Grouped splits only** (`datasets/dedup.py`, `datasets/splits.py`). Never a random image-level split for reported results. Report per-class metrics with confidence intervals, and test externally across datasets.
4. **Never fabricate** numbers, dataset facts, API responses or citations. Model facts shown in the app come from model cards produced by code.
5. **Wording:** "predicted", "model-suggested", "relative suitability", "pending verification". Never "outbreak", "infected", "disease risk" or "detected disease". Map clusters show reporting concentration, not density. No record ≠ absence.
6. **Licences:** Dataset B (Mosquito Alert 2023) is CC BY-NC-SA 4.0, so models trained on it are non-commercial. Ultralytics is AGPL-3.0. Keep `dataset`, `licence` and `group` columns on every record.
7. **Environmental:** backward-looking features only; GBIF `/v2/species/match` with a pinned `checklistKey`; ECDC VectorDistributionStatus records are kept out of point training; grid ≥ climate native resolution; AI photo predictions are never occurrence ground truth.
8. **Privacy:** location is optional, consented, and rounded to 2 decimals. Uploads: jpg/png/webp, ≤5 MB, verified with Pillow, stored under a UUID name. No secrets in the repo.
9. Ask before adding a dependency. GPU work goes into a Colab notebook in `notebooks/` that zips and downloads its results, and is smoke-tested locally first.

## Stack
Python ≥3.10 (Colab: 3.11), PyTorch, torchvision, timm (ConvNeXt), Ultralytics YOLOv8, SAM 2 (annotation help), segmentation_models_pytorch (U-Net), pytorch-grad-cam, scikit-learn, XGBoost, pandas, GeoPandas, requests, Streamlit, Folium, Plotly. Tested versions: `requirements.txt`.

## Code style
Type hints, small functions, docstrings on public functions, `logging` in library code, configuration from `config.yaml`, and pytest for every module (mock HTTP; no network in unit tests). Streamlit pages call `core/` functions only.
Explain every change in plain language: the student must be able to explain every line.
