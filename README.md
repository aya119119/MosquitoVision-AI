# MosquitoVision AI

**An integrated visual and environmental intelligence platform for mosquito surveillance (research prototype).**

The project has four engines:
- **Visual:** detect → segment → identify, with calibrated uncertainty.
- **Environmental:** GBIF occurrences + NASA POWER climate.
- **Predictive:** relative environmental suitability.
- **Geospatial decision support:** Streamlit maps.

It does not diagnose disease, detect infection or predict outbreaks. Its outputs are model estimates with uncertainty, not confirmed observations.

| Document | Contents |
|---|---|
| [docs/PROJECT_VISION.md](docs/PROJECT_VISION.md) | The full project vision |
| [docs/SPEC.md](docs/SPEC.md) | **What exists now, what is next, and each phase's pass condition** |
| [docs/DATASETS.md](docs/DATASETS.md) | Verified dataset facts, licences, what each dataset can and cannot support |
| [docs/COPILOT_MASTER_PROMPT.md](docs/COPILOT_MASTER_PROMPT.md) | Working agreement for coding assistants |
| [reports/dataset_audit/v1_baseline/V1_BASELINE_AUDIT.md](reports/dataset_audit/v1_baseline/V1_BASELINE_AUDIT.md) | Audit of the original CNN (Baseline V1) |

## Run it (3 commands)
```bash
pip install -r requirements.txt      # tested versions (Python 3.10-3.12)
pip install -e .                     # installs the `mosquitovision` package from core/
python -m pytest -q                  # all tests; the V1 golden test proves the frozen baseline is unchanged
```
Then:
```bash
python -m mosquitovision tests/assets/v1_golden/samples      # Baseline V1 on sample photos
```
```python
from mosquitovision import MosquitoClassifier
MosquitoClassifier().predict("photo.jpg")    # genus, probabilities, legacy `certain` flag (NOT calibrated)
```

## Where things are
```
core/mosquitovision/   classification/ (V1 frozen) · datasets/ (dedup, grouped splits) · uncertainty/ (calibration)
                       detection/ segmentation/ features/ morphology/ observation/ environmental/ prediction/ geospatial/ (scaffolds)
models/vision/v1_baseline/   V1 weights, inference_config.json, measured model_card.json, experiment checkpoints
data/raw | processed         git-ignored; re-created by scripts and notebooks
data/splits/                 leakage-safe split files (committed)
notebooks/                   Colab notebooks: each ends by zipping and downloading its results
reports/                     audits and evaluation results (every number produced by code)
docs/archive/                the earlier FastAPI/HTML design and v0.1 files (kept for reference)
```

## Working with Colab
GPU or large-download steps are notebooks in `notebooks/`:
1. Open the notebook in Colab and choose **Runtime → Run all**.
2. Download the results zip it produces.
3. Unzip it into the `reports/...` folder the notebook names.

`notebooks/_build_*.py` regenerate each notebook. They also run its code locally on a tiny synthetic dataset, as a smoke test.

## Licences and attribution
- Datasets have their own licences (see [docs/DATASETS.md](docs/DATASETS.md)). The **AI Mosquito Alert Challenge 2023 dataset is CC BY-NC-SA 4.0**, so models trained on it are for non-commercial research only (credit: Mosquito Alert Community).
- Ultralytics YOLO is AGPL-3.0.
- Occurrence data: GBIF.org (cite the download DOI). Climate data: NASA POWER (cite service, version and access date).
- The project's own licence is still to be chosen by the author (no `LICENSE` file yet).
