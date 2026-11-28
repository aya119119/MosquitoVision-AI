# SPEC: current status, decisions, and pass conditions

Living document; updated **2026-11-27**. The project vision is in `PROJECT_VISION.md`; implementation status and blockers are tracked in `PROGRESS.md`.

## Module status

| Module | Status | Evidence / location |
|---|---|---|
| Baseline V1 classifier | ✅ Frozen; audited | `core/mosquitovision/classification/v1_baseline.py`, `models/vision/v1_baseline/` |
| Dataset A duplicate tools and grouped split | ✅ Implemented and tested | `core/mosquitovision/datasets/`, `data/splits/existing_3000_verified_groups.csv` (pHash version superseded) |
| Dataset B Mosquito Alert audit | ✅ Run in Colab; pHash split invalid, rebuilt by notebook 02 | `reports/dataset_audit/mosquito_alert_2023/REVIEW_FINDINGS.md` |
| Dataset C wing repository audit | 🟡 Audit code exists; selection and mask outputs are pending | `core/mosquitovision/datasets/wing_repository.py` |
| GBIF preliminary audit | 🟡 Client and audit script exist; gate report is incomplete | `core/mosquitovision/environmental/gbif.py`, `reports/dataset_audit/gbif/` |
| Detection (YOLOv8) | 🟡 Baseline trained (Colab) and served in the app; retrain on corrected split pending | `core/mosquitovision/detection/`, `models/detection/yolov8n_ma_v1/` |
| Body segmentation (SAM-assisted → U-Net) | ⬜ Workflow preparation in progress; no corrected masks exist | `core/mosquitovision/segmentation/`, `docs/MASK_ANNOTATION_WORKFLOW.md` |
| ConvNeXt, fusion, and supported morphology heads | 🟡 ConvNeXt-Tiny and fusion in notebook 02 (smoke-tested, not yet run); attribute heads need expert labels | `notebooks/02_convnext_classifier.ipynb` |
| Reliability and explainability | 🟡 Calibration, risk–coverage, unknown inputs and Grad-CAM implemented in notebook 02; results pending | `core/mosquitovision/uncertainty/`, notebook 02 |
| Environmental data and suitability | 🟡 GBIF + NASA POWER + RF/XGBoost pipeline implemented and tested; full-region run pending (notebook 03) | `core/mosquitovision/environmental/`, `core/mosquitovision/prediction/` |
| Local platform | 🟡 Upload, V1, detector boxes, expert portal and suitability map work locally (browser-checked) | `frontend/`, `app/backend/` |
| Research evaluation | ⬜ No V2 experiments or paper results claimed | `reports/research_results/` |

## Decisions recorded

| Decision | Project implication |
|---|---|
| GBIF account is ready | Do not ask the user to create another account. Keep any credentials in local environment variables only. |
| Mask correction time agreed: about 3–8 hours for 150–300 pre-drawn masks | Prepare a guided correction workflow and progress tracker; do not claim any mask has been corrected. |
| No confirmed entomologist is available yet | Build the expert-verification workflow, but do not invent accounts, expert comments, or verified results. Morphology labels remain blocked until an expert actually provides them. |
| Original project code license: MIT | MIT applies only to original project code, not third-party data, weights, or software. |
| Mosquito Alert restrictions | CC BY-NC-SA 4.0 restrictions apply to dataset-derived data and trained weights; no commercial use. |
| Dashboard stack: Next.js, React, TypeScript, Tailwind CSS, FastAPI | Do not use Streamlit. Keep the Python inference service separate. Build/test locally before any authorized deployment. |
| Baseline V1 = `exp2_improved`, frozen | Preserve its preprocessing and weights; use it as a limited comparison baseline. |
| Dataset B = Zenodo 15063886 | Use the verified record and CC BY-NC-SA 4.0 license, not the unrelated 10522893 record. |
| GBIF taxonomy checklist and study region | Use pinned config values; report the gate from actual records rather than assuming it passes. |
| Climate grid | Keep `grid.cell_deg: 0.5`; do not imply finer resolution than the NASA POWER source supports. |

## Phase pass conditions

| Phase | Pass condition |
|---|---|
| 0 Foundation | Packaging and V1 contract/golden tests pass; baseline audit is retained. |
| 1 Dataset audit | Dataset B audit includes A↔B overlap; Dataset C has a specimen-grouped selection manifest with sizes; GBIF gate is computed from real records; dataset register is updated with measured results. |
| 2 Detection | Version-pinned detector, grouped held-out evaluation, mAP@50 and mAP@50:95, precision/recall, failure review, and model card. |
| 3 Segmentation | Corrected and reviewed gold masks exist; annotation provenance is retained; U-Net and raw-mask comparison are measured without fabricated annotations. |
| 4 ConvNeXt and morphology | Grouped/external testing, controlled fusion ablations, and only actually labelled morphology attributes. |
| 5 Reliability and explainability | Calibration, OOD, review flags, and Grad-CAM sanity checks evaluated in-domain and cross-dataset. |
| 6 Environmental data | DOI-backed GBIF download, NASA POWER cell data, quality/missingness reports, and tests for temporal leakage. |
| 7 Suitability | Presence-only methods, background sensitivity, spatial/temporal validation, uncertainty, and coverage; no absence claims. |
| 8 Platform | Local Next.js + FastAPI integration; every shown metric comes from real project outputs; no public deployment without authorization. |
| 9 Research evaluation | Reproducible measured comparisons, limitations, literature-supported claims, and a reproduction guide. |

## Current blockers and next steps

- The three Phase 1 builders were not running in this environment: there were no visible background agents, audit processes, or uncommitted outputs. Their existing scripts/notebook remain intact.
- The Dataset B notebook is not run; Colab execution and the dataset download are still required.
- Dataset C and GBIF report outputs must be generated and independently checked before Phase 1 can pass.
- The user has not supplied mask corrections or expert decisions; both remain future human work.
- The Next.js source is present, but this environment currently lacks Node.js/npm. See `docs/PROGRESS.md` for validation results and the next executable steps.
