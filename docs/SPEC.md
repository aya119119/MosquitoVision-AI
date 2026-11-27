# SPEC: status, next steps and pass conditions

Living document; update it at the end of every phase. Vision: `PROJECT_VISION.md`. Rules: `COPILOT_MASTER_PROMPT.md`.
Last updated: **2026-11-27**.

## Module status
| Module | Vision ref | Status | Where |
|---|---|---|---|
| Baseline V1 classifier (small CNN, 3 genera) | §3.4 A | ✅ **frozen**, audited | `classification/v1_baseline.py`, `models/vision/v1_baseline/` |
| Dataset tools: md5 + dihedral pHash grouping, grouped stratified split | §8.1 | ✅ tested | `datasets/dedup.py`, `datasets/splits.py` |
| Dataset A manifest + `split_v2` | §8.1 | ✅ | `datasets/existing_3000.py` → `data/splits/existing_3000_groups.csv` |
| Calibration metrics + temperature scaling | §3.2 M5 | ✅ tested | `uncertainty/calibration.py` |
| Dataset B audit + YOLO conversion | §3.4 B, Phase 1 | 🔄 notebook ready, run in Colab | `notebooks/01_dataset_audit_mosquito_alert.ipynb` |
| Dataset C audit + download plan | §3.4 C, Phase 1 | 🔄 | `datasets/wing_repository.py`, `reports/dataset_audit/wing_repository/` |
| GBIF client + filters + preliminary audit | §4.2 D, Phase 1 | 🔄 | `environmental/gbif.py`, `environmental/filters.py`, `reports/dataset_audit/gbif/` |
| Detection (YOLOv8) | M1 | ⬜ Phase 2 | `detection/` |
| Segmentation (SAM 2 → U-Net) | M2 | ⬜ Phase 3, needs gold-set annotation | `segmentation/` |
| ConvNeXt-Tiny + multi-scale fusion | M3 | ⬜ Phase 4 | `features/` |
| Multi-task heads | M4 | ⬜ Phase 4. Attribute head blocked: no attribute labels exist | `classification/`, `morphology/` |
| Reliability (quality, OOD, ensembles, review flag) | M5 | ⬜ Phase 5 | `uncertainty/` |
| Grad-CAM + sanity check + CAM-in-mask score | M6 | ⬜ Phase 5 | `uncertainty/` or `features/` |
| Climate (NASA POWER), features | §4.2 E, §4.3 | ⬜ Phase 6 | `environmental/` |
| Suitability models + validation | §5 | ⬜ Phase 7 | `prediction/` |
| Grid, coverage, priority index, maps | §6 | ⬜ Phase 7–8 | `geospatial/` |
| Streamlit app | §6 | ⬜ Phase 8 | `app/` |

## Decisions taken (and why)
| Decision | Reason |
|---|---|
| V1 = `exp2_improved` (repository weights), frozen | It is the documented model and reproduces the reported 98.15%. The Drive weights are a different exp1 run |
| App = Streamlit (FastAPI/HTML design archived) | Matches the vision §6.3; one stack only |
| Dataset B = Zenodo **15063886** | The 10522893 link is an unrelated record |
| Near-duplicate threshold = dihedral pHash ≤ 4, same-label links only | 451 same-label vs 11 cross-label links at ≤ 4; cross-label links jump to 109 at ≤ 6 |
| Climate grid 0.5° | NASA POWER meteorology is natively 0.5° × 0.625°; a finer grid repeats values |
| Visual V2 is non-commercial research | Dataset B licence is CC BY-NC-SA 4.0 |

## Phase pass conditions
See the table in `COPILOT_MASTER_PROMPT.md` §5. Phase 1 is complete when:
1. The Dataset B audit has been run (`AUDIT_SUMMARY.json` in `reports/dataset_audit/mosquito_alert_2023/`), **including the A↔B overlap result**.
2. Dataset C has a selection manifest grouped by specimen, with download sizes.
3. The GBIF gate table has been filled from real records, and the study region has been chosen.
4. `docs/DATASETS.md` has been updated with the measured numbers.

## Open questions for the author
1. **GBIF account:** needed for the DOI-backed download in Phase 6 (free). Put the credentials in `.env`, never in code.
2. **Annotation time** for the Phase 3 mask gold set (about 150–300 images, roughly 1–3 min each with SAM 2 pre-masks).
3. **Entomologist access:** morphological attribute labels (vision Module 4B) need an expert-checked labelling guide. Without one, the attribute head stays out of scope.
4. **Project licence** (no `LICENSE` file yet). Note that models trained on Dataset B must stay non-commercial.
