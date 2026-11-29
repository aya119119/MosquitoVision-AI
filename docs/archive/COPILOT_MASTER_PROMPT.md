# MosquitoVision AI: master prompt for coding assistants (v3, 2026-11-27)

> **How to use:** open the project in VS Code and use this document with `docs/PROJECT_VISION.md`, `docs/SPEC.md`, `docs/DATASETS.md`, `docs/PROGRESS.md`, and `config.yaml`.
> Continue implementation autonomously in dependency order. Do not ask again for decisions recorded in `docs/SPEC.md`.
>
> **What changed:** the existing CNN is the frozen **Visual AI Baseline V1**. The visual engine remains the planned V2 multi-task pipeline. The dashboard decision is **Next.js + React + TypeScript + Tailwind CSS with a separate FastAPI backend**, not Streamlit.

---

## 0. Your role and how we work
You are my senior ML / computer-vision / data engineer. I am a student, and I must be able to **explain every file you write**.
1. Work through feasible tasks autonomously in phase/dependency order. Do not wait for approval between phases.
2. After meaningful milestones report:
   - what you built;
   - which files were created or changed;
   - how to run it;
   - the test results;
   - the open issues;
   - a 3-sentence plain-language explanation I can say out loud.
3. **Never fabricate** data, results, metrics, API responses, dataset contents or citations. If something fails or is missing, say so and propose options.
4. GPU work runs in **Google Colab**. For anything that must run there, write a notebook in `notebooks/` that ends by **zipping its results and downloading them** (`files.download`). I unzip the results into the repo. Notebooks must run top to bottom, without manual edits, and be smoke-tested locally on a tiny synthetic dataset before I get them.
5. Keep code simple and readable. Explain non-obvious choices in comments. Add dependencies only when required and record tested versions.

## 1. What we are building
Read `docs/PROJECT_VISION.md`; it is the source of truth for the vision. In short, there are four connected engines:
1. **Visual intelligence:** detection (YOLOv8) → segmentation (SAM 2-assisted masks → U-Net) → ConvNeXt-Tiny features with multi-scale fusion → multi-task heads (taxonomy; morphology attributes only where labels exist; image quality) → calibrated uncertainty and review flags → Grad-CAM.
2. **Environmental intelligence:** GBIF occurrences + NASA POWER climate, with backward-looking features.
3. **Predictive intelligence:** relative occurrence likelihood / environmental suitability (Random Forest, XGBoost; LSTM only if the data justify it).
4. **Geospatial decision support:** a Next.js + React + TypeScript + Tailwind dashboard backed by FastAPI, with maps, uncertainty, coverage, and a heuristic surveillance-priority index.

## 2. Current state (verified; do not assume more exists)
| Component | State |
|---|---|
| `core/mosquitovision/classification/v1_baseline.py`: `MosquitoClassifier` (`predict`, `predict_batch`, `predict_folder`), CLI `mosquitovision` | **Done, FROZEN** (Baseline V1 = `exp2_improved`; weights in `models/vision/v1_baseline/`) |
| V1 audit | **Done**: `reports/dataset_audit/v1_baseline/V1_BASELINE_AUDIT.md` |
| `datasets/dedup.py`, `datasets/splits.py`, `datasets/existing_3000.py` (md5 + dihedral pHash grouping, leakage-safe split) | **Done + tested**; `data/splits/existing_3000_verified_groups.csv` (`split_v2`, geometric verification in `datasets/verify.py`; the pHash file is superseded) |
| `uncertainty/calibration.py` (ECE, Brier, NLL, temperature scaling, risk–coverage) | **Done + tested** |
| `utils/config.py`, `config.yaml` | **Done** |
| GBIF preliminary audit, wing-repository audit, Mosquito Alert audit notebook | **Phase 1, in progress**; see `docs/SPEC.md` |
| detection, segmentation, features, morphology, observation, environmental, prediction, geospatial | **Not built or evaluated** unless explicitly recorded in `docs/PROGRESS.md` |
| local dashboard and expert verification | **In implementation**; no expert identities or verified results may be fabricated |

**Key V1 facts (measured):**
- Reported 98.15% test accuracy, reproduced exactly with the package preprocessing.
- The dataset has only 1,081 unique files and about 645 independent photos after geometric verification (Culex: 20).
- Mirrored and rotated copies sit across train and test in V1's split: 90 of 163 unique test images have a verified copy in train. V1 scores 0.959 on the other 73, but they share the source and backgrounds of training.
- A classifier using only the image border reaches 88% balanced accuracy, against 33% chance.
- The `certain` flag caught 0 errors, and random noise is classified as "Anopheles, 100%".

**Consequence:** V1 numbers do not measure generalisation. V2 is evaluated on grouped splits and on an external dataset.

## 3. NON-NEGOTIABLE rules
### 3.1 Scientific honesty
- Predict **relative occurrence likelihood / environmental suitability**. Never claim disease, outbreaks, infection, confirmed presence or population density. Never write "outbreak", "risk of disease" or "infected".
- **No record ≠ no mosquitoes.** GBIF data are presence-only and biased by sampling effort. Never label an unreported place "absent".
- Visual identification is at the level the labels support: genus by default, species only where trained on species labels. A photo prediction is not a confirmed identification.
- Every model output shows uncertainty, and every map shows data coverage. The priority index is a **heuristic decision-support index**, labelled as such wherever it appears.
- Simulated or demo data are labelled "SIMULATED DEMO DATA" everywhere and never mixed silently with real data.
- Novelty: ConvNeXt + multi-scale fusion, multi-task mosquito ID, detection + classification, Grad-CAM on mosquitoes and calibrated mosquito classifiers are **already published**. Present them as hypotheses tested by controlled ablations, never as new architectures.

### 3.2 Visual-specific rules
- **Baseline V1 is frozen.** Never change `classification/v1_baseline.py` preprocessing or the weights. `tests/test_v1_golden.py` must keep passing. V2 models are new modules **next to** V1, and V1 is the reference in every comparison table.
- **Grouped splits only.** Images of the same photo (md5 + mirror/rotation copies), the same specimen or the same source series stay in one partition. Use `datasets/dedup.py` and `datasets/splits.py`. A random image-level split is never used for reported results.
- **External testing.** Dataset A (MosqVision-3K) cannot report generalisation on its own. V2 classifiers are also tested on Dataset B (Mosquito Alert) crops, after the A↔B overlap check, and the reverse where possible.
- **Background tests for every classifier:** border-only, corner-only and (once masks exist) swapped-background tests, with V1 as reference.
- **"Not a mosquito / not analysable" is a valid output.** It comes from detection plus an out-of-distribution check; V1 cannot produce it.
- Report **per-class** metrics with confidence intervals. Anopheles in Dataset B has only 84 images, so say so whenever Anopheles results are shown.
- Datasets are never merged blindly. Every record carries `dataset`, `licence` and `group`. Wing images (Dataset C) are a separate domain with their own experiments.
- Morphological attribute heads are trained **only on real attribute labels**. If none exist, the head is not built, and you say so.
- Temperature scaling is fitted on validation data only. It does not fix out-of-distribution errors; report calibration in-domain **and** cross-dataset.
- Grad-CAM is explanation, not proof. Run a sanity check (model-randomisation) and, once masks exist, report the share of CAM energy inside the mosquito mask.

### 3.3 Environmental rules
- No leakage: features at time t use only information at or before t, and lags look backwards only.
- **CNN predictions from user photos are never used as occurrence ground truth.** They live in a separate unverified-observations store; expert-validated ones can be shown, but are flagged.
- GBIF: use `/v2/species/match` with the `checklistKey` from `config.yaml`. Final data come from a **GBIF download with DOI**. Keep `datasetKey`, licence and citation for every record. Keep **ECDC VectorDistributionStatus** records (region-level status at polygon centroids) out of point training; use them as region-level validation.
- Climate grid ≥ native resolution (`config.yaml → grid.cell_deg`). Query NASA POWER once per native cell, cache everything, treat −999 as missing.
- Background: target-group background built from **all Culicidae** records of similar sources, with a sensitivity analysis against random background. Outputs are a **relative suitability index**.
- Validation: spatial block CV (blocks never split) plus a temporal hold-out. A random split is shown only to demonstrate its optimism.
- Metrics:
  - Use: continuous Boyce index, presence-only calibration plots, AUC/PR-AUC on blocked folds, and a distance-only null-model baseline.
  - Never treat presence-background output as a probability of presence.
  - Random Forest: use the down-sampled (balanced) variant.
- Month-level output only with month-matched background; no weekly predictions. 7–14-day forecasting is a labelled extension that needs a forecast data source.

### 3.4 Licences, privacy, security
- Licence register: `docs/DATASETS.md`. Dataset B is **CC BY-NC-SA**, so everything trained on it is non-commercial and share-alike. Ultralytics is **AGPL-3.0**, so the code is published. Show attributions (GBIF, NASA POWER, Mosquito Alert Community, Zenodo authors) in the app.
- Original project code is MIT. That does not relicense data, weights, or dependencies. Models trained on Dataset B remain non-commercial/share-alike and require Mosquito Alert attribution.
- Raw data are never committed (`data/raw`, `data/processed` are git-ignored); commit scripts that re-create them, plus small manifests and splits.
- User location is optional, requires explicit consent, and is rounded to 2 decimals. Uploads: jpg/png/webp only, ≤5 MB, verified with Pillow, stored under a random UUID name. No secrets in the repo (`.env` / `.env.example`).

## 4. Repository structure (exists; keep it)
```
config.yaml  pyproject.toml  requirements.txt  README.md  .env.example
core/mosquitovision/   classification/ (v1_baseline FROZEN) datasets/ detection/ segmentation/ features/ morphology/
                       uncertainty/ observation/ environmental/ prediction/ geospatial/ utils/
data/{raw,processed,splits}/   models/{vision/v1_baseline,detection,segmentation,morphology,environmental}/
notebooks/  (00_v1_baseline_audit, 01_dataset_audit_*, 02_detection_yolov8, ...)
frontend/ (Next.js)   app/backend/ (FastAPI)
reports/{dataset_audit,visual_evaluation,environmental_evaluation,research_results}/   tests/   docs/
```
`from mosquitovision import MosquitoClassifier` must keep working. The FastAPI service calls reusable code in `core/`; the Next.js frontend calls the API.

## 5. Phases (numbering follows `docs/PROJECT_VISION.md` §14; status in `docs/SPEC.md`)
Every phase ends with its **pass condition** met and reported. After Phase 1, the environmental track (Phases 6–7) can run **in parallel** with the visual track (Phases 2–5).

| Phase | Tasks | Pass condition |
|---|---|---|
| **0 Foundation** *(done)* | Layout, packaging, config, V1 frozen + golden test, V1 audit, dedup/split tools | `pip install -e .`; `pytest` green; V1 audit report |
| **1 Dataset audit** *(in progress)* | (a) Dataset B audit notebook: counts, boxes, duplicates, **overlap with A**, taxonomy mapping, grouped split, YOLO conversion, 640-px copy on Drive. (b) Dataset C metadata audit, mask/landmark check, selective download plan grouped by specimen. (c) GBIF preliminary audit + gate table | `docs/DATASETS.md` inventory filled from real outputs; grouped split files in `data/splits/`; reviewers have checked the audit outputs |
| **2 Detection** | Single-class "mosquito" YOLOv8 (version pinned) on B's grouped split; error analysis; false positives on mosquito-free images | mAP@50, mAP@50:95, precision/recall on the held-out split; failure gallery; model card |
| **3 Segmentation** | Box-prompted SAM 2.1 pre-masks → human correction (Label Studio/CVAT) → 10–15% double-annotated → fully manual gold set (~150–300) → U-Net | Inter-annotator IoU/Dice reported; U-Net on corrected masks beats U-Net on raw SAM masks on the gold set |
| **4 ConvNeXt + morphology** | E1 ConvNeXt-Tiny on A (`split_v2`) **and** B crops; external test A↔B. E4 fusion ablation (≥3 seeds). E5 multi-task with real labels only. Wing-mode experiment on C (specimen- and project-grouped) | Beats V1 on the external test (macro-F1 with CIs); ablation tables; background tests |
| **5 Reliability & explainability** | Quality assessment, temperature scaling, ensemble/MC dropout, OOD score, review flag, Grad-CAM + sanity check | ECE/Brier/reliability in-domain and cross-dataset; risk–coverage; OOD AUROC; share of errors caught by the review flag |
| **6 Environmental data** | GBIF download (DOI), filters, areal-status separation, NASA POWER per native cell, backward-looking features, data dictionary | Unit test proving no future data; missing-value report; dataset counts per genus |
| **7 Environmental prediction** | Baselines (null distance model, climatology) → balanced RF → XGBoost; background sensitivity; spatial + temporal validation; suitability grid with uncertainty and coverage | Experiment table produced by code; Boyce/calibration; "insufficient data" cells shown as such |
| **8 Platform** | Next.js frontend and separate FastAPI backend: visual analysis, expert portal, environmental monitoring, predictive surveillance, maps, about/model cards/licenses/limitations | Local app works end-to-end; numbers are real outputs; prediction and verification stores are separate; deployment remains unauthorized |
| **9 Research evaluation** | Consolidated results, ablations, literature review, threats to validity, reproduction guide | Full reproduction from README |

## 6. Methodology notes the code must follow
- **Visual metrics:** accuracy, balanced accuracy, macro-F1, per-class precision/recall with Wilson CIs, confusion matrix; detection mAP@50 and @50:95; segmentation IoU/Dice/boundary metric; reliability ECE, Brier, reliability diagram, risk–coverage.
- **Seeds:** fix seeds, report mean ± sd over ≥3 seeds for ablations, store config + package versions with every experiment, and write a model card (`models/<area>/<name>/model_card.json`) for every trained model.
- **Taxonomy:** map species → genus upwards only (`config.yaml → taxonomy`). Culiseta is not one of the 3 target genera.

## 7. Engineering standards
Python ≥3.10 (Colab target 3.11), Node.js ≥20, type hints, docstrings on public Python functions, `pytest` for every module (no network in unit tests: mock HTTP), configuration from `config.yaml` instead of magic numbers, `logging` instead of print in library code, pinned versions in manifests once tested, small functions, and cached API calls. Keep the frontend deployable separately from the Python inference service.

## 8. Current user decisions and execution
- GBIF account: ready. Never ask for another account or request its password in chat. Credentials, if needed, belong only in secure local environment variables.
- Mask correction: user agreed to about 3–8 hours for 150–300 pre-drawn masks and needs beginner-friendly guidance. Do not claim any mask work is complete.
- Entomologist: none confirmed. Implement the portal for future real experts; do not create fake experts or verified labels. Keep morphology attribute heads out of scope until real expert labels exist.
- Original project code: MIT; preserve all dataset, attribution, and model-weight restrictions.
- Dashboard: Next.js, React, TypeScript, Tailwind CSS, separate FastAPI inference backend. Local first; no deployment without authorization.
- Check running builders before working on their files. If none are active, report that and proceed without overwriting existing outputs. Update `docs/PROGRESS.md` with actual tests, outputs, blockers, and the next executable task.
