# MosquitoVision AI implementation progress

Last updated: **2026-11-28**. Verified state only. Nothing below claims a result that was not measured.

## Status by phase

| Phase | Status | Evidence | What is left |
|---|---|---|---|
| 0 Foundation | ✅ | Frozen V1 reproduces 98.15% (with duplicates); regression tests | - |
| 1 Dataset audits | 🟡 | Dataset A: verified duplicates (645 independent photos, Culex 20; `V1_BASELINE_AUDIT.md` 2b). Dataset B: audited in Colab (10,357 images, licence, boxes); its pHash split found invalid (`REVIEW_FINDINGS.md`) | Dataset C (wings) manifest; GBIF DOI download for publication |
| 2 Detection | 🟡 Baseline trained | YOLOv8n, test recall@IoU0.5 0.974 (1,452/1,491); external check on Dataset A and non-mosquito images; in the app | Retrain on the corrected split (restores 1,485 wrongly excluded images, gives Culex validation) |
| 3 Segmentation | ✅ First version | U-Net (notebook 05, 3 seeds): Dice 0.890 (0.863–0.912) on 48 test photos, **agreement with mostly unchecked SAM 2 masks, not accuracy**; runs on the Analyse page | A carefully checked test set would turn agreement into accuracy |
| 4 ConvNeXt + fusion | 🟡 Quick baseline | Frozen ConvNeXt-Tiny + linear head: MA test balanced acc. 0.771, Anopheles recall 0.38 (13 crops); other dataset ≈ 0.46 accuracy (dataset shortcut). Used as Classifier V2 on the Analyse page | Fine-tuning, multi-scale fusion, seed repeats (full notebook 02); attribute heads need expert labels |
| 5 Reliability | 🟡 | Review flag (5 % validation quantile), Grad-CAM on every analysis, extrapolation and reliability verdicts on maps | Temperature scaling and unknown-input tests come with the full notebook 02 |
| 6 Environmental data | ✅ First version | Notebook 03: 65,016 GBIF records, 47,181 after filters, 1,926 cells, 12 climate downloads failed | GBIF DOI download before publication; climate charts |
| 7 Suitability | 🟡 Run and reviewed | `reports/environmental_evaluation/suitability_v1/` (`REPORT.md`, `REVIEW.md`). Aedes passes both checks; Anopheles and Culex are **not reliable** | Improve background design; confidence intervals; mark extrapolated cells |
| 8 Platform | ✅ | 3D globe start page → Explore map (records, suitability, uncertainty, surveillance gaps, live NASA POWER weather, explanations) → Analyse (detector, U-Net, Classifier V2, Grad-CAM, V1, demo photos) → Dashboard, Results with figures, Expert portal, Masks. Browser-checked at 390 and 1440 px (23/23) | Deployment only with your approval; weather forecast not connected |
| 9 Research evaluation | ⬜ | Environmental baselines and sensitivity done | After notebook 02: ablations, write-up, literature review |

## Checks run on 2026-11-28

| Check | Result |
|---|---|
| `tests/test_environment_pipeline.py` + `tests/test_dedup.py` | 10 passed (synthetic world: planted climate signal recovered, warm month scores higher) |
| XGBoost path | Trained and selected on synthetic data (xgboost 3.0.5) |
| Real-data pipeline run (Tunisia, 2015–2025, relaxed gate) | Worked end to end: 380 GBIF records, 63 climate cells, 0 failed downloads. **Too little data for any conclusion: plumbing test only** |
| `tests/test_expert_portal.py` | 12 passed (incl. new suitability endpoint) |
| Full suite | 68 passed, 1 skipped |
| Frontend typecheck, lint, build | Pass; suitability page checked at 1280 px and 390 px, no horizontal scroll, no browser errors |
| Notebook 02 smoke test | First attempt crashed in PyTorch on this laptop (out of memory, about 600 MB free); with batch 2 it passed a simulated disconnect, resumed at epoch 2 and produced the results zip. Colab uses batch 64 on a 16 GB GPU |

## Dashboard checks, second round (2026-11-28)

| Check | Result |
|---|---|
| Reliability verdict, API and pipeline tests | 29 passed (`test_reliability`, `test_expert_portal`, `test_environment_pipeline`) |
| Full Python suite after these changes | 85 passed, 1 skipped |
| Frontend typecheck and lint | Pass |
| Browser (Edge, headless), real suitability results and 4 real SAM drafts | 32 of 32 checks: verdicts shown; brush, eraser, undo, zoomed painting and saved PNG pixels verified; export; wrong token; 390 px and 1280 px without sideways scroll or browser errors. Touch input was not tested |

## Known limits to keep in mind
- Suitability is relative to where people record mosquitoes; it is not presence, abundance or risk.
- Dataset A has 20 independent Culex photos; any Culex result on it is very uncertain.
- No expert has reviewed anything; the portal has no accounts until you add real ones.

## Earlier records

## Execution status

| Phase | Status | Completed work / actual evidence | Remaining work |
|---|---|---|---|
| 0 Foundation | ✅ Baseline preserved | Frozen V1, V1 audit, grouped-split tools, and prior tests exist. Baseline test run: 40 passed, 1 skipped. | Continue regression testing. |
| 1 Dataset audits | 🟡 Incomplete | GBIF client/audit script and wing audit code are present. The Mosquito Alert Colab notebook is now complete and passed offline syntax/structure checks. Official Zenodo record metadata and the 396-byte `license.txt` were checked with lightweight requests. | No active builders were found. GBIF report tables/gate and Dataset C manifest are not present; Dataset B audit/download has not been run on the 10 GB archive. Independent review outputs were not found. |
| 2 Detection | ⬜ Not started | No detector training/evaluation results claimed. | Depends on Dataset B audit and grouped data export. |
| 3 Segmentation | 🟡 Workflow prepared | Beginner-oriented correction and review instructions are in `MASK_ANNOTATION_WORKFLOW.md`; user has agreed to 3–8 hours of future correction. | Dataset B selection/proposals do not exist yet. No masks have been corrected; no annotation progress is claimed. |
| 4 ConvNeXt and morphology | ⬜ Not started | No V2 model results claimed. | Needs suitable grouped data; attribute head additionally needs real expert-checked labels. No entomologist is confirmed. |
| 5 Reliability and explainability | 🟡 Partial | Existing calibration utilities remain in place; Baseline V1 audit documents its confidence limitations. | V2 quality/OOD/review evaluation and Grad-CAM sanity checks remain. |
| 6 Environmental data | 🟡 Workflow exists | GBIF client, filter module, audit runner, and NASA POWER config exist. User's GBIF account is ready. | No GBIF DOI download or climate data/feature set is in the repo. Preliminary audit results need completion. |
| 7 Suitability | ⬜ Not started | No suitability estimates or metrics claimed. | Requires cleaned occurrence/climate data and presence-only validation. |
| 8 Local platform | 🟡 Local MVP implemented | Next.js routes, FastAPI inference/upload API, SQLite records, per-expert token verification API, and local docs added. Focused API tests pass (8/8). | Node/npm are not installed in the current environment, so frontend install/build/type-check is pending. Actual model-backed HTTP smoke test remains to run. No deployment authorized/performed. |
| 9 Research evaluation | ⬜ Not started | No new scientific findings or paper results claimed. | Requires completed, reproducible Phase 2–7 experiments. |

## Builder and reviewer check

- At session start, the visible agent list was empty and no GBIF, wing-audit, Mosquito Alert, Python audit, or pytest builder process was found.
- The Git worktree was clean at commit `38c2af4` before this implementation. Existing files and the external backup were left untouched.
- Existing Phase 1 scripts/notebooks have not been overwritten. No adversarial-reviewer outputs were present in the inspected audit directories.
- This confirms no currently running builder was interrupted; it does not mean the builders or audits completed.

## Tests and checks

| Check | Result |
|---|---|
| Initial repository suite before changes | `40 passed, 1 skipped` in 37.29 seconds. Two warnings: an unregistered `slow` marker and a read-only NumPy-to-Torch warning in frozen V1. |
| `tests/test_expert_portal.py` | `8 passed` in 4.69 seconds. Covers valid uploads, location consent/rounding, invalid image and size rejection, auth, separate corrections, approval/rejection semantics. |
| `tests/test_mosquito_alert_notebook.py` | `2 passed`. Verifies clean Colab notebook structure, all Python code cells compile offline, and required audit/training/export steps are present. |
| Full Python test suite after notebook work | `50 passed, 1 skipped` in 24.58 seconds; one pre-existing frozen-V1 NumPy/Torch read-only-array warning. |
| Frontend build/type-check | Not run: Node.js/npm were absent when inspected. |
| Dataset processing / GPU training | Intentionally not run locally. The user will run the notebook in Colab. |
| Training/GPU/external data | Not run in this session; no scientific metrics or downloaded data are claimed. |

## Files changed in this implementation

- Added the FastAPI backend in `app/backend/` and focused tests in `tests/test_expert_portal.py`.
- Added the Next.js frontend in `frontend/`.
- Updated Python dependency manifests, `.gitignore`, `.env.example`, and `LICENSE`.
- Updated the README and project/phase/dataset/assistant documentation.
- Added `docs/LOCAL_WEB_APP.md`, `docs/MASK_ANNOTATION_WORKFLOW.md`, and this progress record.

## Human and environment blockers

- Colab is unavailable from this local environment; the Dataset B audit notebook has not been run.
- No local Node/npm toolchain is installed yet; frontend build verification cannot be claimed.
- The Mosquito Alert notebook is ready at `notebooks/01_dataset_audit_mosquito_alert.ipynb`. Run it in Colab with a T4 GPU; it downloads/processes the archive in Colab, saves prepared data and checkpoints to Drive, and downloads `mosquito_alert_results.zip`. Place that ZIP at `reports/dataset_audit/mosquito_alert_2023/` for review.
- The user's GBIF account is ready, but do not request credentials in chat. DOI-backed downloads must use secure local environment variables.
- No mask corrections or expert decisions exist yet. The portal has no pre-created expert accounts or results; the owner must configure real expert tokens before reviewers can access it.
- The FastAPI app is local-only. Public hosting requires authorization, identity management, private image access, persistent storage, HTTPS, and a privacy/security review.

## Next executable tasks

1. Validate the frontend using a supported Node.js/npm installation, then fix any build/type errors.
2. Run an actual local inference request with the installed frozen V1 weights; verify upload, stored prediction, and image retrieval.
3. Generate and inspect the GBIF preliminary gate and Dataset C specimen-grouped selection outputs from their existing scripts; record measured values and adversarial-review findings.
4. Review the returned `mosquito_alert_results.zip`, including split/overlap and model-card findings.
5. Generate and adversarially review GBIF and Dataset C audit outputs when those tracks are next requested; do not make those long-running downloads block the Colab workflow.
6. After Phase 1 outputs are reviewed, implement Phase 3 mask proposal/correction export and subsequent experiments using actual data.

## Notebook 01 end-to-end verification (2026-11-27, later session)

Until this check the Mosquito Alert notebook had only offline syntax and string checks. It has now been **executed
end to end on a synthetic 48-image dataset with real Ultralytics training on CPU** (`tests/notebook_smoke/`),
with NumPy 2.4.6 and Ultralytics 8.4.210. It has still **not** been run on the real data or on a GPU.

Defects found and fixed (each confirmed by execution or in the library source):

| Defect | Effect in Colab | Fix |
|---|---|---|
| Ultralytics 8.3.0 calls `np.trapz`, absent from NumPy 2.4.6 (seen in the library source and NumPy package) | Crash at the first validation | Pin 8.4.210 |
| Validation `.jpg` previews landed in the reports folder (reproduced) | Final cell fails after training; no results ZIP | Delete previews before packaging |
| Whole test set passed as one list, which is one batch (library source) | Likely GPU out of memory in error analysis | Predict in chunks of 16 |
| Re-running a finished or early-stopped run tried to resume (library source) | "Nothing to resume" error | Completion marker / checkpoint epoch check |
| Training read images from Google Drive | Very slow epochs | Train from the Colab disk; checkpoints stay on Drive |
| Embedding-only overlap candidates were removed although marked "review only" | Uncalibrated removal of data | Listed for review, kept by default |
| Audit results only packaged after training | Audit lost if training stopped | Audit-only ZIP saved to Drive before training; final ZIP also copied to Drive |

Scenarios passed after the fixes: fresh run, re-run, simulated disconnect then resume, early stopping then re-run,
no-GPU run, and a final fresh run after the last edits. Full test suite: **51 passed, 1 skipped**.
