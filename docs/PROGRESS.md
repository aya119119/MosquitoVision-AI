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

## Surveillance prioritisation, Phase 1 (2026-11-29)

| Item | State |
|---|---|
| Coverage per cell and genus, transparent priority score, reasons, verification-needed flags | Done (`core/mosquitovision/surveillance/`) |
| Temporal evaluation with development period, baselines, bootstrap, regions, weight sensitivity | Done: Aedes PR-AUC 0.443 vs 0.111 random (top 10 % held 48 % of new cells); Culex 0.343 vs 0.141; Anopheles not evaluated (26 new cells) |
| Coverage gap in the score | Removed by a pre-stated rule (made the ranking worse); shown as its own layer |
| suitability_eval_2020 (separate model, records ≤2020) | Run (notebook 06): reliability "weak evidence" (beat location-only on later years, not on unseen regions). Adding it to the priority score: PR-AUC −0.005 (95 % CI −0.057 to +0.048) → stays out of the score by the pre-stated rule; suitability_v1 untouched |
| Dashboard | Priority panel first; Explore priority and coverage layers, ranked list, evidence panel; Anopheles and Culex maps withheld |
| Tests | 9 surveillance tests + 2 experiment tests; browser 16/16 |

Method and limits: `docs/SURVEILLANCE_PRIORITISATION.md`.

## Known limits to keep in mind
- Suitability is relative to where people record mosquitoes; it is not presence, abundance or risk.
- Dataset A has 20 independent Culex photos; any Culex result on it is very uncertain.
- No expert has reviewed anything; the portal has no accounts until you add real ones.

Older working notes (first audit sessions, 2026-11-27) are in the git history of this file.
