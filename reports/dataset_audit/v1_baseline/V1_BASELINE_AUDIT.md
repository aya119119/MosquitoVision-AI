# Visual AI Baseline V1: audit report

**Model:** `exp2_improved`, a small CNN with 390,147 parameters and a 128×128 input. Weights md5 `89b08090c0a5bd121b1d2c6302aadd03`, stored in `models/vision/v1_baseline/`.
**Dataset:** MosqVision-3K (Zenodo 10.5281/zenodo.14238701), 3,000 JPEG images at 224×224, labelled by genus folder.
**Date:** 2026-11-27.
**Produced by:** `notebooks/00_v1_baseline_audit.ipynb`, run locally on the Zenodo zip (md5 `9e0a5362214732132368f0fb5cfc26ac`), and `python -m mosquitovision.datasets.existing_3000`.
**Status of V1:** frozen baseline. It was not retrained and not modified. Every number below was produced by code; the raw outputs are in `exp2_local_run/`.

## 1. Headline

| Question | Answer |
|---|---|
| Does the packaged inference reproduce the reported result? | **Yes.** It gives 0.9815 test accuracy on the original 540 test rows. The preprocessing contract is confirmed, and `tests/test_v1_reproduce_reported.py` checks it. |
| Is 98.15% a measure of generalisation? | **No.** Duplicated and mirrored copies make the test set overlap the training set, and the label can be predicted from the background alone. |
| Can `certain` be used as uncertainty? | **No.** It flagged **0** of the model's errors, on clean and on perturbed images. It also labelled random noise "certain". |
| Can V1 refuse a non-mosquito image? | **No.** Random noise is classified as **Anopheles with 100% confidence**. |

## 2. Duplication and leakage

| Measure | Value |
|---|---|
| Files | 3,000 (1,000 per genus) |
| Unique files (md5) | **1,081**: Aedes 402, Anopheles 639, **Culex 40** |
| Most copies of one file | 41 (a Culex image) |
| Independent photos, after merging mirrored or rotated copies (dihedral pHash ≤ 4, same label only) | **653**: Aedes 215, Anopheles 418, **Culex 20** |
| Cross-label links at pHash ≤ 2 / 4 / 6 / 8 (estimate of false matches) | 2 / 11 / 109 / 459. Threshold 4 was chosen (`linking_threshold.csv`) |
| Unique val+test images with a near-copy in train | pHash ≤ 4: **161 / 325**; ≤ 8: 224; ≤ 12: 305; ResNet18 cosine ≥ 0.95: 137; ≥ 0.90: 286 |

The original split grouped only byte-identical copies, so there is no exact-copy leakage. But the closest pairs (`exp2_local_run/figures/near_duplicate_pairs.png`) are the **same photograph mirrored or rotated by 90°**, placed in train and in val/test. Only **6** of the 163 unique test images have no visual twin in train (pHash > 12 and cosine < 0.90). That is too few to measure generalisation inside this dataset.

Note: pHash does not catch shifted or zoomed copies, so 653 independent photos is an **upper bound**.

### 2b. Re-check with geometric verification (2026-11-28)

On Mosquito Alert, pHash turned out to link *different* mosquitoes on plain backgrounds (`reports/dataset_audit/mosquito_alert_2023/REVIEW_FINDINGS.md`). So the numbers above were re-measured with a stricter method: one image must align onto the other (mirror, rotation, shift, zoom) and the fine detail must then match (`core/mosquitovision/datasets/verify.py`). Results: `reports/dataset_audit/existing_3000/verified_summary.json`, pairs to inspect in `verified_gallery.png`.

| Measure | Value |
|---|---|
| Verified copy pairs among 1,081 unique files | 483, **0 across labels** |
| pHash ≤ 4 pairs confirmed | 416 of 462 (on this dataset pHash was mostly right) |
| Copies missed by pHash ≤ 4 (shifted or zoomed) | 67 |
| Independent photos (verified groups) | **645**: Aedes 203, Anopheles 422, **Culex 20**; largest group 4 |
| New grouped split | `data/splits/existing_3000_verified_groups.csv` (`split_v2`): Culex test = **3 groups** |

V1's original split, unique images, split by whether a **verified** copy is in train (`predictions_all_rows.csv`):

| Set | With copy in train | Without copy in train |
|---|---|---|
| Validation | 80 images, accuracy 0.988 | 82 images, accuracy 0.976 |
| Test | 90 images, accuracy 0.967 | **73 images, accuracy 0.959** (Anopheles 46/49, Aedes 21/21, Culex 3/3) |

**Correction.** The statement above that "only 6 of 163 test images have no twin" came from loose thresholds (pHash > 12 *and* cosine < 0.90). With verified copies, 73 test images have no copy in train, and V1 still scores 0.959 on them. So copies inflated V1's score less than first claimed. The remaining concerns still hold: these images come from the same source and background as training (Section 4), and Culex has only 3 such test images. Some zoomed crops of one photo score just below the threshold (see the gallery), so 645 is still an upper bound.

## 3. Accuracy, counted honestly

| Test set | n | Accuracy (95% Wilson CI) |
|---|---|---|
| Original rows, duplicates included | 540 | 0.9815 |
| Unique images (md5) | 163 | 0.963 (0.922–0.983) |
| ...of which Aedes / Anopheles / Culex | 61 / 93 / 9 | 1.000 / 0.935 (0.866–0.970) / 1.000 (0.701–1.000) |
| Unique images with a twin in train (pHash ≤ 8 or cos ≥ 0.95) | 113 | 0.982 |
| Unique images without a twin (pHash > 12 and cos < 0.90) | 6 | 1.000 (0.610–1.000) |

Balanced accuracy on unique test images is 0.979 (bootstrap 95%: 0.960–0.993).
**Interpretation:** these figures measure recognition of near-copies of training photos. They do not measure accuracy on new mosquitoes.

## 4. Background shortcut

| Test | Result | Chance level |
|---|---|---|
| Logistic regression on the **20-px image border only** (colour, texture, brightness histogram), unique test images | balanced accuracy **0.883**; all 9 Culex correct | 0.333 |
| V1 CNN fed only the **four 56-px corners** (mostly background) | accuracy 0.736. Per class: Aedes 0.393, Anopheles 0.957, **Culex 0.778** | 0.333 |
| V1 on single corner crops of Culex images | predicted Culex with 0.979–0.999 confidence | – |

Together with the original Grad-CAM, which for Culex highlights the textured paper and not the insect (`reports/visual_evaluation/v1_training/gradcam_examples.png`), this indicates that the genus is partly encoded in the **acquisition background**. The most likely cause is that each genus came from different source collections. The per-image source is not recorded, so this cannot be proven.

## 5. Reliability

| Measure (unique images) | Result |
|---|---|
| Test ECE / Brier / NLL at T = 1 | 0.031 / 0.051 / 0.085 |
| Temperature fitted on val | T = 0.59 → test ECE 0.021 (prediction unchanged) |
| Share of test predictions below the 0.40 threshold | 0.0 |
| Errors flagged `certain = False` | **0 of 6** (clean); **0** under every perturbation |

These calibration numbers are **in-domain**, and the near-copies inflate them. They say nothing about new photographs. Temperature scaling cannot fix confident errors on non-mosquito inputs (Guo et al. 2017). That needs detection or an out-of-distribution check.

## 6. Out-of-distribution probes (no mosquito in the image)

| Probe | V1 output |
|---|---|
| Uniform noise | Anopheles 1.000, certain |
| Uniform grey / white / black | Anopheles 0.627 / Aedes 0.648 / Anopheles 0.552, all certain |
| Horizontal gradient | Anopheles 0.835, certain |

## 7. Robustness (unique test images, n = 163)

| Perturbation | Accuracy | Errors flagged uncertain |
|---|---|---|
| clean | 0.963 | 0 |
| blur radius 1 / 2 | 0.969 / 0.871 | 0 / 0 |
| darker ×0.7 / brighter ×1.3 | 0.749 / 0.779 | 0 / 0 |
| JPEG quality 30 | 0.957 | 0 |
| downscale to 64 px | 0.890 | 0 |
| zoom out ×0.6 | 0.896 | 0 |

The older `v1_training/robustness.csv` reports 0.996 on clean images, not 0.9815, and much larger drops. It was produced by the training notebook with different perturbation settings, and that notebook is not in this repository, so it cannot be reconciled. Use the table above.

## 8. Other findings

- `MyDrive/MosquitoVision/models/` on Google Drive holds **different weights** (an `exp1_baseline` run, md5 `664f775d…`, 93,635 parameters). Those differ from the repository's `experiments/exp1_baseline_best.pth`: 97% prediction agreement, probability differences up to 0.38. The Colab run on those weights is kept in `colab_drive_run_other_exp1_weights/` for transparency. It is not Baseline V1.
- Both Anopheles golden samples (`tests/assets/v1_golden/`) are predicted **Aedes** (0.765 and 0.578) with status "ok". The golden test protects the model's frozen behaviour, mistakes included.

## 9. Consequences for V2 (what changes)

1. V2 experiments on Dataset A use `data/splits/existing_3000_verified_groups.csv` (`split_v2`; replaces the pHash-based `existing_3000_groups.csv`). It keeps every copy family in one partition, but leaves only **3 Culex groups for testing**. Dataset A alone cannot give a credible Culex test result.
2. **Mosquito Alert 2023 is the external test set**, provided the overlap check in `notebooks/01_dataset_audit_mosquito_alert.ipynb` shows it is independent of Dataset A.
3. Background tests (border-only, corner-only, and swapped backgrounds once masks exist) are repeated for every V2 model, with V1 as the reference.
4. The V2 pipeline needs a "no mosquito / not analysable" outcome (detection + OOD check), and must report the share of errors its review flag catches (risk–coverage).

## 10. Plain-language summary

The original model's 98% counts duplicate files several times. On unique test images that have no verified copy in training it still scores about 96%, but all of them come from the same source and backgrounds as training (see Section 2b). It can also guess the genus from the paper behind the mosquito, especially for Culex, which has only about 20 independent photos. Its confidence flag never warns about its mistakes, and it calls random noise "Anopheles" with full confidence. We keep it unchanged as the baseline that V2 must beat on new images.
