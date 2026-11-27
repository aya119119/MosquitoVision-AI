# Review of the Colab run (notebook 01), 2026-11-27

The run completed on a Tesla T4 (Ultralytics 8.4.210, total 6,487 s). This review checks its outputs before they are relied on. `RESULTS_REPORT.md` and `AUDIT_SUMMARY.json` are the notebook's own output and are left unchanged.

## What holds

| Check | Result |
|---|---|
| Archive integrity | md5 matches Zenodo (`3afc8e46…`), 10,359,797,585 bytes |
| Contents | 10,357 images, all decoded; class counts equal the dataset description |
| Boxes | 10,354 fine, 2 clipped, 1 invalid |
| Exact duplicates | 42 md5 groups, none with two labels |
| Detector training | 30/30 epochs; best checkpoint chosen on validation |

## Defect found: the near-duplicate method is invalid on this dataset

The notebook linked images whose perceptual hashes differ by at most 4 bits. On Mosquito Alert photos (a small mosquito on a plain wall or paper), the hash mostly describes the background:

- **Cross-label links (16,922) outnumber same-label links (13,178).** A real copy cannot have two different species labels.
- The pairs shown at distance 0 in `figures/near_duplicate_gallery.png` are plainly different mosquitoes on different surfaces (one image is "identical" to dozens of others).
- Groups of **704** and **356** images appeared.
- Mosquito Alert ↔ MosqVision-3K "overlap" (196 images at ≤ 4 bits): only 27 share a genus, and the pairs in `figures/overlap_gallery_phash.png` are different specimens. The ResNet18 embeddings found no pair above cosine 0.95, and the hash-matched pairs are *less* similar (median 0.76) than the best match of non-matched images (0.87). **There is no evidence of any shared photo.** A verified check is part of notebook 02.

My notebook smoke test did not catch this, because its synthetic pictures had rich, distinct backgrounds. The new test `tests/test_verify.py` includes the plain-background case.

### Consequences

| Consequence | Size |
|---|---|
| Images wrongly excluded from train, validation and test | **1,485** (850 culex, 536 albopictus, 63 culiseta, 29 japonicus-koreicus, 8 anopheles) minus any true overlaps, of which none is verified |
| **Validation set contained no Culex image at all** | The whole Culex validation share was one false group, which was then excluded. `best.pt` was therefore selected without Culex validation |
| Split leakage | Over-grouping cannot place exact or near copies in two partitions, but **different photos of the same specimen** may still be shared between train and test (the dataset has no specimen ID) |
| `mosquito_alert_2023_split.csv`, `near_duplicate_pairs.csv`, overlap CSVs | **Do not reuse them.** Notebook 02 rebuilds the split with geometric verification |

## Detector results (preliminary)

Held-out test: 1,491 images, one annotated box each.

| Measure | Value |
|---|---|
| Precision / recall (Ultralytics) | 0.964 / 0.968 |
| mAP@50 / mAP@50:95 | 0.985 / 0.752 |
| Recall at IoU ≥ 0.5, confidence ≥ 0.25 | 1452/1491 = 0.974 (95% CI 0.964–0.981) |
| Extra boxes at the same threshold | 68 (several are real, unlabelled mosquitoes; see `training/held_out_error_gallery.png`) |
| Trivial baseline: always predict the median training box | IoU ≥ 0.5 on only 0.086 of the same images |

| Class | Recall (95% CI) |
|---|---|
| albopictus | 655/673 (0.958–0.983) |
| culex | 633/651 (0.957–0.982) |
| culiseta | 87/87 (0.958–1.000) |
| japonicus-koreicus | 59/62 (0.867–0.983) |
| anopheles | 11/11 (0.741–1.000) |
| aegypti | 7/7 (0.646–1.000) |

How to read this: it is a good first baseline for **one-mosquito citizen-science photos from the same source**. It is not evidence about photos with several or no mosquitoes, or about another camera or country. See `reports/visual_evaluation/detector_ma_v1_external/` for the check on your own dataset and on pictures without a mosquito.

## Next
1. Run `notebooks/02_convnext_classifier.ipynb`: verified duplicates, a corrected split, classifier V2.
2. Later: retrain the detector on the corrected split (restores the 1,485 images and gives Culex validation).
