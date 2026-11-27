# Mosquito Alert 2023 audit and detector run

## Provenance and license

AI Mosquito Alert Challenge Dataset 2023, [Zenodo record 15063886](https://doi.org/10.5281/zenodo.15063886).
Credit: Mosquito Alert Community (www.mosquitoalert.com). License: **CC BY-NC-SA 4.0**. Dataset-derived
images, annotations and trained weights are non-commercial and share-alike. This result package contains no source
image dataset. The official archive checksum and measured download verification are in `AUDIT_SUMMARY.json`.

## Measured dataset inventory

| Class in source annotations | Annotation rows | Successfully decoded |
|---|---:|---:|
| albopictus | 4612 | 4612 |
| culex | 4563 | 4563 |
| culiseta | 622 | 622 |
| japonicus-koreicus | 429 | 429 |
| anopheles | 84 | 84 |
| aegypti | 47 | 47 |

### Grouped split counts

| Split | aegypti | albopictus | anopheles | culex | culiseta | japonicus-koreicus |
|---|---:|------:|------:|------:|------:|------:|
| train | 33 | 3228 | 59 | 3183 | 435 | 300 |
| val | 7 | 692 | 12 | 704 | 94 | 65 |
| test | 7 | 692 | 13 | 676 | 93 | 64 |
| excluded_unreadable | 0 | 0 | 0 | 0 | 0 | 0 |

Groups use exact file hashes and same-label dihedral perceptual hashes at the configured threshold. The source CSV
does not identify specimens, collectors or source series; this is a visual-duplicate grouping proxy, not true
source-aware partitioning. Review the overlap galleries before interpreting external test performance.

## MosqVision-3K overlap and quality

See `overlap_mosqvision_summary.json`, the per-image overlap CSV, duplicate/group tables, `image_quality_stats.csv`,
box-validation outputs, and the figures. Automated overlap flags are candidates for human review, not proof of identity.
Brightness, contrast and Laplacian variance are descriptive image-quality indicators, not labels or quality thresholds.

## YOLO detector

**Training status:** `trained`. See `training/` for the actual metrics, error analysis, configuration and model card.

This archive has no confirmed mosquito-free negatives, so false positives on unrelated backgrounds are not measured.
Only one annotated box per image is promised; other visible mosquitoes may be unlabelled. The documented Anopheles and
Aedes aegypti sample counts are small, so class-specific inference requires cautious interpretation.

## Human review still required

1. Inspect `overlap_gallery_phash.png` and any embedding-candidate gallery.
2. Check box/size anomalies and confirm whether the group-aware split is suitable for the intended experiment.
3. If masks are later generated, inspect and correct them; no mask correction is claimed by this notebook.

Run settings, environment versions, timings, measured counts and training state are recorded in `AUDIT_SUMMARY.json`.
