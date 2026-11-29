# U-Net segmentation: agreement with mostly unchecked SAM 2 masks

**These scores are AGREEMENT WITH MOSTLY UNCHECKED SAM 2 MASKS. They are not segmentation accuracy: a model that copies SAM 2's mistakes scores high.**

## The masks

| split | photos | hand_edited | median_seconds |
|---|---|---|---|
| test | 48 | 13 | 4.000 |
| train | 206 | 33 | 3.000 |
| val | 24 | 3 | 3.000 |

Training photos removed because they are verified copies of a validation or test photo: 0.

## Test set (mean over photos, 95 % bootstrap interval)

| masks | method | photos | iou | dice | boundary_f |
|---|---|---|---|---|---|
| all | Filled bounding box | 48 | 0.148 (0.136-0.161) | 0.255 (0.237-0.274) | 0.008 (0.006-0.012) |
| all | U-Net | 48 | 0.812 (0.773-0.843) | 0.890 (0.863-0.912) | 0.779 (0.722-0.826) |
| hand-edited | Filled bounding box | 13 | 0.154 (0.127-0.181) | 0.263 (0.223-0.304) | 0.013 (0.006-0.024) |
| hand-edited | SAM 2 draft | 13 | 0.744 (0.568-0.877) | 0.810 (0.645-0.929) | 0.748 (0.569-0.881) |
| hand-edited | U-Net | 13 | 0.743 (0.650-0.819) | 0.842 (0.769-0.898) | 0.653 (0.514-0.760) |
| unchanged | Filled bounding box | 35 | 0.145 (0.132-0.159) | 0.251 (0.232-0.272) | 0.007 (0.004-0.009) |
| unchanged | U-Net | 35 | 0.837 (0.806-0.865) | 0.908 (0.887-0.926) | 0.826 (0.780-0.869) |

## U-Net by class (very few photos per class)

| class_label | iou | dice | boundary_f |
|---|---|---|---|
| aegypti | 0.802 | 0.887 | 0.684 |
| albopictus | 0.784 | 0.864 | 0.769 |
| anopheles | 0.824 | 0.900 | 0.848 |
| culex | 0.783 | 0.872 | 0.770 |
| culiseta | 0.823 | 0.897 | 0.749 |
| japonicus-koreicus | 0.854 | 0.920 | 0.853 |

## U-Net by seed

| seed | iou | dice | boundary_f |
|---|---|---|---|
| 42 | 0.817 | 0.894 | 0.783 |
| 43 | 0.792 | 0.876 | 0.756 |
| 44 | 0.826 | 0.899 | 0.798 |

## Limitations

- These scores are AGREEMENT WITH MOSTLY UNCHECKED SAM 2 MASKS. They are not segmentation accuracy: a model that copies SAM 2's mistakes scores high.
- 'Hand-edited' masks also started from the SAM 2 draft, and the group is small and not random.
- The SAM 2 draft row only shows how far the edits moved the mask. It is not a fair comparison, and U-Net must not be called better or worse than SAM 2 from this report.
- SAM 2 received the dataset's bounding box; U-Net sees a crop made around that box.
- One annotator, no expert check. Photos: Mosquito Alert 2023, CC BY-NC-SA 4.0; weights and masks derived from them are non-commercial.
