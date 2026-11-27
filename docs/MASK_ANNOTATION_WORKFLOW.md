# Mosquito mask correction workflow

## Purpose and status

A segmentation mask is a pixel-level outline: each image pixel is marked as mosquito or background. The Phase 3 masks will start as computer-generated proposals from a bounding box; those proposals are not ground truth and must be inspected and corrected by a person.

The user has agreed to spend about 3–8 hours correcting approximately 150–300 pre-drawn masks. This is a commitment for future work, not evidence that annotations have started. No corrected body masks or expert labels are currently recorded.

## What to inspect

For each proposed outline, compare the overlay with the original photo at a zoom where legs, antennae, wings, and body edges are visible.

- **Remove false foreground:** any background surface, shadow, label, reflection, or other insect included in the mosquito outline.
- **Add missing foreground:** visible mosquito parts omitted from the outline, including detached-looking legs or antennae when they are actually connected to the specimen.
- **Follow the visible boundary:** do not fill holes or bridge gaps unless the pixels are genuinely part of the specimen.
- **Mark uncertainty:** if the image does not show a boundary well enough to decide, flag the image for review rather than guessing.
- **One instance at a time:** follow the project annotation rule for the target specimen; never silently add unlabelled mosquitoes as if they were annotated.

## Planned session steps

1. Wait until the Dataset B audit exports the selected images, boxes, and SAM 2 proposals. Keep the source image, proposal, dataset/license, and split/group ID together.
2. Open the correction task in the selected annotation tool (CVAT or Label Studio will be chosen after the audit confirms the export format). Keep the original image visible beside the editable mask.
3. Use the brush to add missed specimen pixels and the eraser to remove included background. Work from large body regions toward thin structures; zoom in for legs/antennae and zoom out to check the full specimen.
4. Save the corrected mask and reviewer status. Reopen it once against the original image to catch holes, extra background, and accidental edits.
5. Mark each task `accepted`, `needs_second_review`, or `unusable`; do not force a label when the source image is ambiguous.
6. Double-review 10–15% of the gold set after a second annotator is actually available. Report inter-annotator agreement only after both annotations exist.
7. Freeze a versioned gold-set manifest before training or evaluation. Keep related specimens and near-duplicates in one split.

## Progress tracking

The future annotation manifest must contain at least: `image_id`, `source_dataset`, `license`, `group_id`, `split`, `proposal_method`, `annotator_id`, `status`, `correction_started_at`, `correction_completed_at`, `review_status`, and `notes`. Do not put personal names in public reports without consent.

For progress, count only manifest rows marked `accepted` after a saved mask has been reopened and visually reviewed. Report completed/selected, remaining, needs-review, and unusable counts. Never fill these values with estimates.

## Current blocker

Dataset B has not been downloaded and audited in Colab, so there is no verified selection manifest or mask-proposal export to open. The next step is to finish the Dataset B audit and then select the annotation tool/export format. Do not start by editing Dataset C wing masks: those are a different task/domain and are not whole-mosquito masks.
