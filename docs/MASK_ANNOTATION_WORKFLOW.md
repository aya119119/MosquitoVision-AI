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

## Step by step (tools now exist)

1. **Make the drafts.** Run `notebooks/04_sam2_mask_proposals.ipynb` in Colab (T4 GPU, Run all). It fetches only the
   300 selected photos (`data/splits/mask_annotation_selection_v1.csv`) from the Zenodo zip and asks SAM 2 for a draft
   mask per photo. Unzip `mask_proposals_v1.zip` into `data/processed/segmentation/mask_proposals_v1/`
   (git-ignored: the photos are CC BY-NC-SA data).
2. **Start the API with a token you choose** (any long random text; never share it):
   ```powershell
   $env:MV_ANNOTATOR_TOKEN = "choose-a-long-random-secret"
   python -m uvicorn app.backend.main:app --port 8000
   ```
   In a second window: `cd frontend; npm run dev`, then open http://localhost:3000/masks and paste the same token.
3. **Correct, photo by photo.** Pink = what SAM 2 thinks is mosquito. Brush (B) adds, eraser (E) removes,
   `[` `]` change the brush size, M hides the mask, Ctrl+Z undoes. Fix body and wings at "Fit", then zoom in (+) for
   legs and antennae, then zoom out to check. Photos marked ⚑ are doubtful drafts: look at them carefully.
4. **Save** with one of: *mask is right* (accepted), *needs a second look*, or *photo unusable*. The page goes to
   the next photo. Each save records the time spent and how many pixels you added and removed compared with the
   draft (this measures how good SAM 2 was).
5. You can stop any time: the photos are ordered so that any first part of the list is balanced. Aim for at least
   150 accepted.
6. **Hand over.** Click *Download finished masks* on the page (`mask_gold_set.zip`); notebook 05 (U-Net) will use it.

The rules shown on the page (what counts as mosquito) must stay the same for every photo.

## Progress tracking

The future annotation manifest must contain at least: `image_id`, `source_dataset`, `license`, `group_id`, `split`, `proposal_method`, `annotator_id`, `status`, `correction_started_at`, `correction_completed_at`, `review_status`, and `notes`. Do not put personal names in public reports without consent.

For progress, count only manifest rows marked `accepted` after a saved mask has been reopened and visually reviewed. Report completed/selected, remaining, needs-review, and unusable counts. Never fill these values with estimates.

## Status

Drafts, selection and the correction page are built and tested (`tests/test_mask_annotation.py`, notebook 04 smoke run on 4 real photos). No mask has been corrected yet.
