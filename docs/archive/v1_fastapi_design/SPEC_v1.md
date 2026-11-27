# MosquitoVision Platform - Specification (version 1)

## Goal
Turn the trained mosquito-genus CNN into a small surveillance-support platform:
**photo -> quality check -> CNN + uncertainty -> saved observation -> map + dashboard + expert review.**

## Out of scope for version 1 (future work)
YOLO breeding-site detection, water segmentation, anomaly detection, GBIF layer, retraining pipeline, user accounts.

## Scientific boundaries (must appear in the UI footer / About page)
- Genus-level identification only. Not species, not pathogen detection.
- A prediction is not a confirmed identification; experts verify uncertain cases.
- The training dataset is not Moroccan; performance on local photos is untested.
- More reports in an area do NOT mean more mosquitoes (reporting effort differs).
- Surveillance-support prototype, not a disease-prediction tool.

## User flows
**Reporter:** upload photo (optionally approximate location, with consent) -> sees genus, confidence, quality result,
message, public-health context, status "pending verification".
**Expert:** opens review queue -> sees image, AI prediction, probabilities, entropy -> confirms / corrects /
marks unidentifiable (with optional note). Original AI prediction stays stored.

## Decision logic (in this order)
1. Image quality bad (blur / brightness / resolution) -> status `retake_requested`, no genus shown, ask for another photo.
2. Else if `certain` is False (confidence < threshold) -> status `needs_review`, show "Uncertain prediction - expert verification recommended".
3. Else -> status `pending_verification`, show predicted genus as "model-suggested".
Entropy `H = -sum(p_i * ln p_i)` (max = ln 3 = 1.0986) is stored for every prediction and shown to experts.
Quality thresholds live in a config file; start with sensible defaults and calibrate later on real images.

## Pages (frontend)
1. **Overview:** totals (observations, verified, pending, needs review), genus distribution, weekly counts.
2. **Identify:** upload + result card (genus, confidence bar for 3 classes, quality, message, context, disclaimer).
3. **Map:** see below.
4. **Expert review:** queue + review form.
5. **About / Model card:** accuracy, per-class recall, parameters, threshold, limitations (from `model_card.json`).

## The map (page 3)
- Leaflet + OpenStreetMap tiles, centred on the user's chosen city (configurable in `frontend/config.js`).
- One marker per observation that has coordinates. Colour by *predicted* genus:
  Aedes `#E67E22` (orange), Anopheles `#2E8B57` (green), Culex `#7D3C98` (purple). Uncertain / needs review: grey `#7F8C8D`.
- Verified observations get a thick white ring; pending ones have no ring. Corrected-by-expert use the expert label colour.
- Simulated records: dashed marker outline + "SIMULATED DEMO DATA" in the popup and a legend entry.
- Popup: thumbnail, predicted genus + confidence, date, status, "model-suggested, unverified" when not verified.
- Filters: genus, status, date range, "hide simulated". Counter "N observations shown".
- Optional layer: grid-cell counts (0.01 deg cells) labelled "reports per cell (reporting concentration, not density)".
- Data comes from `GET /api/map/geojson` (see API_CONTRACT.md).

## Demo data
`backend/seed_demo.py` creates ~60 clearly labelled simulated observations (`source='simulated_demo'`) around the
configured city, with no image files, so the map looks alive in a presentation. It must be removable with one flag (`--clear`).
During the live demo, real uploads from the audience are added with `source='user'`.

## Definition of done (version 1)
- Upload a photo and see the result in the browser; record saved in SQLite.
- Map shows real + simulated points distinctly, filters work.
- Expert can review; original AI prediction preserved.
- Tests pass; README explains how to run in 3 commands.
