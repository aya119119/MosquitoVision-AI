# Copilot prompts - paste ONE at a time, in order

How to use: open Copilot Chat in VS Code (agent mode if you have it). Attach the context first by typing `#file:docs/SPEC.md`
and `#file:docs/API_CONTRACT.md` (Copilot also reads `.github/copilot-instructions.md` automatically).
After each prompt: run the code, run the tests, read what it wrote. Do not move on until the **Check** passes.
If Copilot invents something that contradicts the docs, say: "This contradicts docs/SPEC.md section X, fix it."

---
## Prompt 1 - Skeleton and health check
"Create the backend skeleton in `backend/`: `app/main.py` (FastAPI), `app/config.py`, `requirements.txt`, and a `GET /api/health`
that loads `MosquitoClassifier` from `core/mosquitovision` once at startup and returns the fields in docs/API_CONTRACT.md.
Add install instructions to README: `pip install -e core` then `pip install -r backend/requirements.txt`, run with
`uvicorn backend.app.main:app --reload`. Add a pytest for /api/health."
**Check:** `http://127.0.0.1:8000/api/health` shows classes + threshold; `http://127.0.0.1:8000/docs` opens.

## Prompt 2 - Database layer
"Implement `backend/app/database.py` using stdlib sqlite3 and `backend/schema.sql`: init_db(), create_observation(),
add_prediction(), add_review(), get_observation(), list_observations(filters), review_queue(), analytics_summary().
Parameterised SQL only. Write pytest tests with a temporary database, including: a review never changes ai_predictions."
**Check:** tests pass.

## Prompt 3 - Image quality module
"Add `core/mosquitovision/quality.py` with `assess_quality(pil_image, config)` returning blur (variance of the Laplacian on a
256x256 grayscale version), mean brightness, width, height, `ok` and a list of human-readable `reasons`.
Thresholds come from a `QualityConfig` dataclass (defaults: min side 100 px, min blur 30, brightness between 40 and 220;
mark these as placeholders to calibrate on real images). Use NumPy + Pillow (scipy only if already installed). Add tests with a blurry,
a dark, and a normal synthetic image."
**Check:** tests pass; try 3 real photos (sharp, blurred, dark) and look at the numbers.

## Prompt 4 - The observation pipeline
"Implement `POST /api/observations` exactly as in docs/API_CONTRACT.md and the decision logic in docs/SPEC.md:
validate upload, assess quality, run `MosquitoClassifier.predict`, compute entropy from the probabilities, decide status,
store everything, return the response. Round coordinates to 2 decimals and store them only with consent.
Add tests with a small generated image."
**Check:** in `/docs`, upload a real mosquito photo; the JSON matches the contract; the row exists in SQLite.

## Prompt 5 - Map data and demo seed
"Implement `GET /api/map/geojson` and `backend/seed_demo.py` (`--city-lat --city-lon --count 60 --clear`). Seeded rows have
source='simulated_demo', no image, a mix of genera/statuses, dates over the last 12 weeks, positions scattered within ~5 km.
The GeoJSON must include `source` so the UI can label simulated points."
**Check:** run the seed, open `/api/map/geojson`, see ~60 features; run with `--clear`, they disappear.

## Prompt 6 - Frontend with the Stitch design
"Using the exported design in `frontend/design/` (and its DESIGN.md for colours/typography), build static pages in `frontend/`:
index (overview), identify, map, review, about. Plain HTML + Tailwind + vanilla JS, served by FastAPI at `/`.
The map page follows docs/SPEC.md 'The map' exactly (Leaflet, colours, rings, simulated label, filters, legend, counter).
Identify page posts to /api/observations and renders the result card. Show the scientific-boundaries footer on every page."
**Check:** upload a photo in the browser; a pin appears on the map after saving with a location.

## Prompt 7 - Expert review
"Implement GET /api/review-queue and POST /api/observations/{id}/review with the validation rules from the contract, and the review page:
image, AI prediction, probabilities, entropy, buttons Confirm / Correct / Unidentifiable, optional note.
After review, the map marker shows the expert label and a verified ring."
**Check:** review one observation; the AI prediction is still visible in its detail record.

## Prompt 8 - Analytics and model card
"Implement GET /api/analytics/summary and GET /api/model-card, and fill the Overview and About pages: totals, genus bar chart,
weekly counts (simple Chart.js), and model-card numbers from `model_card.json`. Never mix simulated and real counts silently:
add a toggle."
**Check:** numbers on the Overview page match a manual SQL count.

---
## When something breaks
Paste the full error message, the file name, and the prompt you ran into Copilot Chat, and ask: "Explain the cause in simple terms, then fix it."
