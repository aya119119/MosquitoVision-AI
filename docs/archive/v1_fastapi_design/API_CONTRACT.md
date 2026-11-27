# API contract (FastAPI, JSON). Base path: /api

## GET /api/health
`{"status":"ok","model_version":"...","classes":["Aedes","Anopheles","Culex"],"threshold":0.xx}`

## POST /api/observations   (multipart/form-data)
Fields: `image` (file, required), `latitude` (float, optional), `longitude` (float, optional), `consent_location` (bool, default false).
Rules: validate type + size (5 MB) + that Pillow can open it. Coordinates are stored only if `consent_location` is true,
rounded to 2 decimals. Pipeline: quality check -> CNN -> entropy -> decision logic (docs/SPEC.md) -> save -> return.
Response 201:
```json
{
  "observation_id": 12,
  "status": "needs_review",
  "quality": {"ok": true, "blur": 143.2, "brightness": 118.4, "width": 1024, "height": 768, "reasons": []},
  "prediction": {
    "label": "Aedes", "confidence": 0.71, "certain": false, "entropy": 0.82,
    "probabilities": {"Aedes": 0.71, "Anopheles": 0.2, "Culex": 0.09},
    "threshold": 0.8, "model_version": "exp2_improved",
    "message": "Uncertain prediction - expert verification recommended.",
    "context": "...", "disclaimer": "..."
  },
  "location": {"latitude": 34.03, "longitude": -5.0, "approximate": true}
}
```
If quality is bad: status `retake_requested`, `prediction` is null, `quality.reasons` explains why (e.g. "too blurry").
(All numbers above are illustrative.)

## GET /api/observations
Query: `genus`, `status`, `date_from`, `date_to`, `include_simulated` (default true), `limit`, `offset`.
Returns a list of observation summaries (id, observed_at, status, predicted label, confidence, expert_label, lat/lon, source).

## GET /api/observations/{id}
Full record: observation + latest AI prediction + all expert reviews.

## GET /api/map/geojson
Same filters as above. Returns a GeoJSON FeatureCollection; one Feature per observation WITH coordinates:
`properties`: id, display_label (expert label if reviewed else predicted), predicted_label, confidence, status, verified (bool),
source, observed_at, thumbnail_url (null for simulated). `geometry`: Point [longitude, latitude].

## GET /api/review-queue
Observations with status `needs_review` (oldest first), plus `pending_verification` with confidence below a configurable
`review_below` value. Include prediction + entropy.

## POST /api/observations/{id}/review
Body: `{"decision":"verified|corrected|unidentifiable","expert_label":"Aedes|Anopheles|Culex|null","notes":"..."}`
Rules: `corrected` requires `expert_label` different from the prediction; `unidentifiable` requires null label.
Updates `observations.status`. NEVER modifies `ai_predictions`.

## GET /api/analytics/summary
`{"total":..., "by_status":{...}, "by_genus":{...}, "weekly":[{"week":"2026-W46","count":..}], "verified":..., "pending_review":...,
"simulated_count":...}` - counts must be split so simulated and real data are never mixed silently (include `include_simulated` filter).

## GET /api/model-card
Returns the content of `model_card.json`.

## GET /uploads/{filename}
Serves stored images (read-only static route).
