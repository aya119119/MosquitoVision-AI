# Local web application

## Architecture

- `frontend/`: Next.js App Router, React, TypeScript, and Tailwind CSS.
- `app/backend/`: FastAPI service that invokes the existing frozen V1 classifier and persists local records.
- `data/mosquitovision.sqlite3`: local SQLite store. AI predictions are stored separately from append-only expert decisions.
- `data/uploads/`: UUID-named local images. Original client filenames are not used as storage paths.

Pages and what to click: see `docs/USER_GUIDE.md`. The globe, Explore map and Results page read real result files and live NASA POWER weather; when a file is missing they say so instead of simulating results.

## Local development

From the project root, install the Python requirements and package, then start:

```powershell
Copy-Item .env.example .env
python -m uvicorn app.backend.main:app --reload --env-file .env
```

The API listens on `http://127.0.0.1:8000`; its OpenAPI page is at `/docs`.

In another terminal:

```powershell
Set-Location frontend
Copy-Item .env.example .env.local
npm install
npm run dev
```

Use Node.js 20 or later. The Next.js app defaults to the local API URL `http://127.0.0.1:8000`; set `NEXT_PUBLIC_API_URL` in `.env.local` to override it.

## Expert verification

The portal has no seeded reviewers. Configure actual expert IDs and independently generated bearer tokens in the FastAPI process environment as a JSON object:

```text
MV_EXPERT_TOKENS={"researcher-id":"long-random-secret"}
```

Generate a secret locally, for example with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Keep it out of Git and out of the frontend environment. The browser stores a token only in `sessionStorage`. API access to the queue and decision endpoints requires a configured token.

Decisions are `approved`, `corrected`, or `rejected`. Approval records the AI label; correction requires a genus label; rejection has no verified label. Comments and the configured expert ID are recorded with each decision. New decisions append to history and never overwrite the AI prediction.

For safe real-world expert participation, public deployment still needs an institutional identity provider, HTTPS, rate limiting, database backups, access-controlled image delivery, retention policy, and a privacy review. The current bearer-token setup is for local development, not public internet deployment.

## Upload and location handling

The local API accepts only JPEG, PNG, or WebP images, up to 5 MB and 20 megapixels. It verifies the file contents with Pillow, stores the image under a random UUID, and does not retain the client filename. Coordinates are optional; the API rejects coordinates without explicit consent and rounds consented coordinates to two decimals.

The API has permissive local read access to saved observations and images. Do not expose it on a public interface. Public deployment must add user authentication/authorization and private media storage before accepting uploads.

## Deployment boundary

No deployment has been performed or authorized.

The frontend is structured for a future Vercel build. A deployed frontend needs `NEXT_PUBLIC_API_URL` pointed at the independently hosted FastAPI API, plus a matching CORS allowlist. The Python service must be deployed separately with:

- A supported Python runtime and the pinned project dependencies.
- The correct Baseline V1 weights and an explicit model/license inventory.
- Persistent, access-controlled storage for SQLite (or a migrated managed database) and uploaded files.
- Secret management for expert credentials and any future GBIF account credentials.
- HTTPS, authentication, backup/retention, request-size limits, monitoring, and a production privacy/security review.
- A documented commercial-use decision: any model trained on Mosquito Alert data remains non-commercial under CC BY-NC-SA 4.0.
