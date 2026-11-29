# Putting MosquitoVision AI online

The project has two parts, and they are hosted in two places:

| Part | Host | Why |
|---|---|---|
| Website (`frontend/`, Next.js) | **Vercel** (free) | Made for Next.js |
| AI API (`app/backend/`, FastAPI + PyTorch models) | **Hugging Face Space** (free CPU, Docker) | Vercel cannot run PyTorch models (far above its size limits); a Space has 16 GB of memory |

Both need an account (sign-up is free). Do the API first, because the website needs its address.

## Part 1: the API on Hugging Face

1. Sign in at https://huggingface.co. Create an access token: avatar → **Settings → Access Tokens → Create new
   token**, type **Write**. Do not paste it into any file or chat.
2. On your computer, in the project folder:
   ```powershell
   python -m pip install huggingface_hub
   hf auth login                  # paste the token when asked (older versions: huggingface-cli login)
   python scripts/install_trained_models.py
   python scripts/prepare_hf_space.py --upload YOUR-HF-NAME/mosquitovision-api
   ```
   This copies only what the API needs (about 115 MB: code, five models, result files) and uploads it.
3. Open `https://huggingface.co/spaces/YOUR-HF-NAME/mosquitovision-api`. The first build takes about 10–15 minutes
   (status **Building**, then **Running**).
4. Check it: `https://YOUR-HF-NAME-mosquitovision-api.hf.space/api/health` must show `"status":"ok"`.
   (The address is your name and the Space name joined by `-`, in lower case; the upload script prints it.)

## Part 2: the website on Vercel

1. Commit and push the project to GitHub (the commands are at the end).
2. At https://vercel.com, **Add New → Project → Import** the `MosquitoVision-AI` repository.
3. **Root Directory**: click Edit and choose `frontend`. Framework: Next.js (detected).
4. **Environment Variables**: add
   `NEXT_PUBLIC_API_URL` = `https://YOUR-HF-NAME-mosquitovision-api.hf.space` (no slash at the end).
5. Click **Deploy**. You get an address such as `https://mosquitovision-ai.vercel.app`.

## Part 3: connect them

The API only answers websites it knows (CORS).

1. In the Space: **Settings → Variables and secrets → New variable**:
   `MV_CORS_ORIGINS` = `https://mosquitovision-ai.vercel.app` (your exact Vercel address).
2. The Space restarts by itself. Open your Vercel address: the globe, map, analysis and results should all work.

Vercel also creates preview addresses for each push. To allow one, add it to `MV_CORS_ORIGINS`, separated by a comma.

## What changes online (public mode)

The Space runs with `MV_PUBLIC_MODE=1`:

- Visitors' photos are analysed and shown to the person who uploaded them, but **never listed** to anyone else.
- **No location** can be stored.
- Uploads live in temporary storage and are **deleted when the Space restarts** (free Spaces also sleep after
  about 48 hours without visitors; the first visit then takes a minute or two to wake it).
- The expert portal shows nothing until you add `MV_EXPERT_TOKENS` as a **secret** in the Space settings
  (`{"expert-id":"long-random-token"}`), and only then for real experts.

## Updating later

- Code or results changed: run `python scripts/prepare_hf_space.py --upload YOUR-HF-NAME/mosquitovision-api` again,
  and push to GitHub (Vercel redeploys by itself).
- Changing `NEXT_PUBLIC_API_URL` requires a **Redeploy** in Vercel (the value is built into the website).

## Licences to respect online

The detector, U-Net, Classifier V2 weights and the demo photos derive from Mosquito Alert 2023 (CC BY-NC-SA 4.0):
keep the site non-commercial and keep the credits (About page and Space README). Ultralytics is AGPL-3.0: the
source is public on GitHub, which this requires for a network service.

## Not set up (would be needed for real field use)

User accounts, rate limiting, permanent storage with backups, and a privacy review. The public demo is for showing
the research, not for collecting surveillance data.
