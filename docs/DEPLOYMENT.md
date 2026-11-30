# Putting MosquitoVision AI online: step by step

You will end with two addresses:

| Part | Where | Address looks like |
|---|---|---|
| **The AI and data (API)** | Hugging Face Space (free) | `https://YOUR-HF-NAME-mosquitovision-api.hf.space` |
| **The website** | Vercel (free) | `https://mosquitovision-ai.vercel.app` |

Why two places: Vercel hosts websites but cannot run PyTorch models (far too large for it). A Hugging Face Space
can. **Do them in this order:** 0 → 1 → 2 → 3 → 4 → 5 → 6. Total time: about 45 minutes, mostly waiting.

> Wherever you see `YOUR-HF-NAME`, write your Hugging Face username **in lower case**.
> Never paste a token into chat, a screenshot, a file in the repository, or a slide.

---

## Step 0 · Before you start (5 min)

1. The project works on your computer (`localhost:3000` shows the globe, the dashboard shows "Live data").
2. Everything is pushed to GitHub. In PowerShell:
   ```powershell
   cd "C:\Users\ayadr\OneDrive\Downloads\mosquitovision_platform (1)\mosquitovision_platform"
   git status --short
   ```
   If it lists files, commit and push them first (same commands as always), excluding `report/`, `main.pdf`,
   `presentation/` and `*.joblib`.
3. Check the trained models are in place (they are not on GitHub, they are uploaded in step 2):
   ```powershell
   python scripts/install_trained_models.py
   ```
   **You should see:** `classifier head installed; review threshold 0.737` and `U-Net installed: ...`.

---

## Step 1 · Hugging Face account and token (5 min)

1. Open **https://huggingface.co** → click **Sign Up** (top right).
2. Type your email and a password → **Next**. Choose a **Username** (short, no spaces, for example `aya-mv`), your
   full name → tick the terms → **Create Account**.
3. Open your mailbox → click the confirmation link from Hugging Face.
4. Back on huggingface.co: click your **round avatar** (top right) → **Settings**.
5. In the left menu click **Access Tokens** → **+ Create new token**.
6. At the top choose the tab **Write**. **Token name:** `mosquitovision-upload` → click **Create token**.
7. A token starting with `hf_` appears **once**. Click **Copy**. Keep this page open until step 2 is done.

---

## Step 2 · Upload the API to a Hugging Face Space (10 min + 15 min waiting)

1. In PowerShell, in the project folder:
   ```powershell
   python -m pip install huggingface_hub
   hf auth login
   ```
   (If `hf` is "not recognized": use `huggingface-cli login` instead.)
2. It asks **`Enter your token (input will not be visible):`** → **right-click** in the PowerShell window to paste
   (nothing appears, that is normal) → **Enter**.
3. It asks **`Add token as git credential? (Y/n)`** → type **`n`** → **Enter**.
   **You should see:** `Login successful`.
4. Upload (replace `YOUR-HF-NAME`):
   ```powershell
   python scripts/prepare_hf_space.py --upload YOUR-HF-NAME/mosquitovision-api
   ```
   **You should see:** `wrote ...build\hf_space (about 115 MB)`, upload progress bars, then
   `uploaded. Build log: https://huggingface.co/spaces/YOUR-HF-NAME/mosquitovision-api` and
   `API address for Vercel: https://YOUR-HF-NAME-mosquitovision-api.hf.space`. **Copy that API address.**
5. Open the build-log link. At the top you see a badge **Building** (blue). Click **Logs** → **Build** tab to watch.
   It installs PyTorch and downloads a model: **10–15 minutes**. Wait until the badge says **Running** (green).
6. Test it: open `https://YOUR-HF-NAME-mosquitovision-api.hf.space/api/health` in your browser.
   **You should see:** `{"status":"ok","detector_available":true,...,"public_mode":true}`.

**If the badge says "Build error":** click **Logs** → **Build**, scroll to the first red line, and send it to me.
**If it says "Runtime error":** click **Logs** → **Container**, copy the last 20 lines, and send them to me.

---

## Step 3 · Put the website on Vercel (10 min)

1. Open **https://vercel.com** → **Sign Up** → choose **Hobby** (free) → type your name → **Continue** →
   **Continue with GitHub** → sign in to GitHub → **Authorize Vercel**.
2. On the Vercel dashboard click **Add New…** (top right) → **Project**.
3. Under **Import Git Repository** find **MosquitoVision-AI** → click **Import**.
   *Not in the list?* Click **Adjust GitHub App Permissions** → **Only select repositories** → choose
   **MosquitoVision-AI** → **Save** → back on Vercel, click **Import**.
4. On **Configure Project**:
   - **Project Name:** `mosquitovision-ai` (this becomes your address).
   - **Framework Preset:** it shows **Next.js** by itself. Leave it.
   - **Root Directory:** click **Edit** → select the folder **frontend** → **Continue**. *(Important: without this the
     build fails.)*
   - Open **Environment Variables**: in **Key** type `NEXT_PUBLIC_API_URL`; in **Value** paste the API address from
     step 2 (`https://YOUR-HF-NAME-mosquitovision-api.hf.space`, **no slash at the end**) → click **Add**.
5. Click **Deploy**. Wait about 2–3 minutes. **You should see:** "Congratulations!" with a picture of your site.
6. Click **Continue to Dashboard**. Under **Domains** you see your address, for example
   `mosquitovision-ai.vercel.app`. **Copy it.**

The site opens, but the data does not load yet: the API does not know your website. That is step 4.

---

## Step 4 · Connect the website and the API (5 min)

1. Go to `https://huggingface.co/spaces/YOUR-HF-NAME/mosquitovision-api` → click **Settings** (top right of the Space).
2. Scroll to **Variables and secrets** → **New variable**:
   - **Name:** `MV_CORS_ORIGINS`
   - **Value:** `https://mosquitovision-ai.vercel.app` (your exact Vercel address, with `https://`, no slash at the end)
   - **Save**.
3. The Space restarts by itself (badge **Restarting**, then **Running**, about 2 minutes).

---

## Step 5 · Check that everything works (5 min)

Open your Vercel address and tick each line:

- [ ] **Globe page:** the globe turns and **orange dots** appear (they come from the API).
- [ ] **Dashboard:** the badge shows **Live data** and the sentence shows real numbers ("41 places are worth a visit").
- [ ] **Explore:** the street map shows cities; clicking a square opens its panel with **Recent weather**.
- [ ] **Analyse:** click a demo photo → **Analyse photo** → the five steps appear (a few seconds).
- [ ] **Results:** seven sections with figures.
- [ ] On your phone: the same address works.

**If the dashboard says "API not reachable":**
1. Open `https://YOUR-HF-NAME-mosquitovision-api.hf.space/api/health` directly. Not OK → the Space is asleep or
   broken: open the Space page and wait for **Running**.
2. OK → in Vercel: **Settings → Environment Variables** → check `NEXT_PUBLIC_API_URL` exactly (https, no slash). If
   you changed it: **Deployments** → the three dots **⋯** on the top deployment → **Redeploy**.
3. Still not → in the Space, check `MV_CORS_ORIGINS` is exactly your Vercel address.

---

## Step 6 · Optional: let experts and field teams sign in online (5 min)

Only when a **real** expert or team has agreed (see `docs/OUTREACH.md`).

1. Make a token on your computer: `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
2. In the Space → **Settings** → **Variables and secrets** → **New secret** (a *secret*, not a variable, so it stays
   hidden):
   - Name `MV_EXPERT_TOKENS`, value `{"dr-their-name":"THE-TOKEN"}` → **Save**.
   - For a field team: Name `MV_COORDINATOR_TOKENS`, value `{"team-name":"ANOTHER-TOKEN"}` → **Save**.
3. Send each person **their own token privately** (not in a group chat), with the site address.

**Important:** on the free Space, everything saved online (photos, field visits, expert decisions) is **deleted
whenever the Space restarts or sleeps**. For a real trial, run the platform on your own computer, where the data
stays, or ask your university for a server.

---

## Updating later

| You changed… | Do this |
|---|---|
| Website code (`frontend/`) | Commit and push to GitHub. Vercel rebuilds by itself (about 2 minutes). |
| Python code, models or results | Run `python scripts/prepare_hf_space.py --upload YOUR-HF-NAME/mosquitovision-api` again; wait for **Running**. |
| The API address | Change `NEXT_PUBLIC_API_URL` in Vercel, then **Redeploy** (the address is built into the website). |

---

## What to say when you share the link

> "This is a public research demo of MosquitoVision AI. You can explore the maps, the priority list and try the photo
> analysis with demo photos. Photos you upload are not shown to anyone else and are deleted regularly; no location
> is stored online. It is a student research prototype: it does not diagnose disease or predict outbreaks."

Free Spaces **sleep after about 48 hours without visitors**: before a presentation, open the API health link
once and wait until it answers (1–2 minutes).

## Licences to respect online

The detector, U-Net, Classifier V2 weights and demo photos derive from Mosquito Alert 2023 (CC BY-NC-SA 4.0): keep the
site **non-commercial** and keep the credits (About page and Space README). Ultralytics is AGPL-3.0: the source is
public on GitHub, which this requires for an online service. Map tiles: © OpenStreetMap contributors (light use only;
a heavily used site needs its own map provider).

## Not set up (needed before real field use)

User accounts, rate limiting, permanent storage with backups, and a privacy review.
