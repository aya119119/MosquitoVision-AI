# MosquitoVision: demo script (about 8 minutes)

**The story in one sentence:** *"Health teams can't check everywhere for disease-carrying mosquitoes. MosquitoVision
tells them where to look, when to look, and keeps a confirmed record of what they find."*

The demo follows one problem from start to finish: **the problem → where → when → go and confirm → proof it works.**

---

## Before you present (10 minutes, without the audience)

| Do this | Why |
|---|---|
| In `.env`, set `MV_DATABASE_PATH=data/demo.sqlite3` | The demo starts with a clean database. |
| In your own terminal: `python scripts/show_demo_tokens.py` | Prints your two tokens. Keep them in a text file **on your laptop, not on the projected screen**. |
| Window 1: `python -m uvicorn app.backend.main:app --env-file .env` | Starts the data service. Wait for "Uvicorn running". |
| Window 2: `cd frontend` then `npm run dev` | Starts the website. |
| Open `localhost:3000/plan?country=MA` once | Loads the maps and the weather, so the demo is fast. |
| Browser full screen (**F11**), zoom 100 % | Easier to read. |

**Tokens:** the **coordinator token** (`field-team-1`) is for the team leader; the **expert token** (`expert-1`) is for
the expert. Paste only the long code: no quotes, no spaces.

---

## 1 · The problem · 1 min

| Click | You see | You say |
|---|---|---|
| Open `localhost:3000` | The green globe with orange dots | *"Aedes mosquitoes, like the tiger mosquito, carry dengue, Zika and chikungunya. Each orange dot is a place where mosquitoes were recorded."* |
| Point at North Africa | Very few dots in Morocco | *"Look at Morocco: almost nothing. Not because there are no mosquitoes, but because nobody looked. The tiger mosquito has been in Rabat since 2015."* |
| Click **See the plan for Morocco** | The Action plan page, dark header, three numbers | *"Health teams can't check everywhere. So the question is: where and when should they look?"* |
| Point at the three numbers | "169 of 219 areas never checked", "1 area to check first · Tangier area", "best months" | *"169 of Morocco's 219 areas have never been checked. The plan gives one clear answer: start with Tangier, in the summer months."* |

---

## 2 · Where to look · 1.5 min

| Click | You see | You say |
|---|---|---|
| Scroll to **Step 1 · Where to look** | Map of Morocco: grey stripes almost everywhere, one orange square in the north | *"Each square is about 50 km. Grey stripes: never checked. Orange: check first."* |
| Point at the **Check first** card: Tangier area | "Found recently in 4 of the 8 neighbouring areas, but here the last record is from 2018" | *"Why Tangier? The mosquito was found recently all around it, just across the sea in Spain, but Tangier itself has no recent check. A visit there can catch it early."* |

---

## 3 · When to look · 1.5 min

| Click | You see | You say |
|---|---|---|
| Scroll to **Step 2 · When to look · Tangier area** | 12 bars, three in orange | *"This is how favourable the weather is for these mosquitoes in Tangier, month by month, from ten years of NASA climate data."* |
| Point at the orange bars | "Best months to look: July, August, September" | *"So a visit gives the best chance of finding them in summer."* |
| Point at **Next 3 months** | e.g. "A quiet period. Conditions become favourable again from April: prepare visits before then." | *"And it tells the team what's coming, so they can prepare."* |
| Point at **Right now** | Last 30 days temperature vs usual | *"This is the real weather of the last 30 days, compared with normal for this month."* |

---

## 4 · Go, record, confirm · 3 min

| Click | You see | You say |
|---|---|---|
| Scroll to **Step 3** → click **Plan a visit · Tangier area** | The **Field visits** page with a sign-in box | *"The team leader plans the visit."* |
| Paste the **coordinator token** → **Sign in** → **Plan investigation** | "Investigation planned"; it appears in the list | *"The visit is planned, and the reason Tangier was chosen is saved with it."* |
| Open the visit → **Mark in progress** | The form "Record a field finding" | *"The team goes there."* |
| Fill: today's date · **Mosquitoes found** · genus **Aedes** · sites **6** · method **larval dipping** → **Save finding** | The finding appears under "Field findings" | *"They record what they found."* |
| **Mark completed** → **Mark awaiting verification** | Expert buttons appear | *"Now an expert confirms it."* |
| **Forget token** → paste the **expert token** → **Sign in** → open the visit → note *"Larvae checked: Aedes albopictus"* → **Expert: verified** | Status **Verified**; history shows every step with names | *"The expert confirms. Every step is saved: who, when and why."* |
| Top menu **Plan** | Tangier has moved to **Keep watching**; "1 confirmed finding" | *"The plan updates by itself. Tangier is now a confirmed place to monitor."* |

---

## 5 · Proof it works · 1 min

| Click | You see | You say |
|---|---|---|
| Scroll to **Step 4 · Does it work?** | Two bars: 48% and 10% | *"We tested it on the past. We gave it only the data up to 2020 and checked where these mosquitoes were first found in 2021 to 2023."* |
| Point at the bars | "Checking only the top 10% of places would have found 48% of the new places" | *"Checking only the top 10% of places would have found almost half of them. Picking places at random finds 10%. That's almost five times better."* |

---

## 6 · Closing · 30 s

*"MosquitoVision turns scattered records into a clear plan: where to look, when to look, and a confirmed record of
what is found, so health teams catch mosquitoes early with the resources they have. My next step is to present it to
the Institut National d'Hygiène and a municipal hygiene office. Thank you."*

---

## If someone asks about photos (optional, 1 min)

Top menu **More → Photo check** → click the demo photo **Labelled Culex** → **Analyse photo**.
*"A citizen or a team member can also send a photo. The system finds the mosquito, outlines it and suggests its type;
an expert confirms it in the Expert portal, like the field findings."*

---

## If something goes wrong

| Problem | What to do |
|---|---|
| "The data service is not running" | Window 1 stopped. Restart: `python -m uvicorn app.backend.main:app --env-file .env`, then refresh. |
| "Wrong or missing token" | Click **Forget token** and paste the right one (no quotes, no spaces). |
| Map background is grey | Internet is down; the squares still show. Continue. |
| "Loading this month's weather" stays | The NASA weather needs internet; skip that box. |
| You want to restart the demo from zero | Stop the API, delete `data/demo.sqlite3`, start the API again. |
| After the demo | Put `MV_DATABASE_PATH=data/mosquitovision.sqlite3` back in `.env`. |

## Questions people often ask

| Question | Simple answer |
|---|---|
| Why Tangier? | These mosquitoes were found recently in 4 of the 8 areas around it, while Tangier itself has no recent check. |
| How do you know the best months? | From ten years of NASA climate data and the months when these mosquitoes are recorded across the region. |
| Does it work? | Tested on the past: the top 10% of places held 48% of the new places, against 10% at random. |
| What about places with no data? | They are shown as "never checked", so nobody mistakes them for "safe". |
| Who confirms a finding? | Only an expert. Every step is saved with who, when and why. |
| What's next? | Working with the Institut National d'Hygiène and a field team in Morocco. |
