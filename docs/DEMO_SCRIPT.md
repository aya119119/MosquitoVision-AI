# MosquitoVision AI: demo script (about 10 minutes)

Clicks are in **bold**. *Italic lines* are what to say, in your own words. Numbers below are the real ones from the
project's data (records up to 2025); if you re-run anything, check them on the Results page first.

---

## Before the audience arrives (10 minutes)

1. **Use a separate demo database** so test records never mix with real ones. In `.env` add:
   `MV_DATABASE_PATH=data/demo.sqlite3`. (Delete that file after the demo to start clean next time.)
2. Check `.env` has your two tokens: `MV_COORDINATOR_TOKENS` and `MV_EXPERT_TOKENS`. Keep them in a text file you can
   copy from, **not visible on the projected screen**.
3. Window 1: `python -m uvicorn app.backend.main:app --env-file .env` → wait for "Uvicorn running".
4. Window 2: `cd frontend` then `npm run dev`.
5. Check the internet works (street maps and live weather need it).
6. In the browser, open once each so they load fast later: `localhost:3000`, `/dashboard`, `/explore`,
   `/analyse` (analyse one demo photo now: the first analysis loads the models, about a minute),
   `/investigations`, `/predictions`, `/results`. Then delete that warm-up record by restarting with a fresh
   `data/demo.sqlite3`, or simply keep it as "an earlier photo".
7. Zoom the browser to 100 % or 110 %, full screen (F11).

**If the internet fails:** everything works except the street map background and live weather; say so and carry on.

---

## 1. The problem (globe page, `localhost:3000`) · 1 min

*"Mosquitoes that carry dengue, chikungunya and Zika are spreading in the Mediterranean. The Asian tiger mosquito,
Aedes albopictus, was first found in Morocco in Rabat in 2015. Health services cannot inspect everywhere, so the real
question is: where should they look next, and how sure can we be about what we find?"*

- Let the globe turn for a few seconds. Point at the **orange dots**.

*"Each orange dot is a place where a mosquito was recorded in the global biodiversity database GBIF between 2000
and 2025: 47,000 records after quality checks. Notice how unevenly they are spread: many in Spain and France, very
few in North Africa."*

- **Click Morocco on the globe** (or the **Morocco** button under "Fly to"). The camera flies in and opens the map.

## 2. Understand: where we know nothing (Explore map) · 2 min

- The map shows Morocco with real cities. Click the layer button **How well surveyed**.

*"Hatched squares mean no mosquito record of any kind. In Morocco that is 169 of 219 squares of about 50 km. This
is the most important point of the project: no record does not mean no mosquitoes. It means nobody looked, or
nobody reported."*

- Click **Where to look next**. Zoom in towards **Tangier** (top of Morocco). Hover the orange square there.

*"The system ranks every place by how much evidence there is close by. In Morocco only one square is high priority
for Aedes: Tangier. Why? Click it."*

- **Click the Tangier square.** The panel opens on the right. Read the reasons aloud:

*"Aedes was recorded in 4 of the 8 neighbouring squares, recently, just across the Strait of Gibraltar in Spain, while
in Tangier itself there are only old records. That is exactly the kind of place where a field team could find the
mosquito next."*

- Scroll the panel to **Recent weather** and **Why might this area be suitable…**

*"This is live NASA weather for the last 7 and 30 days, compared with what is usual for this month. The text explains
it in plain words, and every sentence is labelled: weather data, climate normal, model estimate or general knowledge.
We never present an estimate as an observation."*

## 3. Anticipate: is the ranking any good? (one sentence each, keep it short) · 1 min

- Go to **Dashboard**.

*"We tested the ranking honestly, on the past: we ranked places using only records up to 2020, then checked where
Aedes was first reported in 2021 to 2023. The top 10 % of places held 48 % of those new reports, against 10 % by
chance. We also report what did NOT work: adding a 'little surveyed' indicator made it worse, and a weather model
added nothing measurable. Both were tested with rules fixed in advance."*

- Point at the four numbers at the top and the **Where to look next** list with the small map.

## 4. Act: plan and record a field visit (Investigations) · 3 min

- In the dashboard list, or on the map panel, click **Plan visit** (for the Tangier square: Explore → Tangier →
  **Plan a field visit here**).
- Paste the **coordinator token** (screen not shared, or covered) → **Sign in** → **Plan investigation**.

*"A coordinator plans the visit. The system stores why this place was chosen and its rank at that moment."*

- Open the investigation → **Mark in progress**.
- In **Record a field finding**: visit date = today, outcome **Mosquitoes found**, genus **Aedes**, sites inspected
  **6**, method **larval dipping**, optionally attach a photo → **Save finding**.

*"The field team records what they actually saw. A photo can be attached: it goes through the AI pipeline, but the
AI answer alone is never counted as evidence."*

- **Mark completed** → **Mark awaiting verification**.
- Show that the coordinator cannot verify: type a note, click **Expert: verified** → the page refuses
  ("Only an expert…").

*"Only an expert can confirm. Every step is kept with who did it and when: the history can never be overwritten."*

- **Forget token** → paste the **expert token** → **Sign in** → open the investigation → write a note
  ("Larvae examined: Aedes albopictus") → **Expert: verified**.
- Go back to **Explore** → click Tangier again: it now shows as **Recently recorded (monitor)**.

*"Once an expert verifies it, the evidence flows back into the map, and the priorities update. If they had found
nothing, the system would record 'surveyed, none found', never 'absent'."*

> Say clearly: *"This finding is a demonstration in a test database, not a real field visit."*

## 5. See: the AI on a photo (Analyse) · 2 min

- Go to **Analyse** → click the demo photo **Labelled Culex**.
- Tick **Add where the photo was taken** → the small map appears → **click near Tangier** (or use your own phone
  photo: if it has GPS, the location fills itself).
- **Analyse photo.** Walk through the five steps:

1. *"The detector finds the mosquito (green box)."*
2. *"U-Net draws its outline."*
3. *"Classifier V2 names the genus from the crop: here Culex. The original model, trained on another dataset, says
   Anopheles, which is wrong. We show that rather than hide it: our audit found that model had learnt backgrounds,
   not mosquitoes."*
4. *"Grad-CAM shows where the classifier looked. Warm colour on the mosquito is reassuring; on the background it
   would be a warning sign."* (Check the picture before you say which one it is.)
5. *"There is no morphology output, because no expert-labelled traits exist yet. We say so."*

*"If the classifier is unsure, the photo is flagged for an expert first. AI suggests; experts confirm."*

## 6. Optional extras (only if time allows) · 1 min

- **Suitability maps** → **Play the year**: *"how similar the weather is to where Aedes was recorded, month by month;
  peaks in October. A pattern, not a forecast, and it did not improve the ranking."*
- **Results**: *"every number shown today, with its warnings and source file."*

## 7. Close · 30 s

*"MosquitoVision turns scattered observations into three things a health service can use: where we know nothing,
where to look next and why, and a verified record of what was found. It is honest about its limits: priorities are
regional, about 50 km; records follow observers; and no real expert has validated it yet. That is the next step:
I am contacting the Medical Entomology Laboratory of the Institut National d'Hygiène and municipal hygiene offices to
test it with real experts and a real field team."*

---

## Likely questions and short answers

| Question | Answer |
|---|---|
| Does it predict outbreaks? | No. It ranks where surveillance would be most informative. No disease or risk prediction. |
| Why is Tangier high priority? | Recent Aedes records in 4 of its 8 neighbouring squares (Spain), only old records in Tangier itself. |
| How accurate is the classifier? | About 96 % on its own dataset's test photos, about 46 % on another dataset, weak on Anopheles (38 % recall, 13 photos). That gap is why experts confirm. |
| Why not use the weather model in the ranking? | We tested it on 2021–2023 with a rule fixed in advance: no measurable gain (−0.005, interval includes zero). |
| What about places with no data? | Shown as "no information", never as "safe". That blind spot is itself a result. |
| Is personal data protected? | Locations are optional, rounded to about 1 km; online, nobody else can list visitors' photos. |
| What is next? | Real expert validation, a field trial with a hygiene office, and citizen reporting to fill the blind spots. |
