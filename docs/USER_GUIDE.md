# MosquitoVision AI: user guide

## Start it (two PowerShell windows)

**Window 1: the Python API** (models, data, weather)
```powershell
cd "C:\Users\ayadr\OneDrive\Downloads\mosquitovision_platform (1)\mosquitovision_platform"
python -m uvicorn app.backend.main:app --env-file .env
```
Wait for `Uvicorn running on http://127.0.0.1:8000`.

**Window 2: the website**
```powershell
cd "C:\Users\ayadr\OneDrive\Downloads\mosquitovision_platform (1)\mosquitovision_platform\frontend"
npm run dev
```
Open **http://localhost:3000** in your browser. Stop either window with Ctrl+C.

The weather panel needs an internet connection (NASA POWER). Everything else runs offline.

## Pages and what to click

| Page | What you can do |
|---|---|
| **Globe** (`/`, the start page) | Drag to turn the Earth, scroll or +/− to zoom. Orange points are places with GBIF mosquito records. Click Morocco, Algeria, Tunisia, Spain, Portugal, France or Italy (on the globe or with the **Fly to** buttons): the camera flies in and opens the map. **Skip to dashboard** goes straight in. |
| **Explore** | The main map. Layers **Surveillance priority** and **Surveillance coverage** (hatched = no information, which is not absence). Clicking a place shows its priority, reasons, field visits and a "Plan a field visit here" button. Choose a **genus** and a **month**, then a layer: **Suitability estimate**, **Model uncertainty**, **Historical GBIF records** or **Possible surveillance gaps**. Drag to move, scroll or +/− to zoom, **All** to zoom out, country buttons to jump. **Click any square** to open its panel (below). |
| Explore panel | For the clicked 0.5° cell: the model's score and its 12-month pattern, whether the model passed its checks, **"Why might this area be suitable?"**, GBIF records, and the last 7 and 30 days of weather compared with the usual values for the month. |
| **Analyse** | Drop a photo or click **Browse files**, or click one of the three **demo photos**. Click **Analyse photo** (the first analysis takes about a minute while the models load). You get, step by step: 1 the detector's box, 2 the U-Net outline of the mosquito, 3 the genus from Classifier V2 (on the crop, with an *uncertain - review* flag) and from Baseline V1, 4 a Grad-CAM heatmap, 5 a note that morphology outputs are not available. For a demo, the photo's real label is shown next to both answers. |
| **Dashboard** | Starts with **Where to look next**: the top 10 places for the chosen genus, why, and how well this ranking anticipated past first reports. "Plan a field visit" next to each place. Then shortcuts, counts and recent AI observations. |
| **Investigations** | Sign in with a coordinator or expert token. Plan a visit, mark it in progress, record findings (optionally with a photo), mark it completed and send it for verification. An expert verifies, rejects or asks for more evidence, always with a written reason. The counts at the top show what happened. |
| **Results** | Every measured number of the project, each with its warnings and source file. |
| **Expert portal** | For configured experts only (token in `MV_EXPERT_TOKENS`): approve, correct or reject AI predictions. |
| **Masks** | Mask correction tool (needs `MV_ANNOTATOR_TOKEN`). |
| **Suitability maps** | The older full-area map with the validation table per genus. |
| **About & licences** | Limitations and data licences. |

## Reading the labels

Every piece of information on the Explore page carries one of these labels:

| Label | Meaning |
|---|---|
| Historical record | GBIF occurrence records 2000–2025. No record does **not** mean absent. |
| AI visual observation | A photo analysed by the models, not verified. |
| Expert-validated | An expert approved or corrected the AI answer (none exist yet). |
| Weather data | NASA POWER daily estimates for a ~50 km cell, a few days behind. |
| Climate normal | NASA POWER long-term monthly average (2001–2025). |
| Weather forecast | **Not connected.** Nothing predicts the coming days. |
| Suitability estimate | Model output: how much a place's weather resembles recorded places. Not presence or risk. |
| General knowledge | Textbook mosquito ecology, not a measurement. |

**Possible surveillance gaps** are cells in the top 20 % of Aedes suitability for the month, with no Aedes record and no
extrapolation. They are places where looking could be informative, not predicted outbreaks. The layer is shown only
for Aedes, the one model that passed its checks.

## Installing the trained models (once, after unzipping notebook results)

```powershell
python scripts/install_trained_models.py
```
It copies the U-Net from `reports/visual_evaluation/segmentation_v1/` and converts Classifier V2 from
`reports/visual_evaluation/classifier_v2/` into `models/`. The ConvNeXt backbone (about 110 MB) is downloaded by
torchvision on the first analysis. Restart the API afterwards. Set `MV_SECOND_STAGE=0` to switch the second stage off.

## Rebuilding the static map and demo files

```powershell
python scripts/build_dashboard_assets.py
```
It writes `frontend/public/geo/` (Natural Earth, public domain) and `frontend/public/demo/` (three Mosquito Alert 2023
test photos, CC BY-NC-SA 4.0, see `ATTRIBUTION.txt`).
