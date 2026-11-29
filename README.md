# MosquitoVision AI

**A research prototype for integrated visual and environmental intelligence in mosquito surveillance.**

The roadmap connects four engines:

- **Visual intelligence:** detection, segmentation, taxonomy, reliability, and explainability.
- **Environmental intelligence:** GBIF occurrence records and NASA POWER climate data.
- **Predictive intelligence:** relative environmental suitability, not confirmed presence.
- **Geospatial decision support:** maps and coverage-aware monitoring.

The local dashboard uses **Next.js, React, TypeScript, and Tailwind CSS** with a separate **FastAPI** service. It is not a Streamlit application. The dashboard currently supports local Baseline V1 image analysis and an expert-verification workflow. Other pages intentionally show empty states until real audited data and model outputs exist.

This application does not diagnose disease, detect infection, establish mosquito presence, or predict disease outbreaks. A photo prediction is not a confirmed observation.

## Current status

| Component | Status |
|---|---|
| Baseline V1 classifier and audit | Frozen and documented; audit corrected with verified duplicates (section 2b) |
| Dataset A duplicate/split tools | Geometric verification (`datasets/verify.py`) and verified grouped split; tested |
| Dataset B Mosquito Alert audit + detector | Run in Colab: YOLOv8n trained (test recall@IoU0.5 0.974 on 1,491 images). Its pHash split is invalid; see `reports/dataset_audit/mosquito_alert_2023/REVIEW_FINDINGS.md` |
| Detector in the app | Optional (`pip install -e ".[detection]"`); external check in `reports/visual_evaluation/detector_ma_v1_external/` |
| ConvNeXt-Tiny classifier V2 (+ multi-scale fusion) | Notebook 02 ready and smoke-tested; **not yet run on real data** |
| Environmental suitability (GBIF + NASA POWER + RF/XGBoost) | Pipeline implemented and tested, notebook 03 ready; **not yet run on the full region** |
| Local web dashboard | Next.js + FastAPI: upload, detector boxes, expert portal, suitability map page |
| Segmentation (SAM 2 drafts + mask correction page) | Notebook 04 and Masks page ready; no mask corrected yet |
| U-Net, wing experiment, multi-task heads | Not started; see [docs/PROGRESS.md](docs/PROGRESS.md) |

## Run locally

### 1. Python API

Use Python 3.10 or later. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
Copy-Item .env.example .env
python -m uvicorn app.backend.main:app --reload --env-file .env
```

The API uses the frozen V1 weights in `models/vision/v1_baseline/`, writes its SQLite database to `data/mosquitovision.sqlite3`, and stores uploaded images in `data/uploads/`. These local files are ignored by Git. API docs are available at `http://127.0.0.1:8000/docs`.

### 2. Next.js dashboard

Install Node.js 20 or later, then open a second terminal:

```powershell
Set-Location frontend
Copy-Item .env.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000`. To use another API address, set `NEXT_PUBLIC_API_URL` in `frontend/.env.local` before starting Next.js.

### 3. Expert portal access

The review queue requires a per-expert bearer token configured by the project owner. No expert accounts or tokens are pre-created. Store a JSON mapping of real expert IDs to long random secrets in the local `MV_EXPERT_TOKENS` environment variable, for example:

```text
{"researcher-id":"generated-long-random-token"}
```

Never commit the token, place it in frontend configuration, or share it in chat. The expert UI holds the entered token only in the browser session. AI predictions and expert decisions are stored separately; each decision is append-only.

Image uploads accept JPEG, PNG, or WebP up to 5 MB. Optional coordinates are stored only after explicit consent and are rounded to two decimal places. This local prototype is not yet configured for public deployment.

## Tests

```powershell
python -m pytest -q
```

Frontend setup/build commands are described in [docs/LOCAL_WEB_APP.md](docs/LOCAL_WEB_APP.md). The frontend requires Node/npm, which may not be installed in every Python development environment.

## Mosquito Alert Colab run

The prepared notebook is [notebooks/01_dataset_audit_mosquito_alert.ipynb](notebooks/01_dataset_audit_mosquito_alert.ipynb). To run it:

1. Open [Google Colab](https://colab.research.google.com/).
2. Choose **File → Upload notebook** and select that `.ipynb` file from the repository.
3. Choose **Runtime → Change runtime type → T4 GPU → Save** (or another available GPU).
4. Choose **Runtime → Run all** and approve the Google Drive connection prompt.
5. At the end, download `mosquito_alert_results.zip`. It contains reports and, if training completed, evaluated model checkpoints; it does not contain the source image dataset.
6. Put the ZIP in `reports/dataset_audit/mosquito_alert_2023/` in this repository and share that ZIP for review. Do not unzip it over existing project files.

The notebook defaults to running training and requires a GPU for that step. If no GPU can be assigned, it warns and completes the audit without training; the output clearly records that no model metrics were produced.

## Colab notebooks (run in this order)

| Notebook | Runtime | Result zip → put it in |
|---|---|---|
| `notebooks/01_dataset_audit_mosquito_alert.ipynb` | T4 GPU | done (`reports/dataset_audit/mosquito_alert_2023/`) |
| `notebooks/02_convnext_classifier.ipynb` | T4 GPU, several hours (resumes after a disconnect) | `classifier_results.zip` → unzip into `reports/visual_evaluation/classifier_v2/` |
| `notebooks/04_sam2_mask_proposals.ipynb` | T4 GPU, about 30–60 min | `mask_proposals_v1.zip` → unzip into `data/processed/segmentation/mask_proposals_v1/`, then use the Masks page |
| `notebooks/03_environmental_suitability.ipynb` | CPU is enough, roughly 1–3 h, mostly downloads | `environmental_results.zip` → unzip into `reports/environmental_evaluation/suitability_v1/` |

Notebooks 02–04 also run on **Kaggle** (free GPU): import the notebook, set Internet On and Accelerator GPU T4 x2,
then Save Version → Save & Run All, and take the zip from the Output tab. For notebook 02, upload the crop cache
(`mosquito_alert_2023_allcrops224.zip` from Drive) as a private Kaggle Dataset and attach it with Add Input, so the
10.4 GB archive is not downloaded again. Notebooks 03 and 04 also work on a CPU runtime.

Upload the notebook in Colab (File → Upload notebook), set the runtime, then Runtime → Run all. Notebook 03 clones this
repository from GitHub, so push your latest commit first. Every notebook saves progress to Google Drive: after a
disconnect, run all again and it continues.

## Project documentation

| Document | Contents |
|---|---|
| [docs/PROJECT_VISION.md](docs/PROJECT_VISION.md) | Four-engine research vision and methodology |
| [docs/SPEC.md](docs/SPEC.md) | Current module status, decisions, and phase gates |
| [docs/PROGRESS.md](docs/PROGRESS.md) | Completed work, tests, blockers, and next executable tasks |
| [docs/DATASETS.md](docs/DATASETS.md) | Dataset facts, license restrictions, and attribution |
| [docs/LOCAL_WEB_APP.md](docs/LOCAL_WEB_APP.md) | Local development, expert token setup, and future deployment requirements |
| [docs/MASK_ANNOTATION_WORKFLOW.md](docs/MASK_ANNOTATION_WORKFLOW.md) | Beginner-oriented mask correction and review workflow |
| [reports/dataset_audit/v1_baseline/V1_BASELINE_AUDIT.md](reports/dataset_audit/v1_baseline/V1_BASELINE_AUDIT.md) | Measured Baseline V1 audit |

## Licenses and attribution

Original project code is licensed under the MIT License in [LICENSE](LICENSE). That license does **not** override any dataset, pretrained-weight, or third-party software terms.

The AI Mosquito Alert Challenge 2023 dataset is **CC BY-NC-SA 4.0**. Derived data and models trained on it must follow its non-commercial and share-alike requirements and credit the Mosquito Alert Community. Other datasets and model weights have separate terms; consult [docs/DATASETS.md](docs/DATASETS.md) before redistribution or commercial use.

## Using the dashboard

Start-up commands and a page-by-page guide: [docs/USER_GUIDE.md](docs/USER_GUIDE.md).
