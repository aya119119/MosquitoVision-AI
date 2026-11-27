# MosquitoVision Platform - START HERE

Surveillance-support prototype built around a trained mosquito-genus CNN.

## Step 1 - Put your trained model in place (from Colab)
From Google Drive `MosquitoVision/models/` copy into `core/mosquitovision/weights/`:
- `best_mosquito_cnn_weights.pth`
- `inference_config.json`
Run the "model card" Colab cell (see chat), download `model_card.json` and put it in the project root
(replace/delete `model_card.json.example`).

## Step 2 - Open this folder in VS Code and let Copilot read the context
The files that tell Copilot what exists are:
- `.github/copilot-instructions.md`  (read automatically)
- `docs/SPEC.md`, `docs/API_CONTRACT.md`, `backend/schema.sql`
- `model_card.json`

## Step 3 - Build in order
Open `docs/COPILOT_PROMPTS.md` and paste prompt 1, check it works, then prompt 2, and so on.

## Step 4 - Design
Paste `docs/STITCH_PROMPT.md` into Google Stitch, export HTML/Tailwind + DESIGN.md into `frontend/design/`, then run prompt 6.
