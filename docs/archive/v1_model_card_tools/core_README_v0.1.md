# MosquitoVision (reusable package)

Identify mosquito genus (**Aedes / Anopheles / Culex**) from a photo with a CNN trained from scratch.
Research prototype: genus-level only, not a pathogen test, not a confirmed identification.

## 1. Add your trained model files
From Google Drive (`MyDrive/MosquitoVision/models/`) copy these two files into `mosquitovision/weights/`:
- `best_mosquito_cnn_weights.pth`
- `inference_config.json`

## 2. Install (VS Code terminal)
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -e .
```

## 3. Use it with one command
```bash
mosquitovision photo.jpg
mosquitovision folder_of_photos/
mosquitovision photo.jpg --json
```

## 4. Use it in Python
```python
from mosquitovision import MosquitoClassifier
clf = MosquitoClassifier()
print(clf.predict("photo.jpg"))
```

## 5. Build a dashboard separately
```bash
pip install -e ".[dashboard]"
streamlit run examples/dashboard.py
```
Or expose an API for any frontend:
```bash
pip install -e ".[api]"
uvicorn examples.api:app --reload
```
