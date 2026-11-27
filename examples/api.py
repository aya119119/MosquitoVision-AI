"""Run:  uvicorn examples.api:app --reload   (needs: pip install -e ".[api]")
Then POST an image to http://127.0.0.1:8000/predict - any frontend (React, mobile...) can call it."""
from fastapi import FastAPI, File, UploadFile

from mosquitovision import MosquitoClassifier

app = FastAPI(title="MosquitoVision API")
clf = MosquitoClassifier()


@app.get("/health")
def health():
    return {"status": "ok", "classes": clf.class_names, "threshold": clf.threshold}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    return clf.predict(await file.read())
