"""Run:  streamlit run examples/dashboard.py   (needs: pip install -e ".[dashboard]")"""
import pandas as pd
import streamlit as st
from PIL import Image

from mosquitovision import MosquitoClassifier

st.set_page_config(page_title="MosquitoVision Dashboard", page_icon="🦟", layout="wide")


@st.cache_resource
def get_classifier():
    return MosquitoClassifier()


clf = get_classifier()
st.title("🦟 MosquitoVision Dashboard")
st.caption("Research prototype - genus-level identification, not a pathogen test.")

files = st.file_uploader("Upload one or more mosquito photos", type=["jpg", "jpeg", "png", "webp"],
                         accept_multiple_files=True)
if files:
    images = [Image.open(f) for f in files]
    results = clf.predict_batch(images)
    rows = [{"file": f.name, "prediction": r["label"], "confidence": round(r["confidence"], 3),
             "status": "ok" if r["certain"] else "uncertain"} for f, r in zip(files, results)]
    df = pd.DataFrame(rows)

    c1, c2, c3 = st.columns(3)
    c1.metric("Images analysed", len(df))
    c2.metric("Uncertain", int((df.status == "uncertain").sum()))
    c3.metric("Mean confidence", f"{df.confidence.mean():.0%}")

    st.subheader("Predicted groups")
    st.bar_chart(df.prediction.value_counts())
    st.subheader("Details")
    st.dataframe(df, use_container_width=True)

    st.subheader("Gallery")
    cols = st.columns(4)
    for i, (img, r) in enumerate(zip(images, results)):
        cols[i % 4].image(img, caption=f"{r['label']} ({r['confidence']:.0%})" + ("" if r["certain"] else " - UNCERTAIN"))
else:
    st.info("Upload photos to start.")
