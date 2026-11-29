# MosquitoVision AI API for a Hugging Face Space (Docker SDK, free CPU hardware).
# Built from the folder that scripts/prepare_hf_space.py writes; do not build it from the repository root.
FROM python:3.12-slim

# OpenCV (used by Ultralytics) needs these system libraries
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

ENV PYTHONPATH=/app/core \
    TORCH_HOME=/app/.torch \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    YOLO_AUTOINSTALL=false \
    OMP_NUM_THREADS=2 \
    MV_PUBLIC_MODE=1 \
    MV_PRELOAD=1 \
    MV_EXPERT_TOKENS={} \
    MV_DATABASE_PATH=/tmp/mosquitovision/db.sqlite3 \
    MV_UPLOAD_DIR=/tmp/mosquitovision/uploads \
    MV_WEATHER_CACHE=/tmp/mosquitovision/weather

# ConvNeXt-Tiny ImageNet weights for Classifier V2, downloaded once while building
RUN python -c "from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights as W; convnext_tiny(weights=W.IMAGENET1K_V1)"

COPY --chown=user . .
USER user
EXPOSE 7860
CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
