"""Local FastAPI service for Baseline V1 predictions and expert verification."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Literal, Optional
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from . import store
from .masks import router as masks_router
from .results import router as results_router
from .explore import router as explore_router
from .surveillance import router as surveillance_router
from .investigations import initialize as init_investigations, router as investigations_router

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
TAXA = {"Aedes", "Anopheles", "Culex"}


class VerificationRequest(BaseModel):
    """An expert's explicit decision about one AI prediction."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approved", "corrected", "rejected"]
    label: Optional[Literal["Aedes", "Anopheles", "Culex"]] = None
    comment: Optional[str] = Field(default=None, max_length=2000)


@asynccontextmanager
async def lifespan(application: FastAPI):
    store.initialize()
    init_investigations()
    if os.environ.get("MV_PRELOAD") == "1":      # on a server: load the models now, so no visitor waits a minute
        _preload(application)
    yield


def _preload(application: FastAPI) -> None:
    from mosquitovision.classification.v1_baseline import MosquitoClassifier
    from mosquitovision.detection import yolo

    from .vision import SecondStage

    application.state.classifier = MosquitoClassifier()
    application.state.detector = yolo.MosquitoDetector() if yolo.is_available() else None
    if os.environ.get("MV_SECOND_STAGE", "1") != "0":
        application.state.second_stage = SecondStage()


app = FastAPI(
    title="MosquitoVision AI API",
    description=(
        "Local research prototype. Baseline V1 outputs are AI predictions, not confirmed identifications "
        "or calibrated uncertainty."
    ),
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.environ.get(
            "MV_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["Authorization", "Content-Type"],
)


def get_classifier(request: Request):
    """Load Baseline V1 on first inference and reuse it for subsequent requests."""
    classifier = getattr(request.app.state, "classifier", None)
    if classifier is None:
        try:
            from mosquitovision.classification.v1_baseline import MosquitoClassifier

            classifier = MosquitoClassifier()
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail="Baseline V1 weights are not installed; inference is unavailable.",
            ) from exc
        request.app.state.classifier = classifier
    return classifier


def get_detector(request: Request):
    """Load the optional mosquito detector once. Returns None when it is not installed: analysis still works."""
    if not hasattr(request.app.state, "detector"):
        from mosquitovision.detection import yolo

        request.app.state.detector = yolo.MosquitoDetector() if yolo.is_available() else None
    return request.app.state.detector


def get_second_stage(request: Request):
    """Load U-Net and Classifier V2 once (both optional). Returns None when MV_SECOND_STAGE=0."""
    if os.environ.get("MV_SECOND_STAGE", "1") == "0":
        return None
    if not hasattr(request.app.state, "second_stage"):
        from .vision import SecondStage

        request.app.state.second_stage = SecondStage()
    return request.app.state.second_stage


def _expert_tokens() -> Dict[str, str]:
    raw = os.environ.get("MV_EXPERT_TOKENS", "{}")
    try:
        tokens = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=503,
            detail="Expert verification is not configured correctly.",
        ) from exc
    if not isinstance(tokens, dict) or any(
        not isinstance(expert_id, str)
        or not expert_id.strip()
        or not isinstance(token, str)
        or not token
        for expert_id, token in tokens.items()
    ):
        raise HTTPException(
            status_code=503,
            detail="Expert verification is not configured correctly.",
        )
    return tokens


def require_expert(authorization: Optional[str] = Header(default=None)) -> str:
    """Authenticate experts through locally configured per-expert bearer tokens."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="A configured expert bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    supplied = authorization.removeprefix("Bearer ")
    for expert_id, token in _expert_tokens().items():
        if hmac.compare_digest(supplied, token):
            return expert_id
    raise HTTPException(status_code=401, detail="Invalid expert token.")


def _validate_image(contents: bytes, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG, PNG, or WebP image.",
        )
    try:
        with Image.open(BytesIO(contents)) as image:
            if image.format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="The uploaded file is not a supported image format.",
                )
            if image.width <= 0 or image.height <= 0 or image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions exceed the local upload limit.",
                )
            image.verify()
            return {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[image.format]
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="The uploaded image is invalid.") from exc


def public_mode() -> bool:
    """MV_PUBLIC_MODE=1 on an internet deployment: visitors cannot list other people's photos, and no location is
    stored. A photo stays reachable only by its random ID, which only its uploader receives."""
    return os.environ.get("MV_PUBLIC_MODE", "0") == "1"


def _coordinates(
    consent: bool, latitude: Optional[float], longitude: Optional[float]
) -> tuple[Optional[float], Optional[float]]:
    if consent and public_mode():
        raise HTTPException(status_code=400, detail="Location storage is switched off on the public demo.")
    if not consent:
        if latitude is not None or longitude is not None:
            raise HTTPException(
                status_code=400,
                detail="Coordinates are accepted only when location consent is enabled.",
            )
        return None, None
    if latitude is None or longitude is None:
        raise HTTPException(
            status_code=400,
            detail="Both coordinates are required when location consent is enabled.",
        )
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise HTTPException(status_code=400, detail="Coordinates are outside valid ranges.")
    return round(latitude, 2), round(longitude, 2)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    """Report service and installed model availability without loading the model."""
    from mosquitovision.classification.v1_baseline import find_weights_dir

    weights = find_weights_dir()
    config_exists = (weights / "inference_config.json").is_file()
    weight_file_exists = False
    if config_exists:
        try:
            model_config = json.loads((weights / "inference_config.json").read_text(encoding="utf-8"))
            weight_file_exists = (weights / model_config["weights_file"]).is_file()
        except (json.JSONDecodeError, KeyError, OSError):
            weight_file_exists = False
    from mosquitovision.detection import yolo

    return {
        "status": "ok",
        "detector_available": yolo.is_available(),
        "model": "Baseline V1",
        "model_available": config_exists and weight_file_exists,
        "prediction_status": "AI-generated, not expert-verified",
        "public_mode": public_mode(),
    }


app.include_router(masks_router)
app.include_router(results_router)
app.include_router(explore_router)
app.include_router(surveillance_router)
app.include_router(investigations_router)


def suitability_path() -> Path:
    """Results of notebooks/03_environmental_suitability.ipynb, unzipped into the reports folder."""
    from mosquitovision.utils.config import repo_path

    configured = os.environ.get("MV_SUITABILITY_PATH")
    return Path(configured) if configured else repo_path(
        "reports/environmental_evaluation/suitability_v1/suitability.json")


@app.get("/api/suitability")
def suitability() -> Dict[str, Any]:
    """Monthly relative-suitability maps per genus as written by the pipeline, plus a reliability verdict per genus
    (404 until the pipeline has run)."""
    from mosquitovision.prediction.reliability import annotate

    path = suitability_path()
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No suitability results yet. Run notebook 03 and unzip its "
                                                    "results into reports/environmental_evaluation/suitability_v1/.")
    payload = annotate(json.loads(path.read_text(encoding="utf-8")))
    from mosquitovision.utils.config import load_config

    allowed = load_config()["surveillance"]["suitability_genera"]
    for genus, result in payload.get("genera", {}).items():     # maps of models that failed their checks are withheld
        if genus not in allowed:
            result.pop("months", None)
            result["maps_withheld"] = (f"The {genus} suitability model did not pass its checks, so its maps are not "
                                       "shown. Its validation numbers stay on the Results page.")
    return payload


@app.get("/api/summary")
def summary() -> Dict[str, int]:
    """Return persisted observation and review counts."""
    return store.summary()


@app.post("/api/observations", status_code=201)
async def create_observation(
    file: UploadFile = File(...),
    location_consent: bool = Form(default=False),
    latitude: Optional[float] = Form(default=None),
    longitude: Optional[float] = Form(default=None),
    classifier: Any = Depends(get_classifier),
    detector: Any = Depends(get_detector),
    second_stage: Any = Depends(get_second_stage),
) -> Dict[str, Any]:
    """Validate an image, run Baseline V1, and persist the AI output separately from reviews."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="An image filename is required.")
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image uploads are limited to 5 MB.")
    latitude, longitude = _coordinates(location_consent, latitude, longitude)
    suffix = _validate_image(contents, file.filename)
    prediction = classifier.predict(contents)
    if prediction.get("label") not in TAXA:
        raise HTTPException(
            status_code=502,
            detail="The installed model returned a label outside its documented classes.",
        )

    # Detection is stored next to the genus prediction. It never changes the V1 output, it only qualifies it:
    # V1 always names a genus, even for a picture with no mosquito in it.
    detection = None
    if detector is not None:
        with Image.open(BytesIO(contents)) as image:
            detection = detector.detect(image)
    prediction = {**prediction, "detection": detection}

    observation_id = str(uuid4())
    prediction_id = str(uuid4())
    image_path = store.upload_directory() / f"{observation_id}{suffix}"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    if second_stage is not None:
        with Image.open(BytesIO(contents)) as image:
            prediction.update(second_stage.run(image, detection, image_path.parent, observation_id))
    image_path.write_bytes(contents)
    store.create_observation(
        observation_id=observation_id,
        prediction_id=prediction_id,
        image_path=image_path,
        image_sha256=hashlib.sha256(contents).hexdigest(),
        location_consent=location_consent,
        latitude=latitude,
        longitude=longitude,
        model_version="Baseline V1 (frozen)",
        prediction=prediction,
    )
    return {
        "observation_id": observation_id,
        "prediction_id": prediction_id,
        "image_url": f"/api/observations/{observation_id}/image",
        "prediction": prediction,
        "verification": None,
    }


@app.get("/api/observations")
def observations(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    """List saved observations with AI predictions and any distinct expert decision.

    In public mode only a configured expert may list them; everyone else gets an empty list."""
    if public_mode():
        try:
            require_expert(authorization)
        except HTTPException:
            return {"items": [], "public_mode": True}
    return {"items": store.list_predictions()}


@app.get("/api/observations/{observation_id}/image")
def observation_image(observation_id: str) -> FileResponse:
    """Serve a locally stored image using its server-generated observation ID."""
    path = store.get_image_path(observation_id)
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Observation image not found.")
    return FileResponse(path)


@app.get("/api/observations/{observation_id}/visual/{kind}")
def observation_visual(observation_id: str, kind: Literal["crop", "mask", "cam"]) -> FileResponse:
    """The detector crop, the U-Net mask overlay or the Grad-CAM overlay of an analysed photo."""
    path = store.get_image_path(observation_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Observation not found.")
    picture = path.parent / f"{observation_id}_{kind}.{'png' if kind == 'mask' else 'jpg'}"
    if not picture.is_file():
        raise HTTPException(status_code=404, detail="This picture was not produced for this observation.")
    return FileResponse(picture)


@app.get("/api/review-queue")
def review_queue(
    include_reviewed: bool = False,
    _: str = Depends(require_expert),
) -> Dict[str, Any]:
    """List AI predictions awaiting expert review, or include their latest decisions."""
    return {"items": store.list_predictions(include_reviewed=include_reviewed)}


@app.get("/api/predictions/{prediction_id}/verifications")
def verification_history(
    prediction_id: str,
    _: str = Depends(require_expert),
) -> Dict[str, Any]:
    """Return the append-only expert decision history for one prediction."""
    if store.get_prediction(prediction_id) is None:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    return {"items": store.list_verifications(prediction_id)}


@app.post("/api/predictions/{prediction_id}/verifications", status_code=201)
def verify_prediction(
    prediction_id: str,
    body: VerificationRequest,
    expert_id: str = Depends(require_expert),
) -> Dict[str, Any]:
    """Record an expert approval, correction, or rejection without editing the AI prediction."""
    prediction = store.get_prediction(prediction_id)
    if prediction is None:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    if body.decision == "approved":
        if body.label is not None and body.label != prediction["predicted_label"]:
            raise HTTPException(
                status_code=422,
                detail="An approved label must match the AI prediction; use corrected for a different label.",
            )
        verified_label = prediction["predicted_label"]
    elif body.decision == "corrected":
        if body.label is None:
            raise HTTPException(status_code=422, detail="A corrected decision requires a label.")
        verified_label = body.label
    else:
        if body.label is not None:
            raise HTTPException(status_code=422, detail="A rejected decision cannot have a verified label.")
        verified_label = None

    verification = store.create_verification(
        verification_id=str(uuid4()),
        prediction_id=prediction_id,
        expert_id=expert_id,
        decision=body.decision,
        verified_label=verified_label,
        comment=body.comment.strip() if body.comment and body.comment.strip() else None,
    )
    return {"verification": verification}
