"""Backward-compatible import path. The V1 network now lives in classification/v1_model.py."""
from .classification.v1_model import MosquitoCNN  # noqa: F401
