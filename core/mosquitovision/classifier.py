"""Backward-compatible import path. The V1 baseline now lives in classification/v1_baseline.py."""
from .classification.v1_baseline import (CONTEXT, DISCLAIMER, IMAGE_EXTENSIONS, MosquitoClassifier,  # noqa: F401
                                         find_weights_dir)
