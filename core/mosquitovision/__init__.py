"""MosquitoVision AI - integrated visual and environmental intelligence for mosquito surveillance.

Sub-packages (see docs/SPEC.md for status):
    classification  - taxonomic identification (V1 baseline = frozen small CNN; V2 = ConvNeXt-Tiny heads)
    datasets        - dataset audit tools: hashing, near-duplicate grouping, leakage-safe splits, licences
    detection       - mosquito object detection (Phase 2)
    segmentation    - specimen masks: SAM 2 pre-annotation + U-Net (Phase 3)
    features        - ConvNeXt-Tiny backbone and multi-scale feature fusion (Phase 4)
    morphology      - wing-image experiments and morphological attribute heads (Phase 4)
    uncertainty     - calibration, image quality, out-of-distribution and review flags (Phase 5)
    observation     - structured visual observations and their storage (Phase 8)
    environmental   - GBIF occurrences, climate data, feature engineering (Phase 6)
    prediction      - presence-background suitability models and validation (Phase 7)
    geospatial      - grids, coverage, priority index and maps (Phase 7-8)
    utils           - configuration, paths, seeds
"""
from .classification.v1_baseline import MosquitoClassifier

__all__ = ["MosquitoClassifier"]
__version__ = "0.2.0"
