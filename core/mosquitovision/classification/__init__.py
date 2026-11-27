"""Taxonomic identification.

- v1_baseline: frozen small CNN (Aedes / Anopheles / Culex), kept as the comparison baseline.
- V2 (Phase 4): ConvNeXt-Tiny backbone with hierarchical genus/species heads. Not implemented yet.
"""
from .v1_baseline import MosquitoClassifier

__all__ = ["MosquitoClassifier"]
