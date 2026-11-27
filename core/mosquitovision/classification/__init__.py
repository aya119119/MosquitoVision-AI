"""Taxonomic identification.

- v1_baseline: frozen small CNN (Aedes / Anopheles / Culex), kept as the comparison baseline.
- V2 (Phase 4): ConvNeXt-Tiny backbone with hierarchical genus/species heads. Not implemented yet.
"""
__all__ = ["MosquitoClassifier"]


def __getattr__(name: str):
    """Load PyTorch only when the classifier is requested."""
    if name == "MosquitoClassifier":
        from .v1_baseline import MosquitoClassifier
        return MosquitoClassifier
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
