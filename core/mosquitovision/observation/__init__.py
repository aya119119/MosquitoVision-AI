"""Structured visual observations (vision section 3.3) and their storage.

Status: planned - Phase 8. schema_v1.sql is the original SQLite design (AI prediction and expert review kept
separately, never overwritten). It will be versioned for V2 outputs (model_version, calibrated confidence,
OOD flag, detection boxes). AI-generated observations are NEVER used as occurrence training data.
"""
