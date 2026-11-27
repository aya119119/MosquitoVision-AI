"""Calibration metrics and post-hoc temperature scaling (vision Module 5).

References: Naeini et al. 2015 (ECE binning); Guo et al. 2017 (temperature scaling).
Important: temperature scaling never changes the predicted class, so it cannot fix confident mistakes on
non-mosquito images - that needs detection / out-of-distribution checks.
"""
from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax of logits / temperature along the last axis."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """ECE = sum over confidence bins of (share of samples in bin) * |accuracy - mean confidence|."""
    probs, y = np.asarray(probs), np.asarray(y)
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(ece)


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score: mean squared distance between the probability vector and the one-hot label."""
    probs = np.asarray(probs)
    onehot = np.eye(probs.shape[1])[np.asarray(y)]
    return float(((probs - onehot) ** 2).sum(1).mean())


def negative_log_likelihood(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean -log p(true class)."""
    probs = np.asarray(probs)
    return float(-np.log(np.clip(probs[np.arange(len(y)), np.asarray(y)], 1e-12, 1.0)).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray, grid=None) -> float:
    """Temperature T minimising validation NLL of softmax(logits / T).

    A 1-D grid search followed by local refinement: simple, dependency-free and easy to explain.
    Fit T on VALIDATION data only, then report metrics on test data.
    """
    logits, y = np.asarray(logits, dtype=np.float64), np.asarray(y)
    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 400)) if grid is None else np.asarray(grid)
    nll = [negative_log_likelihood(softmax(logits, t), y) for t in grid]
    best = float(grid[int(np.argmin(nll))])
    fine = np.linspace(best * 0.9, best * 1.1, 201)
    nll = [negative_log_likelihood(softmax(logits, t), y) for t in fine]
    return float(fine[int(np.argmin(nll))])


def risk_coverage(probs: np.ndarray, y: np.ndarray):
    """Selective-prediction curve: accept the most confident predictions first.

    Returns (coverage, risk) arrays where risk = error rate among accepted predictions.
    """
    probs, y = np.asarray(probs), np.asarray(y)
    order = np.argsort(-probs.max(1))
    wrong = (probs.argmax(1) != y)[order].astype(float)
    n = np.arange(1, len(y) + 1)
    return n / len(y), np.cumsum(wrong) / n
