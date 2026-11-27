"""Project configuration (config.yaml at the repository root) and common paths."""
from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=4)
def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load config.yaml. Path order: argument -> env MOSQUITOVISION_CONFIG -> <repo>/config.yaml."""
    cfg_path = Path(path or os.environ.get("MOSQUITOVISION_CONFIG", REPO_ROOT / "config.yaml"))
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def repo_path(relative: str) -> Path:
    """Absolute path of a path given relative to the repository root."""
    return REPO_ROOT / relative


def set_seed(seed: int) -> None:
    """Fix Python, NumPy and (if installed) PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
