# Author: Emrullah Erce Dutkan
"""I/O helpers for saving artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any

import numpy as np


def save_metrics(metrics: Dict[str, Any], output_path: Path) -> None:
    """Save metrics to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def save_run_summary(text: str, output_path: Path) -> None:
    """Save run summary text."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write(text)


def save_model_npz(
    output_path: Path,
    weights: np.ndarray,
    intercept: float,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    metadata: Dict[str, Any],
) -> None:
    """Save model parameters and metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        weights=weights,
        intercept=intercept,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        metadata=json.dumps(metadata),
    )
