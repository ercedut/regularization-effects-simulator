# Author: Emrullah Erce Dutkan
"""Preprocessing utilities for standardization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class Standardizer:
    mean_: np.ndarray
    scale_: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        return X_scaled * self.scale_ + self.mean_


def fit_standardizer(X: np.ndarray) -> Standardizer:
    """Fit a standardizer on training data."""
    mean_ = X.mean(axis=0)
    scale_ = X.std(axis=0, ddof=0)
    scale_safe = np.where(scale_ == 0.0, 1.0, scale_)
    return Standardizer(mean_=mean_, scale_=scale_safe)


def standardize_train_val_test(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Standardizer]:
    """Standardize train/val/test using train statistics."""
    scaler = fit_standardizer(X_train)
    return (
        scaler.transform(X_train),
        scaler.transform(X_val),
        scaler.transform(X_test),
        scaler,
    )


def center_target(y: np.ndarray) -> Tuple[np.ndarray, float]:
    """Center target and return centered values with mean."""
    mean_y = float(y.mean())
    return y - mean_y, mean_y
