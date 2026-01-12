# Author: Emrullah Erce Dutkan
"""Ridge regression implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class RidgeModel:
    weights: np.ndarray
    intercept: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.weights + self.intercept


def fit_ridge(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    fit_intercept: bool = True,
) -> RidgeModel:
    """Fit ridge regression with closed-form solution."""
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    if fit_intercept:
        X_mean = X.mean(axis=0)
        y_mean = float(y.mean())
        X_centered = X - X_mean
        y_centered = y - y_mean
    else:
        X_mean = np.zeros(X.shape[1])
        y_mean = 0.0
        X_centered = X
        y_centered = y

    n_features = X_centered.shape[1]
    A = X_centered.T @ X_centered + alpha * np.eye(n_features)
    b = X_centered.T @ y_centered
    weights = np.linalg.solve(A, b)
    intercept = y_mean - float(X_mean @ weights)
    return RidgeModel(weights=weights, intercept=intercept)


def ridge_objective(
    X: np.ndarray,
    y: np.ndarray,
    model: RidgeModel,
    alpha: float,
) -> float:
    """Compute ridge objective value."""
    n_samples = X.shape[0]
    residual = y - model.predict(X)
    data_term = 0.5 / n_samples * float(np.sum(residual ** 2))
    reg_term = 0.5 * alpha * float(np.sum(model.weights ** 2))
    return data_term + reg_term
