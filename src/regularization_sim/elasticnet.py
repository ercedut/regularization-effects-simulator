# Author: Emrullah Erce Dutkan
"""Elastic Net regression with coordinate descent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class ElasticNetModel:
    weights: np.ndarray
    intercept: float
    n_iter: int
    l1_ratio: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.weights + self.intercept


def soft_threshold(value: float, threshold: float) -> float:
    """Soft-thresholding operator."""
    if value > threshold:
        return value - threshold
    if value < -threshold:
        return value + threshold
    return 0.0


def fit_elasticnet(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    l1_ratio: float,
    max_iter: int = 1000,
    tol: float = 1e-6,
    fit_intercept: bool = True,
) -> ElasticNetModel:
    """Fit elastic net regression using coordinate descent."""
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    if not 0.0 <= l1_ratio <= 1.0:
        raise ValueError("l1_ratio must be in [0, 1]")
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

    n_samples, n_features = X_centered.shape
    weights = np.zeros(n_features)
    X_col_norms = (X_centered ** 2).mean(axis=0)
    X_col_norms = np.where(X_col_norms == 0.0, 1.0, X_col_norms)

    y_pred = X_centered @ weights
    l1_penalty = alpha * l1_ratio
    l2_penalty = alpha * (1.0 - l1_ratio)

    for iteration in range(max_iter):
        max_update = 0.0
        for j in range(n_features):
            residual = y_centered - y_pred + weights[j] * X_centered[:, j]
            rho = float(np.mean(X_centered[:, j] * residual))
            denom = X_col_norms[j] + l2_penalty
            new_w = soft_threshold(rho, l1_penalty) / denom
            delta = new_w - weights[j]
            if delta != 0.0:
                y_pred += delta * X_centered[:, j]
                weights[j] = new_w
                max_update = max(max_update, abs(delta))
        if max_update < tol:
            return ElasticNetModel(
                weights=weights,
                intercept=y_mean - float(X_mean @ weights),
                n_iter=iteration + 1,
                l1_ratio=l1_ratio,
            )

    return ElasticNetModel(
        weights=weights,
        intercept=y_mean - float(X_mean @ weights),
        n_iter=max_iter,
        l1_ratio=l1_ratio,
    )


def elasticnet_objective(
    X: np.ndarray,
    y: np.ndarray,
    model: ElasticNetModel,
    alpha: float,
    l1_ratio: float,
) -> float:
    """Compute elastic net objective value."""
    n_samples = X.shape[0]
    residual = y - model.predict(X)
    data_term = 0.5 / n_samples * float(np.sum(residual ** 2))
    reg_term = alpha * (
        l1_ratio * float(np.sum(np.abs(model.weights)))
        + 0.5 * (1.0 - l1_ratio) * float(np.sum(model.weights ** 2))
    )
    return data_term + reg_term
