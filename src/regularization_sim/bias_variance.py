# Author: Emrullah Erce Dutkan
"""Bias-variance decomposition estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np

from .ridge import fit_ridge


@dataclass
class BiasVarianceResult:
    alphas: np.ndarray
    bias_sq: np.ndarray
    variance: np.ndarray
    error: np.ndarray


def estimate_bias_variance_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    alphas: Iterable[float],
    n_bootstraps: int = 30,
    seed: int = 123,
) -> BiasVarianceResult:
    """Estimate bias and variance for ridge regression."""
    rng = np.random.default_rng(seed)
    alphas_arr = np.array(list(alphas), dtype=float)
    bias_sq = np.zeros_like(alphas_arr)
    variance = np.zeros_like(alphas_arr)
    error = np.zeros_like(alphas_arr)

    n_train = X_train.shape[0]

    for i, alpha in enumerate(alphas_arr):
        preds = []
        for _ in range(n_bootstraps):
            idx = rng.integers(0, n_train, size=n_train)
            model = fit_ridge(X_train[idx], y_train[idx], alpha=alpha)
            preds.append(model.predict(X_eval))
        preds_arr = np.stack(preds, axis=0)
        mean_pred = preds_arr.mean(axis=0)
        bias_sq[i] = float(np.mean((mean_pred - y_eval) ** 2))
        variance[i] = float(np.mean(np.var(preds_arr, axis=0, ddof=0)))
        error[i] = float(np.mean((preds_arr - y_eval) ** 2))

    return BiasVarianceResult(
        alphas=alphas_arr,
        bias_sq=bias_sq,
        variance=variance,
        error=error,
    )
