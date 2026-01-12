# Author: Emrullah Erce Dutkan
"""Grid search utilities for regularization models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np

from .elasticnet import ElasticNetModel, fit_elasticnet
from .lasso import LassoModel, fit_lasso
from .metrics import mse, r2_score, rmse
from .ridge import RidgeModel, fit_ridge


@dataclass
class GridSearchResult:
    best_params: Dict[str, float]
    best_model: object
    history: List[Dict[str, float]]


def evaluate_model(
    model: object,
    X: np.ndarray,
    y: np.ndarray,
) -> Dict[str, float]:
    """Compute regression metrics."""
    y_pred = model.predict(X)
    return {
        "mse": mse(y, y_pred),
        "rmse": rmse(y, y_pred),
        "r2": r2_score(y, y_pred),
    }


def grid_search_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    alphas: Iterable[float],
) -> GridSearchResult:
    """Grid search over alpha for ridge."""
    history: List[Dict[str, float]] = []
    best_rmse = float("inf")
    best_alpha = None
    best_model = None

    for alpha in alphas:
        model = fit_ridge(X_train, y_train, alpha=alpha)
        metrics = evaluate_model(model, X_val, y_val)
        record = {"alpha": float(alpha), **metrics}
        history.append(record)
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_alpha = float(alpha)
            best_model = model

    return GridSearchResult(
        best_params={"alpha": best_alpha},
        best_model=best_model,
        history=history,
    )


def grid_search_lasso(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    alphas: Iterable[float],
    max_iter: int = 2000,
    tol: float = 1e-6,
) -> GridSearchResult:
    """Grid search over alpha for lasso."""
    history: List[Dict[str, float]] = []
    best_rmse = float("inf")
    best_alpha = None
    best_model = None

    for alpha in alphas:
        model = fit_lasso(X_train, y_train, alpha=alpha, max_iter=max_iter, tol=tol)
        metrics = evaluate_model(model, X_val, y_val)
        record = {"alpha": float(alpha), **metrics}
        history.append(record)
        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_alpha = float(alpha)
            best_model = model

    return GridSearchResult(
        best_params={"alpha": best_alpha},
        best_model=best_model,
        history=history,
    )


def grid_search_elasticnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    alphas: Iterable[float],
    l1_ratios: Iterable[float],
    max_iter: int = 2000,
    tol: float = 1e-6,
) -> GridSearchResult:
    """Grid search over alpha and l1_ratio for elastic net."""
    history: List[Dict[str, float]] = []
    best_rmse = float("inf")
    best_alpha = None
    best_l1 = None
    best_model = None

    for alpha in alphas:
        for l1_ratio in l1_ratios:
            model = fit_elasticnet(
                X_train,
                y_train,
                alpha=alpha,
                l1_ratio=l1_ratio,
                max_iter=max_iter,
                tol=tol,
            )
            metrics = evaluate_model(model, X_val, y_val)
            record = {"alpha": float(alpha), "l1_ratio": float(l1_ratio), **metrics}
            history.append(record)
            if metrics["rmse"] < best_rmse:
                best_rmse = metrics["rmse"]
                best_alpha = float(alpha)
                best_l1 = float(l1_ratio)
                best_model = model

    return GridSearchResult(
        best_params={"alpha": best_alpha, "l1_ratio": best_l1},
        best_model=best_model,
        history=history,
    )
