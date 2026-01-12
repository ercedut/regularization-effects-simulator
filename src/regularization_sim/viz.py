# Author: Emrullah Erce Dutkan
"""Visualization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np



def plot_weight_paths(
    alphas: Iterable[float],
    ridge_weights: np.ndarray,
    lasso_weights: np.ndarray,
    elastic_weights: np.ndarray,
    feature_names: List[str],
    output_path: Path,
) -> None:
    """Plot coefficient magnitude paths for ridge, lasso, elastic net."""
    alphas_arr = np.array(list(alphas), dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, weights, title in zip(
        axes,
        [ridge_weights, lasso_weights, elastic_weights],
        ["Ridge", "Lasso", "Elastic Net"],
    ):
        for j, name in enumerate(feature_names):
            ax.plot(alphas_arr, np.abs(weights[:, j]), label=name, linewidth=1.0)
        ax.set_xscale("log")
        ax.set_xlabel("alpha")
        ax.set_title(title)
    axes[0].set_ylabel("|coefficient|")
    axes[-1].legend(fontsize=7, bbox_to_anchor=(1.04, 1.0), loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_lasso_sparsity_heatmap(
    alphas: Iterable[float],
    lasso_weights: np.ndarray,
    feature_names: List[str],
    output_path: Path,
    threshold: float = 1e-6,
) -> None:
    """Plot sparsity heatmap for lasso weights."""
    mask = np.abs(lasso_weights) > threshold
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(mask.astype(int), aspect="auto", cmap="Greys", origin="lower")
    ax.set_yticks(np.arange(len(alphas)))
    ax.set_yticklabels([f"{a:.1e}" for a in alphas])
    ax.set_xticks(np.arange(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("features")
    ax.set_ylabel("alpha")
    ax.set_title("Lasso sparsity pattern (non-zero coefficients)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_rmse_curves(
    ridge_history: List[Dict[str, float]],
    lasso_history: List[Dict[str, float]],
    output_path: Path,
) -> None:
    """Plot validation RMSE vs alpha for ridge and lasso."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for history, label in [(ridge_history, "Ridge"), (lasso_history, "Lasso")]:
        alphas = [item["alpha"] for item in history]
        rmses = [item["rmse"] for item in history]
        ax.plot(alphas, rmses, marker="o", label=label)
    ax.set_xscale("log")
    ax.set_xlabel("alpha")
    ax.set_ylabel("validation RMSE")
    ax.set_title("Validation RMSE vs alpha")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_elasticnet_landscape(
    history: List[Dict[str, float]],
    alphas: Iterable[float],
    l1_ratios: Iterable[float],
    output_path: Path,
) -> None:
    """Plot 2D heatmap of validation RMSE over alpha and l1_ratio."""
    alphas_arr = np.array(list(alphas), dtype=float)
    l1_arr = np.array(list(l1_ratios), dtype=float)
    rmse_grid = np.full((len(l1_arr), len(alphas_arr)), np.nan)
    for item in history:
        alpha = float(item["alpha"])
        l1_ratio = float(item["l1_ratio"])
        i = np.where(l1_arr == l1_ratio)[0][0]
        j = np.where(alphas_arr == alpha)[0][0]
        rmse_grid[i, j] = item["rmse"]

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(rmse_grid, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xticks(np.arange(len(alphas_arr)))
    ax.set_xticklabels([f"{a:.1e}" for a in alphas_arr], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(l1_arr)))
    ax.set_yticklabels([f"{l1:.2f}" for l1 in l1_arr])
    ax.set_xlabel("alpha")
    ax.set_ylabel("l1_ratio")
    ax.set_title("Elastic Net validation RMSE")
    fig.colorbar(im, ax=ax, label="RMSE")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_bias_variance(
    alphas: Iterable[float],
    bias_sq: np.ndarray,
    variance: np.ndarray,
    error: np.ndarray,
    output_path: Path,
) -> None:
    """Plot bias-variance tradeoff curves."""
    alphas_arr = np.array(list(alphas), dtype=float)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(alphas_arr, bias_sq, label="bias^2", marker="o")
    ax.plot(alphas_arr, variance, label="variance", marker="o")
    ax.plot(alphas_arr, error, label="expected error", marker="o")
    ax.set_xscale("log")
    ax.set_xlabel("alpha")
    ax.set_ylabel("value")
    ax.set_title("Bias-variance tradeoff (ridge)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
