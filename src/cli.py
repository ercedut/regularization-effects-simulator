# Author: Emrullah Erce Dutkan
"""Command line interface for regularization simulator."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from regularization_sim.bias_variance import estimate_bias_variance_ridge
from regularization_sim.data import load_dataset, train_val_test_split
from regularization_sim.elasticnet import fit_elasticnet
from regularization_sim.grid_search import (
    GridSearchResult,
    evaluate_model,
    grid_search_elasticnet,
    grid_search_lasso,
    grid_search_ridge,
)
from regularization_sim.io import save_metrics, save_model_npz, save_run_summary
from regularization_sim.lasso import fit_lasso
from regularization_sim.preprocess import standardize_train_val_test
from regularization_sim.ridge import fit_ridge
from regularization_sim.viz import (
    plot_bias_variance,
    plot_elasticnet_landscape,
    plot_lasso_sparsity_heatmap,
    plot_rmse_curves,
    plot_weight_paths,
)


def parse_grid(values: str) -> List[float]:
    """Parse a comma-separated list of floats."""
    return [float(v.strip()) for v in values.split(",") if v.strip()]


def top_coefficients(weights: np.ndarray, feature_names: List[str], k: int = 5) -> List[Tuple[str, float]]:
    """Return top-k coefficients by absolute magnitude."""
    order = np.argsort(np.abs(weights))[::-1][:k]
    return [(feature_names[i], float(weights[i])) for i in order]


def summarize_metrics(metrics: Dict[str, float]) -> str:
    return f"MSE={metrics['mse']:.4f}, RMSE={metrics['rmse']:.4f}, R2={metrics['r2']:.4f}"


def run_model_grid_search(
    model: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    alphas: Iterable[float],
    l1_ratios: Iterable[float],
) -> GridSearchResult:
    if model == "ridge":
        return grid_search_ridge(X_train, y_train, X_val, y_val, alphas=alphas)
    if model == "lasso":
        return grid_search_lasso(X_train, y_train, X_val, y_val, alphas=alphas)
    if model == "elasticnet":
        return grid_search_elasticnet(X_train, y_train, X_val, y_val, alphas=alphas, l1_ratios=l1_ratios)
    raise ValueError(f"Unknown model: {model}")


def refit_best_model(
    model: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: Dict[str, float],
) -> object:
    if model == "ridge":
        return fit_ridge(X_train, y_train, alpha=params["alpha"])
    if model == "lasso":
        return fit_lasso(X_train, y_train, alpha=params["alpha"])
    if model == "elasticnet":
        return fit_elasticnet(
            X_train,
            y_train,
            alpha=params["alpha"],
            l1_ratio=params["l1_ratio"],
        )
    raise ValueError(f"Unknown model: {model}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Regularization simulator")
    parser.add_argument("--dataset", default="wine-red")
    parser.add_argument("--target", default="quality")
    parser.add_argument("--model", choices=["ridge", "lasso", "elasticnet", "all"], default="all")
    parser.add_argument("--alpha-grid", default="1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1,3,10")
    parser.add_argument("--l1-grid", default="0.1,0.5,0.9")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--bias-variance", action="store_true")
    args = parser.parse_args()

    alphas = parse_grid(args.alpha_grid)
    l1_ratios = parse_grid(args.l1_grid)

    X_df, y_series = load_dataset(args.dataset, args.target, Path("data"))
    feature_names = list(X_df.columns)

    X_train, y_train, X_val, y_val, X_test, y_test = train_val_test_split(
        X_df,
        y_series,
        train_size=0.7,
        val_size=0.15,
        seed=args.seed,
    )

    X_train_s, X_val_s, X_test_s, scaler = standardize_train_val_test(X_train, X_val, X_test)

    models_to_run = [args.model] if args.model != "all" else ["ridge", "lasso", "elasticnet"]
    results: Dict[str, Dict[str, float]] = {}
    best_models: Dict[str, object] = {}
    histories: Dict[str, List[Dict[str, float]]] = {}

    for model_name in models_to_run:
        gs_result = run_model_grid_search(
            model_name,
            X_train_s,
            y_train,
            X_val_s,
            y_val,
            alphas,
            l1_ratios,
        )
        histories[model_name] = gs_result.history
        best_model = refit_best_model(
            model_name,
            np.vstack([X_train_s, X_val_s]),
            np.concatenate([y_train, y_val]),
            gs_result.best_params,
        )
        best_models[model_name] = best_model
        results[model_name] = {
            "best_alpha": gs_result.best_params["alpha"],
            "best_l1_ratio": gs_result.best_params.get("l1_ratio", float("nan")),
        }

        train_metrics = evaluate_model(best_model, X_train_s, y_train)
        val_metrics = evaluate_model(best_model, X_val_s, y_val)
        test_metrics = evaluate_model(best_model, X_test_s, y_test)

        results[model_name].update(
            {
                "train_mse": train_metrics["mse"],
                "train_rmse": train_metrics["rmse"],
                "train_r2": train_metrics["r2"],
                "val_mse": val_metrics["mse"],
                "val_rmse": val_metrics["rmse"],
                "val_r2": val_metrics["r2"],
                "test_mse": test_metrics["mse"],
                "test_rmse": test_metrics["rmse"],
                "test_r2": test_metrics["r2"],
            }
        )

        if model_name in ["lasso", "elasticnet"]:
            results[model_name]["non_zero"] = int(np.sum(np.abs(best_model.weights) > 1e-8))

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    if args.plot:
        if set(["ridge", "lasso", "elasticnet"]).issubset(set(models_to_run)):
            ridge_weights = []
            lasso_weights = []
            elastic_weights = []
            for alpha in alphas:
                ridge_weights.append(fit_ridge(X_train_s, y_train, alpha=alpha).weights)
                lasso_weights.append(fit_lasso(X_train_s, y_train, alpha=alpha).weights)
                elastic_weights.append(
                    fit_elasticnet(X_train_s, y_train, alpha=alpha, l1_ratio=0.5).weights
                )
            plot_weight_paths(
                alphas,
                np.vstack(ridge_weights),
                np.vstack(lasso_weights),
                np.vstack(elastic_weights),
                feature_names,
                reports_dir / "weight_paths.png",
            )
            plot_lasso_sparsity_heatmap(
                alphas,
                np.vstack(lasso_weights),
                feature_names,
                reports_dir / "lasso_sparsity_heatmap.png",
            )

        if "ridge" in histories and "lasso" in histories:
            plot_rmse_curves(
                histories["ridge"],
                histories["lasso"],
                reports_dir / "rmse_curves.png",
            )

        if "elasticnet" in histories:
            plot_elasticnet_landscape(
                histories["elasticnet"],
                alphas,
                l1_ratios,
                reports_dir / "elasticnet_landscape.png",
            )

    if args.bias_variance:
        bv_result = estimate_bias_variance_ridge(
            X_train_s,
            y_train,
            X_val_s,
            y_val,
            alphas=alphas,
            n_bootstraps=25,
            seed=args.seed,
        )
        if args.plot:
            plot_bias_variance(
                bv_result.alphas,
                bv_result.bias_sq,
                bv_result.variance,
                bv_result.error,
                reports_dir / "bias_variance_ridge.png",
            )

    summary_lines = ["Regularization Simulator Run Summary"]
    for model_name in models_to_run:
        best_model = best_models[model_name]
        summary_lines.append(f"Model: {model_name}")
        summary_lines.append(f"Best alpha: {results[model_name]['best_alpha']}")
        if model_name == "elasticnet":
            summary_lines.append(f"Best l1_ratio: {results[model_name]['best_l1_ratio']}")
        if model_name in ["lasso", "elasticnet"]:
            summary_lines.append(f"Non-zero coefficients: {results[model_name]['non_zero']}")
        train_summary = summarize_metrics(
            {
                "mse": results[model_name]["train_mse"],
                "rmse": results[model_name]["train_rmse"],
                "r2": results[model_name]["train_r2"],
            }
        )
        val_summary = summarize_metrics(
            {
                "mse": results[model_name]["val_mse"],
                "rmse": results[model_name]["val_rmse"],
                "r2": results[model_name]["val_r2"],
            }
        )
        test_summary = summarize_metrics(
            {
                "mse": results[model_name]["test_mse"],
                "rmse": results[model_name]["test_rmse"],
                "r2": results[model_name]["test_r2"],
            }
        )
        summary_lines.append(f"Train: {train_summary}")
        summary_lines.append(f"Validation: {val_summary}")
        summary_lines.append(f"Test: {test_summary}")
        top_coefs = top_coefficients(best_model.weights, feature_names, k=5)
        top_str = ", ".join([f"{name}={coef:.4f}" for name, coef in top_coefs])
        summary_lines.append(f"Top coefficients: {top_str}")
        summary_lines.append("")

    save_run_summary("\n".join(summary_lines).strip() + "\n", reports_dir / "run_summary.txt")
    save_metrics(results, reports_dir / "metrics.json")

    selected = min(
        models_to_run,
        key=lambda name: results[name]["val_rmse"],
    )
    selected_model = best_models[selected]

    model_metadata = {
        "model": selected,
        "dataset": args.dataset,
        "target": args.target,
        "best_params": results[selected],
        "feature_names": feature_names,
    }

    save_model_npz(
        Path("models") / "best_model.npz",
        selected_model.weights,
        float(selected_model.intercept),
        scaler.mean_,
        scaler.scale_,
        model_metadata,
    )

    print("Run completed. Artifacts saved to reports/ and models/.")
    for model_name in models_to_run:
        print(f"{model_name} best alpha: {results[model_name]['best_alpha']}")
        if model_name == "elasticnet":
            print(f"{model_name} best l1_ratio: {results[model_name]['best_l1_ratio']}")
        print(
            f"{model_name} test RMSE: {results[model_name]['test_rmse']:.4f}, "
            f"R2: {results[model_name]['test_r2']:.4f}"
        )
        if model_name in ["lasso", "elasticnet"]:
            print(f"{model_name} non-zero coefficients: {results[model_name]['non_zero']}")


if __name__ == "__main__":
    main()
