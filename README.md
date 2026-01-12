# Regularization Simulator (L1 vs L2 vs ElasticNet)

## Overview
This project demonstrates the practical differences between L1, L2, and Elastic Net regularization on a real regression dataset. It implements all models from scratch without scikit-learn fitting, performs grid search on validation RMSE, and produces reproducible figures and artifacts.

## Regularization objectives
Given data matrix X in R^{N x D} and target y in R^N, with weights w in R^D and intercept b:

Ordinary least squares (OLS)
(1/2N) ||y - (Xw + b)||^2

Ridge (L2)
(1/2N) ||y - (Xw + b)||^2 + (alpha/2) ||w||^2

Lasso (L1)
(1/2N) ||y - (Xw + b)||^2 + alpha ||w||_1

Elastic Net
(1/2N) ||y - (Xw + b)||^2 + alpha [ l1_ratio ||w||_1 + (1 - l1_ratio)/2 ||w||^2 ]

## Weight shrinkage and sparsity
L2 regularization shrinks weights continuously because the penalty is smooth and quadratic. L1 regularization applies soft-thresholding in coordinate descent, which sets coefficients to exact zeros once their contribution is smaller than the threshold. Elastic Net combines both effects, encouraging sparsity while stabilizing correlated features.

## Bias-variance tradeoff math and estimation
For a predictor f_hat trained on a sample, the expected error at a point x decomposes as:

Bias^2(x) = (E[f_hat(x)] - f(x))^2
Variance(x) = E[(f_hat(x) - E[f_hat(x)])^2]
Expected error(x) = Bias^2(x) + Variance(x) + noise

In this repo, bias and variance are estimated empirically using bootstrap resampling. For each alpha, multiple models are fit on bootstrap samples of the training set, predictions are collected on a fixed evaluation set, and bias^2 and variance are computed by averaging over the evaluation points.

## Dataset and preprocessing
The default dataset is UCI Wine Quality (red). Data is downloaded once into data/ and cached. The pipeline uses a deterministic train/validation/test split and standardizes features based on the training set only. The intercept is not regularized by centering X and y within each model fit.

## How to run
Install dependencies:

```
pip install -r requirements.txt
```

Run all models with plots:

```
python -m src.cli --dataset wine-red --target quality --model all --plot
```

Run a single model:

```
python -m src.cli --dataset wine-red --target quality --model ridge --alpha-grid 1e-4,1e-3,1e-2,1e-1,1 --plot
```

Run Elastic Net with custom l1 grid:

```
python -m src.cli --dataset wine-red --target quality --model elasticnet --alpha-grid 1e-4,1e-3,1e-2,1e-1 --l1-grid 0.1,0.5,0.9 --plot
```

Bias-variance demo:

```
python -m src.cli --bias-variance --model ridge --plot
```

## CLI options
--dataset, --target, --model, --alpha-grid, --l1-grid, --seed, --plot, --bias-variance

## Outputs
Artifacts are saved under reports/ and models/:
- reports/metrics.json
- reports/run_summary.txt
- reports/weight_paths.png
- reports/lasso_sparsity_heatmap.png
- reports/rmse_curves.png
- reports/elasticnet_landscape.png
- reports/bias_variance_ridge.png
- models/best_model.npz

## Notes on standardization and intercept
- Features are standardized using training mean and standard deviation.
- Validation and test sets are transformed using the training scaler.
- Intercepts are not regularized by centering X and y during model fitting.
- L1 and Elastic Net are sensitive to feature scaling, so standardization is critical for fair comparisons.
