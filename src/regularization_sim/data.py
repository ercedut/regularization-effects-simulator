# Author: Emrullah Erce Dutkan
"""Dataset download and loading utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
from urllib.request import urlretrieve

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    url: str
    filename: str
    delimiter: str


DATASETS = {
    "wine-red": DatasetConfig(
        name="wine-red",
        url=(
            "https://archive.ics.uci.edu/ml/machine-learning-databases/"
            "wine-quality/winequality-red.csv"
        ),
        filename="winequality-red.csv",
        delimiter=";",
    ),
}


def _download_if_needed(config: DatasetConfig, data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    target_path = data_dir / config.filename
    if not target_path.exists():
        urlretrieve(config.url, target_path)
    return target_path


def load_dataset(
    name: str,
    target: str,
    data_dir: Path,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load dataset as features and target series."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")
    config = DATASETS[name]
    path = _download_if_needed(config, data_dir)
    df = pd.read_csv(path, delimiter=config.delimiter)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataset")
    y = df[target].astype(float)
    X = df.drop(columns=[target])
    return X, y


def train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_size: float,
    val_size: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into train/val/test arrays with shuffling."""
    if train_size + val_size >= 1.0:
        raise ValueError("train_size + val_size must be < 1")
    n_samples = len(X)
    rng = np.random.default_rng(seed)
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    n_train = int(n_samples * train_size)
    n_val = int(n_samples * val_size)
    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    X_np = X.to_numpy(dtype=float)
    y_np = y.to_numpy(dtype=float)

    return (
        X_np[train_idx],
        y_np[train_idx],
        X_np[val_idx],
        y_np[val_idx],
        X_np[test_idx],
        y_np[test_idx],
    )
