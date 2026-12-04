"""Gaussian noise injection in standardised feature space.

Design note
-----------
Raw-unit noise is not meaningful here: vibration spans ~0.1-1.0 mm/s while
temperature spans ~50-130 degC, so sigma = 0.3 would destroy the vibration
signal while barely perturbing temperature. Instead each feature is
standardised with statistics fitted on the *training split only*, Gaussian
noise with standard deviation ``sigma`` is added there, and the result is
mapped back to raw units. A sigma of 0.1 therefore means "0.1 training-set
standard deviations" for every sensor equally.

The realisation is seeded per (condition, split) and reused across all six
models, so model comparisons differ only by estimator, never by noise draw.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _seed_for(sigma: float, split: str, base_seed: int) -> int:
    """Deterministic, order-independent seed for a (sigma, split) pair."""
    tag = zlib.crc32(f"{split}:{sigma:.4f}".encode())
    return (base_seed + tag) % (2**32 - 1)


def fit_reference_scaler(
    X_train: pd.DataFrame, columns: list[str]
) -> StandardScaler:
    """Fit the scaler that defines the standardized space for noise."""
    return StandardScaler().fit(X_train[columns])


def add_noise(
    X: pd.DataFrame,
    scaler: StandardScaler,
    columns: list[str],
    sigma: float,
    *,
    split: str,
    base_seed: int,
) -> pd.DataFrame:
    """Add Gaussian noise of ``sigma`` standard deviations.

    ``sigma == 0`` returns the frame unchanged (clean baseline).
    """
    if sigma == 0:
        return X.copy()

    rng = np.random.default_rng(_seed_for(sigma, split, base_seed))
    scaled = scaler.transform(X[columns])
    noisy = scaled + rng.normal(0.0, sigma, size=scaled.shape)
    raw = scaler.inverse_transform(noisy)

    out = X.copy()
    out[columns] = raw
    return out


def standardized_noise(
    values: pd.DataFrame,
    scaler: StandardScaler,
    columns: list[str],
    sigma: float,
    *,
    seed: int,
) -> pd.DataFrame:
    """Apply noise to a single inference sample (no reproducibility tag needed)."""
    if sigma == 0:
        return values.copy()
    rng = np.random.default_rng(seed)
    noisy = scaler.transform(values[columns]) + rng.normal(0.0, sigma, values[columns].shape)
    out = values.copy()
    out[columns] = scaler.inverse_transform(noisy)
    return out
