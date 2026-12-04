"""Test fixture generator - NOT the Kaggle dataset.

This produces a small synthetic CSV purely so the test suite can exercise the
loader, label mapping, experiment runner and API without the real data file.
It is never loaded by the application, never written to data/, and never
surfaced in the UI. Any metric produced from it is meaningless.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LABEL_MAP


def make_fixture(n_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Coarse class proportions mirroring the documented Kaggle label counts,
    # so stratified splitting and the binary mapping behave realistically.
    labels = np.array([0] * 609 + [1] * 303 + [2] * 88)
    labels = labels[rng.permutation(len(labels))]

    vibration = rng.uniform(0.1, 1.0, n_rows)
    temperature = np.where(
        labels == 2,
        rng.uniform(95.0, 130.0, n_rows),
        rng.uniform(50.0, 110.0, n_rows),
    )
    pressure = rng.uniform(7.0, 10.0, n_rows)

    return pd.DataFrame(
        {
            "DateTime": pd.date_range("2023-03-10", periods=n_rows, freq="min").astype(str),
            "Vibration (mm/s)": vibration.round(6),
            "Temperature (°C)": temperature.round(6),
            "Pressure (bar)": pressure.round(6),
            "RMS Vibration": 0.6016565374721807,
            "Mean Temp": 90.56138441433629,
            "Fault Label": labels,
        }
    )


def binary_balance(df: pd.DataFrame) -> dict[int, int]:
    mapped = df["Fault Label"].map(LABEL_MAP)
    return {int(k): int(v) for k, v in mapped.value_counts().sort_index().items()}
