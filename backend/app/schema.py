"""Dataset schema: expected columns, alias resolution and validation.

The loader accepts the exact Kaggle export but tolerates harmless header
variation (case, whitespace, degree-symbol spelling) because CSV round-trips
through spreadsheet software routinely mangle column names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from .config import LABEL_MAP

DATETIME_COLUMN = "datetime"
LABEL_COLUMN = "fault_label"

# Canonical feature columns (label and timestamp excluded).
FEATURE_COLUMNS: tuple[str, ...] = (
    "vibration_mm_s",
    "temperature_c",
    "pressure_bar",
    "rms_vibration",
    "mean_temp",
)

CANONICAL_NAMES: dict[str, str] = {
    "vibration_mm_s": "Vibration (mm/s)",
    "temperature_c": "Temperature (°C)",
    "pressure_bar": "Pressure (bar)",
    "rms_vibration": "RMS Vibration",
    "mean_temp": "Mean Temp",
    "fault_label": "Fault Label",
    "datetime": "DateTime",
}

# Lower-cased, symbol-stripped alias -> canonical key.
_ALIASES: dict[str, str] = {
    "datetime": DATETIME_COLUMN,
    "date": DATETIME_COLUMN,
    "timestamp": DATETIME_COLUMN,
    "vibration": "vibration_mm_s",
    "vibrationmms": "vibration_mm_s",
    "vibrationm/sec": "vibration_mm_s",
    "temperature": "temperature_c",
    "temperaturec": "temperature_c",
    "temperaturedegc": "temperature_c",
    "pressure": "pressure_bar",
    "pressurebar": "pressure_bar",
    "rmsvibration": "rms_vibration",
    "rmvibration": "rms_vibration",
    "meantemp": "mean_temp",
    "meantemperature": "mean_temp",
    "faultlabel": LABEL_COLUMN,
    "fault": LABEL_COLUMN,
    "label": LABEL_COLUMN,
    "target": LABEL_COLUMN,
}

_REQUIRED = (LABEL_COLUMN, *FEATURE_COLUMNS)


def is_constant(series: pd.Series) -> bool:
    """True if a column carries no information (zero variance).

    A strict ``std == 0`` test is unreliable: pandas sums in a different order
    after row reordering (e.g. a train/test split), which turns an exactly
    constant column's standard deviation into ~1e-14. The tolerance is scaled to
    the column magnitude so it is safe for both 0.6 and 130.0-scale features.
    """
    std = float(series.std(ddof=0))
    if std != std:  # NaN
        return False
    mean = abs(float(series.mean()))
    return std <= max(1e-12, 1e-12 * mean)


class SchemaError(ValueError):
    """Raised when an uploaded or on-disk CSV cannot be used as sensor data."""


def _normalise(name: str) -> str:
    """Strip all non-alphanumerics and lower-case a column name for matching.

    ``"Vibration (mm/s)"`` -> ``"vibrationmms"``
    ``"Temperature (°C)"`` -> ``"temperaturec"``
    """
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def resolve_columns(df: pd.DataFrame) -> dict[str, str]:
    """Map canonical keys to the actual column names present in ``df``."""
    resolved: dict[str, str] = {}
    for original in df.columns:
        key = _ALIASES.get(_normalise(original))
        if key and key not in resolved:
            resolved[key] = original
    missing = [CANONICAL_NAMES[c] for c in _REQUIRED if c not in resolved]
    if missing:
        raise SchemaError(
            "Missing required column(s): "
            + ", ".join(missing)
            + ". Found: "
            + ", ".join(map(str, df.columns))
        )
    return resolved


@dataclass(frozen=True)
class DatasetReport:
    """Structural facts about a loaded dataset."""

    n_rows: int
    n_columns: int
    columns: list[str]
    original_label_counts: dict[int, int]
    binary_label_counts: dict[int, int]
    feature_ranges: dict[str, dict[str, float]]
    constant_features: list[str]
    dropped_rows: int

    def as_dict(self) -> dict:
        return {
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "columns": self.columns,
            "original_label_counts": self.original_label_counts,
            "binary_label_counts": self.binary_label_counts,
            "feature_ranges": self.feature_ranges,
            "constant_features": self.constant_features,
            "dropped_rows": self.dropped_rows,
        }


def clean_and_map(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, DatasetReport]:
    """Normalise a raw sensor dataframe to canonical columns and binary labels.

    Steps
    -----
    1. Resolve header aliases to canonical keys.
    2. Coerce sensor columns and the label to numeric; drop unusable rows.
    3. Map original labels {0,1,2} -> binary {0,1} via ``config.LABEL_MAP``.
    4. Detect zero-variance ("constant") sensor columns and report them.
    """
    resolved = resolve_columns(df_raw)
    n_input = len(df_raw)

    frame = pd.DataFrame(index=df_raw.index)
    for key in FEATURE_COLUMNS:
        frame[key] = pd.to_numeric(df_raw[resolved[key]], errors="coerce")
    frame[LABEL_COLUMN] = pd.to_numeric(df_raw[resolved[LABEL_COLUMN]], errors="coerce")

    frame = frame.dropna(subset=[LABEL_COLUMN, *FEATURE_COLUMNS])
    frame[LABEL_COLUMN] = frame[LABEL_COLUMN].round().astype(int)
    dropped = n_input - len(frame)

    unknown = sorted(set(frame[LABEL_COLUMN].unique()) - set(LABEL_MAP))
    if unknown:
        raise SchemaError(
            f"Unexpected Fault Label value(s) {unknown}. Expected {sorted(LABEL_MAP)} "
            "matching 0 = No Fault, 1 = Bearing Fault, 2 = Overheating."
        )
    if frame.empty:
        raise SchemaError("Dataset has no usable numeric sensor rows.")

    original_counts = {
        int(k): int(v) for k, v in frame[LABEL_COLUMN].value_counts().sort_index().items()
    }
    frame["normal"] = frame[LABEL_COLUMN].map(LABEL_MAP).astype(int)
    binary_counts = {
        int(k): int(v)
        for k, v in frame["normal"].value_counts().sort_index().items()
        if int(k) in (0, 1)
    }

    if frame["normal"].nunique() < 2:
        raise SchemaError(
            "Binary mapping produced a single class; cannot train a classifier."
        )

    feature_ranges = {}
    constant_features: list[str] = []
    for col in FEATURE_COLUMNS:
        col_series = frame[col]
        std = float(col_series.std(ddof=0))
        feature_ranges[col] = {
            "min": float(col_series.min()),
            "max": float(col_series.max()),
            "mean": float(col_series.mean()),
            "std": std,
            "unique_values": int(col_series.nunique()),
        }
        if is_constant(col_series):
            constant_features.append(col)

    report = DatasetReport(
        n_rows=int(len(frame)),
        n_columns=int(len(df_raw.columns)),
        columns=[CANONICAL_NAMES[c] for c in _REQUIRED],
        original_label_counts=original_counts,
        binary_label_counts=binary_counts,
        feature_ranges=feature_ranges,
        constant_features=constant_features,
        dropped_rows=int(dropped),
    )
    return frame, report
