"""Single-reading inference shared by the API and the CLI."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import CLASS_NAMES, MODEL_LABELS
from ..schema import CANONICAL_NAMES, FEATURE_COLUMNS


def predict_reading(pipe, reference_scaler, readings: dict[str, float], sigma: float, seed: int) -> dict:
    """Predict Normal/Faulty for one sensor reading, optionally noised.

    ``readings`` maps canonical feature keys to raw physical values.
    """
    from .noise import standardized_noise

    row = pd.DataFrame([{c: float(readings[c]) for c in FEATURE_COLUMNS}])
    # Only the informative features the pipeline was trained on are used; the
    # constant columns are carried along for display and then dropped.
    model_features = [c for c in FEATURE_COLUMNS if c in list(reference_scaler.feature_names_in_)]
    used = standardized_noise(row, reference_scaler, model_features, sigma, seed=seed)

    proba = pipe.predict_proba(used[model_features])[0]
    classes = list(pipe.classes_)
    p_faulty = float(proba[classes.index(1)])
    p_normal = float(proba[classes.index(0)])
    label = int(classes[int(np.argmax(proba))])

    kept = [CANONICAL_NAMES[c] for c in model_features]
    dropped = [CANONICAL_NAMES[c] for c in FEATURE_COLUMNS if c not in model_features]

    return {
        "prediction": label,
        "prediction_label": CLASS_NAMES[label],
        "probability_faulty": round(p_faulty, 6),
        "probability_normal": round(p_normal, 6),
        "noise_sigma": sigma,
        "probabilities": [
            {"label": CLASS_NAMES[0], "value": round(p_normal, 6)},
            {"label": CLASS_NAMES[1], "value": round(p_faulty, 6)},
        ],
        "features_used": kept,
        "features_dropped_zero_variance": dropped,
        "input": {
            "raw": {CANONICAL_NAMES[c]: round(float(readings[c]), 4) for c in FEATURE_COLUMNS},
            "after_noise": {
                CANONICAL_NAMES[c]: round(float(used.iloc[0][c]), 4)
                for c in FEATURE_COLUMNS
            },
        },
    }


def model_display_name(key: str) -> str:
    return MODEL_LABELS.get(key, key)
