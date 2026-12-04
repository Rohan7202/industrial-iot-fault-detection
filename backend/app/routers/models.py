"""Model catalogue endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from ..config import MODEL_FAMILY, MODEL_KEYS, MODEL_LABELS, NOISE_LEVELS

router = APIRouter(prefix="/models", tags=["models"])

DESCRIPTIONS = {
    "logistic_regression": (
        "Linear baseline on standardised sensor readings. Produces calibrated "
        "probabilities natively."
    ),
    "svm_linear": (
        "Linear-kernel support vector machine with Platt-calibrated "
        "probabilities."
    ),
    "svm_poly_2": (
        "Degree-2 polynomial kernel, capturing pairwise sensor interactions."
    ),
    "svm_poly_3": (
        "Degree-3 polynomial kernel, capturing three-way sensor interactions."
    ),
    "decision_tree": (
        "Unpruned CART tree. Highly interpretable, but brittle under noise."
    ),
    "random_forest": (
        "300-tree bagged ensemble. Usually the strongest and most "
        "noise-tolerant of the six."
    ),
}


@router.get("")
def list_models() -> dict:
    return {
        "models": [
            {
                "key": key,
                "label": MODEL_LABELS[key],
                "family": MODEL_FAMILY[key],
                "description": DESCRIPTIONS[key],
            }
            for key in MODEL_KEYS
        ],
        "noise_levels": list(NOISE_LEVELS),
    }
