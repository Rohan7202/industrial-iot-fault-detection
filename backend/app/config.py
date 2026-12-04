"""Application configuration and ML constants.

Every experimental constant lives here so the API, the CLI pipeline and the
frontend labels can never drift out of sync.
"""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent

# --- Data -------------------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", REPO_ROOT / "data"))
DATASET_FILENAME = "industrial_fault_detection_data_1000.csv"
DEFAULT_DATASET_PATH = DATA_DIR / DATASET_FILENAME

# --- Experiment design ------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# The four experimental noise conditions, in standardised units.
NOISE_LEVELS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3)

# Arm A: train and evaluate under the same noise condition (24 cells).
# Arm B: train clean, evaluate under each non-zero noise level (18 cells).
ROBUSTNESS_TEST_LEVELS: tuple[float, ...] = (0.1, 0.2, 0.3)

# --- Label mapping ----------------------------------------------------------
# Original Kaggle labels: 0 = No Fault, 1 = Bearing Fault, 2 = Overheating.
# Academic requirement: binary Normal (0) vs Faulty (1).
LABEL_MAP: dict[int, int] = {0: 0, 1: 1, 2: 1}
CLASS_NAMES: dict[int, str] = {0: "Normal", 1: "Faulty"}
ORIGINAL_LABEL_NAMES: dict[int, str] = {
    0: "No Fault",
    1: "Bearing Fault",
    2: "Overheating",
}

# --- Model registry ---------------------------------------------------------
MODEL_KEYS: tuple[str, ...] = (
    "logistic_regression",
    "svm_linear",
    "svm_poly_2",
    "svm_poly_3",
    "decision_tree",
    "random_forest",
)

MODEL_LABELS: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "svm_linear": "SVM (Linear)",
    "svm_poly_2": "SVM (Poly, degree 2)",
    "svm_poly_3": "SVM (Poly, degree 3)",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}

MODEL_FAMILY: dict[str, str] = {
    "logistic_regression": "Linear",
    "svm_linear": "Kernel SVM",
    "svm_poly_2": "Kernel SVM",
    "svm_poly_3": "Kernel SVM",
    "decision_tree": "Tree",
    "random_forest": "Ensemble",
}

# --- CORS -------------------------------------------------------------------
# Comma-separated list of allowed frontend origins.
_default_origins = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173"
ALLOWED_ORIGINS: list[str] = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", _default_origins).split(",")
    if o.strip()
]
# Render static sites are served from https://<name>.onrender.com; allow any
# onrender.com subdomain unless the operator pins an explicit list.
ALLOW_ANY_ONRENDER = os.getenv("ALLOW_ANY_ONRENDER", "1") == "1"

# --- Artifacts --------------------------------------------------------------
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", BACKEND_DIR / "artifacts"))
RESULTS_JSON = ARTIFACT_DIR / "experiment_results.json"
MODEL_DIR = ARTIFACT_DIR / "models"
