"""The full noise-robustness experiment.

Design
------
One stratified 80:20 split (``random_state=42``) is created once from the binary
labels and reused by every cell, so all models see identical rows.

Arm A ("matched") - 6 models x 4 noise levels = 24 cells
    Train on data corrupted at sigma; evaluate on a *separate* test split
    corrupted at the same sigma.

Arm B ("robustness") - 6 models x 3 noise levels = 18 cells
    Train on clean data only; evaluate on test data corrupted at sigma > 0.
    These reuse the fitted sigma = 0 estimators, because a clean-trained model
    is by definition the same object - no refitting and no new randomness.

Preprocessing (zero-variance removal + standardisation) sits inside each
pipeline, so it is fitted on that cell's training data only.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold

from ..config import (
    ARTIFACT_DIR,
    LABEL_MAP,
    MODEL_DIR,
    MODEL_KEYS,
    MODEL_LABELS,
    MODEL_FAMILY,
    NOISE_LEVELS,
    RANDOM_STATE,
    RESULTS_JSON,
    ROBUSTNESS_TEST_LEVELS,
    TEST_SIZE,
)
from ..schema import FEATURE_COLUMNS, clean_and_map, is_constant
from .evaluate import evaluate_binary
from .models import build_estimator
from .noise import add_noise, fit_reference_scaler
from .signal import assess_signal


def build_pipeline(model_key: str) -> Pipeline:
    """VarianceThreshold -> StandardScaler -> estimator (all fitted on train).

    ``VarianceThreshold`` stays in as a defensive guard, but the authoritative
    constant-feature removal happens *before* noise injection (see
    ``run_experiment``). Ordering matters: additive noise gives a constant
    column non-zero variance, so filtering after noising would let these
    meaningless columns back into the model.
    """
    return Pipeline(
        steps=[
            ("variance", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler()),
            ("model", build_estimator(model_key)),
        ]
    )


def find_constant_features(X: pd.DataFrame, columns: list[str]) -> list[str]:
    """Zero-variance columns, measured on clean training data only."""
    return [c for c in columns if is_constant(X[c])]


def run_experiment(df_raw: pd.DataFrame, *, persist: bool = True) -> dict:
    """Execute all 42 cells and return the result payload."""
    frame, report = clean_and_map(df_raw)

    X_full = frame[list(FEATURE_COLUMNS)]
    y = frame["normal"]

    X_tr_full, X_te_full, y_train, y_test = train_test_split(
        X_full, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # Constant features are identified on the CLEAN training split and removed
    # before any noise is injected. Gaussian noise would otherwise give these
    # columns non-zero variance and smuggle them back into the model.
    constant = find_constant_features(X_tr_full, list(FEATURE_COLUMNS))
    model_features = [c for c in FEATURE_COLUMNS if c not in constant]

    X_train = X_tr_full[model_features]
    X_test = X_te_full[model_features]

    # Standardised space for noise is defined by the clean training split.
    reference_scaler = fit_reference_scaler(X_train, model_features)

    # Statistical check for any feature/label association, so a near-baseline
    # result set is reported as a dataset property rather than looking broken.
    signal = assess_signal(X_train, y_train)

    # Pre-corrupt the test split once per sigma; reused by every model.
    noisy_test = {
        sigma: add_noise(
            X_test,
            reference_scaler,
            model_features,
            sigma,
            split="test",
            base_seed=RANDOM_STATE,
        )
        for sigma in NOISE_LEVELS
    }
    noisy_train = {
        sigma: add_noise(
            X_train,
            reference_scaler,
            model_features,
            sigma,
            split="train",
            base_seed=RANDOM_STATE,
        )
        for sigma in NOISE_LEVELS
    }

    cells: list[dict] = []
    fitted: dict[tuple[str, float], Pipeline] = {}

    for model_key in MODEL_KEYS:
        for sigma in NOISE_LEVELS:
            started = time.perf_counter()
            pipe = build_pipeline(model_key)
            pipe.fit(noisy_train[sigma], y_train)
            fit_seconds = time.perf_counter() - started
            fitted[(model_key, sigma)] = pipe

            metrics = evaluate_binary(pipe, noisy_test[sigma], y_test)
            selected = [
                model_features[i]
                for i, keep in enumerate(
                    pipe.named_steps["variance"].get_support()
                )
                if keep
            ]
            cells.append(
                {
                    "arm": "matched",
                    "model": model_key,
                    "model_label": MODEL_LABELS[model_key],
                    "family": MODEL_FAMILY[model_key],
                    "train_sigma": sigma,
                    "test_sigma": sigma,
                    "n_train": int(len(y_train)),
                    "n_test": int(len(y_test)),
                    "features_used": selected,
                    "fit_seconds": round(fit_seconds, 4),
                    **metrics,
                }
            )

    # --- Arm B: clean-trained models against noisy test data -----------------
    for model_key in MODEL_KEYS:
        clean_pipe = fitted[(model_key, 0.0)]
        for sigma in ROBUSTNESS_TEST_LEVELS:
            metrics = evaluate_binary(clean_pipe, noisy_test[sigma], y_test)
            cells.append(
                {
                    "arm": "robustness",
                    "model": model_key,
                    "model_label": MODEL_LABELS[model_key],
                    "family": MODEL_FAMILY[model_key],
                    "train_sigma": 0.0,
                    "test_sigma": sigma,
                    "n_train": int(len(y_train)),
                    "n_test": int(len(y_test)),
                    "features_used": [
                        model_features[i]
                        for i, keep in enumerate(
                            clean_pipe.named_steps["variance"].get_support()
                        )
                        if keep
                    ],
                    "fit_seconds": 0.0,  # reused from the sigma = 0 cell
                    **metrics,
                }
            )

    if persist:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        for (model_key, sigma), pipe in fitted.items():
            joblib.dump(pipe, MODEL_DIR / f"{model_key}__sigma_{sigma:g}.joblib")
        joblib.dump(reference_scaler, MODEL_DIR / "noise_reference_scaler.joblib")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": report.as_dict(),
        "features": {
            "all": list(FEATURE_COLUMNS),
            "constant_dropped": constant,
            "used_for_training": model_features,
            "note": (
                "Constant (zero-variance) features are detected on the clean "
                "training split and removed before noise is injected, so they "
                "never enter any model."
            ),
        },
        "label_mapping": {
            "map": {str(k): v for k, v in LABEL_MAP.items()},
            "description": (
                "Original labels 0 = No Fault, 1 = Bearing Fault, 2 = Overheating "
                "are mapped to binary 0 = Normal, 1 = Faulty. Original label 0 "
                "becomes Normal; original labels 1 and 2 both become Faulty."
            ),
        },
        "design": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "noise_levels": list(NOISE_LEVELS),
            "noise_space": "standardized (standard deviation of training-set z-scores)",
            "positive_class": "Faulty",
            "n_models": len(MODEL_KEYS),
            "n_matched_cells": len(MODEL_KEYS) * len(NOISE_LEVELS),
            "n_robustness_cells": len(MODEL_KEYS) * len(ROBUSTNESS_TEST_LEVELS),
            "preprocessing": (
                "VarianceThreshold(0) -> StandardScaler -> estimator, fitted "
                "inside the pipeline on training data only"
            ),
        },
        "signal_assessment": signal,
        "cells": cells,
    }

    if persist:
        RESULTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload
