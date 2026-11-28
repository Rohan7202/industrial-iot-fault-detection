"""Dataset signal diagnostics.

Why this exists
---------------
A pure noise dataset still trains: every estimator happily fits, and the
resulting metrics are all near the majority-class baseline. Without an explicit
diagnostic, a dashboard showing F1 = 0 across 42 cells looks like a bug rather
than a finding.

This module answers one question with a statistical test rather than an
assertion: *is there any detectable association between the sensor readings and
the fault label?* It reports a 5-fold cross-validated ROC-AUC alongside a
label-permutation null distribution, which yields an empirical p-value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import CV_FOLDS, RANDOM_STATE
from ..schema import CANONICAL_NAMES


def _cv_auc(X: np.ndarray, y: np.ndarray, seed: int, n_trees: int = 100) -> float:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=n_trees, random_state=seed, n_jobs=-1)),
        ]
    )
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    return float(np.mean(scores))


def assess_signal(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_permutations: int = 20,
    seed: int = RANDOM_STATE,
) -> dict:
    """Permutation test for feature/label association.

    Returns the observed cross-validated AUC, the null distribution summary, an
    empirical p-value, and a plain-language verdict for the UI.
    """
    feature_names = list(X.columns)
    Xv = X.to_numpy(dtype=float)
    yv = np.asarray(y)

    observed = _cv_auc(Xv, yv, seed)

    rng = np.random.default_rng(seed)
    null = np.array([_cv_auc(Xv, rng.permutation(yv), seed) for _ in range(n_permutations)])

    # +1 correction avoids reporting p = 0 from a finite permutation sample.
    p_value = float((np.sum(null >= observed) + 1) / (n_permutations + 1))
    threshold = 0.05
    detectable = p_value <= threshold

    per_feature = {}
    for col in feature_names:
        per_feature[CANONICAL_NAMES[col]] = round(float(X[col].corr(y.astype(float))), 4)

    class_means = {}
    for cls, label in ((0, "Normal"), (1, "Faulty")):
        mask = yv == cls
        class_means[label] = {
            CANONICAL_NAMES[c]: round(float(X.loc[mask, c].mean()), 4) for c in feature_names
        }

    majority = float(max(np.mean(yv == 0), np.mean(yv == 1)))

    if detectable:
        verdict = (
            "A statistically detectable association between the sensor readings "
            "and the fault label was found; the classifiers are learning real "
            "structure."
        )
    else:
        verdict = (
            "No statistically detectable association between the sensor readings "
            "and the fault label was found. Observed cross-validated AUC is "
            "indistinguishable from the label-permutation null, so every model is "
            "effectively predicting the majority class. Metrics near the "
            "majority-class baseline are the correct result for this dataset, not "
            "a pipeline failure."
        )

    return {
        "observed_cv_auc": round(observed, 4),
        "null_auc_mean": round(float(null.mean()), 4),
        "null_auc_std": round(float(null.std()), 4),
        "null_auc_max": round(float(null.max()), 4),
        "p_value": round(p_value, 4),
        "n_permutations": n_permutations,
        "alpha": threshold,
        "signal_detectable": bool(detectable),
        "majority_class_baseline_accuracy": round(majority, 4),
        "per_feature_correlation": per_feature,
        "class_conditional_means": class_means,
        "verdict": verdict,
        "method": (
            f"5-fold stratified cross-validated ROC-AUC with a random forest, "
            f"compared against {n_permutations} label permutations. Empirical "
            f"p-value = (count(null >= observed) + 1) / (n_permutations + 1)."
        ),
    }
