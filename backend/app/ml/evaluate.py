"""Binary classification metrics.

Positive class is 1 = Faulty, which is the class an operator cares about, so
precision/recall/F1 are reported for it explicitly (``pos_label=1``) rather than
averaged, plus macro figures for balance.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _proba_positive(model, X) -> np.ndarray:
    """Probability of the positive (Faulty) class."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        return proba[:, classes.index(1)]
    # Fall back to a rank score if only decision_function exists.
    scores = model.decision_function(X)
    return 1.0 / (1.0 + np.exp(-np.asarray(scores)))


def evaluate_binary(model, X_test, y_test) -> dict:
    """Compute the full metric set for a fitted binary model."""
    y_true = np.asarray(y_test)
    y_pred = np.asarray(model.predict(X_test))
    y_score = _proba_positive(model, X_test)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    try:
        auc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        auc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix": {
            "labels": ["Normal", "Faulty"],
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "support": {
            "normal": int((y_true == 0).sum()),
            "faulty": int((y_true == 1).sum()),
        },
    }
