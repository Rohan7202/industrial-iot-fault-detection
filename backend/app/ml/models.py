"""The six required classifiers.

All estimators are wrapped so that preprocessing (variance filtering and
standardisation) happens inside a scikit-learn ``Pipeline``. That guarantees the
scaler statistics are fitted on training data only, never on the test split.
"""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ..config import MODEL_KEYS, RANDOM_STATE


def _svc(**kwargs) -> CalibratedClassifierCV:
    """SVC with calibrated probabilities.

    ``SVC(probability=True)`` is deprecated as of scikit-learn 1.9 (removal in
    1.11) and internally performed the same Platt scaling. Calibrating
    explicitly keeps ``predict_proba`` available for ROC-AUC and the prediction
    endpoint while staying on the supported API.
    """
    return CalibratedClassifierCV(
        SVC(random_state=RANDOM_STATE, **kwargs), ensemble=False, cv=5
    )


def build_estimator(model_key: str) -> BaseEstimator:
    """Instantiate one of the six classifiers by key."""
    if model_key == "logistic_regression":
        return LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
    if model_key == "svm_linear":
        return _svc(kernel="linear")
    if model_key == "svm_poly_2":
        return _svc(kernel="poly", degree=2, gamma="scale", coef0=1.0)
    if model_key == "svm_poly_3":
        return _svc(kernel="poly", degree=3, gamma="scale", coef0=1.0)
    if model_key == "decision_tree":
        return DecisionTreeClassifier(random_state=RANDOM_STATE)
    if model_key == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        )
    raise ValueError(
        f"Unknown model {model_key!r}. Valid keys: {', '.join(MODEL_KEYS)}"
    )
