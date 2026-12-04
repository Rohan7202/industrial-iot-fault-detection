"""Test suite. Uses a synthetic fixture only - never the Kaggle dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import LABEL_MAP, MODEL_KEYS, NOISE_LEVELS  # noqa: E402
from app.fixtures import make_fixture  # noqa: E402
from app.ml.experiment import run_experiment  # noqa: E402
from app.schema import FEATURE_COLUMNS, SchemaError, clean_and_map  # noqa: E402


REAL_CSV = BACKEND_DIR.parent / "data" / "industrial_fault_detection_data_1000.csv"
real_data = pytest.mark.skipif(
    not REAL_CSV.exists(), reason="real Kaggle CSV not present in data/"
)


@pytest.fixture(scope="module")
def fixture_csv(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("data") / "fixture.csv"
    make_fixture().to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def frame(fixture_csv) -> pd.DataFrame:
    return pd.read_csv(fixture_csv)


@pytest.fixture(scope="module")
def results(frame) -> dict:
    return run_experiment(frame, persist=True)


# --- schema / label mapping -------------------------------------------------
def test_label_mapping_is_binary_and_documented():
    assert LABEL_MAP == {0: 0, 1: 1, 2: 1}


def test_clean_and_map_produces_binary_labels(frame):
    cleaned, report = clean_and_map(frame)
    assert set(cleaned["normal"].unique()) == {0, 1}
    assert report.original_label_counts == {0: 609, 1: 303, 2: 88}
    # label 0 -> Normal, labels 1 and 2 -> Faulty
    assert report.binary_label_counts[0] == 609
    assert report.binary_label_counts[1] == 303 + 88


def test_constant_features_detected(frame):
    _, report = clean_and_map(frame)
    assert set(report.constant_features) == {"rms_vibration", "mean_temp"}


def test_schema_error_on_missing_column(frame):
    with pytest.raises(SchemaError):
        clean_and_map(frame.drop(columns=["Temperature (°C)"]))


def test_schema_error_on_unknown_label(frame):
    bad = frame.copy()
    bad.loc[0, "Fault Label"] = 7
    with pytest.raises(SchemaError):
        clean_and_map(bad)


def test_column_alias_tolerance(frame):
    renamed = frame.rename(
        columns={
            "Vibration (mm/s)": "vibration",
            "Temperature (°C)": "Temperature",
            "Pressure (bar)": "pressure",
            "Fault Label": "fault_label",
        }
    )
    cleaned, _ = clean_and_map(renamed)
    assert len(cleaned) == len(frame)


# --- experiment ------------------------------------------------------------
def test_experiment_produces_42_cells(results):
    matched = [c for c in results["cells"] if c["arm"] == "matched"]
    robustness = [c for c in results["cells"] if c["arm"] == "robustness"]
    assert len(matched) == len(MODEL_KEYS) * len(NOISE_LEVELS) == 24
    assert len(robustness) == len(MODEL_KEYS) * 3 == 18
    assert len(results["cells"]) == 42


def test_all_six_models_present(results):
    assert {c["model"] for c in results["cells"]} == set(MODEL_KEYS)


def test_all_four_noise_levels_present(results):
    matched = [c for c in results["cells"] if c["arm"] == "matched"]
    assert {c["test_sigma"] for c in matched} == set(NOISE_LEVELS)


def test_metrics_and_confusion_matrix_present(results):
    for cell in results["cells"]:
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            assert 0.0 <= cell[metric] <= 1.0
        cm = cell["confusion_matrix"]["matrix"]
        assert len(cm) == 2 and len(cm[0]) == 2
        total = sum(sum(row) for row in cm)
        assert total == cell["n_test"]


def test_constant_features_excluded_from_training(results):
    for cell in results["cells"]:
        assert "rms_vibration" not in cell["features_used"]
        assert "mean_temp" not in cell["features_used"]


def test_robustness_cells_train_on_clean_only(results):
    for cell in results["cells"]:
        if cell["arm"] == "robustness":
            assert cell["train_sigma"] == 0.0
            assert cell["test_sigma"] > 0.0


def test_split_is_identical_across_cells(results):
    matched = [c for c in results["cells"] if c["arm"] == "matched"]
    assert len({c["n_train"] for c in matched}) == 1
    assert len({c["n_test"] for c in matched}) == 1


# --- API -------------------------------------------------------------------
@pytest.fixture(scope="module")
def client(results):
    from app.main import app
    from app.services.store import state

    state.results = results
    state.load_dataframe(make_fixture(), name="fixture.csv", source="bundled")
    state.results = results
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"


def test_dataset_summary_flags_constant_features(client):
    body = client.get("/api/dataset/summary").json()
    names = {c["name"] for c in body["constant_features"]}
    assert names == {"RMS Vibration", "Mean Temp"}
    assert body["binary_label_counts"]["1"] == 391


def test_results_endpoint_filters(client):
    assert client.get("/api/experiment/results").json()["n_cells"] == 42
    assert (
        client.get("/api/experiment/results", params={"arm": "matched"}).json()["n_cells"]
        == 24
    )
    assert (
        client.get(
            "/api/experiment/results", params={"arm": "matched", "model": "svm_poly_3"}
        ).json()["n_cells"]
        == 4
    )


def test_curves_have_one_series_per_model(client):
    body = client.get("/api/experiment/curves").json()
    assert len(body["matched"]) == 6
    assert len(body["robustness"]) == 6
    assert len(body["matched"][0]["metrics"]) == 4


def test_noise_endpoint_lists_four_levels(client):
    body = client.get("/api/models").json()
    assert body["noise_levels"] == [0.0, 0.1, 0.2, 0.3]
    assert len(body["models"]) == 6


def test_predict_returns_binary_label(client):
    payload = {
        "vibration_mm_s": 0.8,
        "temperature_c": 120.0,
        "pressure_bar": 8.0,
        "rms_vibration": 0.6,
        "mean_temp": 90.5,
        "model": "random_forest",
        "noise_sigma": 0.0,
    }
    body = client.post("/api/predict", json=payload).json()
    assert body["prediction"] in (0, 1)
    assert body["prediction_label"] in ("Normal", "Faulty")
    assert 0.0 <= body["probability_faulty"] <= 1.0
    assert "Mean Temp" in body["features_dropped_zero_variance"]


def test_predict_rejects_bad_model(client):
    payload = {
        "vibration_mm_s": 0.8,
        "temperature_c": 120.0,
        "pressure_bar": 8.0,
        "rms_vibration": 0.6,
        "mean_temp": 90.5,
        "model": "does_not_exist",
    }
    assert client.post("/api/predict", json=payload).status_code == 422


def test_predict_rejects_out_of_range(client):
    payload = {
        "vibration_mm_s": 9999.0,
        "temperature_c": 120.0,
        "pressure_bar": 8.0,
        "rms_vibration": 0.6,
        "mean_temp": 90.5,
    }
    assert client.post("/api/predict", json=payload).status_code == 422


def test_predict_rejects_unsupported_sigma(client):
    payload = {
        "vibration_mm_s": 0.8,
        "temperature_c": 120.0,
        "pressure_bar": 8.0,
        "rms_vibration": 0.6,
        "mean_temp": 90.5,
        "noise_sigma": 0.15,
    }
    assert client.post("/api/predict", json=payload).status_code == 422


def test_upload_rejects_malformed_csv(client):
    resp = client.post(
        "/api/dataset/upload",
        files={"file": ("bad.csv", b"a,b\n1,2\n", "text/csv")},
    )
    assert resp.status_code == 422


def test_cors_headers_present(client):
    resp = client.get(
        "/api/health", headers={"Origin": "http://localhost:5173"}
    )
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_onrender_origin_allowed(client):
    resp = client.get(
        "/api/health",
        headers={"Origin": "https://fault-detection-frontend.onrender.com"},
    )
    assert (
        resp.headers.get("access-control-allow-origin")
        == "https://fault-detection-frontend.onrender.com"
    )


# --- real dataset (skipped when the CSV is absent) -------------------------
@real_data
def test_real_dataset_structure():
    """Validate the actual Kaggle export against its documented specification."""
    df = pd.read_csv(REAL_CSV)
    assert df.shape == (1000, 7)
    assert df.isna().sum().sum() == 0
    assert df.duplicated().sum() == 0
    assert df["Fault Label"].value_counts().sort_index().to_dict() == {
        0: 609,
        1: 303,
        2: 88,
    }


@real_data
def test_real_dataset_column_aliases_resolve():
    """The export uses 'Timestamp', not 'DateTime'; the alias map must cope."""
    df = pd.read_csv(REAL_CSV)
    cleaned, report = clean_and_map(df)
    assert report.n_rows == 1000
    assert report.binary_label_counts == {0: 609, 1: 391}
    assert set(report.constant_features) == {"rms_vibration", "mean_temp"}


@real_data
def test_real_dataset_full_experiment():
    payload = run_experiment(pd.read_csv(REAL_CSV), persist=False)
    assert len(payload["cells"]) == 42
    assert len([c for c in payload["cells"] if c["arm"] == "matched"]) == 24
    assert len([c for c in payload["cells"] if c["arm"] == "robustness"]) == 18
    for cell in payload["cells"]:
        assert cell["n_test"] == 200
        assert sum(sum(r) for r in cell["confusion_matrix"]["matrix"]) == 200
        assert "rms_vibration" not in cell["features_used"]
        assert "mean_temp" not in cell["features_used"]


@real_data
def test_real_dataset_signal_assessment_is_reported():
    """The dataset carries no detectable signal; the API must say so."""
    payload = run_experiment(pd.read_csv(REAL_CSV), persist=False)
    sig = payload["signal_assessment"]
    assert sig["signal_detectable"] is False
    assert sig["p_value"] > 0.05
    assert 0.0 <= sig["observed_cv_auc"] <= 1.0
    assert abs(sig["observed_cv_auc"] - 0.5) < 0.15
    for value in sig["per_feature_correlation"].values():
        assert abs(value) < 0.15


@real_data
def test_metrics_are_pinned_to_real_values():
    """Guard against silent regressions in the reported metrics."""
    payload = run_experiment(pd.read_csv(REAL_CSV), persist=False)
    matched = {
        (c["model"], c["test_sigma"]): c
        for c in payload["cells"]
        if c["arm"] == "matched"
    }
    # Linear models collapse to the majority class on this dataset.
    lr_clean = matched[("logistic_regression", 0.0)]
    assert lr_clean["accuracy"] == pytest.approx(0.61, abs=1e-9)
    assert lr_clean["f1"] == 0.0
    # Tree models fit noise but still cannot generalise.
    rf_clean = matched[("random_forest", 0.0)]
    assert 0.0 <= rf_clean["roc_auc"] <= 1.0
    dt_clean = matched[("decision_tree", 0.0)]
    assert dt_clean["accuracy"] < 1.0
