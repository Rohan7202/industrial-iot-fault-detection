"""In-process application state: the dataset and the experiment results.

State machine
-------------
``dataset_missing``   no CSV on disk and nothing uploaded -> UI shows upload prompt
``results_missing``   dataset present but the experiment has not been run yet
``ready``             dataset loaded and results available

Nothing is ever synthesised. If the real CSV is absent the API says so.
"""

from __future__ import annotations

import io
import json
import threading
from typing import Any

import joblib
import pandas as pd

from ..config import (
    DATASET_FILENAME,
    DEFAULT_DATASET_PATH,
    MODEL_DIR,
    MODEL_KEYS,
    NOISE_LEVELS,
    RESULTS_JSON,
)
from ..ml.experiment import run_experiment
from ..ml.noise import fit_reference_scaler
from ..schema import FEATURE_COLUMNS, DatasetReport, SchemaError, clean_and_map


class AppState:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.dataset_name: str | None = None
        self.dataset_source: str | None = None  # "bundled" | "upload"
        self.report: DatasetReport | None = None
        self.raw_frame: pd.DataFrame | None = None
        self.results: dict[str, Any] | None = None
        self.uploaded_frame: pd.DataFrame | None = None
        self._pipes: dict[str, Any] = {}
        self._reference_scaler = None

    # -- state ---------------------------------------------------------------
    @property
    def status(self) -> str:
        if self.report is None:
            return "dataset_missing"
        if self.results is None:
            return "results_missing"
        return "ready"

    def load_on_startup(self) -> None:
        """Load the bundled CSV and any previously computed results."""
        if DEFAULT_DATASET_PATH.exists():
            try:
                self.load_dataframe(
                    pd.read_csv(DEFAULT_DATASET_PATH),
                    name=DATASET_FILENAME,
                    source="bundled",
                )
            except SchemaError:
                # Leave the app in dataset_missing so the UI can explain it.
                self.dataset_name = DATASET_FILENAME
                self.dataset_source = "bundled"
        if RESULTS_JSON.exists():
            try:
                self.results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.results = None

    def load_dataframe(self, df: pd.DataFrame, *, name: str, source: str) -> DatasetReport:
        with self._lock:
            frame, report = clean_and_map(df)
            self.raw_frame = frame
            self.report = report
            self.dataset_name = name
            self.dataset_source = source
            if source == "upload":
                self.uploaded_frame = frame
            # Results belong to the previous dataset; invalidate until rerun.
            self.results = None
            self._pipes.clear()
            self._reference_scaler = None
            return report

    def load_upload(self, content: bytes, filename: str) -> DatasetReport:
        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception as exc:  # noqa: BLE001 - surfaced to the client
            raise SchemaError(f"Could not parse CSV: {exc}") from exc
        return self.load_dataframe(df, name=filename, source="upload")

    def reset_to_bundled(self) -> None:
        with self._lock:
            if not DEFAULT_DATASET_PATH.exists():
                raise FileNotFoundError(
                    f"{DATASET_FILENAME} is not present in the data/ directory."
                )
            self.load_dataframe(
                pd.read_csv(DEFAULT_DATASET_PATH),
                name=DATASET_FILENAME,
                source="bundled",
            )
            if RESULTS_JSON.exists():
                self.results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    # -- experiment ----------------------------------------------------------
    def run(self) -> dict[str, Any]:
        with self._lock:
            if self.raw_frame is None:
                raise RuntimeError("No dataset loaded.")
            payload = run_experiment(self.raw_frame, persist=True)
            self.results = payload
            self._pipes.clear()
            self._reference_scaler = None
            return payload

    # -- inference -----------------------------------------------------------
    def get_pipeline(self, model_key: str, sigma: float):
        if model_key not in MODEL_KEYS:
            raise ValueError(f"Unknown model {model_key!r}")
        if sigma not in NOISE_LEVELS:
            raise ValueError(f"Unsupported sigma {sigma!r}; use {NOISE_LEVELS}")
        key = f"{model_key}|{sigma:g}"
        with self._lock:
            if key not in self._pipes:
                self._pipes[key] = joblib.load(MODEL_DIR / f"{model_key}__sigma_{sigma:g}.joblib")
            if self._reference_scaler is None:
                self._reference_scaler = joblib.load(MODEL_DIR / "noise_reference_scaler.joblib")
            return self._pipes[key], self._reference_scaler


state = AppState()
