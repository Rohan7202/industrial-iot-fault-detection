"""Prediction endpoint for a single sensor reading."""

from __future__ import annotations

import random

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..config import MODEL_KEYS, MODEL_LABELS, NOISE_LEVELS
from ..ml.inference import predict_reading
from ..services.store import state

router = APIRouter(prefix="/predict", tags=["predict"])


class SensorReading(BaseModel):
    """One sensor reading in raw physical units.

    Bounds are deliberately wide (wider than the observed dataset ranges) so
    plausible out-of-range machine states are not rejected, but absurd values
    are caught by validation.
    """

    vibration_mm_s: float = Field(..., ge=0.0, le=50.0, description="Vibration, mm/s")
    temperature_c: float = Field(..., ge=-40.0, le=300.0, description="Temperature, degC")
    pressure_bar: float = Field(..., ge=0.0, le=50.0, description="Pressure, bar")
    rms_vibration: float = Field(
        ..., ge=0.0, le=50.0, description="RMS Vibration (constant in this dataset)"
    )
    mean_temp: float = Field(
        ..., ge=-40.0, le=300.0, description="Mean Temp (constant in this dataset)"
    )
    model: str = Field("random_forest", description="Classifier key, see /api/models")
    noise_sigma: float = Field(
        0.0, description=f"Gaussian noise in standardised units; one of {NOISE_LEVELS}"
    )


@router.post("")
def predict(reading: SensorReading) -> dict:
    if state.results is None:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "results_missing",
                "message": "Run the experiment first so models are trained and saved.",
            },
        )
    if reading.model not in MODEL_KEYS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown model {reading.model!r}; choose from {list(MODEL_KEYS)}",
        )
    if reading.noise_sigma not in NOISE_LEVELS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported noise_sigma {reading.noise_sigma}; use {list(NOISE_LEVELS)}",
        )

    # Sigma selects which trained model to use, matching the experiments.
    pipe, reference_scaler = state.get_pipeline(reading.model, reading.noise_sigma)

    values = {
        "vibration_mm_s": reading.vibration_mm_s,
        "temperature_c": reading.temperature_c,
        "pressure_bar": reading.pressure_bar,
        "rms_vibration": reading.rms_vibration,
        "mean_temp": reading.mean_temp,
    }
    seed = random.randint(0, 2**31 - 1)
    result = predict_reading(pipe, reference_scaler, values, reading.noise_sigma, seed)
    result["model"] = reading.model
    result["model_label"] = MODEL_LABELS[reading.model]
    return result
