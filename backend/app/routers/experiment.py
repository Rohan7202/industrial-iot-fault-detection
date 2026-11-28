"""Experiment endpoints: results, curves, leaderboard, degradation, run."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..config import MODEL_KEYS, MODEL_LABELS, NOISE_LEVELS
from ..services import analysis
from ..services.store import state

router = APIRouter(prefix="/experiment", tags=["experiment"])


def _require_results() -> dict:
    if state.results is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "results_missing",
                "message": "No experiment results yet. POST /api/experiment/run.",
            },
        )
    return state.results


@router.get("/results")
def results(
    arm: str | None = None,
    model: str | None = None,
    sigma: float | None = None,
) -> dict:
    payload = _require_results()
    cells = payload["cells"]
    if arm:
        cells = [c for c in cells if c["arm"] == arm]
    if model:
        cells = [c for c in cells if c["model"] == model]
    if sigma is not None:
        cells = [c for c in cells if c["test_sigma"] == sigma]
    return {**payload, "cells": cells, "n_cells": len(cells)}


@router.get("/curves")
def get_curves() -> dict:
    return analysis.curves(_require_results())


@router.get("/leaderboard")
def get_leaderboard() -> dict:
    return analysis.leaderboard(_require_results())


@router.get("/degradation")
def get_degradation() -> dict:
    return {"rows": analysis.degradation(_require_results())}


@router.get("/signal")
def get_signal() -> dict:
    """Statistical assessment of whether the dataset carries learnable signal."""
    payload = _require_results()
    if "signal_assessment" not in payload:
        raise HTTPException(
            status_code=404,
            detail="Signal assessment missing; re-run the experiment.",
        )
    return payload["signal_assessment"]


@router.get("/config")
def get_config() -> dict:
    return {
        "models": [
            {"key": k, "label": MODEL_LABELS[k]} for k in MODEL_KEYS
        ],
        "noise_levels": list(NOISE_LEVELS),
        "metrics": list(analysis.METRICS),
        "arms": {
            "matched": "Train and test at the same noise level (24 cells).",
            "robustness": "Train clean, test noisy (18 cells).",
        },
    }


@router.post("/run")
def run() -> dict:
    if state.raw_frame is None:
        raise HTTPException(status_code=404, detail="No dataset loaded.")
    payload = state.run()
    return {
        "ok": True,
        "n_cells": len(payload["cells"]),
        "generated_at": payload["generated_at"],
    }
