"""Dataset endpoints: summary, upload, reset."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..config import (
    CLASS_NAMES,
    DATASET_FILENAME,
    LABEL_MAP,
    ORIGINAL_LABEL_NAMES,
)
from ..schema import CANONICAL_NAMES, FEATURE_COLUMNS, SchemaError
from ..services.store import state

router = APIRouter(prefix="/dataset", tags=["dataset"])

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB


@router.get("/summary")
def summary() -> dict:
    if state.report is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "dataset_missing",
                "message": (
                    f"{DATASET_FILENAME} was not found in the data/ directory and "
                    "no CSV has been uploaded. Upload the Kaggle export to begin."
                ),
            },
        )

    report = state.report
    constant = report.constant_features
    return {
        "status": state.status,
        "dataset_name": state.dataset_name,
        "source": state.dataset_source,
        "n_rows": report.n_rows,
        "n_columns": report.n_columns,
        "columns": report.columns,
        "feature_columns": [CANONICAL_NAMES[c] for c in FEATURE_COLUMNS],
        "dropped_rows": report.dropped_rows,
        "label_mapping": {
            "map": {str(k): v for k, v in LABEL_MAP.items()},
            "original_names": {str(k): v for k, v in ORIGINAL_LABEL_NAMES.items()},
            "binary_names": {str(k): v for k, v in CLASS_NAMES.items()},
            "explanation": (
                "Original label 0 (No Fault) -> Normal (0). Original labels 1 "
                "(Bearing Fault) and 2 (Overheating) -> Faulty (1)."
            ),
        },
        "original_label_counts": report.original_label_counts,
        "binary_label_counts": report.binary_label_counts,
        "feature_ranges": report.feature_ranges,
        "constant_features": [
            {
                "key": c,
                "name": CANONICAL_NAMES[c],
                "value": report.feature_ranges[c]["mean"],
                "reason": "Zero variance across all rows; excluded from model training.",
            }
            for c in constant
        ],
        "informative_features": [
            CANONICAL_NAMES[c] for c in FEATURE_COLUMNS if c not in constant
        ],
    }


@router.post("/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    try:
        report = state.load_upload(content, file.filename or "upload.csv")
    except SchemaError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "ok": True,
        "dataset_name": state.dataset_name,
        "n_rows": report.n_rows,
        "binary_label_counts": report.binary_label_counts,
        "constant_features": [
            CANONICAL_NAMES[c] for c in report.constant_features
        ],
        "message": "Dataset loaded. Run the experiment to generate results.",
    }


@router.post("/reset")
def reset() -> dict:
    try:
        state.reset_to_bundled()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except SchemaError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"ok": True, "dataset_name": state.dataset_name, "status": state.status}
