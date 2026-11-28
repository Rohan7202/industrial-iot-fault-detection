"""FastAPI application entry point.

Run locally:  uvicorn app.main:app --reload --port 8000
On Render:   uvicorn app.main:app --host 0.0.0.0 --port $PORT
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import ALLOWED_ORIGINS, ALLOW_ANY_ONRENDER, DATASET_FILENAME
from .routers import dataset, experiment, models, predict
from .services.store import state


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.load_on_startup()
    yield


app = FastAPI(
    title="Fault Detection in Industrial Sensor Data Under Different Noise Levels",
    version="1.0.0",
    description=(
        "Binary fault detection (Normal vs Faulty) on industrial IoT sensor data "
        "across six classifiers and four Gaussian noise levels. Original labels "
        "0 = No Fault, 1 = Bearing Fault, 2 = Overheating are mapped to "
        "0 = Normal (from label 0) and 1 = Faulty (from labels 1 and 2)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=(
        r"https://[a-zA-Z0-9-]+\.onrender\.com" if ALLOW_ANY_ONRENDER else None
    ),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(dataset.router, prefix="/api")
app.include_router(experiment.router, prefix="/api")
app.include_router(models.router, prefix="/api")
app.include_router(predict.router, prefix="/api")


@app.get("/api/health", tags=["meta"])
def health() -> dict:
    return {
        "status": "ok",
        "dataset_status": state.status,
        "dataset_file": state.dataset_name or DATASET_FILENAME,
        "dataset_source": state.dataset_source,
        "has_results": state.results is not None,
    }


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {
        "name": "Industrial IoT Fault Detection API",
        "docs": "/docs",
        "health": "/api/health",
    }
