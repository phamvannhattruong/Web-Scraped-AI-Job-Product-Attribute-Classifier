from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from src.models.predict import JobRolePredictor
from src.serving.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

logger = logging.getLogger(__name__)

PREDICTION_COUNTER = Counter(
    "job_classifier_predictions_total",
    "Total number of job role predictions served",
    ["role_category", "endpoint"],
)
INFERENCE_LATENCY = Histogram(
    "job_classifier_inference_latency_seconds",
    "Inference latency in seconds",
    ["endpoint"],
)


def _get_model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", "models/champion_pipeline.joblib"))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    model_path = _get_model_path()
    if model_path.exists():
        app.state.predictor = JobRolePredictor.from_file(model_path)
        logger.info("Loaded champion model '%s' from %s", app.state.predictor.model_name, model_path)
    else:
        app.state.predictor = None
        logger.warning("Model artifact not found at %s. /predict will return 503 until loaded.", model_path)
    yield


app = FastAPI(
    title="Job Attribute Classifier API",
    description="MLOps serving API for classifying web-scraped tech & AI job postings.",
    version="0.1.0",
    lifespan=lifespan,
)


def _require_predictor() -> JobRolePredictor:
    predictor: JobRolePredictor | None = getattr(app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Train the model first or set MODEL_PATH.",
        )
    return predictor


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    predictor: JobRolePredictor | None = getattr(app.state, "predictor", None)
    if predictor is None:
        return HealthResponse(status="degraded", model_loaded=False)
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=predictor.model_name,
        classes=predictor.classes,
    )


@app.get("/metrics", tags=["Monitoring"])
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(request: PredictRequest) -> PredictResponse:
    predictor = _require_predictor()
    t0 = time.perf_counter()
    result = predictor.predict_one(
        title=request.title,
        description_text=request.description_text,
    )
    elapsed_sec = time.perf_counter() - t0

    INFERENCE_LATENCY.labels(endpoint="/predict").observe(elapsed_sec)
    PREDICTION_COUNTER.labels(role_category=result["role_category"], endpoint="/predict").inc()

    return PredictResponse(
        role_category=result["role_category"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        model_name=result["model_name"],
        latency_ms=round(elapsed_sec * 1000, 2),
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    predictor = _require_predictor()
    t0 = time.perf_counter()
    raw_items = [
        {"title": item.title, "description_text": item.description_text}
        for item in request.items
    ]
    results = predictor.predict_batch(raw_items)
    elapsed_sec = time.perf_counter() - t0
    per_item_ms = round((elapsed_sec * 1000) / max(len(results), 1), 2)

    INFERENCE_LATENCY.labels(endpoint="/predict/batch").observe(elapsed_sec)
    responses: list[PredictResponse] = []
    for res in results:
        PREDICTION_COUNTER.labels(role_category=res["role_category"], endpoint="/predict/batch").inc()
        responses.append(
            PredictResponse(
                role_category=res["role_category"],
                confidence=res["confidence"],
                probabilities=res["probabilities"],
                model_name=res["model_name"],
                latency_ms=per_item_ms,
            )
        )

    return BatchPredictResponse(
        predictions=responses,
        total_items=len(responses),
        total_latency_ms=round(elapsed_sec * 1000, 2),
    )

