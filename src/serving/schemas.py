from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Input schema for classifying a single job posting."""

    title: str = Field(..., min_length=2, max_length=300, examples=["Senior MLOps Engineer"])
    description_text: str = Field(
        ...,
        min_length=10,
        max_length=20000,
        examples=["Build CI/CD pipelines for ML models using Docker, MLflow, and FastAPI."],
    )


class BatchPredictRequest(BaseModel):
    """Input schema for batch job classification."""

    items: list[PredictRequest] = Field(..., min_length=1, max_length=100)


class PredictResponse(BaseModel):
    """Output schema for a single job prediction."""

    role_category: str
    confidence: float
    probabilities: dict[str, float]
    model_name: str
    latency_ms: float


class BatchPredictResponse(BaseModel):
    """Output schema for batch predictions."""

    predictions: list[PredictResponse]
    total_items: int
    total_latency_ms: float


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    model_name: str | None = None
    classes: list[str] = Field(default_factory=list)

