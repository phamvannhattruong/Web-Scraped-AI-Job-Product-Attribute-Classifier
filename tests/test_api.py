from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.models.train import build_full_pipeline
from src.serving.api import app


def _create_dummy_model(tmp_path):
    rows = [
        ("ML Engineer", "Build PyTorch machine learning models and MLflow pipelines.", 0),
        ("Data Scientist", "Run SQL data analytics and train predictive models.", 0),
        ("DevOps Engineer", "Manage Kubernetes clusters, AWS Terraform, and Prometheus.", 1),
        ("Cloud SRE", "Operate Linux infrastructure, Docker, and cloud security.", 1),
    ]
    df = pd.DataFrame(rows, columns=["title", "description_text", "label"])
    pipe = build_full_pipeline("logistic_regression", random_state=42, params={"min_df": 1})
    pipe.fit(df[["title", "description_text"]], df["label"].to_numpy(dtype=np.int64))

    model_path = tmp_path / "champion_pipeline.joblib"
    joblib.dump(
        {
            "pipeline": pipe,
            "classes": ["data_ai", "devops_cloud"],
            "model_name": "test_champion",
            "metrics": {"f1_macro": 1.0},
        },
        model_path,
    )
    return model_path


def test_health_predict_batch_and_metrics_endpoints(tmp_path, monkeypatch):
    model_path = _create_dummy_model(tmp_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    with TestClient(app) as client:
        # Health check
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        assert health_data["model_name"] == "test_champion"

        # Single prediction
        pred_resp = client.post(
            "/predict",
            json={
                "title": "Senior MLOps Engineer",
                "description_text": "Deploy PyTorch and MLflow pipelines into production.",
            },
        )
        assert pred_resp.status_code == 200
        pred_data = pred_resp.json()
        assert pred_data["role_category"] in ["data_ai", "devops_cloud"]
        assert 0.0 <= pred_data["confidence"] <= 1.0
        assert pred_data["latency_ms"] >= 0.0

        # Batch prediction
        batch_resp = client.post(
            "/predict/batch",
            json={
                "items": [
                    {
                        "title": "Data Scientist",
                        "description_text": "Statistical modeling and Python machine learning.",
                    },
                    {
                        "title": "Kubernetes SRE",
                        "description_text": "Manage cloud infrastructure and Prometheus alerts.",
                    },
                ]
            },
        )
        assert batch_resp.status_code == 200
        batch_data = batch_resp.json()
        assert batch_data["total_items"] == 2
        assert len(batch_data["predictions"]) == 2

        # Prometheus metrics endpoint
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "job_classifier_predictions_total" in metrics_resp.text
        assert "job_classifier_inference_latency_seconds" in metrics_resp.text


def test_predict_returns_503_when_model_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        resp = client.post(
            "/predict",
            json={
                "title": "ML Engineer",
                "description_text": "Build production machine learning systems.",
            },
        )
        assert resp.status_code == 503

