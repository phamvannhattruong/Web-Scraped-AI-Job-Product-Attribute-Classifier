from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd

from src.features.pipeline import TextStatsTransformer, build_feature_transformer
from src.models.predict import JobRolePredictor
from src.models.train import build_full_pipeline


def _make_synthetic_dataset() -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    rows = [
        ("Senior Machine Learning Engineer", "Build deep learning NLP models with PyTorch and MLflow.", 0),
        ("Data Scientist", "Analyze data pipelines, SQL analytics, and predictive ML models.", 0),
        ("AI Research Engineer", "Train computer vision and machine learning models in Python.", 0),
        ("DevOps Engineer", "Manage Kubernetes clusters, Terraform cloud infra, and CI/CD.", 1),
        ("Cloud SRE", "Operate AWS infrastructure, Prometheus monitoring, and Linux servers.", 1),
        ("Platform Infrastructure Engineer", "Automate Docker deployments, cloud security, and SRE tooling.", 1),
        ("Backend Software Engineer", "Develop REST APIs in Python FastAPI and PostgreSQL microservices.", 2),
        ("Frontend React Developer", "Build responsive TypeScript web applications with React and CSS.", 2),
        ("Fullstack Developer", "Ship end-to-end software features across backend and frontend.", 2),
    ]
    df = pd.DataFrame(rows, columns=["title", "description_text", "label"])
    return df[["title", "description_text"]], df["label"].to_numpy(), ["data_ai", "devops_cloud", "software_engineering"]


def test_text_stats_transformer_shape_and_non_negative():
    X, _, _ = _make_synthetic_dataset()
    stats = TextStatsTransformer().fit_transform(X)
    assert stats.shape == (len(X), 4)
    assert np.all(stats >= 0)
    assert not np.isnan(stats).any()


def test_feature_transformer_outputs_sparse_matrix():
    X, _, _ = _make_synthetic_dataset()
    transformer = build_feature_transformer(max_features_title=100, max_features_desc=200, min_df=1)
    matrix = transformer.fit_transform(X)
    assert matrix.shape[0] == len(X)
    assert matrix.shape[1] > 4


def test_predictor_save_load_and_inference_contract(tmp_path):
    X, y, classes = _make_synthetic_dataset()
    pipe = build_full_pipeline("logistic_regression", random_state=42, params={"min_df": 1})
    pipe.fit(X, y)

    artifact_path = tmp_path / "champion_pipeline.joblib"
    joblib.dump(
        {"pipeline": pipe, "classes": classes, "model_name": "test_lr", "metrics": {"f1_macro": 1.0}},
        artifact_path,
    )

    predictor = JobRolePredictor.from_file(artifact_path)
    t0 = time.perf_counter()
    result = predictor.predict_one(
        title="MLOps & Machine Learning Engineer",
        description_text="Deploy PyTorch and MLflow pipelines in production.",
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert result["role_category"] in classes
    assert 0.0 <= result["confidence"] <= 1.0
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-3
    assert elapsed_ms < 500.0

