from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

from src.models.predict import JobRolePredictor

API_URL = os.getenv("API_URL", "http://localhost:8000")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/champion_pipeline.joblib"))

EXAMPLES: dict[str, tuple[str, str]] = {
    "AI / MLOps Engineer": (
        "Senior MLOps & Machine Learning Engineer",
        "Design end-to-end ML pipelines with Python, scikit-learn, PyTorch, MLflow, DVC, "
        "and Kubernetes. Monitor data drift with Evidently AI and serve models via FastAPI.",
    ),
    "Cloud / DevOps SRE": (
        "Senior DevOps & Cloud Infrastructure Engineer",
        "Manage multi-region AWS Kubernetes clusters using Terraform, Helm, GitHub Actions, "
        "Prometheus, and Grafana. Ensure 99.95% uptime and automated incident response.",
    ),
    "Backend Software Engineer": (
        "Backend Python & Go Software Developer",
        "Build high-throughput REST and gRPC microservices with FastAPI, PostgreSQL, Redis, "
        "and Docker. Write clean, well-tested code and participate in architecture reviews.",
    ),
    "Product Designer (UX/UI)": (
        "Senior Product Designer",
        "Lead end-to-end UX research, wireframing, interactive prototyping in Figma, and "
        "design systems for SaaS web applications alongside product managers and engineers.",
    ),
}


@st.cache_resource
def _load_local_predictor() -> JobRolePredictor | None:
    if MODEL_PATH.exists():
        return JobRolePredictor.from_file(MODEL_PATH)
    return None


def _call_prediction(title: str, description: str) -> tuple[dict[str, Any], str]:
    """Call FastAPI backend if reachable, otherwise fall back to local model artifact."""
    try:
        resp = httpx.post(
            f"{API_URL}/predict",
            json={"title": title, "description_text": description},
            timeout=5.0,
        )
        resp.raise_for_status()
        return resp.json(), f"FastAPI ({API_URL})"
    except Exception:
        predictor = _load_local_predictor()
        if predictor is None:
            raise RuntimeError(
                f"Neither FastAPI ({API_URL}) nor local model ({MODEL_PATH}) is available."
            ) from None
        return predictor.predict_one(title=title, description_text=description), "Local Model Fallback"


def main() -> None:
    st.set_page_config(page_title="Job Attribute Classifier", page_icon="🧭", layout="centered")
    st.title("Job Attribute Classifier")
    st.caption("End-to-End MLOps Demo • Web-Scraped Tech & AI Job Postings")

    with st.sidebar:
        st.header("Quick Examples")
        selected_example = st.selectbox("Load sample job posting:", ["(Custom)"] + list(EXAMPLES.keys()))
        st.divider()
        st.markdown(f"**API Backend:** `{API_URL}`")

    default_title, default_desc = (
        EXAMPLES[selected_example] if selected_example in EXAMPLES else ("", "")
    )

    title = st.text_input("Job Title", value=default_title, placeholder="e.g., Senior MLOps Engineer")
    description = st.text_area(
        "Job Description",
        value=default_desc,
        height=200,
        placeholder="Paste the job description text here...",
    )

    if st.button("Classify Job Role", type="primary", use_container_width=True):
        if len(title.strip()) < 2 or len(description.strip()) < 10:
            st.warning("Please enter a valid job title and description (at least 10 characters).")
            return

        with st.spinner("Running inference..."):
            try:
                result, backend_used = _call_prediction(title.strip(), description.strip())
            except Exception as exc:
                st.error(f"Inference failed: {exc}")
                return

        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted Role", result["role_category"])
        col2.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
        col3.metric("Model", result["model_name"])
        st.caption(f"Served via: **{backend_used}**")

        probs_df = pd.DataFrame(
            [
                {"Role Category": k, "Probability": v}
                for k, v in result["probabilities"].items()
            ]
        ).set_index("Role Category")
        st.subheader("Class Probabilities")
        st.bar_chart(probs_df)


if __name__ == "__main__":
    main()

