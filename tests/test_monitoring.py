from __future__ import annotations

import numpy as np
import pandas as pd

from src.monitoring.drift import (
    compute_categorical_tvd,
    compute_oov_rate,
    compute_psi,
    evaluate_drift,
    render_html_report,
)


def test_psi_is_near_zero_for_identical_distributions():
    rng = np.random.default_rng(42)
    ref = rng.normal(500, 100, size=500)
    assert compute_psi(ref, ref) < 1e-4


def test_psi_detects_shifted_distribution():
    rng = np.random.default_rng(42)
    ref = rng.normal(500, 50, size=500)
    shifted = rng.normal(1200, 50, size=500)
    assert compute_psi(ref, shifted) > 0.2


def test_categorical_tvd_and_oov_rate():
    ref = pd.Series(["data_ai", "data_ai", "software_engineering", "devops_cloud"])
    cur = pd.Series(["other", "other", "other", "other"])
    res = compute_categorical_tvd(ref, cur)
    assert res["drifted"] is True
    assert res["tvd"] == 1.0

    oov = compute_oov_rate(pd.Series(["python docker mlflow"]), pd.Series(["python quantum blockchain"]))
    assert 0.6 <= oov <= 0.7


def test_evaluate_drift_and_html_rendering():
    ref_df = pd.DataFrame(
        {
            "title": ["ML Engineer", "Data Scientist", "Backend Developer"] * 10,
            "description_text": ["python pytorch mlflow docker", "sql pandas analytics", "fastapi postgres api"] * 10,
            "text_length": [100, 120, 110] * 10,
            "word_count": [15, 18, 16] * 10,
            "role_category": ["data_ai", "data_ai", "software_engineering"] * 10,
            "work_mode": ["remote", "remote", "onsite_or_hybrid"] * 10,
        }
    )
    report = evaluate_drift(ref_df, ref_df.copy())
    assert report["drift_detected"] is False
    html = render_html_report(report)
    assert "HEALTHY" in html

