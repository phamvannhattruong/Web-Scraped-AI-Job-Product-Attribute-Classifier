import pandas as pd

from src.validation.cleaning import clean_jobs_dataframe, map_role_category, map_work_mode
from src.validation.schema import get_processed_jobs_schema, get_raw_jobs_schema


def test_map_role_category_keywords():
    assert map_role_category("Data Science", ["python"]) == "data_ai"
    assert map_role_category("DevOps / Sysadmin", []) == "devops_cloud"
    assert map_role_category("Software Development", ["backend"]) == "software_engineering"
    assert map_role_category("Product", ["ux"]) == "product_design"
    assert map_role_category("Unknown", []) == "other"


def test_map_work_mode():
    assert map_work_mode(True) == "remote"
    assert map_work_mode(False) == "onsite_or_hybrid"
    assert map_work_mode(None) == "unknown"


def test_clean_and_validate_pipeline_removes_leakage_columns():
    raw_df = pd.DataFrame(
        [
            {
                "job_id": "1",
                "source": "remotive",
                "title": "Senior Machine Learning Engineer",
                "company": "AI Corp",
                "location": "Worldwide",
                "raw_category": "Data",
                "raw_tags": ["python", "ml"],
                "job_type": "full_time",
                "is_remote": True,
                "seniority_raw": "Senior",
                "description_text": "We are hiring a Senior ML Engineer to build production MLOps systems.",
                "url": "https://example.com/job/1",
                "published_at": "2026-01-01",
                "scraped_at": "2026-01-02T00:00:00Z",
            },
            {
                "job_id": "2",
                "source": "arbeitnow",
                "title": "Backend Python Developer",
                "company": "Web Co",
                "location": "Berlin",
                "raw_category": "Software Development",
                "raw_tags": ["backend", "fastapi"],
                "job_type": "full_time",
                "is_remote": False,
                "seniority_raw": "",
                "description_text": "Join our backend engineering team building scalable FastAPI microservices.",
                "url": "https://example.com/job/2",
                "published_at": "2026-01-01",
                "scraped_at": "2026-01-02T00:00:00Z",
            },
        ]
    )

    get_raw_jobs_schema().validate(raw_df, lazy=True)
    cleaned = clean_jobs_dataframe(raw_df)

    assert "raw_category" not in cleaned.columns
    assert "raw_tags" not in cleaned.columns
    assert list(cleaned["role_category"]) == ["data_ai", "software_engineering"]
    assert list(cleaned["work_mode"]) == ["remote", "onsite_or_hybrid"]

    allowed = ["data_ai", "software_engineering", "devops_cloud", "product_design", "other"]
    get_processed_jobs_schema(allowed).validate(cleaned, lazy=True)

