from __future__ import annotations

from pandera import Check, Column, DataFrameSchema


def get_raw_jobs_schema(min_title_length: int = 3) -> DataFrameSchema:
    """Pandera schema for validating raw scraped job postings."""
    return DataFrameSchema(
        columns={
            "job_id": Column(str, nullable=False, checks=Check.str_length(min_value=1)),
            "source": Column(
                str,
                nullable=False,
                checks=Check.isin(["remotive", "arbeitnow", "jobicy", "weworkremotely"]),
            ),
            "title": Column(str, nullable=False, checks=Check.str_length(min_value=min_title_length)),
            "company": Column(str, nullable=True),
            "location": Column(str, nullable=True),
            "raw_category": Column(str, nullable=True),
            "description_text": Column(str, nullable=False),
            "url": Column(str, nullable=True),
            "scraped_at": Column(str, nullable=False),
        },
        strict=False,
        coerce=True,
    )


def get_processed_jobs_schema(allowed_roles: list[str]) -> DataFrameSchema:
    """Pandera schema for validating cleaned, model-ready job datasets."""
    return DataFrameSchema(
        columns={
            "job_id": Column(str, nullable=False, unique=True),
            "source": Column(str, nullable=False),
            "title": Column(str, nullable=False, checks=Check.str_length(min_value=3)),
            "description_text": Column(str, nullable=False, checks=Check.str_length(min_value=30)),
            "text_length": Column(int, nullable=False, checks=Check.ge(30)),
            "word_count": Column(int, nullable=False, checks=Check.ge(5)),
            "role_category": Column(str, nullable=False, checks=Check.isin(allowed_roles)),
            "work_mode": Column(
                str,
                nullable=False,
                checks=Check.isin(["remote", "onsite_or_hybrid", "unknown"]),
            ),
        },
        strict=False,
        coerce=True,
    )

