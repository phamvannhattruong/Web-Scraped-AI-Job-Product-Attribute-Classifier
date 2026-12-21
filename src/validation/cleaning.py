from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "data_ai": (
        "data",
        "daten",
        "machine learning",
        "artificial intelligence",
        "ai",
        "ml",
        "analytics",
        "nlp",
        "deep learning",
        "bi",
        "scientist",
        "business intelligence",
    ),
    "devops_cloud": (
        "devops",
        "sysadmin",
        "sre",
        "cloud",
        "infrastructure",
        "platform",
        "security",
        "cyber",
        "network",
        "kubernetes",
        "system administration",
        "system and network",
        "it infrastructure",
    ),
    "software_engineering": (
        "software",
        "softwareentwicklung",
        "engineering",
        "developer",
        "entwickler",
        "programming",
        "backend",
        "frontend",
        "fullstack",
        "full-stack",
        "mobile",
        "qa",
        "test",
        "web dev",
        "tech lead",
    ),
    "product_design": (
        "product",
        "design",
        "ux",
        "ui",
        "marketing",
        "sales",
        "vertrieb",
        "growth",
        "customer",
        "support",
        "writing",
        "hr",
        "human resources",
        "finance",
        "accounting",
        "business",
        "operations",
        "project management",
    ),
}


def normalize_text(text: str | None) -> str:
    """Clean whitespace and non-printable characters from text."""
    if not text or not isinstance(text, str):
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def map_role_category(raw_category: str | None, raw_tags: Iterable[str] | None) -> str:
    """Derive standardized role_category from structured website category & tags.

    Note: raw_category and raw_tags are excluded from model input features to prevent data leakage.
    """
    parts: list[str] = []
    if raw_category and isinstance(raw_category, str):
        parts.append(raw_category.lower())
    if raw_tags is not None and not isinstance(raw_tags, str):
        parts.extend(str(t).lower() for t in raw_tags if t)
    metadata_blob = " ".join(parts)

    if not metadata_blob.strip():
        return "other"

    for role, keywords in ROLE_KEYWORDS.items():
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", metadata_blob):
                return role
    return "other"


def map_work_mode(is_remote: bool | None) -> str:
    """Convert boolean remote flag into categorical work_mode."""
    if is_remote is True:
        return "remote"
    if is_remote is False:
        return "onsite_or_hybrid"
    return "unknown"


def clean_jobs_dataframe(
    df: pd.DataFrame,
    min_title_length: int = 3,
    min_description_length: int = 30,
) -> pd.DataFrame:
    """Clean raw scraped jobs and build leak-free modeling columns."""
    out = df.copy()
    out["title"] = out["title"].fillna("").map(normalize_text)
    out["company"] = out["company"].fillna("").map(normalize_text)
    out["location"] = out["location"].fillna("").map(normalize_text)
    out["description_text"] = out["description_text"].fillna("").map(normalize_text)

    # Filter out low-quality, empty, or unlabeled postings (prevents unlabeled rows contaminating 'other')
    has_category = out["raw_category"].fillna("").astype(str).str.strip().str.len() > 0
    if "raw_tags" in out.columns:
        has_tags = out["raw_tags"].map(lambda t: isinstance(t, (list, tuple)) and len(t) > 0)
        has_metadata = has_category | has_tags
    else:
        has_metadata = has_category

    mask = (
        (out["title"].str.len() >= min_title_length)
        & (out["description_text"].str.len() >= min_description_length)
        & has_metadata
    )
    out = out.loc[mask].copy()

    # Deduplicate by normalized title + company + first 120 chars of description
    out["_dedup_key"] = (
        out["title"].str.lower()
        + "|"
        + out["company"].str.lower()
        + "|"
        + out["description_text"].str.slice(0, 120).str.lower()
    )
    out = out.drop_duplicates(subset=["_dedup_key"]).drop(columns=["_dedup_key"])
    out = out.drop_duplicates(subset=["job_id"]).reset_index(drop=True)

    # Construct ground-truth targets from website metadata
    out["role_category"] = [
        map_role_category(cat, tags)
        for cat, tags in zip(
            out["raw_category"].tolist(),
            out["raw_tags"].tolist() if "raw_tags" in out.columns else [None] * len(out),
            strict=True,
        )
    ]
    out["work_mode"] = out["is_remote"].map(map_work_mode) if "is_remote" in out.columns else "unknown"

    # Basic leak-free engineered features
    out["text_length"] = out["description_text"].str.len().astype(int)
    out["word_count"] = out["description_text"].str.split().str.len().astype(int)

    # Keep only leak-free columns for downstream modeling
    keep_cols = [
        "job_id",
        "source",
        "title",
        "company",
        "location",
        "description_text",
        "text_length",
        "word_count",
        "role_category",
        "work_mode",
        "scraped_at",
    ]
    return out[keep_cols].reset_index(drop=True)

