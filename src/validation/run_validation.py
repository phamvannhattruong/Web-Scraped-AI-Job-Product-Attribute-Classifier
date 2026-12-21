from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import load_config, setup_logging
from src.validation.cleaning import clean_jobs_dataframe
from src.validation.schema import get_processed_jobs_schema, get_raw_jobs_schema

logger = logging.getLogger(__name__)


def run_validation_and_cleaning(config_path: str | Path = "configs/config.yaml") -> None:
    """Validate raw data, clean it, validate processed schema, and split train/test."""
    config = load_config(config_path)
    scraper_cfg = config["scraper"]
    val_cfg = config["validation"]
    prep_cfg = config["preprocessing"]
    random_state = int(config["project"].get("random_state", 42))

    raw_path = Path(scraper_cfg.get("output_dir", "data/raw")) / "jobs_latest.parquet"
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {raw_path}. Run scraper first.")

    raw_df = pd.read_parquet(raw_path)
    logger.info("Loaded %d raw records from %s.", len(raw_df), raw_path)

    min_records = int(val_cfg.get("min_records", 50))
    if len(raw_df) < min_records:
        raise ValueError(f"Expected at least {min_records} raw records, got {len(raw_df)}.")

    # Step 1: Validate raw schema
    raw_schema = get_raw_jobs_schema(min_title_length=int(val_cfg.get("min_title_length", 3)))
    raw_schema.validate(raw_df, lazy=True)
    logger.info("Raw dataset passed Pandera schema validation.")

    # Step 2: Clean & engineer leak-free features
    cleaned_df = clean_jobs_dataframe(
        raw_df,
        min_title_length=int(val_cfg.get("min_title_length", 3)),
        min_description_length=int(val_cfg.get("min_description_length", 30)),
    )
    logger.info("Cleaned dataset contains %d records.", len(cleaned_df))
    logger.info("Class distribution:\n%s", cleaned_df["role_category"].value_counts().to_string())

    # Step 3: Validate processed schema
    allowed_roles = prep_cfg["allowed_roles"]
    processed_schema = get_processed_jobs_schema(allowed_roles=allowed_roles)
    processed_schema.validate(cleaned_df, lazy=True)
    logger.info("Processed dataset passed Pandera schema validation.")

    # Step 4: Stratified train/test split (fall back gracefully if a class has < 2 samples)
    target_col = prep_cfg.get("target_column", "role_category")
    test_size = float(prep_cfg.get("test_size", 0.2))
    class_counts = cleaned_df[target_col].value_counts()
    stratify_col = cleaned_df[target_col] if (class_counts >= 2).all() else None

    train_df, test_df = train_test_split(
        cleaned_df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )

    processed_dir = Path(prep_cfg.get("processed_dir", "data/processed"))
    reference_dir = Path(prep_cfg.get("reference_dir", "data/reference"))
    processed_dir.mkdir(parents=True, exist_ok=True)
    reference_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_parquet(processed_dir / "train.parquet", index=False)
    test_df.to_parquet(processed_dir / "test.parquet", index=False)
    train_df.to_parquet(reference_dir / "reference_data.parquet", index=False)

    logger.info(
        "Saved train (%d rows), test (%d rows), and reference dataset.",
        len(train_df),
        len(test_df),
    )


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Validate and clean scraped job postings.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    args = parser.parse_args()
    run_validation_and_cleaning(args.config)


if __name__ == "__main__":
    main()

