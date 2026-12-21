from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.scraper.base import BaseScraper, JobRecord
from src.scraper.sources import (
    ArbeitnowScraper,
    JobicyScraper,
    RemotiveScraper,
    WeWorkRemotelyRSSScraper,
)
from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)


def build_scrapers(scraper_cfg: dict[str, Any]) -> list[BaseScraper]:
    """Instantiate enabled scrapers from configuration."""
    common_kwargs = {
        "user_agent": scraper_cfg.get("user_agent", "JobAttributeClassifierBot/0.1"),
        "timeout_seconds": float(scraper_cfg.get("timeout_seconds", 20.0)),
        "request_delay_seconds": float(scraper_cfg.get("request_delay_seconds", 1.0)),
        "max_retries": int(scraper_cfg.get("max_retries", 3)),
    }
    sources_cfg = scraper_cfg.get("sources", {})
    scrapers: list[BaseScraper] = []

    if sources_cfg.get("remotive", {}).get("enabled", False):
        cfg = sources_cfg["remotive"]
        scrapers.append(RemotiveScraper(url=cfg["url"], limit=int(cfg.get("limit", 500)), **common_kwargs))

    if sources_cfg.get("arbeitnow", {}).get("enabled", False):
        cfg = sources_cfg["arbeitnow"]
        scrapers.append(
            ArbeitnowScraper(url=cfg["url"], max_pages=int(cfg.get("max_pages", 5)), **common_kwargs)
        )

    if sources_cfg.get("jobicy", {}).get("enabled", False):
        cfg = sources_cfg["jobicy"]
        scrapers.append(JobicyScraper(url=cfg["url"], count=int(cfg.get("count", 100)), **common_kwargs))

    if sources_cfg.get("weworkremotely", {}).get("enabled", False):
        cfg = sources_cfg["weworkremotely"]
        scrapers.append(WeWorkRemotelyRSSScraper(feeds=list(cfg.get("feeds", [])), **common_kwargs))

    return scrapers


def run_scrape(config_path: str | Path = "configs/config.yaml") -> Path:
    """Run all configured scrapers, deduplicate results, and save to Parquet."""
    config = load_config(config_path)
    scraper_cfg = config["scraper"]
    output_dir = Path(scraper_cfg.get("output_dir", "data/raw"))
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[JobRecord] = []
    for scraper in build_scrapers(scraper_cfg):
        try:
            records = scraper.scrape()
            logger.info("Source '%s' collected %d records.", scraper.source_name, len(records))
            all_records.extend(records)
        except Exception as exc:
            logger.error("Source '%s' failed and will be skipped: %s", scraper.source_name, exc)

    if not all_records:
        raise RuntimeError("No job records were scraped from any source.")

    df = pd.DataFrame([r.model_dump() for r in all_records])
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["source", "job_id"]).reset_index(drop=True)
    logger.info("Total records: %d (removed %d duplicates).", len(df), before_dedup - len(df))

    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    dated_path = output_dir / f"jobs_{date_str}.parquet"
    latest_path = output_dir / "jobs_latest.parquet"

    df.to_parquet(dated_path, index=False)
    df.to_parquet(latest_path, index=False)
    logger.info("Saved scraped dataset to %s and %s", dated_path, latest_path)
    return latest_path


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Run multi-source job web scraper.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    args = parser.parse_args()
    run_scrape(args.config)


if __name__ == "__main__":
    main()

