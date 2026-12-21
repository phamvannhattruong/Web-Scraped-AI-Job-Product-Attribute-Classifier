from __future__ import annotations

import hashlib
import logging
import re
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


def html_to_text(raw_html: str | None) -> str:
    """Convert raw HTML job description to clean plain text."""
    if not raw_html:
        return ""
    try:
        soup = BeautifulSoup(raw_html, "lxml")
    except Exception:
        soup = BeautifulSoup(raw_html, "html.parser")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator=" ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def make_job_fingerprint(source: str, title: str, company: str, url: str) -> str:
    """Create a deterministic unique ID for deduplication."""
    raw = f"{source}|{title.strip().lower()}|{company.strip().lower()}|{url.strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class JobRecord(BaseModel):
    """Normalized schema for a scraped job posting."""

    job_id: str
    source: str
    title: str
    company: str = ""
    location: str = ""
    raw_category: str = ""
    raw_tags: list[str] = Field(default_factory=list)
    job_type: str = ""
    is_remote: bool | None = None
    seniority_raw: str = ""
    description_text: str = ""
    url: str = ""
    published_at: str = ""
    scraped_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class BaseScraper(ABC):
    """Abstract base class for polite, rate-limited job scrapers."""

    source_name: str = "base"

    def __init__(
        self,
        user_agent: str,
        timeout_seconds: float = 20.0,
        request_delay_seconds: float = 1.0,
        max_retries: int = 3,
    ) -> None:
        self.user_agent = user_agent
        self.timeout_seconds = timeout_seconds
        self.request_delay_seconds = request_delay_seconds
        self.max_retries = max_retries

    def _get_json(self, client: httpx.Client, url: str, params: dict[str, Any] | None = None) -> Any:
        """Execute HTTP GET with exponential backoff retry."""
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = client.get(url, params=params)
                response.raise_for_status()
                return response.json()
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                wait_time = self.request_delay_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "[%s] Request failed (attempt %d/%d) for %s: %s. Retrying in %.1fs...",
                    self.source_name,
                    attempt,
                    self.max_retries,
                    url,
                    exc,
                    wait_time,
                )
                time.sleep(wait_time)
        raise RuntimeError(f"[{self.source_name}] Failed to fetch {url}: {last_exc}") from last_exc

    def _build_client(self) -> httpx.Client:
        return httpx.Client(
            headers={"User-Agent": self.user_agent, "Accept": "application/json"},
            timeout=self.timeout_seconds,
            follow_redirects=True,
        )

    @abstractmethod
    def scrape(self) -> list[JobRecord]:
        """Fetch and parse job postings from the target source."""

