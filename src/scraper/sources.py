from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from typing import Any

from src.scraper.base import BaseScraper, JobRecord, html_to_text, make_job_fingerprint

logger = logging.getLogger(__name__)


class RemotiveScraper(BaseScraper):
    """Scraper for Remotive public remote jobs feed."""

    source_name = "remotive"

    def __init__(self, url: str, limit: int = 500, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.url = url
        self.limit = limit

    def scrape(self) -> list[JobRecord]:
        records: list[JobRecord] = []
        with self._build_client() as client:
            payload = self._get_json(client, self.url, params={"limit": self.limit})
        jobs = payload.get("jobs", []) if isinstance(payload, dict) else []
        logger.info("[%s] Retrieved %d raw job items.", self.source_name, len(jobs))

        for item in jobs:
            title = str(item.get("title") or "").strip()
            company = str(item.get("company_name") or "").strip()
            url = str(item.get("url") or "").strip()
            raw_tags = item.get("tags") or []
            if isinstance(raw_tags, str):
                raw_tags = [t.strip() for t in raw_tags.split(",") if t.strip()]

            records.append(
                JobRecord(
                    job_id=str(item.get("id") or make_job_fingerprint(self.source_name, title, company, url)),
                    source=self.source_name,
                    title=title,
                    company=company,
                    location=str(item.get("candidate_required_location") or "").strip(),
                    raw_category=str(item.get("category") or "").strip(),
                    raw_tags=[str(t).strip() for t in raw_tags if str(t).strip()],
                    job_type=str(item.get("job_type") or "").strip(),
                    is_remote=True,
                    seniority_raw="",
                    description_text=html_to_text(item.get("description")),
                    url=url,
                    published_at=str(item.get("publication_date") or "").strip(),
                )
            )
        return records


class ArbeitnowScraper(BaseScraper):
    """Paginated scraper for Arbeitnow public job board feed."""

    source_name = "arbeitnow"

    def __init__(self, url: str, max_pages: int = 5, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.url = url
        self.max_pages = max_pages

    def scrape(self) -> list[JobRecord]:
        records: list[JobRecord] = []
        with self._build_client() as client:
            for page in range(1, self.max_pages + 1):
                payload = self._get_json(client, self.url, params={"page": page})
                jobs = payload.get("data", []) if isinstance(payload, dict) else []
                if not jobs:
                    break
                logger.info("[%s] Page %d: retrieved %d items.", self.source_name, page, len(jobs))

                for item in jobs:
                    title = str(item.get("title") or "").strip()
                    company = str(item.get("company_name") or "").strip()
                    url = str(item.get("url") or "").strip()
                    tags = item.get("tags") or []
                    job_types = item.get("job_types") or []
                    slug = str(item.get("slug") or "")

                    records.append(
                        JobRecord(
                            job_id=slug or make_job_fingerprint(self.source_name, title, company, url),
                            source=self.source_name,
                            title=title,
                            company=company,
                            location=str(item.get("location") or "").strip(),
                            raw_category=", ".join(str(t) for t in tags[:2]) if tags else "",
                            raw_tags=[str(t).strip() for t in tags if str(t).strip()],
                            job_type=", ".join(str(jt) for jt in job_types if str(jt).strip()),
                            is_remote=bool(item.get("remote")) if item.get("remote") is not None else None,
                            seniority_raw="",
                            description_text=html_to_text(item.get("description")),
                            url=url,
                            published_at=str(item.get("created_at") or "").strip(),
                        )
                    )

                if page < self.max_pages:
                    time.sleep(self.request_delay_seconds)
        return records


class JobicyScraper(BaseScraper):
    """Scraper for Jobicy public remote jobs feed."""

    source_name = "jobicy"

    def __init__(self, url: str, count: int = 100, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.url = url
        self.count = count

    def scrape(self) -> list[JobRecord]:
        records: list[JobRecord] = []
        with self._build_client() as client:
            payload = self._get_json(client, self.url, params={"count": self.count})
        jobs = payload.get("jobs", []) if isinstance(payload, dict) else []
        logger.info("[%s] Retrieved %d raw job items.", self.source_name, len(jobs))

        for item in jobs:
            title = str(item.get("jobTitle") or "").strip()
            company = str(item.get("companyName") or "").strip()
            url = str(item.get("url") or "").strip()
            industries = item.get("jobIndustry") or []
            if isinstance(industries, str):
                industries = [industries]
            job_types = item.get("jobType") or []
            if isinstance(job_types, str):
                job_types = [job_types]

            records.append(
                JobRecord(
                    job_id=str(item.get("id") or make_job_fingerprint(self.source_name, title, company, url)),
                    source=self.source_name,
                    title=title,
                    company=company,
                    location=str(item.get("jobGeo") or "").strip(),
                    raw_category=", ".join(str(i) for i in industries if str(i).strip()),
                    raw_tags=[str(i).strip() for i in industries if str(i).strip()],
                    job_type=", ".join(str(jt) for jt in job_types if str(jt).strip()),
                    is_remote=True,
                    seniority_raw=str(item.get("jobLevel") or "").strip(),
                    description_text=html_to_text(item.get("jobDescription") or item.get("jobExcerpt")),
                    url=url,
                    published_at=str(item.get("pubDate") or "").strip(),
                )
            )
        return records


class WeWorkRemotelyRSSScraper(BaseScraper):
    """Scraper for categorized WeWorkRemotely RSS feeds."""

    source_name = "weworkremotely"

    def __init__(self, feeds: list[dict[str, str]], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.feeds = feeds

    def scrape(self) -> list[JobRecord]:
        records: list[JobRecord] = []
        with self._build_client() as client:
            for idx, feed in enumerate(self.feeds):
                url = feed["url"]
                category = feed.get("category", "")
                try:
                    resp = client.get(url, headers={"Accept": "application/rss+xml, application/xml"})
                    resp.raise_for_status()
                    root = ET.fromstring(resp.text)
                except Exception as exc:
                    logger.warning("[%s] Skipping feed %s: %s", self.source_name, url, exc)
                    continue

                items = root.findall("./channel/item")
                logger.info("[%s] Feed '%s': retrieved %d items.", self.source_name, category, len(items))
                for item in items:
                    raw_title = (item.findtext("title") or "").strip()
                    if ":" in raw_title:
                        company, title = [part.strip() for part in raw_title.split(":", 1)]
                    else:
                        company, title = "", raw_title

                    link = (item.findtext("link") or "").strip()
                    desc_html = item.findtext("description") or ""
                    pub_date = (item.findtext("pubDate") or "").strip()
                    region = (item.findtext("region") or "Remote").strip()

                    records.append(
                        JobRecord(
                            job_id=make_job_fingerprint(self.source_name, title, company, link),
                            source=self.source_name,
                            title=title,
                            company=company,
                            location=region,
                            raw_category=category,
                            raw_tags=[category] if category else [],
                            job_type="full_time",
                            is_remote=True,
                            seniority_raw="",
                            description_text=html_to_text(desc_html),
                            url=link,
                            published_at=pub_date,
                        )
                    )

                if idx < len(self.feeds) - 1:
                    time.sleep(self.request_delay_seconds)
        return records

