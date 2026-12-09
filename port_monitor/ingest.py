"""News ingestion: RSS feeds, GDELT DOC API, and offline sample data."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from .models import Article

log = logging.getLogger(__name__)
UA = {"User-Agent": "port-disruption-monitor/0.1"}
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


# ---------------------------------------------------------------- RSS
def fetch_rss(feeds: list[dict], since: datetime) -> list[Article]:
    import feedparser

    out: list[Article] = []
    for feed in feeds:
        try:
            resp = requests.get(feed["url"], headers=UA, timeout=20)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
        except Exception as e:  # one bad feed must not kill the run
            log.warning("RSS %s failed: %s", feed["name"], e)
            continue
        for e in parsed.entries:
            ts = e.get("published_parsed") or e.get("updated_parsed")
            published = datetime(*ts[:6], tzinfo=timezone.utc) if ts else datetime.now(timezone.utc)
            if published < since:
                continue
            out.append(Article(
                title=e.get("title", "").strip(),
                url=e.get("link", ""),
                published=published,
                source=feed["name"],
                text=_strip_html(e.get("summary", "")),
            ))
        log.info("RSS %-25s -> %d items", feed["name"], len(parsed.entries))
    return out


def _strip_html(s: str) -> str:
    import re
    return re.sub(r"<[^>]+>", " ", s or "").strip()


# ---------------------------------------------------------------- GDELT
def fetch_gdelt(ports: list[dict], chokepoints: list[dict], lookback_hours: int,
                ports_per_query: int = 6) -> list[Article]:
    """Query GDELT DOC 2.0 in batches of place names (GDELT caps query length)."""
    names = [p["name"] for p in ports] + [c["name"] for c in chokepoints]
    out: list[Article] = []
    for i in range(0, len(names), ports_per_query):
        batch = names[i:i + ports_per_query]
        places = " OR ".join(f'"{n}"' for n in batch)
        query = f"({places}) (port OR shipping OR vessel) sourcelang:english"
        params = {"query": query, "mode": "artlist", "format": "json",
                  "maxrecords": 75, "timespan": f"{lookback_hours}h", "sort": "datedesc"}
        try:
            r = requests.get(GDELT_URL, params=params, headers=UA, timeout=30)
            r.raise_for_status()
            arts = r.json().get("articles", []) if r.text.strip() else []
        except Exception as e:
            log.warning("GDELT batch %s failed: %s", batch, e)
            arts = []
        for a in arts:
            published = datetime.strptime(a["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            out.append(Article(title=a.get("title", ""), url=a["url"], published=published,
                               source=f"GDELT/{a.get('domain', '')}"))
        log.info("GDELT batch %d -> %d items", i // ports_per_query + 1, len(arts))
        time.sleep(5)  # GDELT asks for max 1 request / 5 s
    return out


# ---------------------------------------------------------------- full text (optional)
def enrich_fulltext(articles: list[Article]) -> None:
    try:
        import trafilatura
    except ImportError:
        log.warning("trafilatura not installed - skipping full-text fetch")
        return
    for a in articles:
        if len(a.text) > 500:
            continue
        try:
            html = trafilatura.fetch_url(a.url)
            a.text = (trafilatura.extract(html) or a.text)[:6000]
        except Exception as e:
            log.debug("fulltext %s: %s", a.url, e)


# ---------------------------------------------------------------- sample data
def load_sample(path: str | Path) -> list[Article]:
    """Sample articles store `hours_ago` so the demo always looks current."""
    now = datetime.now(timezone.utc)
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    return [Article(title=r["title"], url=r["url"], source=r["source"], text=r["text"],
                    published=now - timedelta(hours=r["hours_ago"])) for r in rows]


def collect(cfg: dict, demo: bool = False) -> list[Article]:
    if demo:
        return load_sample(Path(cfg["_root"]) / "sample_data" / "articles.json")
    since = datetime.now(timezone.utc) - timedelta(hours=cfg["pipeline"]["lookback_hours"])
    articles = fetch_rss(cfg["sources"].get("rss", []), since)
    if cfg["sources"]["gdelt"]["enabled"]:
        articles += fetch_gdelt(cfg["ports"], cfg["chokepoints"],
                                cfg["pipeline"]["lookback_hours"],
                                cfg["sources"]["gdelt"]["ports_per_query"])
    return articles
