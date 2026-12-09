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
GNEWS_URL = "https://news.google.com/rss/search"


def rss_feeds(cfg: dict) -> list[dict]:
    """Direct RSS feeds plus generated Google News site-search feeds."""
    feeds = list(cfg["sources"].get("rss", []))
    gn = cfg["sources"].get("google_news", {})
    if gn.get("enabled"):
        days = max(1, round(cfg["pipeline"]["lookback_hours"] / 24))
        for site in gn["sites"]:
            params = {"q": f"site:{site['domain']} {gn['query']} when:{days}d",
                      "hl": "en-US", "gl": "US", "ceid": "US:en"}
            url = requests.Request("GET", GNEWS_URL, params=params).prepare().url
            feeds.append({"name": f"{site['name']} (Google News)", "url": url, "google_news": True})
    return feeds


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


# ---------------------------------------------------------------- RSS
def fetch_rss(feeds: list[dict], since: datetime, fetch_log: list | None = None) -> list[Article]:
    import feedparser

    out: list[Article] = []
    for feed in feeds:
        entry = {"type": "RSS", "name": feed["name"], "url": feed["url"]}
        try:
            resp = requests.get(feed["url"], headers=UA, timeout=20)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
        except Exception as e:  # one bad feed must not kill the run
            log.warning("RSS %s failed: %s", feed["name"], e)
            _record(fetch_log, entry, status=f"error: {e}"[:120], items=0)
            continue
        before = len(out)
        for e in parsed.entries:
            ts = e.get("published_parsed") or e.get("updated_parsed")
            published = datetime(*ts[:6], tzinfo=timezone.utc) if ts else datetime.now(timezone.utc)
            if published < since:
                continue
            title = e.get("title", "").strip()
            if feed.get("google_news"):  # Google News appends " - Outlet" to titles
                title = title.rsplit(" - ", 1)[0]
            out.append(Article(
                title=title,
                url=e.get("link", ""),
                published=published,
                source=feed["name"],
                text=_strip_html(e.get("summary", "")),
            ))
        log.info("RSS %-25s -> %d items", feed["name"], len(parsed.entries))
        _record(fetch_log, entry, status=f"HTTP {resp.status_code}", items=len(out) - before)
    return out


def _record(fetch_log: list | None, entry: dict, **kw) -> None:
    if fetch_log is not None:
        fetch_log.append({**entry, **kw, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})


def _strip_html(s: str) -> str:
    import re
    return re.sub(r"<[^>]+>", " ", s or "").strip()


# ---------------------------------------------------------------- GDELT
def gdelt_requests(ports: list[dict], chokepoints: list[dict], lookback_hours: int,
                   ports_per_query: int = 6) -> list[tuple[str, str]]:
    """(label, full request URL) for each GDELT batch query - GDELT caps query length."""
    names = [p["name"] for p in ports] + [c["name"] for c in chokepoints]
    reqs = []
    for i in range(0, len(names), ports_per_query):
        batch = names[i:i + ports_per_query]
        places = " OR ".join(f'"{n}"' for n in batch)
        params = {"query": f"({places}) (port OR shipping OR vessel) sourcelang:english",
                  "mode": "artlist", "format": "json", "maxrecords": 75,
                  "timespan": f"{lookback_hours}h", "sort": "datedesc"}
        url = requests.Request("GET", GDELT_URL, params=params).prepare().url
        reqs.append((f"GDELT: {', '.join(batch)}", url))
    return reqs


def fetch_gdelt(ports: list[dict], chokepoints: list[dict], lookback_hours: int,
                ports_per_query: int = 6, fetch_log: list | None = None) -> list[Article]:
    """Query GDELT DOC 2.0 in batches of place names."""
    out: list[Article] = []
    for i, (label, url) in enumerate(gdelt_requests(ports, chokepoints, lookback_hours, ports_per_query)):
        entry = {"type": "GDELT", "name": label, "url": url}
        try:
            r = requests.get(url, headers=UA, timeout=30)
            r.raise_for_status()
            arts = r.json().get("articles", []) if r.text.strip() else []
            _record(fetch_log, entry, status=f"HTTP {r.status_code}", items=len(arts))
        except Exception as e:
            log.warning("GDELT %s failed: %s", label, e)
            _record(fetch_log, entry, status=f"error: {e}"[:120], items=0)
            arts = []
        for a in arts:
            published = datetime.strptime(a["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            out.append(Article(title=a.get("title", ""), url=a["url"], published=published,
                               source=f"GDELT/{a.get('domain', '')}"))
        log.info("GDELT batch %d -> %d items", i + 1, len(arts))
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


def collect(cfg: dict, demo: bool = False, fetch_log: list | None = None) -> list[Article]:
    if demo:
        path = Path(cfg["_root"]) / "sample_data" / "articles.json"
        arts = load_sample(path)
        _record(fetch_log, {"type": "Sample", "name": "Demo articles (offline)",
                            "url": str(path.relative_to(cfg["_root"]))}, status="local file", items=len(arts))
        return arts
    since = datetime.now(timezone.utc) - timedelta(hours=cfg["pipeline"]["lookback_hours"])
    articles = fetch_rss(rss_feeds(cfg), since, fetch_log)
    if cfg["sources"]["gdelt"]["enabled"]:
        articles += fetch_gdelt(cfg["ports"], cfg["chokepoints"],
                                cfg["pipeline"]["lookback_hours"],
                                cfg["sources"]["gdelt"]["ports_per_query"], fetch_log)
    return articles
