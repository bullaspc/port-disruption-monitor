"""News ingestion: RSS feeds, GDELT (raw GKG files, DOC API fallback), and offline sample data."""
from __future__ import annotations

import csv
import io
import json
import logging
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import requests

from .models import Article

log = logging.getLogger(__name__)
UA = {"User-Agent": "port-disruption-monitor/0.1"}
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GNEWS_URL = "https://news.google.com/rss/search"
GDELT_PAUSE_S = 5
GDELT_FILES_URL = "https://data.gdeltproject.org/gdeltv2/{ts}.gkg.csv.zip"   # GKG 2.1, every 15 min
GDELT_FILE_LAG_MIN = 15   # newest file can take a few minutes to appear
# notify(row) is called before each request (row has no "status") and after it (with status + items)
Notify = Callable[[dict], None]


def _on(item: dict) -> bool:
    return item.get("enabled", True)


def enabled_queries(queries: dict | None) -> list[tuple[str, str]]:
    """Query values are a string, or {query: ..., enabled: false} when switched off in Sources admin."""
    out = []
    for name, q in (queries or {}).items():
        if isinstance(q, dict):
            if not _on(q):
                continue
            q = q["query"]
        out.append((name, q))
    return out


def rss_feeds(cfg: dict) -> list[dict]:
    """Enabled direct RSS feeds plus generated Google News site-search feeds."""
    feeds = [f for f in cfg["sources"].get("rss", []) if _on(f)]
    gn = cfg["sources"].get("google_news", {})
    if not gn.get("enabled"):
        return feeds
    days = max(1, round(cfg["pipeline"]["lookback_hours"] / 24))
    # Separate narrow queries instead of one big OR: each feed is capped at ~100 items.
    targets = [(s["name"], f"site:{s['domain']} ") for s in gn.get("sites", []) if _on(s)]
    if gn.get("open_web", True):          # no site restriction: catches outlets not listed
        targets.append(("Open web", ""))
    for label, prefix in targets:
        for qname, q in enabled_queries(gn.get("queries")):
            feeds.append(_gnews_feed(f"{label} - {qname}", f"{prefix}{q}", days))
    # Open-web only (not repeated per site): e.g. official advisories as reported by the press
    for qname, q in enabled_queries(gn.get("open_web_queries")):
        feeds.append(_gnews_feed(qname, q, days))
    return feeds


def _gnews_feed(name: str, q: str, days: int) -> dict:
    params = {"q": f"{q} when:{days}d", "hl": "en-US", "gl": "US", "ceid": "US:en"}
    url = requests.Request("GET", GNEWS_URL, params=params).prepare().url
    return {"name": f"{name} (Google News)", "url": url, "google_news": True}


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


# ---------------------------------------------------------------- RSS
def fetch_rss(feeds: list[dict], since: datetime, fetch_log: list | None = None,
              notify: Notify | None = None) -> list[Article]:
    import feedparser

    out: list[Article] = []
    for feed in feeds:
        entry = {"type": "RSS", "name": feed["name"], "url": feed["url"]}
        _starting(notify, entry)
        try:
            resp = requests.get(feed["url"], headers=UA, timeout=20)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
        except Exception as e:  # one bad feed must not kill the run
            log.warning("RSS %s failed: %s", feed["name"], e)
            _record(fetch_log, entry, notify, status=f"error: {e}"[:120], items=0)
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
                sections=[t.get("term", "") for t in e.get("tags", []) if t.get("term")],
            ))
        log.info("RSS %-25s -> %d items", feed["name"], len(parsed.entries))
        _record(fetch_log, entry, notify, status=f"HTTP {resp.status_code}", items=len(out) - before)
    return out


def _starting(notify: Notify | None, entry: dict) -> None:
    if notify:
        notify(entry)


def _record(fetch_log: list | None, entry: dict, notify: Notify | None = None, **kw) -> None:
    row = {**entry, **kw, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if fetch_log is not None:
        fetch_log.append(row)
    if notify:
        notify(row)


def _strip_html(s: str) -> str:
    import re
    return re.sub(r"<[^>]+>", " ", s or "").strip()


# ---------------------------------------------------------------- GDELT
def _gdelt_terms(ports: list[dict], chokepoints: list[dict]) -> list[str]:
    """Names plus aliases, deduplicated; GDELT rejects very short keywords."""
    seen, terms = set(), []
    for item in [*ports, *chokepoints]:
        for t in [item["name"], *item.get("aliases", [])]:
            if len(t) >= 4 and t.lower() not in seen:
                seen.add(t.lower())
                terms.append(t)
    return terms


def gdelt_requests(cfg: dict) -> list[tuple[str, str]]:
    """(label, full request URL) for each GDELT batch query - GDELT caps query length."""
    g = cfg["sources"]["gdelt"]
    terms = _gdelt_terms(cfg["ports"], cfg["chokepoints"])
    size = g.get("terms_per_query", 8)
    context = " OR ".join(g.get("context_terms", ["port", "shipping", "vessel"]))
    themes = " OR ".join(f"theme:{t}" for t in g.get("themes", []))
    langs = g.get("languages", ["english"])
    lang = " OR ".join(f"sourcelang:{l}" for l in langs) if langs else ""
    reqs = []
    for i in range(0, len(terms), size):
        batch = terms[i:i + size]
        places = " OR ".join(f'"{n}"' for n in batch)
        q = f"({places}) ({context})"
        if themes:
            q += f" ({themes})"
        if lang:
            q += f" ({lang})" if len(langs) > 1 else f" {lang}"
        params = {"query": q, "mode": "artlist", "format": "json",
                  "maxrecords": g.get("maxrecords", 250),
                  "timespan": f"{cfg['pipeline']['lookback_hours']}h", "sort": "datedesc"}
        url = requests.Request("GET", GDELT_URL, params=params).prepare().url
        reqs.append((f"GDELT: {', '.join(batch)}", url))
    return reqs


def fetch_gdelt(cfg: dict, fetch_log: list | None = None, notify: Notify | None = None) -> list[Article]:
    """Query GDELT DOC 2.0 in batches of place names."""
    out: list[Article] = []
    reqs = gdelt_requests(cfg)
    for i, (label, url) in enumerate(reqs):
        entry = {"type": "GDELT", "name": label, "url": url}
        _starting(notify, entry)
        try:
            r = requests.get(url, headers=UA, timeout=30)
            r.raise_for_status()
            arts = r.json().get("articles", []) if r.text.strip() else []
            _record(fetch_log, entry, notify, status=f"HTTP {r.status_code}", items=len(arts))
        except Exception as e:
            log.warning("GDELT %s failed: %s", label, e)
            _record(fetch_log, entry, notify, status=f"error: {e}"[:120], items=0)
            arts = []
        for a in arts:
            published = datetime.strptime(a["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            # The query already required place + shipping context (+ disruption themes), but GDELT
            # gives only a title, so the keyword pre-filter would wrongly drop most of these.
            out.append(Article(title=a.get("title", ""), url=a["url"], published=published,
                               source=f"GDELT/{a.get('domain', '')}", query_qualified=True))
        log.info("GDELT batch %d -> %d items", i + 1, len(arts))
        if i < len(reqs) - 1:
            time.sleep(GDELT_PAUSE_S)  # GDELT asks for max 1 request / 5 s
    return out


def gdelt_mode(cfg: dict) -> str:
    """'files' (default): raw GKG 15-minute files, falling back to the DOC API if they fail; 'api': API only."""
    return cfg["sources"]["gdelt"].get("mode", "files")


def gdelt_file_urls(cfg: dict, now: datetime | None = None) -> list[tuple[str, str]]:
    """(timestamp, URL) of every GKG file in the lookback window, newest first."""
    now = _utc(now or datetime.now(timezone.utc)) - timedelta(minutes=GDELT_FILE_LAG_MIN)
    t = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)
    n = int(cfg["pipeline"]["lookback_hours"] * 4)
    out = []
    for k in range(n):
        ts = (t - timedelta(minutes=15 * k)).strftime("%Y%m%d%H%M%S")
        out.append((ts, GDELT_FILES_URL.format(ts=ts)))
    return out


def _gkg_matcher(cfg: dict) -> Callable[[list[str]], dict | None]:
    """Same intent as the API query: a place name + shipping context + one of the GKG themes."""
    g = cfg["sources"]["gdelt"]
    themes = set(g.get("themes", []))
    places = [t.lower() for t in _gdelt_terms(cfg["ports"], cfg["chokepoints"])]
    place_re = re.compile(r"\b(" + "|".join(re.escape(p) for p in places) + r")\b")
    ctx_re = re.compile(r"\b(" + "|".join(re.escape(c.lower()) for c in g.get(
        "context_terms", ["port", "shipping", "vessel"])) + r")", re.I)

    def match(row: list[str]) -> dict | None:
        if len(row) < 27:
            return None
        row_themes = set(filter(None, row[7].split(";")))
        if themes and not themes & row_themes:
            return None
        m = re.search(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", row[26])
        title = (m.group(1) if m else "").strip()
        url = row[4]
        locs = " ".join(loc.split("#")[1] for loc in row[10].split(";") if loc.count("#") > 1).lower()
        if not place_re.search(f"{title.lower()} {locs}"):
            return None
        if not (ctx_re.search(f"{title} {url}") or "MARITIME_INCIDENT" in row_themes):
            return None
        return {"title": title, "url": url, "date": row[1], "domain": row[3]}
    return match


def _gkg_file(url: str, match: Callable, cache: Path | None) -> tuple[list[dict], str]:
    """Matched rows of one GKG file; only the matches are cached, so a re-run skips the download."""
    cached = cache / (url.rsplit("/", 1)[1] + ".json") if cache else None
    if cached and cached.exists():
        return json.loads(cached.read_text()), "cached"
    r = requests.get(url, headers=UA, timeout=60)
    if r.status_code == 404:
        return [], "HTTP 404 (not published)"
    r.raise_for_status()
    csv.field_size_limit(10 ** 9)
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        with z.open(z.namelist()[0]) as f:
            text = io.TextIOWrapper(f, encoding="utf-8", errors="replace")
            hits = [h for row in csv.reader(text, delimiter="\t", quoting=csv.QUOTE_NONE) if (h := match(row))]
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(hits))
    return hits, f"HTTP {r.status_code}"


def fetch_gdelt_files(cfg: dict, fetch_log: list | None = None,
                      notify: Notify | None = None) -> tuple[list[Article], int]:
    """GKG files for the lookback window. Returns (articles, number of files that failed)."""
    match = _gkg_matcher(cfg)
    cache = Path(cfg["storage"]["sqlite_path"]).parent / "gdelt_cache"
    if not cache.is_absolute() and cfg.get("_root"):
        cache = Path(cfg["_root"]) / cache
    files = gdelt_file_urls(cfg)
    keep = {u.rsplit("/", 1)[1] + ".json" for _, u in files}
    for old in cache.glob("*.json") if cache.exists() else []:
        if old.name not in keep:
            old.unlink(missing_ok=True)

    def one(url: str) -> tuple[list[dict], str]:
        # Worker threads only download: Streamlit UI calls (notify) must stay on the script thread.
        try:
            return _gkg_file(url, match, cache)
        except Exception as e:
            return [], f"error: {e}"[:120]

    results = []
    with ThreadPoolExecutor(max_workers=cfg["sources"]["gdelt"].get("file_workers", 4)) as ex:
        futures = [(ts, url, ex.submit(one, url)) for ts, url in files]
        for ts, url, fut in futures:          # in order, on this thread
            entry = {"type": "GDELT", "name": f"GDELT file {ts}", "url": url}
            _starting(notify, entry)
            hits, status = fut.result()
            if status.startswith("error"):
                log.warning("GDELT file %s failed: %s", ts, status)
            _record(fetch_log, entry, notify, status=status, items=len(hits))
            results.append((hits, int(status.startswith("error"))))
    out, seen = [], set()
    for hits, _ in results:
        for h in hits:
            if h["url"] in seen:
                continue
            seen.add(h["url"])
            published = datetime.strptime(h["date"], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            out.append(Article(title=h["title"], url=h["url"], published=published,
                               source=f"GDELT/{h['domain']}", query_qualified=True))
    failed = sum(f for _, f in results)
    log.info("GDELT files: %d files, %d failed, %d items", len(files), failed, len(out))
    return out, failed


# ---------------------------------------------------------------- UKMTO (official)
BROWSER_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                            "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
              "Origin": "https://www.ukmto.org", "Referer": "https://www.ukmto.org/"}


def _km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    from math import asin, cos, radians, sin, sqrt
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 6371 * 2 * asin(sqrt(a))


def nearest_place(cfg: dict, lat: float, lon: float, radius_km: float) -> str | None:
    """Name of the closest configured port/chokepoint within radius_km, else None."""
    best = min(((_km(lat, lon, x["lat"], x["lon"]), x["name"]) for x in [*cfg["ports"], *cfg["chokepoints"]]),
               default=None)
    return best[1] if best and best[0] <= radius_km else None


def parse_ukmto(rows: list[dict], cfg: dict, since: datetime) -> list[Article]:
    radius = cfg["sources"]["ukmto"].get("radius_km", 300)
    out = []
    for r in rows:
        try:
            created = datetime.fromisoformat(r["utcDateCreated"].replace("Z", "+00:00"))
        except (KeyError, TypeError, ValueError):
            continue
        if created < since:   # advisories can be issued after the incident: filter on issue time
            continue
        lat, lon = r.get("locationLatitude"), r.get("locationLongitude")
        near = nearest_place(cfg, lat, lon, radius) if lat is not None and lon is not None else None
        place = (r.get("place") or "").strip()
        vessel = (r.get("vesselType") or "").strip()
        title = f"UKMTO {r.get('incidentTypeName', 'incident')}: {vessel + ' near ' if vessel else ''}{place or near or ''}"
        details = (r.get("otherDetails") or "").replace("\r\n", "\n").strip()
        text = "\n".join(x for x in [
            f"Official UKMTO maritime security incident #{r.get('incidentNumber')} "
            f"(level {r.get('incidentTypeLevel')}, {r.get('incidentTypeName')}).",
            f"Location: {place} ({lat}, {lon})" + (f", nearest monitored location: {near}." if near else "."),
            details] if x)
        url = r.get("pdf") or f"https://www.ukmto.org/maritime-security-alerts#{r.get('sitecoreId', '')}"
        out.append(Article(title=title.strip(), url=url, published=created, source="UKMTO", text=text,
                           query_qualified=True))   # official incident = shipping disruption by definition
    return out


def fetch_ukmto(cfg: dict, since: datetime, fetch_log: list | None = None,
                notify: Notify | None = None) -> list[Article]:
    """UKMTO incidents from the JSON API behind ukmto.org. Cloudflare blocks most data-centre IPs,
    so this usually works only from an office/home network; failures are logged, not fatal."""
    url = cfg["sources"]["ukmto"]["url"]
    entry = {"type": "Official", "name": "UKMTO incidents", "url": url}
    _starting(notify, entry)
    try:
        r = requests.get(url, headers=BROWSER_UA, timeout=30)
        r.raise_for_status()
        rows = r.json()
    except Exception as e:
        status = f"HTTP {e.response.status_code}" if getattr(e, "response", None) is not None else f"error: {e}"
        log.warning("UKMTO failed: %s", status)
        _record(fetch_log, entry, notify, status=status[:120], items=0)
        return []
    arts = parse_ukmto(rows if isinstance(rows, list) else [], cfg, since)
    _record(fetch_log, entry, notify, status=f"HTTP {r.status_code}", items=len(arts))
    log.info("UKMTO -> %d incidents in window (%d total)", len(arts), len(rows))
    return arts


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


def collect(cfg: dict, demo: bool = False, fetch_log: list | None = None,
            progress: Callable | None = None) -> list[Article]:
    """progress(stage="collect", done, total, detail) is called before and after every request."""
    feeds = [] if demo else rss_feeds(cfg)
    ukmto = not demo and cfg["sources"].get("ukmto", {}).get("enabled", False)
    gdelt = not demo and cfg["sources"]["gdelt"]["enabled"]
    gdelt_n = 0
    if gdelt:
        gdelt_n = len(gdelt_file_urls(cfg)) if gdelt_mode(cfg) == "files" else len(gdelt_requests(cfg))
    total = 1 if demo else len(feeds) + ukmto + gdelt_n
    done = 0

    def notify(row: dict) -> None:
        nonlocal done, total
        if "status" in row:
            done += 1
            total = max(total, done)  # the GDELT API fallback adds requests
            detail = f"{row['name']}: {row['status']}, {row['items']} items"
        else:
            slow = row["type"] == "GDELT" and "api.gdeltproject.org" in row["url"]
            detail = f"Fetching {row['name']}" + (" (GDELT allows 1 query every 5 s)" if slow else "")
        if progress:
            progress("collect", done, total, detail)

    if demo:
        path = Path(cfg["_root"]) / "sample_data" / "articles.json"
        arts = load_sample(path)
        _record(fetch_log, {"type": "Sample", "name": "Demo articles (offline)",
                            "url": str(path.relative_to(cfg["_root"]))}, notify, status="local file", items=len(arts))
        return arts
    since = datetime.now(timezone.utc) - timedelta(hours=cfg["pipeline"]["lookback_hours"])
    articles = fetch_rss(feeds, since, fetch_log, notify)
    if ukmto:
        articles += fetch_ukmto(cfg, since, fetch_log, notify)
    if gdelt:
        articles += fetch_gdelt_preferred(cfg, fetch_log, notify)
    return articles


def fetch_gdelt_preferred(cfg: dict, fetch_log: list | None = None,
                          notify: Notify | None = None) -> list[Article]:
    """Raw GKG files first; the DOC API only if more than half the files could not be fetched."""
    if gdelt_mode(cfg) != "files":
        return fetch_gdelt(cfg, fetch_log, notify)
    arts, failed = fetch_gdelt_files(cfg, fetch_log, notify)
    n = len(gdelt_file_urls(cfg))
    if failed * 2 > n and cfg["sources"]["gdelt"].get("api_fallback", True):
        log.warning("GDELT files: %d of %d failed, falling back to the DOC API", failed, n)
        seen = {a.url for a in arts}
        arts += [a for a in fetch_gdelt(cfg, fetch_log, notify) if a.url not in seen]
    return arts
