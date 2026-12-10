"""GDELT Global Knowledge Graph (GKG 2.1) as a news source: raw 15-minute files or BigQuery.

Unlike the DOC API (rate-limited, often HTTP 429 from cloud hosts) the GKG gives, for every
article, its themes and geocoded locations. A record is kept when it has
  - a disruption theme   (sources.gdelt.themes, prefix match: MARITIME_INCIDENT, STRIKE, ...),
  - a place: a city/landmark location within gkg.port_radius_km of a port (chokepoint_radius_km
    of a chokepoint), or a location name / title that names one, and
  - shipping context: a maritime/port theme (gkg.context_themes) or a context term in title/URL.
Records that pass are `query_qualified`, like DOC API hits; location names go into `text` so
the gazetteer pre-filter and the classifier can see where the story is.
"""
from __future__ import annotations

import csv
import io
import logging
import math
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import requests

from .models import Article

log = logging.getLogger(__name__)
FILES_URL = "https://data.gdeltproject.org/gdeltv2/{ts}.{kind}.csv.zip"
BQ_TABLE = "gdelt-bq.gdeltv2.gkg_partitioned"
# GKG 2.1 column positions
DATE, SOURCE, URL, THEMES, LOCATIONS, TRANSLATION, EXTRAS = 1, 3, 4, 8, 10, 25, 26
CITY_TYPES = {"3", "4"}          # US city, world city/landmark; country/state centroids are too coarse
DEFAULT_CONTEXT_THEMES = ["MARITIME_INCIDENT", "MARITIME_PIRACY", "WB_167_PORTS"]
csv.field_size_limit(sys.maxsize)


def _gkg_cfg(cfg: dict) -> dict:
    return cfg["sources"]["gdelt"].get("gkg", {})


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(a))


class GkgFilter:
    """Turns raw GKG fields into an Article, or None if the record is not relevant."""

    def __init__(self, cfg: dict):
        g, k = cfg["sources"]["gdelt"], _gkg_cfg(cfg)
        self.themes = tuple(g.get("themes", []))
        self.context_themes = tuple(k.get("context_themes", DEFAULT_CONTEXT_THEMES))
        terms = g.get("context_terms", ["port", "shipping", "vessel"])
        self.context_re = re.compile(r"\b(" + "|".join(map(re.escape, terms)) + r")s?\b", re.I)
        self.places = ([(p["lat"], p["lon"], k.get("port_radius_km", 25), p["name"]) for p in cfg["ports"]]
                       + [(c["lat"], c["lon"], k.get("chokepoint_radius_km", 75), c["name"])
                          for c in cfg["chokepoints"]])
        names = [n for x in [*cfg["ports"], *cfg["chokepoints"]] for n in [x["name"], *x.get("aliases", [])]]
        self.names_re = re.compile(r"\b(" + "|".join(map(re.escape, sorted(set(names), key=len, reverse=True)))
                                   + r")\b", re.I)
        self.chokepoint_names = {n.lower() for c in cfg["chokepoints"] for n in [c["name"], *c.get("aliases", [])]}
        self.english_only = g.get("languages", ["english"]) == ["english"]

    def near(self, lat: float, lon: float) -> str | None:
        for plat, plon, radius, name in self.places:
            if _haversine_km(lat, lon, plat, plon) <= radius:
                return name
        return None

    def article(self, date: str, source: str, url: str, themes: str, locations: str,
                title: str, translation: str = "") -> Article | None:
        if self.english_only and translation:
            return None
        theme_set = {t.split(",")[0] for t in themes.split(";") if t}
        if self.themes and not any(t.startswith(self.themes) for t in theme_set):
            return None
        title = _unescape(title)
        loc_names, hits = [], set()
        for loc in locations.split(";"):
            f = loc.split("#")
            if len(f) < 7:
                continue
            if f[1] not in loc_names:
                loc_names.append(f[1])
            if f[0] in CITY_TYPES and f[5] and f[6]:
                try:
                    if name := self.near(float(f[5]), float(f[6])):
                        hits.add(name)
                except ValueError:
                    pass
        named = set(self.names_re.findall(f"{title}\n{'; '.join(loc_names)}"))
        hits |= named
        if not hits:
            return None
        # A strait/canal named in the story is shipping context itself (being near one is not).
        chokepoint_named = bool({n.lower() for n in named} & self.chokepoint_names)
        if not (chokepoint_named or any(t.startswith(self.context_themes) for t in theme_set)
                or self.context_re.search(f"{title} {url}")):
            return None
        # Put the matched place names first: the gazetteer pre-filter tags ports from title + text.
        text = (f"Near: {', '.join(sorted(hits))}. Locations: {'; '.join(loc_names[:15])}. "
                f"GDELT themes: {', '.join(sorted(t for t in theme_set if t.startswith(self.themes + self.context_themes)))}")
        published = datetime.strptime(str(date)[:14], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        return Article(title=title or url, url=url, published=published, source=f"GDELT GKG/{source}",
                       text=text, query_qualified=True)


def _unescape(s: str) -> str:
    import html
    return html.unescape(s or "").strip()


def _title(extras: str) -> str:
    m = re.search(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", extras or "")
    return m.group(1) if m else ""


def _dedupe(arts: list[Article]) -> list[Article]:
    seen, out = set(), []
    for a in arts:
        if a.uid not in seen:
            seen.add(a.uid)
            out.append(a)
    return out


# ---------------------------------------------------------------- raw 15-minute files
def file_urls(cfg: dict, now: datetime | None = None) -> list[str]:
    """GKG files cover 15-minute slots; newest first, back to lookback_hours (capped by max_files)."""
    k = _gkg_cfg(cfg)
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    slot = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0) - timedelta(minutes=15)
    n = min(cfg["pipeline"]["lookback_hours"] * 4, k.get("max_files", 96))
    kinds = ["gkg"] + (["translation.gkg"] if k.get("translingual") else [])
    return [FILES_URL.format(ts=(slot - timedelta(minutes=15 * i)).strftime("%Y%m%d%H%M%S"), kind=kind)
            for i in range(n) for kind in kinds]


def _parse_file(content: bytes, flt: GkgFilter) -> list[Article]:
    out = []
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        with z.open(z.namelist()[0]) as fh:
            reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"),
                                delimiter="\t", quoting=csv.QUOTE_NONE)
            for r in reader:
                if len(r) <= EXTRAS:
                    continue
                if a := flt.article(r[DATE], r[SOURCE], r[URL], r[THEMES], r[LOCATIONS],
                                    _title(r[EXTRAS]), r[TRANSLATION]):
                    out.append(a)
    return out


def fetch_gkg_files(cfg: dict, record) -> list[Article]:
    flt = GkgFilter(cfg)
    # Translingual files are translated already, so keep them even when languages = [english].
    flt_tl = GkgFilter(cfg)
    flt_tl.english_only = False
    urls = file_urls(cfg)

    def one(url: str) -> tuple[str, str, list[Article]]:
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:      # slot not published yet or skipped by GDELT
                return url, "HTTP 404 (not published)", []
            r.raise_for_status()
            return url, f"HTTP {r.status_code}", _parse_file(r.content, flt_tl if "translation" in url else flt)
        except Exception as e:
            log.warning("GDELT GKG file %s failed: %s", url, e)
            return url, f"error: {e}"[:120], []

    out, ok, errors = [], 0, []
    with ThreadPoolExecutor(max_workers=_gkg_cfg(cfg).get("download_workers", 4)) as pool:
        for url, status, arts in pool.map(one, urls):
            out += arts
            ok += status.startswith("HTTP 2")
            if not status.startswith("HTTP 2"):
                errors.append(status)
    out = _dedupe(out)
    status = f"{ok}/{len(urls)} files OK" + (f"; last issue: {errors[-1]}" if errors else "")
    record({"type": "GDELT", "name": f"GKG raw files ({len(urls)} x 15 min)",
            "url": urls[-1] if urls else ""}, status=status, items=len(out))
    log.info("GDELT GKG files: %s -> %d items", status, len(out))
    return out


# ---------------------------------------------------------------- BigQuery
def bigquery_sql(cfg: dict) -> str:
    """Coarse server-side filter (themes + region box + time); GkgFilter does the exact match.
    Only the five needed columns and the needed daily partitions are scanned."""
    g, k = cfg["sources"]["gdelt"], _gkg_cfg(cfg)
    pts = [(x["lat"], x["lon"]) for x in [*cfg["ports"], *cfg["chokepoints"]]]
    pad = 2.0
    lat0, lat1 = min(p[0] for p in pts) - pad, max(p[0] for p in pts) + pad
    lon0, lon1 = min(p[1] for p in pts) - pad, max(p[1] for p in pts) + pad
    themes = "|".join(re.escape(t) for t in g.get("themes", [])) or "."
    english = "AND (TranslationInfo IS NULL OR TranslationInfo = '')" \
        if g.get("languages", ["english"]) == ["english"] and not k.get("translingual") else ""
    return f"""
SELECT CAST(DATE AS STRING) AS date, SourceCommonName AS source, DocumentIdentifier AS url,
       V2Themes AS themes, V2Locations AS locations,
       REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>') AS title,
       IFNULL(TranslationInfo, '') AS translation
FROM `{k.get('bigquery_table', BQ_TABLE)}`
WHERE _PARTITIONTIME >= TIMESTAMP_TRUNC(TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @hours HOUR), DAY)
  AND DATE >= CAST(FORMAT_TIMESTAMP('%Y%m%d%H%M%S', TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @hours HOUR)) AS INT64)
  AND REGEXP_CONTAINS(V2Themes, r'(^|;)({themes})')
  AND EXISTS (
    SELECT 1 FROM UNNEST(SPLIT(V2Locations, ';')) AS loc
    WHERE SAFE_CAST(SPLIT(loc, '#')[SAFE_OFFSET(5)] AS FLOAT64) BETWEEN {lat0:.2f} AND {lat1:.2f}
      AND SAFE_CAST(SPLIT(loc, '#')[SAFE_OFFSET(6)] AS FLOAT64) BETWEEN {lon0:.2f} AND {lon1:.2f})
  {english}
""".strip()


def fetch_gkg_bigquery(cfg: dict, record) -> list[Article]:
    k = _gkg_cfg(cfg)
    entry = {"type": "GDELT", "name": "GKG via BigQuery", "url": f"bigquery://{k.get('bigquery_table', BQ_TABLE)}"}
    try:
        from google.cloud import bigquery
        client = bigquery.Client(project=k.get("bigquery_project"))   # None = default credentials' project
        job_cfg = bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("hours", "INT64", cfg["pipeline"]["lookback_hours"])],
            maximum_bytes_billed=int(k.get("max_bytes_billed", 20e9)))
        job = client.query(bigquery_sql(cfg), job_config=job_cfg)
        rows = list(job.result())
    except Exception as e:
        log.warning("GDELT BigQuery failed: %s", e)
        record(entry, status=f"error: {e}"[:120], items=0)
        return []
    flt = GkgFilter(cfg)
    flt.english_only = False          # already handled in SQL
    out = _dedupe([a for r in rows if (a := flt.article(r["date"], r["source"], r["url"], r["themes"] or "",
                                                       r["locations"] or "", r["title"] or ""))])
    gb = (job.total_bytes_processed or 0) / 1e9
    record(entry, status=f"{len(rows)} rows, {gb:.1f} GB scanned", items=len(out))
    log.info("GDELT BigQuery: %d rows (%.1f GB) -> %d items", len(rows), gb, len(out))
    return out
