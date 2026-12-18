"""Vessel tracking (Open Waters AIS): find a vessel by name or MMSI, its last known state and registered
particulars, and the track the network heard from it.

GET /v1/vessels?q=...            name prefix (case-insensitive) or MMSI prefix, 2+ characters, at most 50 hits
GET /v1/vessels/{mmsi}           last known state however long ago it was heard, plus registered particulars
                                 when an enrichment source (Wikidata, USCG PSIX, ...) knows the ship
GET /v1/vessels/{mmsi}/track     positions heard, up to 366 days a call; 1,000 positions anonymous / personal token
Looking a vessel up by IMO needs a feeder or partner token, but every tier sees the IMO in what comes back, so a
schedule vessel is found by name and confirmed by IMO. Same User-Agent, limits and credit rules as ais.py.
Docs: https://openwaters.io/api/ais/ - a supplement to onboard AIS, not for navigation.
"""
from __future__ import annotations

import functools
import html
import json
import math
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

from .ais import NAV_STATUS, _assign, _state, areas, headers, valid_imo

API = "https://ais.openwaters.io/v1/vessels"

MAX_TRACK_DAYS = 366   # one track request covers at most this
# sampling intervals, finest first: a track gets the finest that stays under ~1,000 positions, the anonymous /
# personal-token cap (24 h -> 2 min, 7 days -> 15 min, 30 days -> 1 h, 366 days -> 12 h)
INTERVALS = [("2m", 120), ("5m", 300), ("10m", 600), ("15m", 900), ("30m", 1800), ("1h", 3600), ("2h", 7200),
             ("3h", 10800), ("6h", 21600), ("12h", 43200)]

VESSEL_COLUMNS = ["mmsi", "name", "imo", "callsign", "flag", "type_label", "ship_type", "length", "beam",
                  "draught", "destination", "eta", "state", "nav_status", "sog", "cog", "heading", "lat", "lon",
                  "near", "seen", "age_min", "first_seen", "source"]
TRACK_COLUMNS = ["time", "lat", "lon", "sog", "cog", "heading", "nav_status", "state", "segment"]
PASS_COLUMNS = ["area", "area_kind", "entered", "left", "hours", "positions", "stopped", "min_sog"]
LEG_COLUMNS = ["path", "over_land", "start", "end", "hours", "km"]
# Natural Earth 1:10m land polygons (public domain), downloaded once into output/land
LAND_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_land.geojson"


class AISError(RuntimeError):
    """An Open Waters request was refused; the message says why (a rate limit says how long to wait)."""


def type_label(t) -> str:
    """ITU ship and cargo type code as a word."""
    if t is None or pd.isna(t):
        return "unknown"
    t = int(t)
    named = {30: "fishing", 31: "towing", 32: "towing", 33: "dredging", 34: "diving", 35: "military",
             36: "sailing", 37: "pleasure craft", 50: "pilot", 51: "search & rescue", 52: "tug",
             53: "port tender", 55: "law enforcement", 58: "medical"}
    if t in named:
        return named[t]
    for lo, hi, label in ((20, 29, "wing in ground"), (40, 49, "high-speed craft"), (60, 69, "passenger"),
                          (70, 79, "cargo"), (80, 89, "tanker"), (90, 99, "other")):
        if lo <= t <= hi:
            return label
    return "unknown"


def _mmsi_path(mmsi) -> str:
    """Nine digits: seven would be read as an IMO number, which needs a feeder token."""
    s = str(mmsi).strip()
    s = s[:-2] if s.endswith(".0") else s
    if not s.isdigit() or len(s) > 9:
        raise ValueError(f"Not an MMSI: {mmsi!r}")
    return s.zfill(9)


def _get(cfg: dict, path: str = "", params: dict | None = None, session=None, timeout: int = 30) -> dict | None:
    """JSON answer, None for 404 (vessel never heard). Raises AISError on a refusal."""
    r = (session or requests).get(API + path, params=params, headers=headers(cfg.get("ais", {})), timeout=timeout)
    if r.status_code == 404:
        return None
    if r.status_code == 429:  # penalties grow with each repeat: say how long to wait, do not retry
        wait = r.headers.get("Retry-After")
        raise AISError(f"Open Waters rate limit reached: try again in {wait + ' s' if wait else 'a minute'}.")
    if r.status_code >= 400:
        raise AISError(f"Open Waters answered {r.status_code}: {(r.text or '').strip()[:200]}")
    return r.json()


def _row(f: dict, now: datetime) -> dict:
    p, g = f.get("properties") or {}, f.get("geometry") or {}
    lon, lat = (g.get("coordinates") or [None, None])[:2]
    seen = pd.to_datetime(p.get("seen"), utc=True, errors="coerce")
    return {"mmsi": p.get("mmsi", f.get("id")), "name": (p.get("name") or "").strip(), "imo": p.get("imo"),
            "callsign": p.get("callsign"), "flag": p.get("flag"), "type_label": type_label(p.get("type")),
            "ship_type": p.get("type"), "length": p.get("length"), "beam": p.get("beam"),
            "draught": p.get("draught"), "destination": p.get("destination"), "eta": p.get("eta"),
            "state": _state(p) if lat is not None else "unknown",
            "nav_status": NAV_STATUS.get(p.get("nav_status"), p.get("nav_status")),
            "sog": p.get("sog"), "cog": p.get("cog"), "heading": p.get("heading"), "lat": lat, "lon": lon,
            "near": p.get("near"), "seen": None if pd.isna(seen) else seen.isoformat(),
            "age_min": None if pd.isna(seen) else round((now - seen).total_seconds() / 60),
            "first_seen": p.get("first_seen"), "source": p.get("source")}


def search_vessels(cfg: dict, q: str, around: tuple[float, float] | None = None,
                   session=None) -> tuple[pd.DataFrame, dict]:
    """(vessels whose name or MMSI starts with q, {source: credit}). `around` (lat, lon) orders the hits
    nearest first, so a same-named ship in the region comes before one on the other side of the world."""
    q = (q or "").strip()
    if len(q) < 2:
        raise ValueError("Type at least 2 characters of the name or MMSI.")
    params = {"q": q, "kind": "vessel"}
    if around:
        params["around"] = f"{around[0]:.4f},{around[1]:.4f}"
    data = _get(cfg, params=params, session=session) or {}
    now = datetime.now(timezone.utc)
    return (pd.DataFrame([_row(f, now) for f in data.get("features", [])], columns=VESSEL_COLUMNS),
            data.get("attribution") or {})


def vessel_details(cfg: dict, mmsi, session=None) -> tuple[dict | None, dict]:
    """(last known state + particulars, {source: credit}); (None, {}) if the network never heard the MMSI.
    `particulars` are as registered, `provenance` names each field's source, `sources` their credit lines."""
    data = _get(cfg, f"/{_mmsi_path(mmsi)}", session=session)
    if data is None:
        return None, {}
    p = data.get("properties") or {}
    row = _row(data, datetime.now(timezone.utc))
    row.update(particulars=p.get("particulars") or {}, provenance=p.get("provenance") or {},
               sources=p.get("sources") or {})
    return row, data.get("attribution") or {}


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def pick_interval(span: timedelta, max_points: int = 950) -> str:
    """The finest sampling interval that keeps a track over `span` under max_points positions."""
    secs = span.total_seconds()
    return next((label for label, s in INTERVALS if secs / s <= max_points), INTERVALS[-1][0])


def date_window(start: date, end: date, now: datetime | None = None) -> tuple[datetime, datetime, bool]:
    """(from, to, clipped) in UTC for whole days start..end: from start 00:00 to the end of the end day, or now
    if that is sooner. A range over MAX_TRACK_DAYS keeps its last MAX_TRACK_DAYS (clipped=True)."""
    now = now or datetime.now(timezone.utc)
    start, end = min(start, end), max(start, end)
    t0 = datetime.combine(start, time.min, tzinfo=timezone.utc)
    t1 = min(datetime.combine(end + timedelta(days=1), time.min, tzinfo=timezone.utc), now)
    clipped = t1 - t0 > timedelta(days=MAX_TRACK_DAYS)
    return (t1 - timedelta(days=MAX_TRACK_DAYS) if clipped else t0), t1, clipped


def vessel_track(cfg: dict, mmsi, start: datetime, end: datetime | None = None, interval: str | None = None,
                 session=None) -> tuple[pd.DataFrame, dict, dict]:
    """(one row per position, oldest first; {from, to, interval, points, truncated}; {source: credit}).
    `segment` goes up by one where the vessel was unheard for a while (the API's `breaks`), so a map does
    not draw a straight line across the gap. With `interval`, at most one position per interval; when the
    cap is hit the newest positions are kept and `truncated` is true."""
    params = {"from": _iso(start), **({"to": _iso(end)} if end else {}), **({"interval": interval} if interval else {})}
    data = _get(cfg, f"/{_mmsi_path(mmsi)}/track", params=params, session=session)
    if data is None:
        return pd.DataFrame(columns=TRACK_COLUMNS), {}, {}
    g, p = data.get("geometry") or {}, data.get("properties") or {}
    coords = g.get("coordinates") or []
    if g.get("type") == "Point":
        coords = [coords]
    n = len(coords)

    def col(key):
        v = list(p.get(key) or [])
        return (v + [None] * n)[:n]

    sog, nav = col("sog"), col("nav_status")
    breaks = set(p.get("breaks") or [])
    seg, segments = 0, []
    for i in range(n):
        seg += i in breaks and i > 0
        segments.append(seg)
    df = pd.DataFrame({
        "time": pd.to_datetime(col("times"), utc=True, errors="coerce"),
        "lat": [c[1] for c in coords], "lon": [c[0] for c in coords],
        "sog": sog, "cog": col("cog"), "heading": col("heading"),
        "nav_status": [NAV_STATUS.get(x, x) for x in nav],
        "state": [_state({"nav_status": ns, "sog": s}) for ns, s in zip(nav, sog)],
        "segment": segments}, columns=TRACK_COLUMNS)
    meta = {k: p.get(k) for k in ("from", "to", "interval", "points", "truncated", "simplified")}
    return df.sort_values("time", kind="stable").reset_index(drop=True), meta, data.get("attribution") or {}


def areas_on_track(track: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Each pass through a monitored port or chokepoint box (the same boxes as the AIS snapshot): first and
    last position heard inside, hours between them, and whether the vessel stopped there (at anchor,
    moored or stopped). A pass shorter than the sampling interval can be missed."""
    if track is None or track.empty:
        return pd.DataFrame(columns=PASS_COLUMNS)
    boxes = areas(cfg)
    runs: list[dict] = []
    for i, r in enumerate(track.itertuples()):
        box = _assign(r.lat, r.lon, boxes)
        if box is None:
            continue
        last = runs[-1] if runs else None
        if last and last["area"] == box["area"] and last["_i"] == i - 1:
            last.update(_i=i, left=r.time, positions=last["positions"] + 1)
        else:
            last = {"area": box["area"], "area_kind": box["area_kind"], "entered": r.time, "left": r.time,
                    "positions": 1, "_i": i, "_sogs": [], "_states": []}
            runs.append(last)
        last["_sogs"].append(r.sog)
        last["_states"].append(r.state)
    rows = []
    for x in runs:
        sogs = [s for s in x["_sogs"] if s is not None and not pd.isna(s)]
        hours = (x["left"] - x["entered"]).total_seconds() / 3600 if pd.notna(x["left"]) and pd.notna(x["entered"]) else None
        rows.append({"area": x["area"], "area_kind": x["area_kind"], "entered": x["entered"], "left": x["left"],
                     "hours": None if hours is None else round(hours, 1), "positions": x["positions"],
                     "stopped": any(s in ("at anchor", "moored", "stopped") for s in x["_states"]),
                     "min_sog": min(sogs) if sogs else None})
    return pd.DataFrame(rows, columns=PASS_COLUMNS)


def match_imo(hits: pd.DataFrame, imo) -> pd.DataFrame:
    """Search hits whose IMO is the given one (check digit validated): a same-named ship is not ours."""
    want = valid_imo(imo)
    if want is None or hits is None or hits.empty:
        return hits.iloc[0:0] if hits is not None else pd.DataFrame(columns=VESSEL_COLUMNS)
    return hits[hits["imo"].map(valid_imo) == want]


def fit_view(lats, lons, width_px: int = 900, height_px: int = 450) -> tuple[float, float, float]:
    """(lat, lon, zoom) that frames the points on a deck.gl map of about this size (512 px world at zoom 0)."""
    lats, lons = [x for x in lats if x is not None], [x for x in lons if x is not None]
    if not lats:
        return 23.0, 45.0, 3.0
    lat0, lat1, lon0, lon1 = min(lats), max(lats), min(lons), max(lons)
    span_lon = max(lon1 - lon0, 0.02)
    span_lat = max(lat1 - lat0, 0.02) / max(math.cos(math.radians((lat0 + lat1) / 2)), 0.2)  # mercator stretch
    zoom = min(math.log2(360 * width_px / (512 * span_lon)), math.log2(360 * height_px / (512 * span_lat))) - 0.4
    return (lat0 + lat1) / 2, (lon0 + lon1) / 2, max(1.0, min(zoom, 11.0))


def track_gpx(track: pd.DataFrame, name: str, credit: str) -> str:
    """GPX 1.1 with one segment per heard stretch, the source credit in the metadata."""
    segs = []
    for _, part in track.groupby("segment", sort=True):
        pts = "".join(
            f'<trkpt lat="{r.lat:.6f}" lon="{r.lon:.6f}">'
            + (f"<time>{r.time:%Y-%m-%dT%H:%M:%SZ}</time>" if pd.notna(r.time) else "") + "</trkpt>"
            for r in part.itertuples())
        segs.append(f"<trkseg>{pts}</trkseg>")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<gpx version="1.1" creator="port-disruption-monitor" xmlns="http://www.topografix.com/GPX/1/1">'
            f"<metadata><desc>{html.escape(credit)}. Not for navigation.</desc></metadata>"
            f"<trk><name>{html.escape(name)}</name>{''.join(segs)}</trk></gpx>\n")


# ---------------------------------------------------------------- legs over land
def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (numpy arrays or scalars)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


@functools.lru_cache(maxsize=2)
def load_land(source: str, cache_dir: str):
    """Land polygons as (STRtree, tiles). `source` is a GeoJSON URL, downloaded once into cache_dir, or a local
    path. Large polygons are cut into 5-degree tiles, so a leg is only intersected with the coastline near it
    (about 1.5 s once for Natural Earth 1:10m, then milliseconds a track). Needs shapely."""
    import shapely
    from shapely.geometry import shape
    from shapely.strtree import STRtree

    if source.startswith(("http://", "https://")):
        path = Path(cache_dir) / Path(urlparse(source).path).name
        if not path.exists():
            r = requests.get(source, timeout=120)
            r.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(path)   # never leave a half-written file to be read next time
    else:
        path = Path(source)
    tiles = []
    for f in json.loads(path.read_text(encoding="utf-8")).get("features", []):
        g = shape(f["geometry"])
        for poly in getattr(g, "geoms", [g]):
            if len(poly.exterior.coords) < 2000:
                tiles.append(poly)
                continue
            x0, y0, x1, y1 = poly.bounds
            for x in np.arange(math.floor(x0 / 5) * 5, x1, 5):
                for y in np.arange(math.floor(y0 / 5) * 5, y1, 5):
                    piece = shapely.clip_by_rect(poly, x, y, x + 5, y + 5)
                    if not piece.is_empty:
                        tiles.append(piece)
    tiles = np.array(tiles, dtype=object)
    return STRtree(tiles), tiles


def legs_over_land(track: pd.DataFrame, land, min_km: float = 1.0) -> np.ndarray:
    """One flag per leg (position i to i+1): True where the straight line between two reports crosses at least
    `min_km` of land. The vessel cannot have sailed that line: the reports are too far apart and it went around.
    Land a leg starts or ends on is not counted: a ship at a berth is often inside the generalised coastline
    (dug basins, reclaimed quays). Shorter crossings are ignored for the same reason. Legs across a coverage
    gap (not drawn) are False."""
    n = len(track)
    if n < 2 or land is None:
        return np.zeros(max(n - 1, 0), dtype=bool)
    import shapely
    tree, tiles = land
    xy = track[["lon", "lat"]].to_numpy(dtype=float)
    lines = shapely.linestrings(np.stack([xy[:-1], xy[1:]], axis=1))
    li, ti = tree.query(lines, predicate="intersects")
    on_land = np.zeros(n - 1)
    if len(li):
        try:
            pieces = shapely.intersection(lines[li], tiles[ti])
        except shapely.errors.GEOSException:   # an odd tile: cut one by one, skip what fails
            pieces = np.array([_safe_cut(lines[a], tiles[b]) for a, b in zip(li, ti)], dtype=object)
        for leg in np.unique(li):
            on_land[leg] = _crossed(pieces[li == leg], xy[leg], xy[leg + 1])
    # pieces lie along their leg, so the share of its length in degrees is its share in km
    share = np.divide(on_land, shapely.length(lines), out=np.zeros(n - 1), where=shapely.length(lines) > 0)
    km = haversine_km(xy[:-1, 1], xy[:-1, 0], xy[1:, 1], xy[1:, 0])
    seg = track["segment"].to_numpy()
    return (share * km >= min_km) & (seg[1:] == seg[:-1])


def _safe_cut(line, tile):
    import shapely
    try:
        return line.intersection(tile)
    except Exception:  # noqa: BLE001
        return shapely.LineString()


def _crossed(pieces, start, end) -> float:
    """Length (degrees) of the land a leg crosses between its ends: pieces from neighbouring tiles are
    joined first, then any stretch that touches the start or end of the leg is left out."""
    import shapely
    parts = [g for piece in pieces for g in shapely.get_parts(piece) if g.geom_type == "LineString" and g.length > 0]
    if not parts:
        return 0.0
    ends = shapely.points([start, end])
    return float(sum(g.length for g in shapely.get_parts(shapely.line_merge(shapely.MultiLineString(parts)))
                     if shapely.distance(g, ends).min() > 1e-7))


def track_legs(track: pd.DataFrame, over_land) -> pd.DataFrame:
    """The track as paths to draw: consecutive legs with the same over_land flag joined, within one heard
    stretch (nothing is drawn across a coverage gap). start/end/hours/km describe each path."""
    rows: list[dict] = []
    if track is None or len(track) < 2:
        return pd.DataFrame(columns=LEG_COLUMNS)
    lat, lon = track["lat"].to_numpy(dtype=float), track["lon"].to_numpy(dtype=float)
    times, seg = list(track["time"]), track["segment"].to_numpy()
    km = haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:])
    cur = None
    for i in range(len(track) - 1):
        if seg[i] != seg[i + 1]:
            cur = None
            continue
        flag = bool(over_land[i])
        if cur is None or cur["over_land"] != flag:
            cur = {"path": [[lon[i], lat[i]]], "over_land": flag, "start": times[i], "km": 0.0}
            rows.append(cur)
        cur["path"].append([lon[i + 1], lat[i + 1]])
        cur["end"], cur["km"] = times[i + 1], cur["km"] + float(km[i])
    for r in rows:
        r["hours"] = (round((r["end"] - r["start"]).total_seconds() / 3600, 1)
                      if pd.notna(r["start"]) and pd.notna(r["end"]) else None)
        r["km"] = round(r["km"], 1)
    return pd.DataFrame(rows, columns=LEG_COLUMNS)
