"""Streamlit map of a vessel's last known position and recent track, coloured by speed: purple = slow, green = fast.

Single-file helper over the Open Waters AIS API (https://openwaters.io/api/ais/). Copy it into any Streamlit
project. Find the vessel by name, fetch its track, and draw it with pydeck (ships with Streamlit):

    from vessel_map import st_period, st_vessel_map
    st_vessel_map("EVER GIVEN", days=7)
    st_vessel_map("EVER GIVEN", start="2026-12-15", end="2026-12-18")          # a period, both days included
    start, end = st_period()                        # start / finish pickers (date and time, UTC)
    st_vessel_map("EVER GIVEN", start=start, end=end)

When several vessels match the name (a namesake, or the same ship under an earlier flag), a list lets you choose.
That draws the map, the speed legend and the required source credits, and caches the AIS answers (cache_ttl
seconds) so reruns do not hit the API's rate limits. Demo page: streamlit run vessel_map.py

Building blocks for your own layout: find_vessel() / search_vessels() / vessel_track() return plain dicts
(pd.DataFrame(points) gives a table); track_deck() makes the pydeck Deck from any positions you already have
(e.g. from BigQuery: df.to_dict("records") with lat, lon and optionally sog in knots, time, cog, heading,
nav_status); legend_html() and credits() give the legend and the credit line to show next to it.

Colour: diverging purple -> neutral gray -> green over speed_range (default 0-20 kn), the gray at center_kn
(default the middle of the range, 10 kn). Faster than the range is darkest green. A hollow dot is a position with
no speed reported. The track line runs in time order, coloured light blue (older) -> dark blue (newer), so you
see which point came before which; it is fainter and thinner across a coverage gap (vessel not heard for a while).

Numbers: 1 marks the first position of the period, the count marks the last one; tooltips give the ones between.

Land: two positions are left unjoined where the straight line between them would cross land_min_km or more of
land: the vessel went around, or one position is wrong. The coastline is Natural Earth 1:10m (public domain),
downloaded once (10 MB) to ~/.cache/vessel_map, or to the folder in VESSEL_MAP_CACHE. Without shapely or that
file every position is joined, and the page says so.

Needs: requests, shapely, streamlit (pydeck and numpy come with it).
Environment (optional): OPENWATERS_TOKEN = personal token from https://openwaters.io/ais/token (higher limits),
OPENWATERS_CONTACT = URL or e-mail for the User-Agent the API asks for.
Data: free for personal, non-commercial use; the source credit lines must be shown wherever the data is
(st_vessel_map does this). A supplement to onboard AIS: not for navigation.
"""
from __future__ import annotations

import base64
import functools
import json
import logging
import math
import os
import re
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import requests

log = logging.getLogger(__name__)

API = "https://ais.openwaters.io/v1/vessels"
USER_AGENT = "vessel-map-helper/1.0"
MAX_TRACK_DAYS = 366
# sampling intervals, finest first: a track takes the finest that stays under ~1,000 positions (the anonymous /
# personal-token cap): 1 day -> 2 min, 7 days -> 15 min, 30 days -> 1 h, 366 days -> 12 h
INTERVALS = [("2m", 120), ("5m", 300), ("10m", 600), ("15m", 900), ("30m", 1800), ("1h", 3600), ("2h", 7200),
             ("3h", 10800), ("6h", 21600), ("12h", 43200)]

# Natural Earth 1:10m land polygons (public domain), downloaded once
LAND_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_land.geojson"

# Diverging slow -> fast: purple arm, neutral gray midpoint, green arm (ColorBrewer PRGn, 4 steps per arm)
SLOW_TO_FAST = ["#762a83", "#9970ab", "#c2a5cf", "#e7d4e8", "#efefef", "#d9f0d3", "#a6dba0", "#5aae61", "#1b7837"]
OUTLINE = [25, 25, 25]          # ring around every dot, so the light midpoint still reads on the basemap
OLD_TO_NEW = ["#84b9f3", "#338ced", "#1b64be", "#0f4a96"]   # track line by time: light blue = older -> dark = newer

NAV_STATUS = {0: "under way (engine)", 1: "at anchor", 2: "not under command", 3: "restricted manoeuvrability",
              4: "constrained by draught", 5: "moored", 6: "aground", 7: "fishing", 8: "under way (sail)",
              14: "AIS-SART", 15: "not defined"}


class AISError(RuntimeError):
    """Open Waters refused or failed a request; the message says why (a rate limit says how long to wait)."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


# ------------------------------------------------------------------------------------------------ API
def _headers() -> dict:
    contact = os.getenv("OPENWATERS_CONTACT", "").strip()
    token = os.getenv("OPENWATERS_TOKEN", "").strip()
    h = {"User-Agent": USER_AGENT + (f" ({contact})" if contact else "")}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _get(path: str = "", params: dict | None = None, timeout: int = 30) -> dict | None:
    """JSON answer; None for 404 (never heard). Raises AISError on a refusal. Never retries a 429: the
    penalty grows with each repeat."""
    r = requests.get(API + path, params=params, headers=_headers(), timeout=timeout)
    if r.status_code == 404:
        return None
    if r.status_code == 429:
        wait = r.headers.get("Retry-After")
        raise AISError(f"Open Waters rate limit reached: try again in {wait + ' s' if wait else 'a minute'}.", 429)
    if r.status_code >= 400:
        raise AISError(f"Open Waters answered {r.status_code}: {(r.text or '').strip()[:300]}", r.status_code)
    return r.json()


def _mmsi(value) -> str:
    """Nine digits, zero-padded (seven digits would be read as an IMO number)."""
    s = str(value).strip()
    s = s[:-2] if s.endswith(".0") else s
    if not s.isdigit() or len(s) > 9:
        raise ValueError(f"Not an MMSI: {value!r}")
    return s.zfill(9)


def _time(value) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _iso(t: datetime) -> str:
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _moment(v, end_of_day: bool = False) -> datetime | None:
    """date, datetime, pandas Timestamp or ISO text -> aware UTC datetime (no zone given = UTC). A plain date is
    the whole day: 00:00 as a start, 23:59:59 as a finish."""
    if v is None or v != v or v == "":   # NaT != NaT
        return None
    if isinstance(v, str):
        text = v.strip()
        try:
            v = date.fromisoformat(text)
        except ValueError:
            v = _time(text)
            if v is None:
                raise ValueError(f"Not a date or time: {text!r} (use e.g. 2026-12-15 or 2026-12-15 14:30)") from None
    if not isinstance(v, datetime):
        v = datetime.combine(v, time(23, 59, 59) if end_of_day else time(0, 0))
    return v.replace(tzinfo=timezone.utc) if v.tzinfo is None else v.astimezone(timezone.utc)


def track_period(start=None, end=None, days: float = 7) -> tuple[datetime, datetime]:
    """(from, to) in UTC. No finish, or one in the future: now. No start: `days` before the finish. More than
    MAX_TRACK_DAYS: the last MAX_TRACK_DAYS before the finish."""
    now = datetime.now(timezone.utc)
    t0, t1 = _moment(start), _moment(end, end_of_day=True) or now
    if t0 and t0 >= t1:
        raise ValueError(f"The start ({_fmt_time(t0)}) must be before the finish ({_fmt_time(t1)}).")
    if t0 and t0 >= now:
        raise ValueError(f"The start ({_fmt_time(t0)}) is in the future.")
    t1 = min(t1, now)
    t0 = t0 or t1 - timedelta(days=days)
    return max(t0, t1 - timedelta(days=MAX_TRACK_DAYS)), t1


def _vessel(feature: dict, attribution: dict | None = None) -> dict:
    """Flat dict: the API's properties, plus lat/lon, `seen` as a datetime, nav status as text, credits."""
    v = dict(feature.get("properties") or {})
    coords = (feature.get("geometry") or {}).get("coordinates") or [None, None]
    v["lon"], v["lat"] = coords[0], coords[1]
    v["seen"] = _time(v.get("seen"))
    v["nav_status_text"] = NAV_STATUS.get(v.get("nav_status"))
    v["name"] = (v.get("name") or "").strip()
    v["attribution"] = attribution or feature.get("attribution") or {}
    return v


def search_vessels(name: str) -> list[dict]:
    """Vessels whose name starts with `name` (case-insensitive), most recently heard first, at most 50."""
    q = (name or "").strip()
    if len(q) < 2:
        raise ValueError("Give at least 2 characters of the name.")
    data = _get(params={"q": q, "kind": "vessel"}) or {}
    return [_vessel(f, data.get("attribution")) for f in data.get("features", [])]


def vessel_details(mmsi) -> dict | None:
    """Last known state of one vessel however long ago it was heard, with registered `particulars` when an
    enrichment source knows it. None if the network never heard the MMSI."""
    data = _get(f"/{_mmsi(mmsi)}")
    return None if data is None else _vessel(data)


def match_vessels(name: str) -> list[dict]:
    """Vessels with exactly this name (case and spacing ignored), else those whose name starts with it; most
    recently heard first. Raises AISError when there is none."""
    hits = search_vessels(name)
    key = " ".join(name.split()).casefold()
    hits = [v for v in hits if " ".join(v["name"].split()).casefold() == key] or hits
    if not hits:
        raise AISError(f"No vessel named like {name!r}.", 404)
    return sorted(hits, key=lambda v: v["seen"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)


def find_vessel(name: str) -> dict:
    """Last known state of the vessel with this name; of several, the most recently heard (see match_vessels)."""
    best = match_vessels(name)[0]
    return vessel_details(best["mmsi"]) or best


def _pick_interval(span: timedelta, max_points: int = 950) -> str:
    secs = span.total_seconds()
    return next((label for label, s in INTERVALS if secs / s <= max_points), INTERVALS[-1][0])


def vessel_track(mmsi, days: float = 7, start=None, end=None,
                 interval: str | None = None) -> tuple[list[dict], dict]:
    """(positions oldest first, info). Covers start..end (dates, datetimes or ISO text, UTC; a finish date counts
    whole), or the `days` before `end` (default now) when there is no start; at most 366 days (see track_period).
    Each position: time, lat, lon, sog (kn), cog, heading, nav_status, new_stretch (True where the vessel was
    heard again after going unheard). info: from, to, interval (s), points, truncated, attribution.
    `interval` (e.g. '15m') defaults to the finest that keeps the track under ~1,000 positions."""
    t0, t1 = track_period(start, end, days)
    params = {"from": _iso(t0), "to": _iso(t1), "interval": interval or _pick_interval(t1 - t0)}
    data = _get(f"/{_mmsi(mmsi)}/track", params)
    if not data or not data.get("geometry"):
        return [], {"from": params["from"], "to": params["to"], "attribution": (data or {}).get("attribution") or {}}
    g, p = data["geometry"], data.get("properties") or {}
    coords = [g["coordinates"]] if g.get("type") == "Point" else g.get("coordinates") or []
    n = len(coords)

    def col(key):
        return (list(p.get(key) or []) + [None] * n)[:n]

    breaks = set(p.get("breaks") or [])
    points = [{"time": _time(t), "lat": c[1], "lon": c[0], "sog": s, "cog": cg, "heading": h,
               "nav_status": NAV_STATUS.get(ns, ns), "new_stretch": i in breaks and i > 0}
              for i, (c, t, s, cg, h, ns) in enumerate(zip(coords, col("times"), col("sog"), col("cog"),
                                                          col("heading"), col("nav_status")))]
    info = {k: p.get(k) for k in ("from", "to", "interval", "points", "truncated")}
    info["attribution"] = data.get("attribution") or {}
    if info.get("truncated"):
        log.warning("Track truncated at %s positions (newest kept); pass a coarser interval or a shorter range.", n)
    return points, info


# ------------------------------------------------------------------------------------------------ colour
def _rgb(hex_color: str) -> list[int]:
    return [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]


def _stops(speed_range: tuple[float, float], center_kn: float | None) -> list[float]:
    """Speed at each SLOW_TO_FAST colour: equal steps on each arm, the gray at center_kn."""
    lo, hi = map(float, speed_range)
    mid = (lo + hi) / 2 if center_kn is None else float(center_kn)
    if not lo < mid < hi:
        raise ValueError(f"center_kn must lie inside speed_range {speed_range}")
    k = len(SLOW_TO_FAST) // 2
    return [lo + (mid - lo) * i / k for i in range(k)] + [mid + (hi - mid) * i / k for i in range(k + 1)]


def _interp(x: float, xs: list[float], hexes: list[str]) -> list[int]:
    """[r, g, b] at x along colour stops (hexes at xs), clipped at both ends."""
    cs = [_rgb(c) for c in hexes]
    if x <= xs[0]:
        return cs[0]
    for x0, x1, c0, c1 in zip(xs, xs[1:], cs, cs[1:]):
        if x <= x1:
            f = (x - x0) / (x1 - x0)
            return [round(a + (b - a) * f) for a, b in zip(c0, c1)]
    return cs[-1]


def speed_color(sog, speed_range: tuple[float, float] = (0, 20), center_kn: float | None = None) -> list[int] | None:
    """[r, g, b] for a speed in knots (clipped to the range), or None when there is no speed."""
    sog = _num(sog)
    return None if sog is None else _interp(sog, _stops(speed_range, center_kn), SLOW_TO_FAST)


def time_color(frac: float) -> list[int]:
    """[r, g, b] for a place along the track in time: 0 = oldest (light blue) -> 1 = newest (dark blue)."""
    k = len(OLD_TO_NEW) - 1
    return _interp(min(max(frac, 0.0), 1.0), [i / k for i in range(k + 1)], OLD_TO_NEW)


def legend_html(speed_range: tuple[float, float] = (0, 20), center_kn: float | None = None,
                hollow: bool = False, time_range: tuple | None = None) -> str:
    """The speed legend: gradient bar with the range ends and the neutral speed; with time_range (first, last
    position time) also the track line's older -> newer bar. Inherits the text colour, so it reads in light and
    dark themes. Show with st.markdown(..., unsafe_allow_html=True)."""
    xs = _stops(speed_range, center_kn)
    lo, hi, mid = xs[0], xs[-1], xs[len(xs) // 2]
    pos = [100 * (x - lo) / (hi - lo) for x in xs]
    gradient = ", ".join(f"{c} {p:.1f}%" for c, p in zip(SLOW_TO_FAST, pos))
    ticks = "".join(f'<span style="position:absolute;left:{100 * (x - lo) / (hi - lo):.1f}%;'
                    f'transform:translateX(-50%)">{label}</span>'
                    for x, label in ((lo, f"{lo:g}"), (mid, f"{mid:g}"), (hi, f"{hi:g}+")))
    hollow_note = ('<span style="margin-left:16px;white-space:nowrap"><span style="display:inline-block;width:9px;'
                   'height:9px;border:1.5px solid currentColor;border-radius:50%;vertical-align:-1px"></span>'
                   ' no speed reported</span>') if hollow else ""
    return (f'<div style="font-size:0.8rem;max-width:420px;margin:4px 0 2px">'
            f'<div><span style="opacity:.75">Speed over ground (kn): slower</span> ◀ ▶ '
            f'<span style="opacity:.75">faster</span>{hollow_note}</div>'
            f'<div style="height:10px;border-radius:2px;margin:4px 6px 0;background:linear-gradient(to right, '
            f'{gradient});box-shadow:inset 0 0 0 1px rgba(128,128,128,.35)"></div>'
            f'<div style="position:relative;height:1.3em;margin:2px 6px 0;opacity:.75">{ticks}</div>'
            f'{_time_legend(time_range)}</div>')


def _time_legend(time_range: tuple | None) -> str:
    t0, t1 = (_as_time(t) for t in (time_range or (None, None)))
    if not (t0 and t1):
        return ""
    return (f'<div style="margin-top:6px"><span style="opacity:.75">Track line: older</span> ◀ ▶ '
            f'<span style="opacity:.75">newer</span></div>'
            f'<div style="height:6px;border-radius:2px;margin:4px 6px 0;'
            f'background:linear-gradient(to right, {", ".join(OLD_TO_NEW)})"></div>'
            f'<div style="display:flex;justify-content:space-between;margin-top:2px;opacity:.75">'
            f'<span>{_fmt_time(t0)}</span><span>{_fmt_time(t1)}</span></div>')


def credits(*sources: dict) -> str:
    """Plain-text credit line from the `attribution` of vessels/tracks (or the dicts themselves): it must be
    shown wherever the data is."""
    pieces: list[str] = []
    for s in sources:
        attribution = (s or {}).get("attribution", s) or {}
        for line in attribution.values():
            if not isinstance(line, str):
                continue
            for piece in re.split(r"\.\s+", line.strip().rstrip(".")):
                if piece and piece not in pieces:
                    pieces.append(piece)
    return "AIS: " + " · ".join(pieces or ["Open Waters AIS (https://openwaters.io/ais/)"]) + ". Not for navigation."


# ------------------------------------------------------------------------------------------------ map
def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f   # NaN -> None


def _as_time(v) -> datetime | None:
    """datetime / pandas Timestamp / ISO string -> aware UTC datetime; NaT, None or junk -> None."""
    if isinstance(v, str):
        v = _time(v)
    if not isinstance(v, datetime) or v != v:   # NaT != NaT
        return None
    return v.replace(tzinfo=timezone.utc) if v.tzinfo is None else v


def _clean(row: dict) -> dict:
    """Numbers as floats (NaN -> None) and times as aware datetimes, so DataFrame rows work too."""
    out = dict(row)
    for k in ("lat", "lon", "sog", "cog", "heading"):
        out[k] = _num(row.get(k))
    for k in ("time", "seen"):
        if k in row:
            out[k] = _as_time(row[k])
    return out


def _fmt_time(t: datetime | None) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if t else "?"


def _text(v) -> str | None:
    """Stripped text; None, NaN and blanks -> None."""
    if v is None or (isinstance(v, float) and v != v):
        return None
    return str(v).strip() or None


def _fmt_eta(v) -> str | None:
    """AIS ETA: the API's 'MM-DD HH:MM' (UTC, no year) as reported, or a datetime from your own rows."""
    if isinstance(v, datetime):   # pandas Timestamp too; NaT -> None
        t = _as_time(v)
        return _fmt_time(t) if t else None
    return f"{_text(v)} UTC" if _text(v) else None


def _voyage(dest, eta) -> str:
    """'Next port: X · ETA Y', or '' when neither is known."""
    dest, eta = _text(dest), _fmt_eta(eta)
    return " · ".join(x for x in (f"Next port: {dest}" if dest else "", f"ETA {eta}" if eta else "") if x)


def _fmt_age(t: datetime | None) -> str:
    if not t:
        return ""
    mins = max(0, int((datetime.now(timezone.utc) - t).total_seconds() // 60))
    d, h, m = mins // 1440, mins % 1440 // 60, mins % 60
    return f"{d} d {h} h ago" if d else f"{h} h {m} min ago" if h else f"{m} min ago"


def _unwrap(lons: list[float]) -> list[float]:
    """Keep a track that crosses the antimeridian continuous."""
    out: list[float] = []
    for lon in lons:
        if out:
            while lon - out[-1] > 180:
                lon -= 360
            while lon - out[-1] < -180:
                lon += 360
        out.append(lon)
    return out


def fit_view(lats, lons, width_px: int = 900, height_px: int = 500) -> tuple[float, float, float]:
    """(lat, lon, zoom) that frames the points on a deck.gl map of about this size (512 px world at zoom 0)."""
    if not lats:
        return 0.0, 0.0, 1.0
    lat0, lat1, lon0, lon1 = min(lats), max(lats), min(lons), max(lons)
    span_lon = max(lon1 - lon0, 0.05)
    span_lat = max(lat1 - lat0, 0.05) / max(math.cos(math.radians((lat0 + lat1) / 2)), 0.2)   # mercator stretch
    zoom = min(math.log2(360 * width_px / (512 * span_lon)), math.log2(360 * height_px / (512 * span_lat))) - 0.5
    return (lat0 + lat1) / 2, (lon0 + lon1) / 2, max(1.0, min(zoom, 11.0))


def load_land(source: str = LAND_URL, cache_dir: str | None = None):
    """Land polygons for track_deck(land=...), as (STRtree, tiles). `source` is a GeoJSON URL, downloaded once into
    cache_dir, or a local path. Large polygons are cut into 5-degree tiles, so a leg is only compared with the
    coastline near it (about 1.5 s once, then milliseconds a track). Needs shapely."""
    folder = cache_dir or os.getenv("VESSEL_MAP_CACHE") or Path.home() / ".cache" / "vessel_map"
    return _load_land(source, str(folder))


@functools.lru_cache(maxsize=2)
def _load_land(source: str, cache_dir: str):
    import numpy as np
    import shapely
    from shapely.geometry import shape

    path = Path(source)
    if source.startswith(("http://", "https://")):
        path = Path(cache_dir) / source.rsplit("/", 1)[-1]
        if not path.exists():
            r = requests.get(source, timeout=60)
            r.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.part")
            tmp.write_bytes(r.content)
            tmp.replace(path)   # never leave a half-written file to be read next time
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
    return shapely.STRtree(tiles), tiles


def legs_over_land(points: list[dict], land, min_km: float = 1.0) -> list[bool]:
    """One flag per leg (point i to i+1): True where the straight line crosses at least min_km of land, so the
    vessel cannot have sailed it. Land the leg starts or ends on is not counted: a ship at a berth is often
    inside the generalised coastline."""
    n = len(points) - 1
    if n < 1 or land is None:
        return [False] * max(n, 0)
    import numpy as np
    import shapely

    tree, tiles = land
    xy = np.column_stack([_unwrap([p["lon"] for p in points]), [p["lat"] for p in points]]).astype(float)
    on_land = np.zeros(n)
    for shift in (0, 360, -360):   # an unwrapped track can run past +/-180; the land does not
        ends = xy + [shift, 0]
        if shift and not ((ends[:, 0] >= -180) & (ends[:, 0] <= 180)).any():
            continue
        lines = shapely.linestrings(np.stack([ends[:-1], ends[1:]], axis=1))
        li, ti = tree.query(lines, predicate="intersects")
        for leg in np.unique(li):
            on_land[leg] += _crossed(lines[leg], tiles[ti[li == leg]], ends[leg:leg + 2])
    # a piece lies along its leg, so its share of the length in degrees is its share in km
    lat, lon = np.radians(xy[:, 1]), np.radians(xy[:, 0])
    a = np.sin(np.diff(lat) / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(np.diff(lon) / 2) ** 2
    km = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    deg = np.hypot(*np.diff(xy, axis=0).T)
    return [bool(x) for x in np.divide(on_land, deg, out=np.zeros(n), where=deg > 0) * km >= min_km]


def _crossed(line, tiles, ends) -> float:
    """Length (degrees) of the land a leg crosses between its ends: pieces from neighbouring tiles are joined
    first, then any stretch that touches the start or end of the leg is left out."""
    import shapely

    parts = []
    for tile in tiles:
        try:
            parts += [g for g in shapely.get_parts(shapely.intersection(line, tile))
                      if g.geom_type == "LineString" and g.length > 0]
        except shapely.errors.GEOSException:   # an odd tile: skip it
            continue
    if not parts:
        return 0.0
    ends = shapely.points(ends)
    return float(sum(g.length for g in shapely.get_parts(shapely.line_merge(shapely.MultiLineString(parts)))
                     if shapely.distance(g, ends).min() > 1e-7))


def _arrow_icon(rgb: list[int]) -> dict:
    """IconLayer icon: an arrow pointing up (north), filled with the speed colour, dark outline."""
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="-16 -16 32 32">'
           '<path d="M0,-13 L8,11 L0,6 L-8,11 Z" fill="rgb({},{},{})" stroke="#191919" stroke-width="2" '
           'stroke-linejoin="round"/></svg>').format(*rgb)
    return {"url": "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode(),
            "width": 64, "height": 64, "anchorY": 32, "mask": False}


def track_deck(points: list[dict], vessel: dict | None = None, *, info: dict | None = None,
               speed_range: tuple[float, float] = (0, 20), center_kn: float | None = None, gap_hours: float = 2,
               land=None, land_min_km: float = 1.0, map_style=None, width_px: int = 900, height_px: int = 500):
    """pydeck Deck: positions coloured by speed (sog, knots), joined in time order by a line coloured by time
    (light blue = older -> dark blue = newer, so you see which point came before which; fainter and thinner
    across gaps longer than gap_hours or 3 sampling intervals), the first and last position numbered, and the
    vessel's last known position as an arrow along its heading (or course), labelled with its name. With
    land=load_land(), positions are left unjoined where the line would cross land_min_km of land. `points` are
    dicts with lat, lon and optionally sog, time, cog, heading, nav_status, new_stretch: vessel_track()'s output
    or your own rows.
    Each point's tooltip shows its next port and ETA: the row's own destination / eta when it has them (e.g. your
    AIS table with static data joined), else the vessel's latest report, marked as such, because the Open Waters
    track carries no voyage data per position. map_style=None lets Streamlit pick its light/dark basemap.
    When info["to"] (the period's finish) is before the vessel was last heard, the arrow marks the last position in
    the period instead. Show with st.pydeck_chart(deck, height=...), together with legend_html() and credits()."""
    import pydeck as pdk

    vessel, info = _clean(vessel or {}), info or {}
    points = [q for q in map(_clean, points) if q["lat"] is not None and q["lon"] is not None]
    if not points and vessel.get("lat") is None:
        raise ValueError("Nothing to map: no positions and no last known position.")
    color = lambda sog: speed_color(sog, speed_range, center_kn)  # noqa: E731
    if points and all(p.get("time") for p in points):   # the line runs oldest -> newest
        points.sort(key=lambda p: p["time"])
    until = _as_time(info.get("to"))
    past = bool(points and until and vessel.get("seen") and vessel["seen"] > until)
    if past:
        vessel.update({k: points[-1].get(k) for k in ("lat", "lon", "sog", "cog", "heading")},
                      seen=points[-1].get("time"), nav_status_text=points[-1].get("nav_status"))

    lons = _unwrap([p["lon"] for p in points])
    for p, lon in zip(points, lons):
        p["lon"] = lon
    if vessel.get("lon") is not None and lons:   # last position on the same side of the antimeridian
        vessel["lon"] = _unwrap([lons[-1], vessel["lon"]])[1]

    # track line, leg by leg, coloured by time (place in the time span; position order if times are missing).
    # Drawn over the dots, so it stays visible where they crowd; a leg across a gap (vessel not heard) is
    # fainter, thinner and drawn under them, with its own tooltip.
    gap_s = max(gap_hours * 3600, 3 * float(info.get("interval") or 0))
    ts = [p.get("time") for p in points]
    if len(points) > 1 and all(ts) and ts[-1] > ts[0]:
        fracs = [(t - ts[0]).total_seconds() / (ts[-1] - ts[0]).total_seconds() for t in ts]
    else:
        fracs = [i / max(len(points) - 1, 1) for i in range(len(points))]
    over_land = legs_over_land(points, land, land_min_km)
    legs, gaps = [], []
    for i in range(1, len(points)):
        if over_land[i - 1]:   # not sailed: the vessel went around, or a position is wrong
            continue
        a, b = points[i - 1], points[i]
        dt = (b["time"] - a["time"]).total_seconds() if a.get("time") and b.get("time") else 0
        rgb = time_color((fracs[i - 1] + fracs[i]) / 2)
        path = [[a["lon"], a["lat"]], [b["lon"], b["lat"]]]
        if b.get("new_stretch") or dt > gap_s:
            gaps.append({"path": path, "color": rgb + [120],
                         "title": f"Not heard for {dt / 3600:.1f} h" if dt else "Not heard",
                         "body": f"{_fmt_time(a['time'])} → {_fmt_time(b['time'])}" if dt else ""})
        else:
            legs.append({"path": path, "color": rgb + [235]})
    name = vessel.get("name") or "Vessel"

    # positions; next port / ETA from the row itself, else the vessel's latest static report
    latest = _voyage(vessel.get("destination"), vessel.get("eta"))
    dots = []
    for n, p in enumerate(points, 1):
        rgb = color(p.get("sog"))
        own = _voyage(p.get("destination"), p.get("eta"))
        body = [f"position {n} of {len(points)}",
                f"{p['sog']:.1f} kn" if p.get("sog") is not None else "speed not reported",
                f"course {p['cog']:.0f}°" if p.get("cog") is not None else "",
                str(p["nav_status"]) if p.get("nav_status") is not None else "",
                own or (f"{latest} (latest report)" if latest else "")]
        dots.append({"lon": p["lon"], "lat": p["lat"], "fill": (rgb + [240]) if rgb else [255, 255, 255, 0],
                     "title": _fmt_time(p.get("time")) if p.get("time") else "Position",
                     "body": "\n".join(x for x in body if x)})

    layers = [
        pdk.Layer("PathLayer", gaps, get_path="path", get_color="color", width_min_pixels=1.5,
                  width_max_pixels=1.5, cap_rounded=True, pickable=True),
        pdk.Layer("ScatterplotLayer", dots, get_position="[lon, lat]", get_fill_color="fill",
                  get_line_color=OUTLINE + [200], stroked=True, filled=True, line_width_min_pixels=1,
                  get_radius=1, radius_min_pixels=5, radius_max_pixels=5, pickable=True),
        # not pickable: hovering finds the dot under the line
        pdk.Layer("PathLayer", legs, get_path="path", get_color="color", width_min_pixels=2,
                  width_max_pixels=2, cap_rounded=True, joint_rounded=True, pickable=False),
    ]

    # last known position: halo, arrow along heading/course (circle if neither is known), name label
    if vessel.get("lat") is not None:
        sog = vessel.get("sog")
        rgb = color(sog) or [255, 255, 255]
        bearing = vessel.get("heading") if vessel.get("heading") is not None else vessel.get("cog")
        part = vessel.get("particulars") or {}
        note = " (latest report)" if past else ""   # voyage data is today's, the position is not
        dest, eta = _text(vessel.get("destination")), _fmt_eta(vessel.get("eta"))
        rows = [("MMSI", vessel.get("mmsi")), ("IMO", vessel.get("imo")), ("Flag", vessel.get("flag")),
                ("Type", part.get("ship_type")),
                ("Speed", f"{sog:.1f} kn" if sog is not None else "not reported"),
                ("Course", f"{vessel['cog']:.0f}°" if vessel.get("cog") is not None else None),
                ("Status", vessel.get("nav_status_text")), ("Next port", dest and dest + note),
                ("ETA", eta and eta + note),
                ("Heard" if past else "Last heard", f"{_fmt_time(vessel.get('seen'))} ({_fmt_age(vessel.get('seen'))})"
                 if vessel.get("seen") else None)]
        body = "\n".join(f"{k}: {v}" for k, v in rows if v not in (None, ""))
        what = "last position in this period" if past else "last known position"
        here = [{"lon": vessel["lon"], "lat": vessel["lat"], "title": f"{name}: {what}",
                 "body": body, "label": name,
                 "angle": -float(bearing or 0), "icon": _arrow_icon(rgb), "fill": rgb + [255]}]
        layers.append(pdk.Layer("ScatterplotLayer", here, get_position="[lon, lat]",
                                get_fill_color=[255, 255, 255, 210], get_radius=1, radius_min_pixels=14, radius_max_pixels=14, pickable=True))
        if bearing is not None:
            layers.append(pdk.Layer("IconLayer", here, get_position="[lon, lat]", get_icon="icon", get_size=28,
                                    size_units='"pixels"', get_angle="angle", pickable=True))
        else:
            layers.append(pdk.Layer("ScatterplotLayer", here, get_position="[lon, lat]", get_fill_color="fill",
                                    get_line_color=OUTLINE + [255], stroked=True, line_width_min_pixels=2,
                                    get_radius=1, radius_min_pixels=8, radius_max_pixels=8, pickable=True))
        layers.append(pdk.Layer("TextLayer", here, get_position="[lon, lat]", get_text="label", get_size=13,
                                font_weight='"bold"', font_family='"system-ui, Helvetica, Arial, sans-serif"',
                                get_color=[25, 25, 25], get_pixel_offset=[0, -22],
                                outline_width=3, outline_color=[255, 255, 255, 230],
                                font_settings={"sdf": True}))

    # number of the first and last position, in the colours of the line's two ends; one on each side of its dot,
    # so both can be read when the vessel is back where it started
    marks = []
    if points:
        marks.append({"lon": points[0]["lon"], "lat": points[0]["lat"], "text": "1", "anchor": "end",
                      "offset": [-18, 0], "fill": _rgb(OLD_TO_NEW[0]), "ink": OUTLINE})
    if len(points) > 1:
        marks.append({"lon": points[-1]["lon"], "lat": points[-1]["lat"], "text": str(len(points)),
                      "anchor": "start", "offset": [18, 0], "fill": _rgb(OLD_TO_NEW[-1]), "ink": [255, 255, 255]})
    layers.append(pdk.Layer("TextLayer", marks, get_position="[lon, lat]", get_text="text", get_size=13,
                            font_weight='"bold"', font_family='"system-ui, Helvetica, Arial, sans-serif"',
                            get_color="ink", get_text_anchor="anchor", get_pixel_offset="offset", background=True,
                            get_background_color="fill", background_padding=[5, 3]))

    lats = [p["lat"] for p in points] + ([vessel["lat"]] if vessel.get("lat") is not None else [])
    lons = [p["lon"] for p in points] + ([vessel["lon"]] if vessel.get("lon") is not None else [])
    lat, lon, zoom = fit_view(lats, lons, width_px, height_px)
    return pdk.Deck(layers=layers, map_style=map_style,
                    initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom),
                    # Streamlit escapes the values, so they are plain text; pre-line keeps their line breaks
                    tooltip={"html": "<b>{title}</b><br/>{body}",
                             "style": {"fontSize": "12px", "maxWidth": "320px", "whiteSpace": "pre-line"}})


# ------------------------------------------------------------------------------------------------ Streamlit
def st_period(days: int = 7, key: str = "vessel_period") -> tuple[datetime, datetime]:
    """Start and finish pickers (date and time, UTC), by default the last `days` days up to now. Returns
    (start, end) for st_vessel_map or vessel_track."""
    import streamlit as st

    today = datetime.now(timezone.utc).date()
    c = st.columns(4)
    d0 = c[0].date_input("Start date (UTC)", today - timedelta(days=days), max_value=today, format="DD/MM/YYYY",
                         key=f"{key}_start_date")
    h0 = c[1].time_input("Start time (UTC)", time(0, 0), key=f"{key}_start_time")
    d1 = c[2].date_input("Finish date (UTC)", today, max_value=today, format="DD/MM/YYYY", key=f"{key}_end_date",
                         help=f"At most {MAX_TRACK_DAYS} days after the start. Longer periods are sampled more "
                              "sparsely (about 1,000 positions).")
    h1 = c[3].time_input("Finish time (UTC)", time(23, 59), key=f"{key}_end_time")
    return datetime.combine(d0, h0, tzinfo=timezone.utc), datetime.combine(d1, h1, tzinfo=timezone.utc)


def _fetch(mmsi, days, start, end):
    vessel = vessel_details(mmsi)
    if vessel is None:
        raise AISError(f"Open Waters has never heard MMSI {_mmsi(mmsi)}.", 404)
    points, info = vessel_track(mmsi, days=days, start=start, end=end) if (days or start) else ([], {})
    return vessel, points, info


def _try_land():
    """(land, error): offline or without shapely the map still draws, with every position joined."""
    try:
        return load_land(), None
    except Exception as e:  # noqa: BLE001
        log.warning("Land check unavailable: %s", e)
        return None, str(e)


def st_vessel_map(name: str, *, days: float = 7, start=None, end=None,
                  speed_range: tuple[float, float] = (0, 20), center_kn: float | None = None,
                  height: int = 500, cache_ttl: int = 300, key: str | None = None, land_min_km: float = 1.0,
                  **deck_kwargs) -> dict | None:
    """Draw the last known position and track of the vessel with this name in Streamlit: a one-line summary, the
    pydeck map, the legends and the source credits. When several vessels match the name, a list above the map
    chooses between them (the most recently heard first).
    The track covers start..end (dates, datetimes or ISO text, UTC; a finish date counts whole; no finish = now),
    else the last `days`. days=0 and no start: last position only. For a period that finished before the vessel
    was last heard, the arrow marks its last position in that period. Positions are left unjoined where the line
    would cross land_min_km of land. AIS answers are cached for cache_ttl seconds. Give a `key` when you draw the
    same name twice on a page. Returns the vessel dict (with `points` and `track_info` added), or None after
    showing an error. Extra keywords go to track_deck (gap_hours, map_style)."""
    import streamlit as st

    cached = st.cache_data(ttl=cache_ttl, show_spinner="Fetching AIS positions…")
    try:
        if start:
            track_period(start, end)   # a bad period fails before any request
        found = {str(v["mmsi"]): v for v in cached(match_vessels)(name)}
        mmsi = next(iter(found))
        if len(found) > 1:
            mmsi = st.selectbox(
                f"{len(found)} vessels match this name", list(found), key=f"vessel_pick_{key or name}",
                format_func=lambda m: " · ".join((
                    found[m]["name"], f"flag {found[m].get('flag') or '?'}", f"MMSI {m}",
                    "last heard " + (f"{found[m]['seen']:%Y-%m-%d}" if found[m]["seen"] else "?"))))
        vessel, points, info = cached(_fetch)(mmsi, days, start, end)
    except (AISError, ValueError, requests.RequestException) as e:
        st.error(str(e))
        return None

    seen, sog = vessel.get("seen"), vessel.get("sog")
    summary = [f"**{vessel.get('name') or '?'}**", f"MMSI {vessel.get('mmsi')}",
               f"IMO {vessel['imo']}" if vessel.get("imo") else "",
               f"last heard {_fmt_time(seen)} ({_fmt_age(seen)})" if seen else "never heard at a position",
               f"{sog:.1f} kn" if sog is not None else "", vessel.get("nav_status_text") or "",
               f"{len(points)} positions" if points else ("no positions in this period" if (days or start) else "")]
    st.markdown(" · ".join(x for x in summary if x))
    t0, t1 = _as_time(info.get("from")), _as_time(info.get("to"))
    if t0 and t1:
        asked = _moment(start)
        st.caption(f"Track period: {_fmt_time(t0)} → {_fmt_time(t1)}" + (
            f" (a track covers at most {MAX_TRACK_DAYS} days)" if asked and t0 - asked > timedelta(minutes=1) else ""))
    if not points and vessel.get("lat") is None:
        st.info("Open Waters has no position for this vessel in this period.")
        return {**vessel, "points": points, "track_info": info}
    if not points and t0:
        st.info("The vessel was not heard in this period: the map shows its last known position.")

    land, land_err = None, None
    if len(points) > 1:
        land, land_err = st.cache_resource(ttl=3600, show_spinner="Loading the coastline…")(_try_land)()
    deck = track_deck(points, vessel, info=info, speed_range=speed_range, center_kn=center_kn, land=land,
                      land_min_km=land_min_km, height_px=height, **deck_kwargs)
    st.pydeck_chart(deck, height=height, key=key)
    hollow = any(_num(p.get("sog")) is None for p in points)
    span = (points[0].get("time"), points[-1].get("time")) if len(points) > 1 else None
    st.markdown(legend_html(speed_range, center_kn, hollow, time_range=span), unsafe_allow_html=True)
    unjoined = sum(legs_over_land(points, land, land_min_km))
    if unjoined:
        st.caption(f"{unjoined} pair(s) of consecutive positions not joined: the straight line would cross land.")
    if land_err:
        st.caption(f"Land check unavailable, so the line may cross land: {land_err}")
    st.caption(credits(vessel, info))
    return {**vessel, "points": points, "track_info": info}


if __name__ == "__main__":   # demo page: streamlit run vessel_map.py
    import streamlit as st

    st.set_page_config(page_title="Vessel map", layout="wide")
    st.title("Vessel position and track")
    q_name = st.text_input("Vessel name", "EVER GIVEN")
    q_start, q_end = st_period()
    if q_name.strip():
        st_vessel_map(q_name, start=q_start, end=q_end)
