"""Live weather at ports (Open-Meteo) and active tropical cyclones (GDACS). No API keys needed."""
from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

log = logging.getLogger(__name__)
UA = {"User-Agent": "port-disruption-monitor/0.1"}
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
GDACS_LIST_URL = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH"
GDACS_GEOM_URL = "https://www.gdacs.org/gdacsapi/api/polygons/getgeometry"

# WMO weather codes (Open-Meteo) -> short description
WMO = {0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast", 45: "Fog", 48: "Freezing fog",
       51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle", 61: "Light rain", 63: "Rain",
       65: "Heavy rain", 66: "Freezing rain", 67: "Freezing rain", 71: "Light snow", 73: "Snow",
       75: "Heavy snow", 77: "Snow grains", 80: "Rain showers", 81: "Rain showers",
       82: "Violent rain showers", 85: "Snow showers", 86: "Snow showers", 95: "Thunderstorm",
       96: "Thunderstorm, hail", 99: "Thunderstorm, heavy hail"}



def weather_emoji(code, visibility_km=None) -> str:
    """One emoji per WMO code; low visibility without rain/fog code = dust or haze (common in the Gulf)."""
    if code is None or pd.isna(code):
        return "❔"
    code = int(code)
    if code >= 95:
        return "⛈️"
    if code in (71, 73, 75, 77, 85, 86):
        return "❄️"
    if code in (80, 81, 82):
        return "🌦️"
    if 51 <= code <= 67:
        return "🌧️"
    if code in (45, 48) or (visibility_km is not None and not pd.isna(visibility_km) and visibility_km < 2):
        return "🌫️"
    return {0: "☀️", 1: "🌤️", 2: "⛅", 3: "☁️"}.get(code, "🌡️")


DEFAULT_THRESHOLDS = {
    "watch": {"wind_kn": 22, "gust_kn": 30, "wave_m": 2.0, "visibility_km": 2.0},
    "warning": {"wind_kn": 34, "gust_kn": 41, "wave_m": 3.5, "visibility_km": 0.5},
}


def _as_list(x):
    return x if isinstance(x, list) else [x]


# ---------------------------------------------------------------- port weather
def fetch_port_weather(places: list[dict], thresholds: dict | None = None, timeout: int = 20) -> pd.DataFrame:
    """Current conditions for each place ({name, lat, lon, ...}). One batched request per API."""
    if not places:
        return pd.DataFrame()
    lat = ",".join(str(p["lat"]) for p in places)
    lon = ",".join(str(p["lon"]) for p in places)
    r = requests.get(FORECAST_URL, headers=UA, timeout=timeout, params={
        "latitude": lat, "longitude": lon, "wind_speed_unit": "kn", "timezone": "UTC",
        "current": "temperature_2m,weather_code,wind_speed_10m,wind_gusts_10m,wind_direction_10m,visibility"})
    r.raise_for_status()
    body = r.json()
    if isinstance(body, dict) and body.get("error"):
        raise RuntimeError(body.get("reason", "Open-Meteo error"))
    current = [b["current"] for b in _as_list(body)]

    waves: list[float | None] = [None] * len(places)
    try:  # waves are optional: inland grid cells or an API hiccup must not hide the wind data
        m = requests.get(MARINE_URL, headers=UA, timeout=timeout, params={
            "latitude": lat, "longitude": lon, "timezone": "UTC", "current": "wave_height"})
        m.raise_for_status()
        waves = [b.get("current", {}).get("wave_height") for b in _as_list(m.json())]
    except Exception as e:  # noqa: BLE001
        log.warning("Marine API failed: %s", e)

    rows = []
    for p, c, w in zip(places, current, waves):
        vis = c.get("visibility")
        rows.append({
            "name": p["name"], "unlocode": p.get("unlocode"), "lat": p["lat"], "lon": p["lon"],
            "conditions": WMO.get(c.get("weather_code"), "n/a"), "weather_code": c.get("weather_code"),
            "temp_c": c.get("temperature_2m"), "wind_kn": c.get("wind_speed_10m"),
            "gust_kn": c.get("wind_gusts_10m"), "wind_dir": c.get("wind_direction_10m"),
            "wave_m": w, "visibility_km": None if vis is None else round(vis / 1000, 1),
            "observed": c.get("time"),
        })
    df = pd.DataFrame(rows)
    df["risk"] = df.apply(lambda r: weather_risk(r, thresholds or DEFAULT_THRESHOLDS), axis=1)
    df["emoji"] = [weather_emoji(c, v) for c, v in zip(df["weather_code"], df["visibility_km"])]
    return df


def weather_reasons(row, thresholds: dict, level: str) -> list[str]:
    """Which limits of one level ('watch' or 'warning') the row breaches, e.g. ['gusts 45 kn ≥ 41']."""
    t, out = thresholds[level], []
    for col, key, label, unit in (("wind_kn", "wind_kn", "wind", "kn"), ("gust_kn", "gust_kn", "gusts", "kn"),
                                  ("wave_m", "wave_m", "waves", "m")):
        if _ge(row.get(col), t[key]):
            out.append(f"{label} {row[col]:g} {unit} ≥ {t[key]:g}")
    vis = row.get("visibility_km")
    if vis is not None and not pd.isna(vis) and vis < t["visibility_km"]:
        out.append(f"visibility {vis:g} km < {t['visibility_km']:g}")
    if level == "watch" and (row.get("weather_code") or 0) >= 95:
        out.append("thunderstorm")
    return out


def weather_risk(row, thresholds: dict) -> str:
    """'warning' / 'watch' / 'ok' from wind, gusts, waves, visibility and thunderstorms."""
    if weather_reasons(row, thresholds, "warning"):
        return "warning"
    if weather_reasons(row, thresholds, "watch"):
        return "watch"
    return "ok"


def weather_alerts(wx: pd.DataFrame, thresholds: dict | None = None) -> pd.DataFrame:
    """Ports on watch or warning, warnings first, with a readable 'reasons' column."""
    thresholds = thresholds or DEFAULT_THRESHOLDS
    if wx.empty:
        return wx
    out = wx[wx["risk"] != "ok"].copy()
    out["reasons"] = [", ".join(weather_reasons(r, thresholds, r["risk"])) for _, r in out.iterrows()]
    return out.sort_values("risk", key=lambda c: c.map({"warning": 0, "watch": 1}))


def weather_exposure(alerts: pd.DataFrame, schedule: pd.DataFrame, hours: int = 48) -> pd.DataFrame:
    """Scheduled calls at alerted ports with an ETA in the next `hours`."""
    if alerts.empty or schedule is None or schedule.empty:
        return pd.DataFrame()
    now = pd.Timestamp.now(tz="UTC")
    calls = schedule[(schedule["eta"] >= now - pd.Timedelta(hours=12)) &
                     (schedule["eta"] <= now + pd.Timedelta(hours=hours)) &
                     (schedule["port_unlocode"].isin(alerts["unlocode"]))]
    return calls[["vessel", "voyage", "port_unlocode", "port_name", "eta"]].sort_values("eta")


def _ge(v, limit) -> bool:
    return v is not None and not pd.isna(v) and v >= limit


# ---------------------------------------------------------------- tropical cyclones
def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(a))


def fetch_cyclones(places: list[dict], days: int = 10, timeout: int = 25) -> pd.DataFrame:
    """Tropical cyclones GDACS currently tracks worldwide, with the nearest monitored port/place."""
    today = datetime.now(timezone.utc).date()
    r = requests.get(GDACS_LIST_URL, headers=UA, timeout=timeout, params={
        "eventlist": "TC", "fromdate": str(today - timedelta(days=days)), "todate": str(today),
        "alertlevel": "green;orange;red"})
    r.raise_for_status()
    rows = []
    for f in r.json().get("features", []):
        p = f["properties"]
        if str(p.get("iscurrent")).lower() != "true" or f["geometry"]["type"] != "Point":
            continue
        lon, lat = f["geometry"]["coordinates"][:2]
        sev = p.get("severitydata") or {}
        wind_kmh = sev.get("severity")
        near = min(places, key=lambda q: haversine_km(lat, lon, q["lat"], q["lon"])) if places else None
        rows.append({
            "name": p.get("eventname") or p.get("name"), "eventid": p["eventid"], "episodeid": p["episodeid"],
            "lat": lat, "lon": lon, "alert": p.get("alertlevel"),
            "wind_kmh": round(wind_kmh) if wind_kmh else None,
            "wind_kn": round(wind_kmh / 1.852) if wind_kmh else None,
            "category": sev.get("severitytext"),
            "nearest": near["name"] if near else None,
            "distance_km": round(haversine_km(lat, lon, near["lat"], near["lon"])) if near else None,
            "updated": p.get("datemodified"), "report": (p.get("url") or {}).get("report"),
        })
    return pd.DataFrame(rows).sort_values("distance_km") if rows else pd.DataFrame()


def fetch_cyclone_geometry(eventid, episodeid, timeout: int = 90, retries: int = 1) -> dict:
    """Observed/forecast track (lines), forecast cone and wind-buffer polygons for one storm.

    GDACS answers this endpoint in anything from ~5 s to ~90 s, so the timeout is generous and a
    timed-out call is retried once. Per-point circles (Point_Polygon_Point_*) are skipped: they
    only clutter the map.
    """
    for attempt in range(retries + 1):
        try:
            r = requests.get(GDACS_GEOM_URL, headers=UA, timeout=timeout,
                             params={"eventtype": "TC", "eventid": eventid, "episodeid": episodeid})
            r.raise_for_status()
            break
        except requests.Timeout:
            if attempt == retries:
                raise
    paths, cones, winds, points = [], [], [], []
    for f in r.json().get("features", []):
        g, cls = f.get("geometry") or {}, str(f["properties"].get("Class", ""))
        t, coords = g.get("type"), g.get("coordinates")
        if t in ("Polygon", "MultiPolygon"):
            rings = [coords[0]] if t == "Polygon" else [poly[0] for poly in coords]
            if cls == "Poly_Cones":
                cones.extend({"ring": ring, "kind": "forecast cone"} for ring in rings)
            elif cls.startswith("Poly_"):                     # Poly_Green / Poly_Orange / Poly_Red
                level = cls.removeprefix("Poly_")
                winds.extend({"ring": ring, "kind": f"{level} wind buffer", "level": level} for ring in rings)
        elif t == "LineString":
            paths.append(coords)
        elif t == "MultiLineString":
            paths.extend(coords)
        elif t == "Point" and "Point_" in cls and cls != "Point_Centroid":
            points.append(coords[:2])
    if not paths and len(points) > 1:  # some episodes only carry track points: join them
        paths.append(points)
    return {"paths": paths, "cones": cones, "winds": winds, "polygons": cones + winds}


def cyclones_near_ports(places: list[dict], radius_km: float, close_km: float = 300) -> pd.DataFrame:
    """Active storms within radius_km of at least one place, with every place in range listed."""
    tc = fetch_cyclones(places)
    if tc.empty:
        return tc
    tc = tc[tc["distance_km"] <= radius_km].copy()

    def in_range(r):
        hits = sorted(((round(haversine_km(r["lat"], r["lon"], q["lat"], q["lon"])), q) for q in places),
                      key=lambda x: x[0])
        return [{"name": q["name"], "unlocode": q.get("unlocode"), "km": km} for km, q in hits if km <= radius_km]

    tc["ports_in_range"] = tc.apply(in_range, axis=1) if not tc.empty else []
    tc["proximity"] = tc["distance_km"].apply(lambda d: "close" if d <= close_km else "in range")
    return tc


def cyclone_exposure(tc: pd.DataFrame, schedule: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    """Scheduled calls in the next horizon_days at ports within range of each storm."""
    if tc.empty or schedule.empty:
        return pd.DataFrame()
    now = pd.Timestamp.now(tz="UTC")
    window = schedule[(schedule["eta"] >= now - pd.Timedelta(days=1)) &
                      (schedule["eta"] <= now + pd.Timedelta(days=horizon_days))]
    hits = []
    for _, r in tc.iterrows():
        km = {p["unlocode"]: p["km"] for p in r["ports_in_range"]}
        m = window[window["port_unlocode"].isin(km)]
        hits.append(m.assign(storm=r["name"], eventid=r["eventid"], km_from_storm=m["port_unlocode"].map(km)))
    out = pd.concat(hits, ignore_index=True) if hits else pd.DataFrame()
    return out[["storm", "eventid", "vessel", "voyage", "port_name", "eta", "km_from_storm"]] if not out.empty else out


def ports_in_range_text(ports: list[dict], limit: int = 4) -> str:
    txt = ", ".join(f"{p['name']} ({p['km']:,} km)" for p in ports[:limit])
    return txt + (f" +{len(ports) - limit} more" if len(ports) > limit else "")
